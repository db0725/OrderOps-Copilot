"""SSE 全链路流式对话、HITL 审批恢复与会话状态查询路由。"""

from __future__ import annotations

import contextlib
import json
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from orderops.api.runtime import AppRuntime
from orderops.api.schemas import ChatStreamRequest, HITLResumeRequest
from orderops.observability import TurnTraceAccumulator, extract_token_usage

router = APIRouter(prefix="/api/chat", tags=["chat"])

GRAPH_NODE_NAMES = frozenset(
    {
        "compact",
        "router",
        "direct_reply",
        "clarify",
        "policy_rag",
        "planner",
        "mcp_read",
        "guard",
        "hitl",
        "mcp_write",
    }
)
STREAMABLE_NODES = frozenset({"planner", "clarify", "direct_reply"})


def format_sse(event: str, data: dict[str, Any]) -> str:
    """格式化标准 SSE 事件帧。"""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _extract_chunk_text(chunk: Any) -> str:
    if chunk is None:
        return ""
    content = getattr(chunk, "content", chunk)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text") or ""))
        return "".join(parts)
    return ""


def _extract_last_ai_text(messages: list[Any]) -> str:
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and str(msg.content or "").strip():
            return str(msg.content)
        if isinstance(msg, dict) and msg.get("type") == "ai" and msg.get("content"):
            return str(msg["content"])
    return ""


def _build_state_snapshot_payload(
    values: dict[str, Any],
    *,
    interrupted: bool,
) -> dict[str, Any]:
    return {
        "intent": values.get("intent", ""),
        "sub_intents": values.get("sub_intents", []),
        "intent_changed": bool(values.get("intent_changed", False)),
        "intent_switch_count": int(values.get("intent_switch_count", 0)),
        "route_target": values.get("route_target", ""),
        "risk_flags": values.get("risk_flags", []),
        "slots": values.get("slots", {}),
        "missing_slots": values.get("missing_slots", []),
        "policy_refs": values.get("policy_refs", []),
        "recalled_memories": values.get("recalled_memories", []),
        "last_guardrail_events": values.get("last_guardrail_events", []),
        "last_tool_receipts": values.get("last_tool_receipts", []),
        "conversation_summary": values.get("conversation_summary", ""),
        "compaction_count": int(values.get("compaction_count", 0)),
        "interrupted": interrupted,
    }


async def _run_memory_evolution_safe(
    runtime: AppRuntime,
    *,
    user_id: str,
    user_text: str,
    assistant_text: str,
    session_id: str,
) -> None:
    if runtime.memory_engine is None or not user_text.strip():
        return
    # 后台记忆抽取异常不得影响主链路服务
    with contextlib.suppress(Exception):
        await runtime.memory_engine.extract_and_evolve(
            user_id,
            user_text,
            assistant_text,
            session_id=session_id,
        )


async def _stream_graph_turn(
    runtime: AppRuntime,
    *,
    graph_input: Any,
    actor_user_id: str,
    session_id: str,
    thread_id: str,
    user_text_for_memory: str = "",
) -> AsyncIterator[str]:
    graph = await runtime.get_graph(actor_user_id, session_id)
    run_cfg = {"configurable": {"thread_id": thread_id}}
    turn_idx = runtime.trace_repo.count_turns(session_id)
    acc = TurnTraceAccumulator(
        session_id=session_id,
        thread_id=thread_id,
        user_id=actor_user_id,
        turn_index=turn_idx,
        model_name=runtime.settings.openai_model,
    )

    emitted_tokens = False
    streamed_parts: list[str] = []

    try:
        async for ev in graph.astream_events(graph_input, config=run_cfg, version="v2"):
            ev_type = ev.get("event", "")
            ev_name = ev.get("name", "")
            meta = ev.get("metadata") or {}
            lg_node = meta.get("langgraph_node", "")

            if ev_type == "on_chain_start" and ev_name in GRAPH_NODE_NAMES and lg_node == ev_name:
                acc.start_node(ev_name)
                yield format_sse("node_start", {"node": ev_name})
            elif ev_type == "on_chain_end" and ev_name in GRAPH_NODE_NAMES and lg_node == ev_name:
                elapsed = acc.end_node(ev_name)
                yield format_sse("node_end", {"node": ev_name, "elapsed_ms": elapsed})
            elif ev_type == "on_chat_model_stream" and lg_node in STREAMABLE_NODES:
                chunk_text = _extract_chunk_text((ev.get("data") or {}).get("chunk"))
                if chunk_text:
                    acc.mark_first_token()
                    emitted_tokens = True
                    streamed_parts.append(chunk_text)
                    yield format_sse("token", {"text": chunk_text, "node": lg_node})
            elif ev_type == "on_chat_model_end":
                output_obj = (ev.get("data") or {}).get("output")
                p_tok, c_tok, cached_tok = extract_token_usage(output_obj)
                if p_tok or c_tok:
                    acc.add_usage(p_tok, c_tok, cached_tok)

        state_snap = await graph.aget_state(run_cfg)
        values = (
            state_snap.values
            if state_snap is not None and isinstance(state_snap.values, dict)
            else {}
        )
        interrupts = [
            intr.value
            for task in (getattr(state_snap, "tasks", None) or ())
            for intr in (getattr(task, "interrupts", None) or ())
        ]

        if interrupts:
            acc.hitl_triggered = True
            yield format_sse("hitl_interrupt", interrupts[0])
        elif not emitted_tokens:
            final_text = _extract_last_ai_text(list(values.get("messages") or []))
            if final_text:
                acc.mark_first_token()
                streamed_parts.append(final_text)
                yield format_sse(
                    "token",
                    {"text": final_text, "node": values.get("route_target", "planner")},
                )

        acc.intent = str(values.get("intent") or "")
        acc.route_target = str(values.get("route_target") or "")
        guard_events = list(values.get("last_guardrail_events") or [])
        if any(g.get("decision") in {"block", "escalate_required"} for g in guard_events):
            acc.guardrail_triggered = True

        yield format_sse(
            "state_update",
            _build_state_snapshot_payload(values, interrupted=bool(interrupts)),
        )

        trace_record = acc.to_record()
        runtime.trace_repo.save_trace(trace_record)
        yield format_sse("trace_metrics", trace_record)

        if not interrupts and user_text_for_memory.strip():
            runtime.schedule_background_task(
                _run_memory_evolution_safe(
                    runtime,
                    user_id=actor_user_id,
                    user_text=user_text_for_memory,
                    assistant_text="".join(streamed_parts),
                    session_id=session_id,
                )
            )

        yield format_sse(
            "done",
            {
                "thread_id": thread_id,
                "interrupted": bool(interrupts),
                "trace_id": trace_record["trace_id"],
            },
        )
    except Exception as exc:
        acc.error_message = str(exc)
        trace_record = acc.to_record()
        runtime.trace_repo.save_trace(trace_record)
        yield format_sse("error", {"message": str(exc), "trace_id": trace_record["trace_id"]})
        yield format_sse("done", {"thread_id": thread_id, "interrupted": False, "error": True})


@router.post("/stream")
async def chat_stream(req: ChatStreamRequest, request: Request) -> StreamingResponse:
    """全链路流式对话 SSE 接口（node_start/token/hitl_interrupt/state_update/trace_metrics）。"""
    runtime: AppRuntime = request.app.state.runtime
    graph_input = {
        "messages": [HumanMessage(content=req.message)],
        "actor_user_id": req.actor_user_id,
        "session_id": req.session_id,
        "thread_id": req.thread_id,
        "locale": req.locale,
    }
    return StreamingResponse(
        _stream_graph_turn(
            runtime,
            graph_input=graph_input,
            actor_user_id=req.actor_user_id,
            session_id=req.session_id,
            thread_id=req.thread_id,
            user_text_for_memory=req.message,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/resume")
async def chat_resume(req: HITLResumeRequest, request: Request) -> StreamingResponse:
    """HITL 审批确认/拒绝/修改参数恢复流式接口（Command(resume=...)）。"""
    runtime: AppRuntime = request.app.state.runtime
    resume_cmd = Command(
        resume={
            "action": req.action,
            "edited_args": req.edited_args,
            "comment": req.comment,
        }
    )
    return StreamingResponse(
        _stream_graph_turn(
            runtime,
            graph_input=resume_cmd,
            actor_user_id=req.actor_user_id,
            session_id=req.session_id,
            thread_id=req.thread_id,
            user_text_for_memory="",
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/state/{thread_id}")
async def get_thread_state(
    thread_id: str,
    request: Request,
    actor_user_id: str = "U1001",
    session_id: str = "web_default",
) -> dict[str, Any]:
    """查询指定 thread_id 的最新 LangGraph 状态快照与挂起审批信息。"""
    runtime: AppRuntime = request.app.state.runtime
    try:
        graph = await runtime.get_graph(actor_user_id, session_id)
        snap = await graph.aget_state({"configurable": {"thread_id": thread_id}})
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    values = snap.values if snap is not None and isinstance(snap.values, dict) else {}
    interrupts = [
        intr.value
        for task in (getattr(snap, "tasks", None) or ())
        for intr in (getattr(task, "interrupts", None) or ())
    ]
    return {
        "ok": True,
        "thread_id": thread_id,
        "state": _build_state_snapshot_payload(values, interrupted=bool(interrupts)),
        "interrupt": interrupts[0] if interrupts else None,
    }
