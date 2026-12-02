"""Phase 3 验收测试：跨会话记忆冲突演化、TTFT/Cost 监控与 FastAPI 全链路 SSE/HITL/回滚接口。"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
from langchain_core.messages import AIMessage, AnyMessage, ToolMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from orderops.agent import RouterDecision, SlotPatch, build_orderops_graph
from orderops.api import create_app
from orderops.clock import DEFAULT_SEED_NOW_ISO
from orderops.config import Settings
from orderops.db import BusinessRepository
from orderops.mcp_server import MCPBusinessClient
from orderops.memory import MemoryEvolutionEngine
from orderops.observability import (
    TraceRepository,
    compute_kv_cache_hit_rate,
    estimate_cost_usd,
)


class _FakeStructuredInvoker:
    def __init__(self, router_fn: Callable[[list[AnyMessage]], RouterDecision]) -> None:
        self._router_fn = router_fn

    async def ainvoke(self, messages: list[AnyMessage]) -> RouterDecision:
        return self._router_fn(messages)


class _FakeFastLLM:
    def __init__(self, router_fn: Callable[[list[AnyMessage]], RouterDecision]) -> None:
        self._router_fn = router_fn

    def with_structured_output(self, _schema: Any) -> _FakeStructuredInvoker:
        return _FakeStructuredInvoker(self._router_fn)

    async def ainvoke(self, messages: list[AnyMessage]) -> AIMessage:
        return AIMessage(content=f"澄清上下文：{messages[-1].content}")


class _FakeBoundPlanner:
    def __init__(self, planner_fn: Callable[[list[AnyMessage]], AIMessage]) -> None:
        self._planner_fn = planner_fn

    async def ainvoke(self, messages: list[AnyMessage]) -> AIMessage:
        return self._planner_fn(messages)


class _FakePlannerLLM:
    def __init__(self, planner_fn: Callable[[list[AnyMessage]], AIMessage]) -> None:
        self._planner_fn = planner_fn

    def bind_tools(self, _tools: list[Any]) -> _FakeBoundPlanner:
        return _FakeBoundPlanner(self._planner_fn)


def _parse_sse_stream(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        ev_name = "message"
        ev_data = "{}"
        for line in block.splitlines():
            if line.startswith("event:"):
                ev_name = line[6:].strip()
            elif line.startswith("data:"):
                ev_data = line[5:].strip()
        events.append((ev_name, json.loads(ev_data)))
    return events


async def test_memory_evolution_add_noop_update_invalidate_and_recall(
    seeded_business_db: Path,
    runtime_db: Path,
    temp_db_paths: dict[str, Path],
    test_settings: Settings,
) -> None:
    engine = MemoryEvolutionEngine(runtime_db)

    # 1. ADD：首次抽取尺码、退回偏好与城市
    ev1 = await engine.extract_and_evolve(
        "U1001",
        "我平时穿L码，以后退货习惯上门取件，目前住在上海市",
        session_id="sess_1",
    )
    assert [e.operation for e in ev1] == ["ADD", "ADD", "ADD"]
    active1 = {m.slot_key: m for m in engine.store.list_memories("U1001")}
    assert active1["clothing_size"].structured_value == {"size": "L"}
    assert active1["default_city"].structured_value == {"city": "上海市"}
    assert active1["return_method"].structured_value == {"return_method": "doorstep_pickup"}

    # 2. NOOP：重复表述同一偏好不重复新增
    ev2 = await engine.extract_and_evolve("U1001", "我平时穿L码", session_id="sess_2")
    assert [e.operation for e in ev2] == ["NOOP"]
    assert len(engine.store.list_memories("U1001")) == 3

    # 3. UPDATE：搬家到杭州 + 改穿 XL 码 -> 覆盖旧记忆并写入 superseded_by
    old_city_id = active1["default_city"].memory_id
    ev3 = await engine.extract_and_evolve(
        "U1001",
        "我最近搬家到杭州市了，以后改穿XL码",
        session_id="sess_3",
    )
    assert sorted(e.operation for e in ev3) == ["UPDATE", "UPDATE"]
    old_city_item = engine.store.get_memory(old_city_id)
    assert old_city_item is not None
    assert old_city_item.status == "superseded"
    assert old_city_item.superseded_by is not None

    active3 = {m.slot_key: m for m in engine.store.list_memories("U1001")}
    assert active3["default_city"].structured_value == {"city": "杭州市"}
    assert active3["clothing_size"].structured_value == {"size": "XL"}

    # 4. INVALIDATE：废止尺码与默认退回方式，仅保留杭州市
    ev4 = await engine.extract_and_evolve(
        "U1001",
        "忘记我的尺码吧，以后不再用默认退回方式",
        session_id="sess_4",
    )
    assert [e.operation for e in ev4] == ["INVALIDATE", "INVALIDATE"]
    active4 = engine.store.list_memories("U1001")
    assert len(active4) == 1
    assert active4[0].slot_key == "default_city"
    assert "杭州市" in active4[0].content

    # 5. 跨会话在 policy_rag 节点召回验证：只召回 active 杭州市，不召回 superseded 上海市
    async with (
        MCPBusinessClient(
            business_db_path=seeded_business_db,
            runtime_db_path=runtime_db,
            clock_override_iso=DEFAULT_SEED_NOW_ISO,
        ) as mcp_client,
        AsyncSqliteSaver.from_conn_string(str(temp_db_paths["checkpoint"])) as checkpointer,
    ):
        await checkpointer.setup()
        graph = await build_orderops_graph(
            mcp_client=mcp_client,
            actor_user_id="U1001",
            session_id="sess_recall",
            checkpointer=checkpointer,
            business_db_path=seeded_business_db,
            runtime_db_path=runtime_db,
            settings=test_settings,
            fast_llm=_FakeFastLLM(
                lambda _m: RouterDecision(
                    primary_intent="order_query",
                    route_target="policy_rag",
                )
            ),
            planner_llm=_FakePlannerLLM(lambda _m: AIMessage(content="已收到您的查询。")),
        )
        res = await graph.ainvoke(
            {
                "messages": [{"role": "user", "content": "查一下我的订单"}],
                "actor_user_id": "U1001",
                "session_id": "sess_recall",
                "thread_id": "th_recall",
            },
            config={"configurable": {"thread_id": "th_recall"}},
        )
        recalled_contents = [m["content"] for m in res["recalled_memories"]]
        assert len(recalled_contents) == 1
        assert "杭州市" in recalled_contents[0]
        assert not any("上海市" in c for c in recalled_contents)


def test_observability_pricing_and_trace_summary(runtime_db: Path) -> None:
    assert compute_kv_cache_hit_rate(1000, 750) == 0.75
    cost = estimate_cost_usd(
        "deepseek-chat",
        prompt_tokens=1000,
        completion_tokens=500,
        cached_tokens=500,
    )
    # 500 uncached * 0.27/1M + 500 cached * 0.07/1M + 500 out * 1.10/1M
    expected = round((500 * 0.27 + 500 * 0.07 + 500 * 1.10) / 1_000_000.0, 8)
    assert cost == expected

    repo = TraceRepository(runtime_db)
    for idx, (ttft, lat) in enumerate(((120.0, 400.0), (240.0, 800.0), (180.0, 600.0))):
        repo.save_trace(
            {
                "trace_id": f"TRC_T{idx}",
                "session_id": "sess_obs",
                "thread_id": "th_obs",
                "user_id": "U1001",
                "turn_index": idx,
                "ttft_ms": ttft,
                "total_latency_ms": lat,
                "prompt_tokens": 1000,
                "completion_tokens": 200,
                "cached_tokens": 600,
                "kv_cache_hit_rate": 0.6,
                "estimated_cost_usd": 0.0005,
                "intent": "order_query",
                "route_target": "policy_rag",
                "guardrail_triggered": 1 if idx == 1 else 0,
                "hitl_triggered": 1 if idx == 2 else 0,
                "node_timings": {"router": 12.0, "planner": 250.0},
            }
        )

    summary = repo.get_metrics_summary("sess_obs")
    assert summary["total_turns"] == 3
    assert summary["ttft_p50_ms"] == 180.0
    assert summary["latency_p50_ms"] == 600.0
    assert summary["avg_kv_cache_hit_rate"] == 0.6
    assert summary["guardrail_triggers"] == 1
    assert summary["hitl_triggers"] == 1


async def test_fastapi_sse_stream_hitl_rollback_and_memory_endpoints(
    seeded_business_db: Path,
    runtime_db: Path,
    test_settings: Settings,
    frozen_seed_clock: None,
) -> None:
    repo = BusinessRepository(seeded_business_db)

    def router_fn(msgs: list[AnyMessage]) -> RouterDecision:
        txt = str(msgs[-1].content).split("最新用户输入:", 1)[-1]
        if "改地址" in txt:
            return RouterDecision(
                primary_intent="modify_address",
                slot_updates=SlotPatch(order_id="ORD20261130002", address_id="ADDR002"),
                route_target="policy_rag",
            )
        return RouterDecision(
            primary_intent="order_query",
            route_target="policy_rag",
        )

    def planner_fn(msgs: list[AnyMessage]) -> AIMessage:
        last = msgs[-1]
        if isinstance(last, ToolMessage):
            payload = json.loads(str(last.content))
            return AIMessage(
                content=f"改址已完成！审计编号：{payload.get('audit_id')}"
            )
        user_txt = str(last.content)
        if "改地址" in user_txt:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_sse_addr",
                        "name": "modify_shipping_address",
                        "args": {"order_id": "ORD20261130002", "address_id": "ADDR002"},
                    }
                ],
            )
        return AIMessage(content="已记录您的常用尺码，您当前有 4 笔订单。")

    app = create_app(
        settings=test_settings,
        fast_llm=_FakeFastLLM(router_fn),
        planner_llm=_FakePlannerLLM(planner_fn),
    )

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. 前端页面与防缓存头校验
            idx_resp = await client.get("/")
            assert idx_resp.status_code == 200
            assert "no-cache" in idx_resp.headers.get("cache-control", "")
            assert "OrderOps Copilot" in idx_resp.text

            js_resp = await client.get("/static/app.js")
            assert js_resp.status_code == 200

            # 2. 健康检查（密钥脱敏）、用户列表与数据库概览
            health = (await client.get("/api/health")).json()
            assert health["ok"] is True
            assert health["mcp_connected"] is True
            assert "sk-test-secret-1234567890" not in json.dumps(health)

            users_resp = (await client.get("/api/users")).json()
            assert len(users_resp["users"]) == 4

            db_ov = (await client.get("/api/db/overview")).json()
            assert db_ov["table_counts"]["orders"] == 10

            # 3. 普通 SSE 对话 + 后台长期记忆自动抽取
            sse_res1 = await client.post(
                "/api/chat/stream",
                json={
                    "message": "我平时穿L码，帮我查下订单",
                    "actor_user_id": "U1001",
                    "session_id": "sess_api_1",
                    "thread_id": "th_api_1",
                },
            )
            assert sse_res1.status_code == 200
            events1 = _parse_sse_stream(sse_res1.text)
            ev_names1 = [e[0] for e in events1]
            assert "node_start" in ev_names1
            assert "token" in ev_names1
            assert "state_update" in ev_names1
            assert "trace_metrics" in ev_names1
            assert ev_names1[-1] == "done"

            await app.state.runtime.drain_background_tasks()
            mem_after_chat = (await client.get("/api/memories/U1001")).json()
            assert any(
                m["slot_key"] == "clothing_size" and m["structured_value"] == {"size": "L"}
                for m in mem_after_chat["active_memories"]
            )

            # 4. HITL 暂停 SSE -> 状态查询 -> Approve 恢复 SSE -> 一键回滚
            sse_hitl = await client.post(
                "/api/chat/stream",
                json={
                    "message": "请把订单 ORD20261130002 改地址到 ADDR002",
                    "actor_user_id": "U1001",
                    "session_id": "sess_api_2",
                    "thread_id": "th_api_2",
                },
            )
            events_hitl = _parse_sse_stream(sse_hitl.text)
            hitl_ev = next(data for name, data in events_hitl if name == "hitl_interrupt")
            assert hitl_ev["approvals"][0]["tool_name"] == "modify_shipping_address"
            assert repo.get_order_detail("ORD20261130002")["shipping_district"] == "浦东新区"

            st_resp = (
                await client.get(
                    "/api/chat/state/th_api_2",
                    params={"actor_user_id": "U1001", "session_id": "sess_api_2"},
                )
            ).json()
            assert st_resp["state"]["interrupted"] is True
            assert st_resp["interrupt"] is not None

            sse_resume = await client.post(
                "/api/chat/resume",
                json={
                    "actor_user_id": "U1001",
                    "session_id": "sess_api_2",
                    "thread_id": "th_api_2",
                    "action": "approve",
                },
            )
            events_res = _parse_sse_stream(sse_resume.text)
            token_text = "".join(d["text"] for n, d in events_res if n == "token")
            assert "改址已完成" in token_text
            assert repo.get_order_detail("ORD20261130002")["shipping_district"] == "徐汇区"

            # 从概览获取 audit_id 并执行工作台一键回滚
            ov_after = (await client.get("/api/db/overview", params={"user_id": "U1001"})).json()
            latest_audit_id = ov_after["audit_logs"][0]["audit_id"]
            rb_resp = await client.post(
                f"/api/db/rollback/{latest_audit_id}",
                json={"reason": "api_undo_test", "actor_user_id": "U1001"},
            )
            assert rb_resp.status_code == 200
            assert repo.get_order_detail("ORD20261130002")["shipping_district"] == "浦东新区"

            # 5. 记忆演化测试接口 + 手动废止 + 删除 + Trace 汇总
            evo1 = (
                await client.post(
                    "/api/memories/U1001/evolve",
                    json={"text": "我搬家到杭州市了", "session_id": "s_evo1"},
                )
            ).json()
            assert evo1["events"][0]["operation"] == "ADD"

            evo2 = (
                await client.post(
                    "/api/memories/U1001/evolve",
                    json={"text": "我最近搬家到成都市了", "session_id": "s_evo2"},
                )
            ).json()
            assert evo2["events"][0]["operation"] == "UPDATE"
            city_mem = next(
                m for m in evo2["active_memories"] if m["slot_key"] == "default_city"
            )
            assert city_mem["structured_value"]["city"] == "成都市"

            inv_resp = await client.post(
                f"/api/memories/{city_mem['memory_id']}/invalidate",
                json={"reason": "test_inv"},
            )
            assert inv_resp.status_code == 200

            del_resp = await client.delete(f"/api/memories/{city_mem['memory_id']}")
            assert del_resp.status_code == 200

            traces_resp = (await client.get("/api/traces")).json()
            assert traces_resp["summary"]["total_turns"] >= 3
