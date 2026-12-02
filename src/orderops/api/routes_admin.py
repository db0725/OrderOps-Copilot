"""工作台管理接口：健康检查、用户切换、数据库查看/重置/回滚、长期记忆与 Trace 指标。"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request

from orderops.api.runtime import AppRuntime
from orderops.api.schemas import (
    MemoryCreateRequest,
    MemoryEvolveRequest,
    MemoryInvalidateRequest,
    RollbackRequest,
)
from orderops.db import get_connection, reset_and_seed_business_db
from orderops.memory import MemoryCandidate

router = APIRouter(prefix="/api", tags=["admin"])


@router.get("/health")
async def health_check(request: Request) -> dict[str, Any]:
    """服务健康检查与脱敏配置摘要。"""
    runtime: AppRuntime = request.app.state.runtime
    counts = runtime.biz_repo.get_table_counts()
    return {
        "ok": True,
        "service": "orderops-copilot",
        "mcp_connected": runtime.mcp_client is not None,
        "checkpointer_ready": runtime.checkpointer is not None,
        "table_counts": counts,
        "settings": runtime.settings.safe_dump(),
    }


@router.get("/users")
async def list_users(request: Request) -> dict[str, Any]:
    """列出全部可选演示用户（手机号掩码脱敏）。"""
    runtime: AppRuntime = request.app.state.runtime
    conn = get_connection(runtime.biz_db)
    try:
        rows = conn.execute(
            """
            SELECT user_id, name, phone_last4, vip_level, account_status
            FROM users
            ORDER BY user_id;
            """
        ).fetchall()
        users = []
        for row in rows:
            d = dict(row)
            d["phone_masked"] = f"***{d['phone_last4']}"
            users.append(d)
        return {"ok": True, "users": users}
    finally:
        conn.close()


@router.get("/db/overview")
async def db_overview(request: Request, user_id: str | None = None) -> dict[str, Any]:
    """返回业务库实时全表快照、表行数及策略拦截审计事件。"""
    runtime: AppRuntime = request.app.state.runtime
    snap = runtime.biz_repo.export_business_snapshot()
    counts = runtime.biz_repo.get_table_counts()

    # 敏感手机号统一掩码脱敏后再输出给工作台视图
    orders = []
    for o in snap["orders"]:
        if user_id and o["user_id"] != user_id:
            continue
        item = dict(o)
        raw_phone = str(item.get("shipping_phone") or "")
        item["shipping_phone"] = (
            f"{raw_phone[:3]}****{raw_phone[-4:]}" if len(raw_phone) >= 7 else "***"
        )
        orders.append(item)

    audit_logs = list(reversed(snap["audit_logs"]))[:30]
    policy_audits = runtime.trace_repo.list_policy_audit_events(limit=30)
    return {
        "ok": True,
        "table_counts": counts,
        "orders": orders,
        "order_items": snap["order_items"],
        "skus": snap["skus"],
        "after_sales_tickets": list(reversed(snap["after_sales_tickets"])),
        "payment_refund_ledger": list(reversed(snap["payment_refund_ledger"])),
        "audit_logs": audit_logs,
        "policy_audit_events": policy_audits,
    }


@router.post("/db/reset")
async def reset_database(request: Request) -> dict[str, Any]:
    """一键将业务中台数据库重置为确定性种子数据。"""
    runtime: AppRuntime = request.app.state.runtime
    counts = reset_and_seed_business_db(runtime.biz_db)
    return {"ok": True, "message": "业务数据库已重置为初始种子状态。", "table_counts": counts}


@router.post("/db/rollback/{audit_id}")
async def rollback_by_audit_id(
    audit_id: str,
    req: RollbackRequest,
    request: Request,
) -> dict[str, Any]:
    """通过 MCP Server 对指定审计记录执行单步原子回滚（LIFO + 版本号校验）。"""
    runtime: AppRuntime = request.app.state.runtime
    if runtime.mcp_client is None:
        raise HTTPException(status_code=503, detail="MCP 服务尚未就绪。")
    result = await runtime.mcp_client.call_tool(
        "rollback_transaction",
        {
            "audit_id": audit_id,
            "reason": req.reason,
            "actor_user_id": req.actor_user_id,
        },
    )
    if not result.get("ok"):
        raise HTTPException(status_code=409, detail=result.get("error") or "回滚被拒绝")
    return result


@router.get("/memories/{user_id}")
async def get_user_memories(user_id: str, request: Request) -> dict[str, Any]:
    """查看指定用户的 active 长期记忆、历史被覆盖记录与演化流水。"""
    runtime: AppRuntime = request.app.state.runtime
    if runtime.memory_engine is None:
        raise HTTPException(status_code=503, detail="记忆引擎尚未初始化。")
    return {"ok": True, **runtime.memory_engine.get_snapshot(user_id)}


@router.post("/memories/{user_id}")
async def upsert_user_memory(
    user_id: str,
    req: MemoryCreateRequest,
    request: Request,
) -> dict[str, Any]:
    """工作台手动写入或冲突更新一条用户记忆。"""
    runtime: AppRuntime = request.app.state.runtime
    if runtime.memory_engine is None:
        raise HTTPException(status_code=503, detail="记忆引擎尚未初始化。")
    candidate = MemoryCandidate(
        category=req.category,
        slot_key=req.slot_key,
        content=req.content,
        structured_value=req.structured_value or {"value": req.content},
        intent_op="upsert",
        confidence=req.confidence,
        reason="工作台手动写入或冲突演化",
    )
    events = runtime.memory_engine.evolve(user_id, [candidate], session_id=req.session_id)
    return {
        "ok": True,
        "events": [e.model_dump(mode="json") for e in events],
        **runtime.memory_engine.get_snapshot(user_id),
    }


@router.post("/memories/{user_id}/evolve")
async def evolve_user_memory_from_text(
    user_id: str,
    req: MemoryEvolveRequest,
    request: Request,
) -> dict[str, Any]:
    """输入一句自然语言，现场演示跨会话记忆抽取与 ADD/UPDATE/INVALIDATE 演化。"""
    runtime: AppRuntime = request.app.state.runtime
    if runtime.memory_engine is None:
        raise HTTPException(status_code=503, detail="记忆引擎尚未初始化。")
    events = await runtime.memory_engine.extract_and_evolve(
        user_id,
        req.text,
        req.assistant_text,
        session_id=req.session_id,
    )
    return {
        "ok": True,
        "events": [e.model_dump(mode="json") for e in events],
        **runtime.memory_engine.get_snapshot(user_id),
    }


@router.post("/memories/{memory_id}/invalidate")
async def invalidate_memory(
    memory_id: str,
    req: MemoryInvalidateRequest,
    request: Request,
) -> dict[str, Any]:
    """废止指定记忆。"""
    runtime: AppRuntime = request.app.state.runtime
    if runtime.memory_engine is None:
        raise HTTPException(status_code=503, detail="记忆引擎尚未初始化。")
    try:
        ev = runtime.memory_engine.store.invalidate_memory(
            memory_id,
            reason=req.reason,
            source_session_id=req.session_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"ok": True, "event": ev.model_dump(mode="json")}


@router.delete("/memories/{memory_id}")
async def delete_memory(memory_id: str, request: Request) -> dict[str, Any]:
    """删除指定记忆。"""
    runtime: AppRuntime = request.app.state.runtime
    if runtime.memory_engine is None:
        raise HTTPException(status_code=503, detail="记忆引擎尚未初始化。")
    deleted = runtime.memory_engine.store.delete_memory(memory_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"未找到记忆 {memory_id}")
    return {"ok": True, "deleted": True, "memory_id": memory_id}


@router.get("/traces")
async def get_traces(
    request: Request,
    session_id: str | None = None,
    limit: int = 40,
) -> dict[str, Any]:
    """获取单轮 TTFT、耗时、Token、KV 缓存命中率及费用汇总。"""
    runtime: AppRuntime = request.app.state.runtime
    traces = runtime.trace_repo.list_traces(session_id=session_id, limit=limit)
    summary = runtime.trace_repo.get_metrics_summary(session_id=session_id)
    return {"ok": True, "summary": summary, "traces": traces}
