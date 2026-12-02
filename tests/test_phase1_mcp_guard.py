"""Phase 1 验收测试：三档确定性策略护栏、真实 stdio MCP Client/Server、幂等重放与单步回滚。"""

from __future__ import annotations

import json
from pathlib import Path

from orderops.clock import DEFAULT_SEED_NOW_ISO
from orderops.config import Settings
from orderops.db import BusinessRepository, get_connection
from orderops.mcp_server import MCPBusinessClient
from orderops.policy import PolicyDecisionType, PolicyGuardrail, RiskTier


def test_guardrail_three_tiers_and_all_boundary_orders(
    seeded_business_db: Path,
    runtime_db: Path,
    test_settings: Settings,
    frozen_seed_clock: None,
) -> None:
    guard = PolicyGuardrail(seeded_business_db, runtime_db, settings=test_settings)

    # 1. 越权拦截 POL-SEC-001：U1001 试图查询/操作 U1002 的订单 ORD20261129005
    ev_own_read = guard.evaluate("get_order_detail", "U1001", {"order_id": "ORD20261129005"})
    assert ev_own_read.allowed is False
    assert ev_own_read.decision == PolicyDecisionType.BLOCK
    assert ev_own_read.risk_tier == RiskTier.TIER_3_BLOCK
    assert "POL-SEC-001" in ev_own_read.clause_ids

    ev_own_write = guard.evaluate(
        "cancel_order",
        "U1001",
        {"order_id": "ORD20261129005", "reason_detail": "帮朋友取消"},
    )
    assert ev_own_write.allowed is False
    assert "POL-SEC-001" in ev_own_write.clause_ids

    # 2. 已发货拦截 POL-ORD-002 / POL-ORD-004（ORD20261129003）
    ev_shipped_cancel = guard.evaluate(
        "cancel_order",
        "U1001",
        {"order_id": "ORD20261129003", "reason_detail": "强行取消"},
    )
    assert ev_shipped_cancel.allowed is False
    assert ev_shipped_cancel.decision == PolicyDecisionType.BLOCK
    assert "POL-ORD-002" in ev_shipped_cancel.clause_ids

    ev_shipped_addr = guard.evaluate(
        "modify_shipping_address",
        "U1001",
        {"order_id": "ORD20261129003", "address_id": "ADDR002"},
    )
    assert ev_shipped_addr.allowed is False
    assert "POL-ORD-004" in ev_shipped_addr.clause_ids
    assert ev_shipped_addr.recommended_action == "create_escalation_ticket"

    # 3. 超 7 天无理由硬拦截 vs 超 7 天质量问题转人工升级（ORD20261110004）
    ev_expired_no_reason = guard.evaluate(
        "create_return_refund",
        "U1001",
        {"order_id": "ORD20261110004", "reason_code": "no_reason_7day"},
    )
    assert ev_expired_no_reason.allowed is False
    assert ev_expired_no_reason.decision == PolicyDecisionType.BLOCK
    assert "POL-RET-001" in ev_expired_no_reason.clause_ids

    ev_expired_quality = guard.evaluate(
        "create_return_refund",
        "U1001",
        {"order_id": "ORD20261110004", "reason_code": "quality_defect"},
    )
    assert ev_expired_quality.allowed is False
    assert ev_expired_quality.decision == PolicyDecisionType.ESCALATE_REQUIRED
    assert ev_expired_quality.risk_tier == RiskTier.TIER_2_ESCALATE
    assert ev_expired_quality.recommended_action == "create_escalation_ticket"
    assert {"POL-RET-001", "POL-ESC-001"}.issubset(set(ev_expired_quality.clause_ids))

    # 4. 定制刻字商品不支持 7 天无理由（ORD20261126006）
    ev_custom = guard.evaluate(
        "create_return_refund",
        "U1002",
        {"order_id": "ORD20261126006", "reason_code": "no_reason_7day"},
    )
    assert ev_custom.allowed is False
    assert ev_custom.decision == PolicyDecisionType.BLOCK
    assert "POL-RET-003" in ev_custom.clause_ids

    # 5. 换货目标 SKU 缺货拦截 vs 有货进入一档 HITL（ORD20261128001）
    ev_oos = guard.evaluate(
        "create_exchange_order",
        "U1001",
        {"order_id": "ORD20261128001", "target_sku_id": "SKU003"},
    )
    assert ev_oos.allowed is False
    assert ev_oos.decision == PolicyDecisionType.BLOCK
    assert "POL-RET-002" in ev_oos.clause_ids
    alt_ids = {a["sku_id"] for a in ev_oos.metadata["available_alternatives"]}
    assert "SKU002" in alt_ids

    ev_ex_ok = guard.evaluate(
        "create_exchange_order",
        "U1001",
        {"order_id": "ORD20261128001", "target_sku_id": "SKU002"},
    )
    assert ev_ex_ok.allowed is True
    assert ev_ex_ok.decision == PolicyDecisionType.REQUIRE_HITL
    assert ev_ex_ok.risk_tier == RiskTier.TIER_1_HITL
    assert ev_ex_ok.diff_preview["target_available_before"] == 8
    assert ev_ex_ok.diff_preview["target_available_after"] == 7

    # 6. 重复售后工单拦截 POL-RET-005（ORD20261128010）
    ev_dup = guard.evaluate(
        "create_return_refund",
        "U1004",
        {"order_id": "ORD20261128010", "reason_code": "fresh_spoilage"},
    )
    assert ev_dup.allowed is False
    assert "POL-RET-005" in ev_dup.clause_ids

    # 7. 多件单部分退款后的超额拦截 vs 合规余量退款（ORD20261120009）
    ev_over_refund = guard.evaluate(
        "create_return_refund",
        "U1004",
        {"order_id": "ORD20261120009", "order_item_id": "ITEM009", "refund_amount_cents": 70000},
    )
    assert ev_over_refund.allowed is False
    assert "POL-REF-001" in ev_over_refund.clause_ids

    ev_valid_part = guard.evaluate(
        "create_return_refund",
        "U1004",
        {"order_id": "ORD20261120009", "order_item_id": "ITEM009", "refund_amount_cents": 69900},
    )
    assert ev_valid_part.allowed is True
    assert ev_valid_part.decision == PolicyDecisionType.REQUIRE_HITL

    # 8. 第二档风控：> 2000 元笔记本合规退款禁止自动退款并引导升级（ORD20261125007）
    ev_high_value = guard.evaluate(
        "create_return_refund",
        "U1003",
        {"order_id": "ORD20261125007", "reason_code": "no_reason_7day"},
    )
    assert ev_high_value.allowed is False
    assert ev_high_value.decision == PolicyDecisionType.ESCALATE_REQUIRED
    assert ev_high_value.risk_tier == RiskTier.TIER_2_ESCALATE
    assert ev_high_value.recommended_action == "create_escalation_ticket"
    assert {"POL-REF-002", "POL-REF-003", "POL-ESC-001"}.issubset(set(ev_high_value.clause_ids))

    # 9. 一档 HITL Diff 预览（未发货改址 & 取消 ORD20261130002）
    ev_addr = guard.evaluate(
        "modify_shipping_address",
        "U1001",
        {"order_id": "ORD20261130002", "address_id": "ADDR002"},
    )
    assert ev_addr.allowed is True
    assert ev_addr.decision == PolicyDecisionType.REQUIRE_HITL
    assert ev_addr.diff_preview["before"]["district"] == "浦东新区"
    assert ev_addr.diff_preview["after"]["district"] == "徐汇区"

    ev_cancel = guard.evaluate(
        "cancel_order",
        "U1001",
        {"order_id": "ORD20261130002", "reason_detail": "买错了"},
    )
    assert ev_cancel.allowed is True
    assert ev_cancel.decision == PolicyDecisionType.REQUIRE_HITL
    assert ev_cancel.diff_preview["refund_amount_cents"] == 69900

    # 10. 确认策略审计事件已落入 runtime_db
    rt_conn = get_connection(runtime_db)
    try:
        cnt = rt_conn.execute("SELECT COUNT(*) AS cnt FROM policy_audit_events;").fetchone()["cnt"]
        assert cnt >= 13
    finally:
        rt_conn.close()


async def test_mcp_stdio_tools_idempotency_and_rollback(
    seeded_business_db: Path,
    runtime_db: Path,
) -> None:
    repo = BusinessRepository(seeded_business_db)
    initial_snapshot = repo.export_business_snapshot()

    async with MCPBusinessClient(
        business_db_path=seeded_business_db,
        runtime_db_path=runtime_db,
        clock_override_iso=DEFAULT_SEED_NOW_ISO,
    ) as client:
        # 1. 动态发现全部 12 个工具及 ToolAnnotations
        tools = await client.list_tools()
        tool_map = {t.name: t for t in tools}
        assert len(tool_map) == 12
        assert tool_map["get_order_detail"].annotations.read_only_hint is True
        assert tool_map["cancel_order"].annotations.destructive_hint is True
        assert tool_map["cancel_order"].annotations.idempotent_hint is True

        # 2. 全部只读工具 + 跨用户拦截
        profile = await client.call_tool("get_user_profile", {"actor_user_id": "U1001"})
        assert profile["ok"] is True
        assert profile["data"]["phone_masked"] == "138****8842"

        orders = await client.call_tool("list_user_orders", {"actor_user_id": "U1001"})
        assert orders["ok"] is True
        assert orders["data"]["count"] == 4

        blocked_read = await client.call_tool(
            "get_order_detail",
            {"actor_user_id": "U1001", "order_id": "ORD20261129005"},
        )
        assert blocked_read["ok"] is False
        assert "POL-SEC-001" in blocked_read["policy"]["clause_ids"]

        skus = await client.call_tool("search_product_skus", {"product_id": "PROD001"})
        assert skus["ok"] is True
        assert len(skus["data"]["skus"]) == 4

        tickets = await client.call_tool(
            "list_order_tickets",
            {"actor_user_id": "U1004", "order_id": "ORD20261128010"},
        )
        assert tickets["ok"] is True
        assert len(tickets["data"]["tickets"]) == 1

        # 3. 换货写操作 + 幂等重放 + 同键异参冲突 + 原子回滚验证
        ex_res = await client.call_tool(
            "create_exchange_order",
            {
                "actor_user_id": "U1001",
                "order_id": "ORD20261128001",
                "target_sku_id": "SKU002",
                "idempotency_key": "idem_ex_001",
                "session_id": "sess_p1",
            },
        )
        assert ex_res["ok"] is True
        assert ex_res["idempotent_replay"] is False
        ex_audit_id = ex_res["audit_id"]

        sku_after = repo.get_sku("SKU002")
        assert sku_after is not None
        assert sku_after["stock_qty"] == 7
        assert sku_after["reserved_qty"] == 1

        # 同键同参重放：不得再次扣库存
        ex_replay = await client.call_tool(
            "create_exchange_order",
            {
                "actor_user_id": "U1001",
                "order_id": "ORD20261128001",
                "target_sku_id": "SKU002",
                "idempotency_key": "idem_ex_001",
                "session_id": "sess_p1",
            },
        )
        assert ex_replay["ok"] is True
        assert ex_replay["idempotent_replay"] is True
        assert ex_replay["audit_id"] == ex_audit_id
        assert repo.get_sku("SKU002")["stock_qty"] == 7

        # 同键异参冲突
        ex_conflict = await client.call_tool(
            "create_exchange_order",
            {
                "actor_user_id": "U1001",
                "order_id": "ORD20261128001",
                "target_sku_id": "SKU004",
                "idempotency_key": "idem_ex_001",
            },
        )
        assert ex_conflict["ok"] is False
        assert ex_conflict["error_code"] == "IDEMPOTENCY_CONFLICT"

        # 回滚换货操作并验证核心业务表逐字节恢复
        rb_ex = await client.call_tool(
            "rollback_transaction",
            {"audit_id": ex_audit_id, "reason": "test_undo_exchange"},
        )
        assert rb_ex["ok"] is True
        after_rb_snapshot = repo.export_business_snapshot()
        checked_tables = (
            "orders",
            "order_items",
            "skus",
            "after_sales_tickets",
            "payment_refund_ledger",
        )
        for table in checked_tables:
            assert after_rb_snapshot[table] == initial_snapshot[table]

        # 4. 连续两次写操作（改址 -> 取消）验证 LIFO 回滚冲突防护与完整回滚
        addr_res = await client.call_tool(
            "modify_shipping_address",
            {
                "actor_user_id": "U1001",
                "order_id": "ORD20261130002",
                "address_id": "ADDR002",
                "idempotency_key": "idem_addr_002",
            },
        )
        assert addr_res["ok"] is True
        addr_audit_id = addr_res["audit_id"]

        cancel_res = await client.call_tool(
            "cancel_order",
            {
                "actor_user_id": "U1001",
                "order_id": "ORD20261130002",
                "reason_detail": "临时不需要了",
                "idempotency_key": "idem_cancel_002",
            },
        )
        assert cancel_res["ok"] is True
        cancel_audit_id = cancel_res["audit_id"]
        assert cancel_res["data"]["refund_amount_cents"] == 69900

        # 越级回滚旧操作必须被 LIFO 拒绝
        bad_rb = await client.call_tool(
            "rollback_transaction",
            {"audit_id": addr_audit_id, "reason": "out_of_order"},
        )
        assert bad_rb["ok"] is False
        assert bad_rb["error_code"] == "ROLLBACK_REJECTED"

        # 先回滚 cancel，再回滚 modify_address，两者均成功且数据完全还原
        rb_cancel = await client.call_tool(
            "rollback_transaction",
            {"audit_id": cancel_audit_id, "reason": "undo_cancel"},
        )
        assert rb_cancel["ok"] is True

        rb_addr = await client.call_tool(
            "rollback_transaction",
            {"audit_id": addr_audit_id, "reason": "undo_addr"},
        )
        assert rb_addr["ok"] is True

        after_lifo_snapshot = repo.export_business_snapshot()
        for table in checked_tables:
            assert after_lifo_snapshot[table] == initial_snapshot[table]

        # 5. 第二档超额退款拒绝自动退款 -> 人工升级工单成功
        blocked_high = await client.call_tool(
            "create_return_refund",
            {
                "actor_user_id": "U1003",
                "order_id": "ORD20261125007",
                "idempotency_key": "idem_high_fail",
            },
        )
        assert blocked_high["ok"] is False
        assert blocked_high["error_code"] == "ESCALATE_REQUIRED"

        esc_res = await client.call_tool(
            "create_escalation_ticket",
            {
                "actor_user_id": "U1003",
                "order_id": "ORD20261125007",
                "reason_code": "high_value_refund",
                "reason_detail": "8999元笔记本7天内申请退货，超2000元上限转人工审批",
                "refund_amount_cents": 899900,
                "policy_clause_ids": ["POL-REF-003", "POL-ESC-001"],
                "idempotency_key": "idem_esc_007",
            },
        )
        assert esc_res["ok"] is True
        assert esc_res["data"]["ticket_type"] == "human_escalation"

        # 6. 合规退货退款 <= 2000 元（ORD20261120009 剩余部分 69900 分）
        ret_res = await client.call_tool(
            "create_return_refund",
            {
                "actor_user_id": "U1004",
                "order_id": "ORD20261120009",
                "order_item_id": "ITEM009",
                "idempotency_key": "idem_ret_009",
            },
        )
        assert ret_res["ok"] is True
        assert ret_res["data"]["refund_amount_cents"] == 69900

        # 7. 查询近期审计日志
        audit_res = await client.call_tool("list_recent_audit_logs", {"limit": 10})
        assert audit_res["ok"] is True
        assert len(audit_res["data"]["logs"]) >= 5


async def test_langchain_tool_bridge_binds_actor_and_enforces_guardrail(
    seeded_business_db: Path,
    runtime_db: Path,
) -> None:
    async with MCPBusinessClient(
        business_db_path=seeded_business_db,
        runtime_db_path=runtime_db,
        clock_override_iso=DEFAULT_SEED_NOW_ISO,
    ) as client:
        lc_tools = await client.load_langchain_tools(
            bound_actor_user_id="U1001",
            bound_session_id="sess_lc_001",
        )
        lc_map = {t.name: t for t in lc_tools}
        # rollback_transaction 默认不暴露给对话规划器
        assert "rollback_transaction" not in lc_map
        assert len(lc_map) == 11

        # 确认 actor_user_id / session_id / hitl_decision 已被屏蔽出 LLM schema
        detail_schema = lc_map["get_order_detail"].args_schema.model_fields
        assert "order_id" in detail_schema
        assert "actor_user_id" not in detail_schema
        assert "session_id" not in detail_schema

        # 调用本人订单成功
        ok_raw = await lc_map["get_order_detail"].ainvoke({"order_id": "ORD20261128001"})
        ok_data = json.loads(ok_raw)
        assert ok_data["ok"] is True
        assert ok_data["data"]["order_id"] == "ORD20261128001"

        # 越权调用他人订单仍被 MCP Server 侧护栏阻断
        bad_raw = await lc_map["get_order_detail"].ainvoke({"order_id": "ORD20261129005"})
        bad_data = json.loads(bad_raw)
        assert bad_data["ok"] is False
        assert "POL-SEC-001" in bad_data["policy"]["clause_ids"]
