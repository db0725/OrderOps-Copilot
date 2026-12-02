"""OrderOps Copilot 业务工具 MCP Server（基于官方 mcp 2.x MCPServer，支持 stdio 独立进程解耦）。"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from orderops.clock import clock
from orderops.config import get_settings
from orderops.mcp_server.tools_read import BusinessReadService
from orderops.mcp_server.tools_write import BusinessWriteService

# stdio 传输下 stdout 严格保留给 JSON-RPC 帧，日志必须输出到 stderr
logging.basicConfig(
    level=logging.WARNING,
    stream=sys.stderr,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


def create_mcp_server(
    business_db_path: Path | str | None = None,
    runtime_db_path: Path | str | None = None,
    *,
    enforce_policy: bool = True,
) -> MCPServer:
    """构建并注册全部 12 个电商履约与售后业务工具的 MCPServer 实例。"""
    settings = get_settings()
    biz_db = Path(business_db_path) if business_db_path else settings.resolved_business_db_path
    rt_db = Path(runtime_db_path) if runtime_db_path else settings.resolved_runtime_db_path

    read_svc = BusinessReadService(
        biz_db,
        rt_db,
        enforce_policy=enforce_policy,
        settings=settings,
    )
    write_svc = BusinessWriteService(
        biz_db,
        rt_db,
        enforce_policy=enforce_policy,
        settings=settings,
    )

    mcp = MCPServer(
        name="orderops-business-mcp",
        instructions="电商交易履约与售后中台 MCP 业务工具服务（内置策略护栏、幂等键与审计快照）。",
        log_level="WARNING",
    )

    read_annotations = ToolAnnotations(
        read_only_hint=True,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    )
    write_idempotent_annotations = ToolAnnotations(
        read_only_hint=False,
        destructive_hint=True,
        idempotent_hint=True,
        open_world_hint=False,
    )

    @mcp.tool(
        name="get_user_profile",
        description="查询当前已核验用户档案（脱敏手机号、VIP等级与常用地址簿）。",
        annotations=read_annotations,
    )
    def get_user_profile(actor_user_id: str, session_id: str = "default") -> dict[str, Any]:
        return read_svc.get_user_profile(actor_user_id, session_id=session_id)

    @mcp.tool(
        name="list_user_orders",
        description="列出当前用户名下的订单列表及子单摘要，可按状态筛选。",
        annotations=read_annotations,
    )
    def list_user_orders(
        actor_user_id: str,
        status: str | None = None,
        session_id: str = "default",
    ) -> dict[str, Any]:
        return read_svc.list_user_orders(actor_user_id, status=status, session_id=session_id)

    @mcp.tool(
        name="get_order_detail",
        description="查询订单完整详情（含商品政策属性、收货地址、资金流水与售后工单，强校验归属）。",
        annotations=read_annotations,
    )
    def get_order_detail(
        actor_user_id: str,
        order_id: str,
        session_id: str = "default",
    ) -> dict[str, Any]:
        return read_svc.get_order_detail(actor_user_id, order_id, session_id=session_id)

    @mcp.tool(
        name="search_product_skus",
        description="查询商品全部 SKU 规格（颜色/尺码）及实时可用库存。",
        annotations=read_annotations,
    )
    def search_product_skus(product_id: str) -> dict[str, Any]:
        return read_svc.search_product_skus(product_id)

    @mcp.tool(
        name="list_order_tickets",
        description="查询指定订单关联的售后工单列表（强校验归属）。",
        annotations=read_annotations,
    )
    def list_order_tickets(
        actor_user_id: str,
        order_id: str,
        session_id: str = "default",
    ) -> dict[str, Any]:
        return read_svc.list_order_tickets(actor_user_id, order_id, session_id=session_id)

    @mcp.tool(
        name="list_recent_audit_logs",
        description="查询近期业务写操作事务审计日志（支持按用户或订单号过滤）。",
        annotations=read_annotations,
    )
    def list_recent_audit_logs(
        actor_user_id: str | None = None,
        order_id: str | None = None,
        limit: int = 20,
    ) -> dict[str, Any]:
        return read_svc.list_recent_audit_logs(
            actor_user_id=actor_user_id,
            order_id=order_id,
            limit=limit,
        )

    @mcp.tool(
        name="modify_shipping_address",
        description="修改未发货订单收货地址（支持 address_id 或完整信息，含幂等键与快照）。",
        annotations=write_idempotent_annotations,
    )
    def modify_shipping_address(
        actor_user_id: str,
        order_id: str,
        idempotency_key: str,
        address_id: str | None = None,
        recipient_name: str | None = None,
        recipient_phone: str | None = None,
        province: str | None = None,
        city: str | None = None,
        district: str | None = None,
        detail_address: str | None = None,
        session_id: str = "default",
        hitl_decision: str = "approved",
    ) -> dict[str, Any]:
        return write_svc.modify_shipping_address(
            actor_user_id,
            order_id,
            idempotency_key,
            address_id=address_id,
            recipient_name=recipient_name,
            recipient_phone=recipient_phone,
            province=province,
            city=city,
            district=district,
            detail_address=detail_address,
            session_id=session_id,
            hitl_decision=hitl_decision,
        )

    @mcp.tool(
        name="cancel_order",
        description="取消未发货或待付款订单，已付款订单触发原路退款（超 2000 元转人工升级）。",
        annotations=write_idempotent_annotations,
    )
    def cancel_order(
        actor_user_id: str,
        order_id: str,
        reason_detail: str,
        idempotency_key: str,
        session_id: str = "default",
        hitl_decision: str = "approved",
    ) -> dict[str, Any]:
        return write_svc.cancel_order(
            actor_user_id,
            order_id,
            reason_detail,
            idempotency_key,
            session_id=session_id,
            hitl_decision=hitl_decision,
        )

    @mcp.tool(
        name="create_return_refund",
        description="办理 7 天内合规商品退货退款（自动校验时效、例外品类与 2000 元上限）。",
        annotations=write_idempotent_annotations,
    )
    def create_return_refund(
        actor_user_id: str,
        order_id: str,
        idempotency_key: str,
        order_item_id: str | None = None,
        reason_code: str = "no_reason_7day",
        reason_detail: str = "7天无理由退货",
        return_method: str = "doorstep_pickup",
        refund_amount_cents: int | None = None,
        session_id: str = "default",
        hitl_decision: str = "approved",
    ) -> dict[str, Any]:
        return write_svc.create_return_refund(
            actor_user_id,
            order_id,
            idempotency_key,
            order_item_id=order_item_id,
            reason_code=reason_code,
            reason_detail=reason_detail,
            return_method=return_method,
            refund_amount_cents=refund_amount_cents,
            session_id=session_id,
            hitl_decision=hitl_decision,
        )

    @mcp.tool(
        name="create_exchange_order",
        description="办理同款换货并扣减目标 SKU 库存（校验 7 天窗口与目标 SKU 实时库存）。",
        annotations=write_idempotent_annotations,
    )
    def create_exchange_order(
        actor_user_id: str,
        order_id: str,
        target_sku_id: str,
        idempotency_key: str,
        order_item_id: str | None = None,
        reason_code: str = "size_issue",
        reason_detail: str = "尺码不合申请换货",
        return_method: str = "doorstep_pickup",
        session_id: str = "default",
        hitl_decision: str = "approved",
    ) -> dict[str, Any]:
        return write_svc.create_exchange_order(
            actor_user_id,
            order_id,
            target_sku_id,
            idempotency_key,
            order_item_id=order_item_id,
            reason_code=reason_code,
            reason_detail=reason_detail,
            return_method=return_method,
            session_id=session_id,
            hitl_decision=hitl_decision,
        )

    @mcp.tool(
        name="create_escalation_ticket",
        description="创建人工审批升级工单（适用于超2000元退款、超期质量问题、生鲜定制凭证核验等）。",
        annotations=write_idempotent_annotations,
    )
    def create_escalation_ticket(
        actor_user_id: str,
        order_id: str,
        reason_code: str,
        reason_detail: str,
        idempotency_key: str,
        ticket_type: str = "human_escalation",
        order_item_id: str | None = None,
        refund_amount_cents: int = 0,
        policy_clause_ids: list[str] | None = None,
        session_id: str = "default",
        hitl_decision: str = "auto_approved",
    ) -> dict[str, Any]:
        return write_svc.create_escalation_ticket(
            actor_user_id,
            order_id,
            reason_code,
            reason_detail,
            idempotency_key,
            ticket_type=ticket_type,
            order_item_id=order_item_id,
            refund_amount_cents=refund_amount_cents,
            policy_clause_ids=policy_clause_ids,
            session_id=session_id,
            hitl_decision=hitl_decision,
        )

    @mcp.tool(
        name="rollback_transaction",
        description="按审计 audit_id 前置快照执行 LIFO 单步原子回滚（管理员/撤销补偿专用）。",
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=True,
            idempotent_hint=False,
            open_world_hint=False,
        ),
    )
    def rollback_transaction(
        audit_id: str,
        reason: str = "manual_undo",
        actor_user_id: str = "system",
    ) -> dict[str, Any]:
        return write_svc.rollback_transaction(
            audit_id,
            reason=reason,
            actor_user_id=actor_user_id,
        )

    return mcp


def main() -> None:
    """以 stdio 模式启动独立 MCP 业务工具服务进程。"""
    clock_override = os.environ.get("ORDEROPS_CLOCK_OVERRIDE_ISO", "").strip()
    if clock_override:
        clock.set_override(clock_override)

    biz_db = os.environ.get("ORDEROPS_BUSINESS_DB_PATH") or None
    rt_db = os.environ.get("ORDEROPS_RUNTIME_DB_PATH") or None
    enforce_raw = os.environ.get("ORDEROPS_ENFORCE_POLICY", "true").strip().lower()
    enforce_policy = enforce_raw not in {"0", "false", "no"}

    server = create_mcp_server(
        business_db_path=biz_db,
        runtime_db_path=rt_db,
        enforce_policy=enforce_policy,
    )
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
