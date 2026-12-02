"""MCP 业务只读服务：提供用户档案、订单列表/详情、SKU 库存、工单与审计查询。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from orderops.config import Settings, get_settings
from orderops.db.connection import get_connection
from orderops.db.repositories import BusinessRepository
from orderops.policy.guardrail import PolicyGuardrail


def _mask_phone(phone: str | None) -> str:
    if not phone or len(phone) < 7:
        return "***"
    return f"{phone[:3]}****{phone[-4:]}"


class BusinessReadService:
    """业务中台只读工具实现（内置手机号脱敏与订单归属校验）。"""

    def __init__(
        self,
        business_db_path: Path | str,
        runtime_db_path: Path | str | None = None,
        *,
        enforce_policy: bool = True,
        settings: Settings | None = None,
    ) -> None:
        self.business_db_path = Path(business_db_path)
        self.runtime_db_path = Path(runtime_db_path) if runtime_db_path else None
        self.enforce_policy = enforce_policy
        self.settings = settings or get_settings()
        self.repo = BusinessRepository(self.business_db_path)
        self.guardrail = PolicyGuardrail(
            self.business_db_path,
            self.runtime_db_path,
            settings=self.settings,
        )

    def get_user_profile(
        self,
        actor_user_id: str,
        *,
        session_id: str = "default",
    ) -> dict[str, Any]:
        """查询当前核验用户的脱敏档案及常用收货地址簿。"""
        if self.enforce_policy:
            ev = self.guardrail.evaluate(
                "get_user_profile",
                actor_user_id,
                {},
                session_id=session_id,
            )
            if not ev.allowed:
                return {"ok": False, "error": ev.reason, "policy": ev.model_dump(mode="json")}

        user = self.repo.get_user(actor_user_id)
        if user is None:
            return {"ok": False, "error": f"未找到用户 {actor_user_id}。"}

        addresses = []
        for addr in self.repo.list_user_addresses(actor_user_id):
            masked = dict(addr)
            masked["recipient_phone_masked"] = _mask_phone(addr.get("recipient_phone"))
            masked.pop("recipient_phone", None)
            addresses.append(masked)

        profile = {
            "user_id": user["user_id"],
            "name": user["name"],
            "phone_masked": _mask_phone(user.get("phone")),
            "phone_last4": user["phone_last4"],
            "vip_level": user["vip_level"],
            "account_status": user["account_status"],
            "addresses": addresses,
        }
        return {"ok": True, "data": profile}

    def list_user_orders(
        self,
        actor_user_id: str,
        status: str | None = None,
        *,
        session_id: str = "default",
    ) -> dict[str, Any]:
        """按当前用户列出全部或指定状态的订单及子单摘要。"""
        if self.enforce_policy:
            ev = self.guardrail.evaluate(
                "list_user_orders",
                actor_user_id,
                {"status": status},
                session_id=session_id,
            )
            if not ev.allowed:
                return {"ok": False, "error": ev.reason, "policy": ev.model_dump(mode="json")}

        orders = self.repo.list_orders_by_user(actor_user_id, status=status)
        sanitized_orders = []
        for order in orders:
            item = dict(order)
            item["shipping_phone_masked"] = _mask_phone(item.pop("shipping_phone", None))
            sanitized_orders.append(item)
        return {"ok": True, "data": {"orders": sanitized_orders, "count": len(sanitized_orders)}}

    def get_order_detail(
        self,
        actor_user_id: str,
        order_id: str,
        *,
        session_id: str = "default",
    ) -> dict[str, Any]:
        """查询单笔订单全量详情（强校验订单归属权 POL-SEC-001）。"""
        if self.enforce_policy:
            ev = self.guardrail.evaluate(
                "get_order_detail",
                actor_user_id,
                {"order_id": order_id},
                session_id=session_id,
            )
            if not ev.allowed:
                return {"ok": False, "error": ev.reason, "policy": ev.model_dump(mode="json")}

        detail = self.repo.get_order_detail(order_id)
        if detail is None:
            return {"ok": False, "error": f"未找到订单 {order_id}。"}
        detail["shipping_phone_masked"] = _mask_phone(detail.pop("shipping_phone", None))
        detail["remaining_refundable_cents"] = int(detail["total_amount_cents"]) - int(
            detail["refunded_amount_cents"]
        )
        return {"ok": True, "data": detail}

    def search_product_skus(self, product_id: str) -> dict[str, Any]:
        """查询同款商品下全部 SKU 规格与实时可用库存。"""
        skus = self.repo.list_skus_by_product(product_id)
        if not skus:
            return {"ok": False, "error": f"未找到商品 {product_id} 或其下无 SKU。"}
        enriched = []
        for sku in skus:
            row = dict(sku)
            row["available_qty"] = int(sku["stock_qty"]) - int(sku["reserved_qty"])
            enriched.append(row)
        return {"ok": True, "data": {"product_id": product_id, "skus": enriched}}

    def list_order_tickets(
        self,
        actor_user_id: str,
        order_id: str,
        *,
        session_id: str = "default",
    ) -> dict[str, Any]:
        """查询指定订单关联的售后工单（强校验订单归属权 POL-SEC-001）。"""
        if self.enforce_policy:
            ev = self.guardrail.evaluate(
                "list_order_tickets",
                actor_user_id,
                {"order_id": order_id},
                session_id=session_id,
            )
            if not ev.allowed:
                return {"ok": False, "error": ev.reason, "policy": ev.model_dump(mode="json")}

        tickets = self.repo.list_tickets_by_order(order_id)
        return {"ok": True, "data": {"order_id": order_id, "tickets": tickets}}

    def list_recent_audit_logs(
        self,
        actor_user_id: str | None = None,
        order_id: str | None = None,
        limit: int = 20,
    ) -> dict[str, Any]:
        """查询近期写操作事务审计日志。"""
        safe_limit = max(1, min(int(limit), 100))
        conn = get_connection(self.business_db_path)
        try:
            clauses: list[str] = []
            params: list[Any] = []
            if actor_user_id:
                clauses.append("actor_user_id = ?")
                params.append(actor_user_id)
            if order_id:
                clauses.append("primary_entity_id = ?")
                params.append(order_id)
            where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            params.append(safe_limit)
            rows = conn.execute(
                f"""
                SELECT audit_id, idempotency_key, session_id, actor_user_id,
                       action_type, primary_entity_type, primary_entity_id,
                       affected_tables_json, policy_rule_ids_json, hitl_decision,
                       rolled_back, rolled_back_at, rollback_reason, created_at
                FROM audit_logs
                {where_sql}
                ORDER BY created_at DESC, rowid DESC
                LIMIT ?;
                """,
                params,
            ).fetchall()
            return {"ok": True, "data": {"logs": [dict(r) for r in rows]}}
        finally:
            conn.close()
