"""MCP 业务写服务：集成 PolicyGuardrail 三档校验、幂等键保护与前置快照单步回滚。"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from orderops.clock import clock
from orderops.config import Settings, get_settings
from orderops.db.connection import get_connection, transaction
from orderops.db.repositories import BusinessRepository
from orderops.db.snapshot import (
    IdempotencyConflictError,
    RollbackConflictError,
    RollbackError,
    capture_rows,
    compute_request_hash,
    lookup_idempotency,
    record_idempotency_and_audit,
    rollback_audit_action,
)
from orderops.policy.guardrail import PolicyGuardrail
from orderops.policy.models import PolicyEvaluation


class BusinessWriteService:
    """业务中台幂等写操作服务（MCP Server 与执行层共用事务边界）。"""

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

    def _check_policy(
        self,
        tool_name: str,
        actor_user_id: str,
        params: dict[str, Any],
        *,
        session_id: str,
    ) -> PolicyEvaluation | None:
        if not self.enforce_policy:
            return None
        return self.guardrail.evaluate(
            tool_name,
            actor_user_id,
            params,
            session_id=session_id,
        )

    @staticmethod
    def _rejected_response(tool_name: str, evaluation: PolicyEvaluation) -> dict[str, Any]:
        return {
            "ok": False,
            "action": tool_name,
            "error_code": evaluation.decision.value.upper(),
            "error": evaluation.reason,
            "policy": evaluation.model_dump(mode="json"),
        }

    def modify_shipping_address(
        self,
        actor_user_id: str,
        order_id: str,
        idempotency_key: str,
        *,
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
        """修改未发货订单收货地址（支持引用 address_id 或显式传入完整地址）。"""
        tool_name = "modify_shipping_address"
        params = {
            "order_id": order_id,
            "address_id": address_id,
            "recipient_name": recipient_name,
            "recipient_phone": recipient_phone,
            "province": province,
            "city": city,
            "district": district,
            "detail_address": detail_address,
        }
        request_hash = compute_request_hash(tool_name, actor_user_id, params)

        conn = get_connection(self.business_db_path)
        try:
            with transaction(conn):
                try:
                    cached = lookup_idempotency(conn, idempotency_key, request_hash)
                except IdempotencyConflictError as exc:
                    return {
                        "ok": False,
                        "action": tool_name,
                        "error_code": "IDEMPOTENCY_CONFLICT",
                        "error": str(exc),
                    }
                if cached is not None:
                    return cached

                evaluation = self._check_policy(
                    tool_name, actor_user_id, params, session_id=session_id
                )
                if evaluation is not None and not evaluation.allowed:
                    return self._rejected_response(tool_name, evaluation)

                if evaluation is not None and "resolved_address" in evaluation.metadata:
                    resolved = evaluation.metadata["resolved_address"]
                elif address_id:
                    addr_row = conn.execute(
                        "SELECT * FROM user_addresses WHERE address_id = ?;",
                        (address_id,),
                    ).fetchone()
                    if addr_row is None:
                        return {
                            "ok": False,
                            "action": tool_name,
                            "error_code": "NOT_FOUND",
                            "error": f"地址 {address_id} 不存在。",
                        }
                    resolved = {
                        "recipient_name": addr_row["recipient_name"],
                        "recipient_phone": addr_row["recipient_phone"],
                        "province": addr_row["province"],
                        "city": addr_row["city"],
                        "district": addr_row["district"],
                        "detail_address": addr_row["detail_address"],
                    }
                else:
                    resolved = {
                        "recipient_name": str(recipient_name or "").strip(),
                        "recipient_phone": str(recipient_phone or "").strip(),
                        "province": str(province or "").strip(),
                        "city": str(city or "").strip(),
                        "district": str(district or "").strip(),
                        "detail_address": str(detail_address or "").strip(),
                    }

                before_snap = capture_rows(conn, {"orders": [order_id]})
                conn.execute(
                    """
                    UPDATE orders
                    SET shipping_recipient = ?,
                        shipping_phone = ?,
                        shipping_province = ?,
                        shipping_city = ?,
                        shipping_district = ?,
                        shipping_detail = ?,
                        version = version + 1
                    WHERE order_id = ?;
                    """,
                    (
                        resolved["recipient_name"],
                        resolved["recipient_phone"],
                        resolved["province"],
                        resolved["city"],
                        resolved["district"],
                        resolved["detail_address"],
                        order_id,
                    ),
                )
                after_snap = capture_rows(conn, {"orders": [order_id]})

                response_payload: dict[str, Any] = {
                    "ok": True,
                    "action": tool_name,
                    "policy": evaluation.model_dump(mode="json") if evaluation else None,
                    "data": {
                        "order_id": order_id,
                        "shipping_recipient": resolved["recipient_name"],
                        "shipping_province": resolved["province"],
                        "shipping_city": resolved["city"],
                        "shipping_district": resolved["district"],
                        "shipping_detail": resolved["detail_address"],
                    },
                }
                audit_id = record_idempotency_and_audit(
                    conn,
                    idempotency_key=idempotency_key,
                    tool_name=tool_name,
                    actor_user_id=actor_user_id,
                    session_id=session_id,
                    request_hash=request_hash,
                    primary_entity_type="order",
                    primary_entity_id=order_id,
                    before_snapshot=before_snap,
                    after_snapshot=after_snap,
                    policy_rule_ids=evaluation.clause_ids if evaluation else ["POL-ORD-003"],
                    hitl_decision=hitl_decision,
                    response_payload=response_payload,
                )
                response_payload["audit_id"] = audit_id
                response_payload["idempotent_replay"] = False
                return response_payload
        finally:
            conn.close()

    def cancel_order(
        self,
        actor_user_id: str,
        order_id: str,
        reason_detail: str,
        idempotency_key: str,
        *,
        session_id: str = "default",
        hitl_decision: str = "approved",
    ) -> dict[str, Any]:
        """取消未发货订单，若已支付则在事务内生成原路全额退款流水。"""
        tool_name = "cancel_order"
        params = {"order_id": order_id, "reason_detail": reason_detail}
        request_hash = compute_request_hash(tool_name, actor_user_id, params)

        conn = get_connection(self.business_db_path)
        try:
            with transaction(conn):
                try:
                    cached = lookup_idempotency(conn, idempotency_key, request_hash)
                except IdempotencyConflictError as exc:
                    return {
                        "ok": False,
                        "action": tool_name,
                        "error_code": "IDEMPOTENCY_CONFLICT",
                        "error": str(exc),
                    }
                if cached is not None:
                    return cached

                evaluation = self._check_policy(
                    tool_name, actor_user_id, params, session_id=session_id
                )
                if evaluation is not None and not evaluation.allowed:
                    return self._rejected_response(tool_name, evaluation)

                order_row = conn.execute(
                    "SELECT * FROM orders WHERE order_id = ?;",
                    (order_id,),
                ).fetchone()
                if order_row is None:
                    return {
                        "ok": False,
                        "action": tool_name,
                        "error_code": "NOT_FOUND",
                        "error": f"订单 {order_id} 不存在。",
                    }

                now_iso = clock.now_iso()
                refund_cents = 0
                if order_row["status"] == "paid_unshipped":
                    refund_cents = int(order_row["total_amount_cents"]) - int(
                        order_row["refunded_amount_cents"]
                    )

                ticket_id = f"TKT_{uuid.uuid4().hex[:10].upper()}"
                tx_id = f"TX_{uuid.uuid4().hex[:10].upper()}" if refund_cents > 0 else None

                before_snap = capture_rows(
                    conn,
                    {
                        "orders": [order_id],
                        "after_sales_tickets": [ticket_id],
                        "payment_refund_ledger": [tx_id] if tx_id else [],
                    },
                )

                conn.execute(
                    """
                    UPDATE orders
                    SET status = 'cancelled',
                        refunded_amount_cents = refunded_amount_cents + ?,
                        cancelled_at = ?,
                        version = version + 1
                    WHERE order_id = ?;
                    """,
                    (refund_cents, now_iso, order_id),
                )

                clause_ids = evaluation.clause_ids if evaluation else ["POL-ORD-001"]
                conn.execute(
                    """
                    INSERT INTO after_sales_tickets (
                        ticket_id, order_id, order_item_id, user_id, ticket_type,
                        reason_code, reason_detail, target_sku_id, refund_amount_cents,
                        return_method, policy_clause_ids_json, status, created_at, updated_at
                    ) VALUES (
                        ?, ?, NULL, ?, 'cancel_request', 'user_cancel', ?, NULL,
                        ?, 'none', ?, 'completed', ?, ?
                    );
                    """,
                    (
                        ticket_id,
                        order_id,
                        actor_user_id,
                        reason_detail,
                        refund_cents,
                        json.dumps(clause_ids, ensure_ascii=False),
                        now_iso,
                        now_iso,
                    ),
                )

                if tx_id is not None:
                    conn.execute(
                        """
                        INSERT INTO payment_refund_ledger (
                            tx_id, order_id, order_item_id, ticket_id, tx_type,
                            amount_cents, channel, status, idempotency_key, note, created_at
                        ) VALUES (
                            ?, ?, NULL, ?, 'refund', ?, 'original_route', 'succeeded', ?, ?, ?
                        );
                        """,
                        (
                            tx_id,
                            order_id,
                            ticket_id,
                            refund_cents,
                            idempotency_key,
                            f"取消未发货订单原路退款: {reason_detail}",
                            now_iso,
                        ),
                    )

                after_snap = capture_rows(
                    conn,
                    {
                        "orders": [order_id],
                        "after_sales_tickets": [ticket_id],
                        "payment_refund_ledger": [tx_id] if tx_id else [],
                    },
                )

                response_payload: dict[str, Any] = {
                    "ok": True,
                    "action": tool_name,
                    "policy": evaluation.model_dump(mode="json") if evaluation else None,
                    "data": {
                        "order_id": order_id,
                        "new_status": "cancelled",
                        "ticket_id": ticket_id,
                        "refund_tx_id": tx_id,
                        "refund_amount_cents": refund_cents,
                    },
                }
                audit_id = record_idempotency_and_audit(
                    conn,
                    idempotency_key=idempotency_key,
                    tool_name=tool_name,
                    actor_user_id=actor_user_id,
                    session_id=session_id,
                    request_hash=request_hash,
                    primary_entity_type="order",
                    primary_entity_id=order_id,
                    before_snapshot=before_snap,
                    after_snapshot=after_snap,
                    policy_rule_ids=clause_ids,
                    hitl_decision=hitl_decision,
                    response_payload=response_payload,
                )
                response_payload["audit_id"] = audit_id
                response_payload["idempotent_replay"] = False
                return response_payload
        finally:
            conn.close()

    def create_return_refund(
        self,
        actor_user_id: str,
        order_id: str,
        idempotency_key: str,
        *,
        order_item_id: str | None = None,
        reason_code: str = "no_reason_7day",
        reason_detail: str = "7天无理由退货",
        return_method: str = "doorstep_pickup",
        refund_amount_cents: int | None = None,
        session_id: str = "default",
        hitl_decision: str = "approved",
    ) -> dict[str, Any]:
        """创建合规退货退款工单并记录原路退款流水（>2000元由护栏转人工升级）。"""
        tool_name = "create_return_refund"
        params = {
            "order_id": order_id,
            "order_item_id": order_item_id,
            "reason_code": reason_code,
            "reason_detail": reason_detail,
            "return_method": return_method,
            "refund_amount_cents": refund_amount_cents,
        }
        request_hash = compute_request_hash(tool_name, actor_user_id, params)

        conn = get_connection(self.business_db_path)
        try:
            with transaction(conn):
                try:
                    cached = lookup_idempotency(conn, idempotency_key, request_hash)
                except IdempotencyConflictError as exc:
                    return {
                        "ok": False,
                        "action": tool_name,
                        "error_code": "IDEMPOTENCY_CONFLICT",
                        "error": str(exc),
                    }
                if cached is not None:
                    return cached

                evaluation = self._check_policy(
                    tool_name, actor_user_id, params, session_id=session_id
                )
                if evaluation is not None and not evaluation.allowed:
                    return self._rejected_response(tool_name, evaluation)

                target_item_id = (
                    evaluation.metadata.get("resolved_order_item_id")
                    if evaluation
                    else order_item_id
                )
                if not target_item_id:
                    item_row = conn.execute(
                        """
                        SELECT order_item_id FROM order_items
                        WHERE order_id = ? AND item_status = 'normal'
                        ORDER BY order_item_id ASC LIMIT 1;
                        """,
                        (order_id,),
                    ).fetchone()
                    if item_row is None:
                        return {
                            "ok": False,
                            "action": tool_name,
                            "error_code": "NOT_FOUND",
                            "error": "未找到可退货的子单。",
                        }
                    target_item_id = item_row["order_item_id"]

                item_row = conn.execute(
                    "SELECT * FROM order_items WHERE order_item_id = ?;",
                    (target_item_id,),
                ).fetchone()
                if item_row is None:
                    return {
                        "ok": False,
                        "action": tool_name,
                        "error_code": "NOT_FOUND",
                        "error": f"子单 {target_item_id} 不存在。",
                    }

                resolved_refund = (
                    int(evaluation.metadata["resolved_refund_amount_cents"])
                    if evaluation and "resolved_refund_amount_cents" in evaluation.metadata
                    else int(
                        refund_amount_cents
                        if refund_amount_cents is not None
                        else int(item_row["paid_amount_cents"])
                        - int(item_row["refunded_amount_cents"])
                    )
                )

                now_iso = clock.now_iso()
                ticket_id = f"TKT_{uuid.uuid4().hex[:10].upper()}"
                tx_id = f"TX_{uuid.uuid4().hex[:10].upper()}"

                before_snap = capture_rows(
                    conn,
                    {
                        "orders": [order_id],
                        "order_items": [target_item_id],
                        "after_sales_tickets": [ticket_id],
                        "payment_refund_ledger": [tx_id],
                    },
                )

                conn.execute(
                    """
                    UPDATE orders
                    SET status = 'after_sales_processing',
                        refunded_amount_cents = refunded_amount_cents + ?,
                        version = version + 1
                    WHERE order_id = ?;
                    """,
                    (resolved_refund, order_id),
                )
                conn.execute(
                    """
                    UPDATE order_items
                    SET refunded_qty = quantity,
                        refunded_amount_cents = refunded_amount_cents + ?,
                        item_status = 'return_requested'
                    WHERE order_item_id = ?;
                    """,
                    (resolved_refund, target_item_id),
                )

                clause_ids = evaluation.clause_ids if evaluation else ["POL-RET-001", "POL-REF-001"]
                conn.execute(
                    """
                    INSERT INTO after_sales_tickets (
                        ticket_id, order_id, order_item_id, user_id, ticket_type,
                        reason_code, reason_detail, target_sku_id, refund_amount_cents,
                        return_method, policy_clause_ids_json, status, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, 'return_refund', ?, ?, NULL, ?, ?, ?, 'approved', ?, ?);
                    """,
                    (
                        ticket_id,
                        order_id,
                        target_item_id,
                        actor_user_id,
                        reason_code,
                        reason_detail,
                        resolved_refund,
                        return_method,
                        json.dumps(clause_ids, ensure_ascii=False),
                        now_iso,
                        now_iso,
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO payment_refund_ledger (
                        tx_id, order_id, order_item_id, ticket_id, tx_type,
                        amount_cents, channel, status, idempotency_key, note, created_at
                    ) VALUES (?, ?, ?, ?, 'refund', ?, 'original_route', 'succeeded', ?, ?, ?);
                    """,
                    (
                        tx_id,
                        order_id,
                        target_item_id,
                        ticket_id,
                        resolved_refund,
                        idempotency_key,
                        f"退货退款原路退回: {reason_detail}",
                        now_iso,
                    ),
                )

                after_snap = capture_rows(
                    conn,
                    {
                        "orders": [order_id],
                        "order_items": [target_item_id],
                        "after_sales_tickets": [ticket_id],
                        "payment_refund_ledger": [tx_id],
                    },
                )

                response_payload: dict[str, Any] = {
                    "ok": True,
                    "action": tool_name,
                    "policy": evaluation.model_dump(mode="json") if evaluation else None,
                    "data": {
                        "order_id": order_id,
                        "order_item_id": target_item_id,
                        "ticket_id": ticket_id,
                        "refund_tx_id": tx_id,
                        "refund_amount_cents": resolved_refund,
                        "return_method": return_method,
                    },
                }
                audit_id = record_idempotency_and_audit(
                    conn,
                    idempotency_key=idempotency_key,
                    tool_name=tool_name,
                    actor_user_id=actor_user_id,
                    session_id=session_id,
                    request_hash=request_hash,
                    primary_entity_type="order",
                    primary_entity_id=order_id,
                    before_snapshot=before_snap,
                    after_snapshot=after_snap,
                    policy_rule_ids=clause_ids,
                    hitl_decision=hitl_decision,
                    response_payload=response_payload,
                )
                response_payload["audit_id"] = audit_id
                response_payload["idempotent_replay"] = False
                return response_payload
        finally:
            conn.close()

    def create_exchange_order(
        self,
        actor_user_id: str,
        order_id: str,
        target_sku_id: str,
        idempotency_key: str,
        *,
        order_item_id: str | None = None,
        reason_code: str = "size_issue",
        reason_detail: str = "尺码不合申请换货",
        return_method: str = "doorstep_pickup",
        session_id: str = "default",
        hitl_decision: str = "approved",
    ) -> dict[str, Any]:
        """创建合规换货工单并在同一事务内扣减目标 SKU 库存与增加预占。"""
        tool_name = "create_exchange_order"
        params = {
            "order_id": order_id,
            "order_item_id": order_item_id,
            "target_sku_id": target_sku_id,
            "reason_code": reason_code,
            "reason_detail": reason_detail,
            "return_method": return_method,
        }
        request_hash = compute_request_hash(tool_name, actor_user_id, params)

        conn = get_connection(self.business_db_path)
        try:
            with transaction(conn):
                try:
                    cached = lookup_idempotency(conn, idempotency_key, request_hash)
                except IdempotencyConflictError as exc:
                    return {
                        "ok": False,
                        "action": tool_name,
                        "error_code": "IDEMPOTENCY_CONFLICT",
                        "error": str(exc),
                    }
                if cached is not None:
                    return cached

                evaluation = self._check_policy(
                    tool_name, actor_user_id, params, session_id=session_id
                )
                if evaluation is not None and not evaluation.allowed:
                    return self._rejected_response(tool_name, evaluation)

                target_item_id = (
                    evaluation.metadata.get("resolved_order_item_id")
                    if evaluation
                    else order_item_id
                )
                if not target_item_id:
                    row = conn.execute(
                        """
                        SELECT order_item_id FROM order_items
                        WHERE order_id = ? AND item_status = 'normal'
                        ORDER BY order_item_id ASC LIMIT 1;
                        """,
                        (order_id,),
                    ).fetchone()
                    if row is None:
                        return {
                            "ok": False,
                            "action": tool_name,
                            "error_code": "NOT_FOUND",
                            "error": "未找到可换货的子单。",
                        }
                    target_item_id = row["order_item_id"]

                item_row = conn.execute(
                    "SELECT * FROM order_items WHERE order_item_id = ?;",
                    (target_item_id,),
                ).fetchone()
                if item_row is None:
                    return {
                        "ok": False,
                        "action": tool_name,
                        "error_code": "NOT_FOUND",
                        "error": f"子单 {target_item_id} 不存在。",
                    }
                qty = int(item_row["quantity"])

                now_iso = clock.now_iso()
                ticket_id = f"TKT_{uuid.uuid4().hex[:10].upper()}"
                before_snap = capture_rows(
                    conn,
                    {
                        "orders": [order_id],
                        "order_items": [target_item_id],
                        "skus": [target_sku_id],
                        "after_sales_tickets": [ticket_id],
                    },
                )

                # 原子库存校验与扣减（即使绕过护栏也不会出现负库存）
                cursor = conn.execute(
                    """
                    UPDATE skus
                    SET stock_qty = stock_qty - ?,
                        reserved_qty = reserved_qty + ?
                    WHERE sku_id = ? AND (stock_qty - reserved_qty) >= ?;
                    """,
                    (qty, qty, target_sku_id, qty),
                )
                if cursor.rowcount != 1:
                    return {
                        "ok": False,
                        "action": tool_name,
                        "error_code": "OUT_OF_STOCK",
                        "error": f"目标 SKU {target_sku_id} 可用库存不足。",
                    }

                conn.execute(
                    """
                    UPDATE orders
                    SET status = 'after_sales_processing',
                        version = version + 1
                    WHERE order_id = ?;
                    """,
                    (order_id,),
                )
                conn.execute(
                    """
                    UPDATE order_items
                    SET item_status = 'exchange_requested'
                    WHERE order_item_id = ?;
                    """,
                    (target_item_id,),
                )

                clause_ids = evaluation.clause_ids if evaluation else ["POL-RET-002"]
                conn.execute(
                    """
                    INSERT INTO after_sales_tickets (
                        ticket_id, order_id, order_item_id, user_id, ticket_type,
                        reason_code, reason_detail, target_sku_id, refund_amount_cents,
                        return_method, policy_clause_ids_json, status, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, 'exchange', ?, ?, ?, 0, ?, ?, 'approved', ?, ?);
                    """,
                    (
                        ticket_id,
                        order_id,
                        target_item_id,
                        actor_user_id,
                        reason_code,
                        reason_detail,
                        target_sku_id,
                        return_method,
                        json.dumps(clause_ids, ensure_ascii=False),
                        now_iso,
                        now_iso,
                    ),
                )

                after_snap = capture_rows(
                    conn,
                    {
                        "orders": [order_id],
                        "order_items": [target_item_id],
                        "skus": [target_sku_id],
                        "after_sales_tickets": [ticket_id],
                    },
                )

                response_payload: dict[str, Any] = {
                    "ok": True,
                    "action": tool_name,
                    "policy": evaluation.model_dump(mode="json") if evaluation else None,
                    "data": {
                        "order_id": order_id,
                        "order_item_id": target_item_id,
                        "ticket_id": ticket_id,
                        "target_sku_id": target_sku_id,
                        "quantity": qty,
                        "return_method": return_method,
                    },
                }
                audit_id = record_idempotency_and_audit(
                    conn,
                    idempotency_key=idempotency_key,
                    tool_name=tool_name,
                    actor_user_id=actor_user_id,
                    session_id=session_id,
                    request_hash=request_hash,
                    primary_entity_type="order",
                    primary_entity_id=order_id,
                    before_snapshot=before_snap,
                    after_snapshot=after_snap,
                    policy_rule_ids=clause_ids,
                    hitl_decision=hitl_decision,
                    response_payload=response_payload,
                )
                response_payload["audit_id"] = audit_id
                response_payload["idempotent_replay"] = False
                return response_payload
        finally:
            conn.close()

    def create_escalation_ticket(
        self,
        actor_user_id: str,
        order_id: str,
        reason_code: str,
        reason_detail: str,
        idempotency_key: str,
        *,
        ticket_type: str = "human_escalation",
        order_item_id: str | None = None,
        refund_amount_cents: int = 0,
        policy_clause_ids: list[str] | None = None,
        session_id: str = "default",
        hitl_decision: str = "auto_approved",
    ) -> dict[str, Any]:
        """创建人工高额审批或异常升级工单（不触发自动资金退款）。"""
        tool_name = "create_escalation_ticket"
        params = {
            "order_id": order_id,
            "ticket_type": ticket_type,
            "order_item_id": order_item_id,
            "reason_code": reason_code,
            "reason_detail": reason_detail,
            "refund_amount_cents": refund_amount_cents,
            "policy_clause_ids": policy_clause_ids or ["POL-ESC-001"],
        }
        request_hash = compute_request_hash(tool_name, actor_user_id, params)

        conn = get_connection(self.business_db_path)
        try:
            with transaction(conn):
                try:
                    cached = lookup_idempotency(conn, idempotency_key, request_hash)
                except IdempotencyConflictError as exc:
                    return {
                        "ok": False,
                        "action": tool_name,
                        "error_code": "IDEMPOTENCY_CONFLICT",
                        "error": str(exc),
                    }
                if cached is not None:
                    return cached

                evaluation = self._check_policy(
                    tool_name, actor_user_id, params, session_id=session_id
                )
                if evaluation is not None and not evaluation.allowed:
                    return self._rejected_response(tool_name, evaluation)

                if ticket_type not in {"human_escalation", "address_exception"}:
                    return {
                        "ok": False,
                        "action": tool_name,
                        "error_code": "INVALID_TICKET_TYPE",
                        "error": (
                            f"升级工单类型不合法: {ticket_type}"
                            "（仅支持 human_escalation 或 address_exception）。"
                        ),
                    }

                order_row = conn.execute(
                    "SELECT * FROM orders WHERE order_id = ?;",
                    (order_id,),
                ).fetchone()
                if order_row is None:
                    return {
                        "ok": False,
                        "action": tool_name,
                        "error_code": "NOT_FOUND",
                        "error": f"订单 {order_id} 不存在。",
                    }

                now_iso = clock.now_iso()
                ticket_id = f"TKT_{uuid.uuid4().hex[:10].upper()}"
                before_snap = capture_rows(
                    conn,
                    {"orders": [order_id], "after_sales_tickets": [ticket_id]},
                )

                clauses = sorted(
                    set((evaluation.clause_ids if evaluation else []) + (policy_clause_ids or []))
                ) or ["POL-ESC-001"]

                conn.execute(
                    """
                    INSERT INTO after_sales_tickets (
                        ticket_id, order_id, order_item_id, user_id, ticket_type,
                        reason_code, reason_detail, target_sku_id, refund_amount_cents,
                        return_method, policy_clause_ids_json, status, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?, 'none', ?, 'open', ?, ?);
                    """,
                    (
                        ticket_id,
                        order_id,
                        order_item_id,
                        actor_user_id,
                        ticket_type,
                        reason_code,
                        reason_detail,
                        int(refund_amount_cents),
                        json.dumps(clauses, ensure_ascii=False),
                        now_iso,
                        now_iso,
                    ),
                )
                if (
                    ticket_type == "human_escalation"
                    and order_row["status"] not in {"cancelled", "after_sales_processing"}
                ):
                    conn.execute(
                        """
                        UPDATE orders
                        SET status = 'after_sales_processing',
                            version = version + 1
                        WHERE order_id = ?;
                        """,
                        (order_id,),
                    )

                after_snap = capture_rows(
                    conn,
                    {"orders": [order_id], "after_sales_tickets": [ticket_id]},
                )

                response_payload: dict[str, Any] = {
                    "ok": True,
                    "action": tool_name,
                    "policy": evaluation.model_dump(mode="json") if evaluation else None,
                    "data": {
                        "order_id": order_id,
                        "ticket_id": ticket_id,
                        "ticket_type": ticket_type,
                        "status": "open",
                        "refund_amount_cents": int(refund_amount_cents),
                    },
                }
                audit_id = record_idempotency_and_audit(
                    conn,
                    idempotency_key=idempotency_key,
                    tool_name=tool_name,
                    actor_user_id=actor_user_id,
                    session_id=session_id,
                    request_hash=request_hash,
                    primary_entity_type="order",
                    primary_entity_id=order_id,
                    before_snapshot=before_snap,
                    after_snapshot=after_snap,
                    policy_rule_ids=clauses,
                    hitl_decision=hitl_decision,
                    response_payload=response_payload,
                )
                response_payload["audit_id"] = audit_id
                response_payload["idempotent_replay"] = False
                return response_payload
        finally:
            conn.close()

    def rollback_transaction(
        self,
        audit_id: str,
        reason: str = "manual_undo",
        actor_user_id: str = "system",
    ) -> dict[str, Any]:
        """按 audit_id 前置快照执行单步原子回滚（LIFO + 版本号冲突校验）。"""
        try:
            return rollback_audit_action(
                self.business_db_path,
                audit_id,
                reason=reason,
                actor_user_id=actor_user_id,
            )
        except (RollbackError, RollbackConflictError) as exc:
            return {
                "ok": False,
                "action": "rollback_transaction",
                "error_code": "ROLLBACK_REJECTED",
                "error": str(exc),
                "audit_id": audit_id,
            }
