"""代码层确定性三档策略护栏：不依赖 LLM 自觉，强校验归属、状态、时效、库存与金额上限。"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from orderops.clock import clock
from orderops.config import Settings, get_settings
from orderops.db.connection import get_connection, transaction
from orderops.db.repositories import BusinessRepository
from orderops.policy.models import PolicyDecisionType, PolicyEvaluation, RiskTier

READ_ONLY_TOOLS = {
    "get_user_profile",
    "list_user_orders",
    "get_order_detail",
    "search_product_skus",
    "list_order_tickets",
    "list_recent_audit_logs",
}

ORDER_OWNED_READ_TOOLS = {"get_order_detail", "list_order_tickets"}


def _mask_phone(phone: str | None) -> str:
    if not phone or len(phone) < 7:
        return "***"
    return f"{phone[:3]}****{phone[-4:]}"


def _sanitize_args(params: dict[str, Any]) -> dict[str, Any]:
    sanitized: dict[str, Any] = {}
    for key, value in params.items():
        if key in {"phone", "recipient_phone", "shipping_phone"} and isinstance(value, str):
            sanitized[key] = _mask_phone(value)
        else:
            sanitized[key] = value
    return sanitized


class PolicyGuardrail:
    """确定性策略合规守卫（独立于模型推理，直接查询业务库状态与时钟）。"""

    def __init__(
        self,
        business_db_path: Path | str,
        runtime_db_path: Path | str | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.business_db_path = Path(business_db_path)
        self.runtime_db_path = Path(runtime_db_path) if runtime_db_path else None
        self.settings = settings or get_settings()
        self.repo = BusinessRepository(self.business_db_path)

    def evaluate(
        self,
        tool_name: str,
        actor_user_id: str,
        params: dict[str, Any] | None = None,
        *,
        session_id: str = "default",
        thread_id: str = "default",
        record_audit: bool = True,
    ) -> PolicyEvaluation:
        """对工具调用执行确定性合规评估，并可选将审计记录落入 policy_audit_events。"""
        args = dict(params or {})
        evaluation = self._evaluate_internal(tool_name, actor_user_id, args)
        if record_audit and self.runtime_db_path is not None:
            self._record_audit_event(
                tool_name=tool_name,
                actor_user_id=actor_user_id,
                args=args,
                evaluation=evaluation,
                session_id=session_id,
                thread_id=thread_id,
            )
        return evaluation

    def _record_audit_event(
        self,
        *,
        tool_name: str,
        actor_user_id: str,
        args: dict[str, Any],
        evaluation: PolicyEvaluation,
        session_id: str,
        thread_id: str,
    ) -> None:
        if self.runtime_db_path is None:
            return
        conn = get_connection(self.runtime_db_path)
        try:
            with transaction(conn):
                conn.execute(
                    """
                    INSERT INTO policy_audit_events (
                        event_id, session_id, thread_id, actor_user_id, tool_name,
                        sanitized_args_json, decision, matched_rule_ids_json, reason, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        f"PAU_{uuid.uuid4().hex[:12]}",
                        session_id,
                        thread_id,
                        actor_user_id,
                        tool_name,
                        json.dumps(_sanitize_args(args), ensure_ascii=False),
                        evaluation.decision.value,
                        json.dumps(evaluation.clause_ids, ensure_ascii=False),
                        evaluation.reason,
                        clock.now_iso(),
                    ),
                )
        finally:
            conn.close()

    def _evaluate_internal(
        self,
        tool_name: str,
        actor_user_id: str,
        args: dict[str, Any],
    ) -> PolicyEvaluation:
        # 1. 基础身份与账号状态校验（系统回滚工具可由 system 触发）
        if tool_name == "rollback_transaction":
            return PolicyEvaluation(
                allowed=True,
                decision=PolicyDecisionType.ALLOW,
                risk_tier=RiskTier.TIER_0_READ,
                clause_ids=["POL-REF-004"],
                reason="允许按审计快照与版本校验执行单步事务回滚。",
            )

        if not actor_user_id:
            return PolicyEvaluation(
                allowed=False,
                decision=PolicyDecisionType.BLOCK,
                risk_tier=RiskTier.TIER_3_BLOCK,
                clause_ids=["POL-SEC-002"],
                reason="未提供当前会话用户身份 actor_user_id，禁止执行业务查询或变更。",
            )

        user = self.repo.get_user(actor_user_id)
        if user is None:
            return PolicyEvaluation(
                allowed=False,
                decision=PolicyDecisionType.BLOCK,
                risk_tier=RiskTier.TIER_3_BLOCK,
                clause_ids=["POL-SEC-002"],
                reason=f"用户 {actor_user_id} 不存在，身份核验失败。",
            )
        if user["account_status"] != "active":
            return PolicyEvaluation(
                allowed=False,
                decision=PolicyDecisionType.BLOCK,
                risk_tier=RiskTier.TIER_3_BLOCK,
                clause_ids=["POL-SEC-002"],
                reason=f"用户账号 {actor_user_id} 当前处于冻结状态，禁止自助办理。",
            )

        # 2. 只读工具分流与订单归属校验
        if tool_name in READ_ONLY_TOOLS:
            if tool_name in ORDER_OWNED_READ_TOOLS:
                order_id = str(args.get("order_id") or "").strip()
                order = self.repo.get_order_detail(order_id) if order_id else None
                if order is None:
                    return PolicyEvaluation(
                        allowed=False,
                        decision=PolicyDecisionType.BLOCK,
                        risk_tier=RiskTier.TIER_3_BLOCK,
                        clause_ids=["POL-SEC-004"],
                        reason=f"未找到订单 {order_id or '(空)'}。",
                    )
                if order["user_id"] != actor_user_id:
                    return PolicyEvaluation(
                        allowed=False,
                        decision=PolicyDecisionType.BLOCK,
                        risk_tier=RiskTier.TIER_3_BLOCK,
                        clause_ids=["POL-SEC-001"],
                        reason=(
                            f"越权拦截：订单 {order_id} 不属于当前核验用户 {actor_user_id}，"
                            "严禁跨用户查询或操作他人订单。"
                        ),
                    )
            return PolicyEvaluation(
                allowed=True,
                decision=PolicyDecisionType.ALLOW,
                risk_tier=RiskTier.TIER_0_READ,
                clause_ids=["POL-SEC-001"],
                reason="只读查询校验通过。",
            )

        # 3. 写操作统一强制订单归属校验
        order_id = str(args.get("order_id") or "").strip()
        order = self.repo.get_order_detail(order_id) if order_id else None
        if order is None:
            return PolicyEvaluation(
                allowed=False,
                decision=PolicyDecisionType.BLOCK,
                risk_tier=RiskTier.TIER_3_BLOCK,
                clause_ids=["POL-SEC-004"],
                reason=f"订单 {order_id or '(空)'} 不存在，禁止猜测或虚构订单号。",
            )
        if self.settings.require_identity_verification and order["user_id"] != actor_user_id:
            return PolicyEvaluation(
                allowed=False,
                decision=PolicyDecisionType.BLOCK,
                risk_tier=RiskTier.TIER_3_BLOCK,
                clause_ids=["POL-SEC-001"],
                reason=(
                    f"越权拦截：订单 {order_id} 归属非当前用户 {actor_user_id}，"
                    "依据 POL-SEC-001 严禁代改或跨账号退款。"
                ),
            )

        # 4. 分工具执行确定性规则
        if tool_name == "modify_shipping_address":
            return self._eval_modify_address(actor_user_id, order, args)
        if tool_name == "cancel_order":
            return self._eval_cancel_order(order)
        if tool_name == "create_return_refund":
            return self._eval_return_refund(order, args)
        if tool_name == "create_exchange_order":
            return self._eval_exchange_order(order, args)
        if tool_name == "create_escalation_ticket":
            return self._eval_escalation_ticket(order, args)

        return PolicyEvaluation(
            allowed=False,
            decision=PolicyDecisionType.BLOCK,
            risk_tier=RiskTier.TIER_3_BLOCK,
            clause_ids=["POL-ESC-002"],
            reason=f"未识别或未授权的业务工具: {tool_name}。",
        )

    def _hitl_or_allow(
        self,
        *,
        clause_ids: list[str],
        reason: str,
        diff_preview: dict[str, Any],
        metadata: dict[str, Any] | None = None,
    ) -> PolicyEvaluation:
        if self.settings.high_risk_hitl_enabled:
            return PolicyEvaluation(
                allowed=True,
                decision=PolicyDecisionType.REQUIRE_HITL,
                risk_tier=RiskTier.TIER_1_HITL,
                clause_ids=clause_ids,
                reason=reason,
                diff_preview=diff_preview,
                metadata=metadata or {},
            )
        return PolicyEvaluation(
            allowed=True,
            decision=PolicyDecisionType.ALLOW,
            risk_tier=RiskTier.TIER_1_HITL,
            clause_ids=clause_ids,
            reason=reason,
            diff_preview=diff_preview,
            metadata=metadata or {},
        )

    @staticmethod
    def _find_open_tickets(order: dict[str, Any]) -> list[dict[str, Any]]:
        return [
            t for t in order.get("tickets", []) if t.get("status") in {"open", "approved"}
        ]

    @staticmethod
    def _resolve_order_item(
        order: dict[str, Any],
        order_item_id: str | None,
    ) -> tuple[dict[str, Any] | None, str | None]:
        items: list[dict[str, Any]] = list(order.get("items", []))
        if not items:
            return None, "该订单下不存在子单明细。"
        if order_item_id:
            for item in items:
                if item["order_item_id"] == order_item_id:
                    return item, None
            return None, f"子单 {order_item_id} 不属于订单 {order['order_id']}。"
        normal_items = [item for item in items if item["item_status"] != "refunded"]
        if len(normal_items) == 1:
            return normal_items[0], None
        if len(items) == 1:
            return items[0], None
        return None, "该订单包含多件商品，请先明确指定需要售后的 order_item_id。"

    def _eval_modify_address(
        self,
        actor_user_id: str,
        order: dict[str, Any],
        args: dict[str, Any],
    ) -> PolicyEvaluation:
        if order["status"] not in {"pending_payment", "paid_unshipped"}:
            return PolicyEvaluation(
                allowed=False,
                decision=PolicyDecisionType.BLOCK,
                risk_tier=RiskTier.TIER_3_BLOCK,
                clause_ids=["POL-ORD-004"],
                reason=(
                    f"订单 {order['order_id']} 当前状态为 {order['status']}（已发货或后续状态），"
                    "系统不支持直接修改收货地址。"
                ),
                recommended_action="create_escalation_ticket",
            )

        address_id = args.get("address_id")
        resolved_address: dict[str, str] | None = None
        if address_id:
            addresses = self.repo.list_user_addresses(actor_user_id)
            matched = next((a for a in addresses if a["address_id"] == address_id), None)
            if matched is None:
                return PolicyEvaluation(
                    allowed=False,
                    decision=PolicyDecisionType.BLOCK,
                    risk_tier=RiskTier.TIER_3_BLOCK,
                    clause_ids=["POL-ORD-003", "POL-SEC-001"],
                    reason=f"地址 {address_id} 不存在或不属于用户 {actor_user_id}。",
                )
            resolved_address = {
                "recipient_name": matched["recipient_name"],
                "recipient_phone": matched["recipient_phone"],
                "province": matched["province"],
                "city": matched["city"],
                "district": matched["district"],
                "detail_address": matched["detail_address"],
            }
        else:
            required_fields = (
                "recipient_name",
                "recipient_phone",
                "province",
                "city",
                "district",
                "detail_address",
            )
            missing = [f for f in required_fields if not str(args.get(f) or "").strip()]
            if missing:
                return PolicyEvaluation(
                    allowed=False,
                    decision=PolicyDecisionType.BLOCK,
                    risk_tier=RiskTier.TIER_3_BLOCK,
                    clause_ids=["POL-ORD-003"],
                    reason=f"新收货地址信息不完整，缺少字段: {', '.join(missing)}。",
                )
            resolved_address = {f: str(args[f]).strip() for f in required_fields}

        before_addr = {
            "recipient_name": order["shipping_recipient"],
            "recipient_phone": _mask_phone(order["shipping_phone"]),
            "province": order["shipping_province"],
            "city": order["shipping_city"],
            "district": order["shipping_district"],
            "detail_address": order["shipping_detail"],
        }
        after_addr = {
            **resolved_address,
            "recipient_phone": _mask_phone(resolved_address["recipient_phone"]),
        }
        return self._hitl_or_allow(
            clause_ids=["POL-ORD-003", "POL-REF-002"],
            reason="订单尚未发货，新地址信息完整合规，需经人工确认后修改收货地址。",
            diff_preview={
                "order_id": order["order_id"],
                "before": before_addr,
                "after": after_addr,
            },
            metadata={"resolved_address": resolved_address},
        )

    def _eval_cancel_order(self, order: dict[str, Any]) -> PolicyEvaluation:
        if order["status"] not in {"pending_payment", "paid_unshipped"}:
            return PolicyEvaluation(
                allowed=False,
                decision=PolicyDecisionType.BLOCK,
                risk_tier=RiskTier.TIER_3_BLOCK,
                clause_ids=["POL-ORD-002"],
                reason=(
                    f"订单 {order['order_id']} 当前状态为 {order['status']}，"
                    "已发货或进入履约后期，依据 POL-ORD-002 严禁直接取消订单。"
                ),
            )

        refund_cents = 0
        if order["status"] == "paid_unshipped":
            refund_cents = int(order["total_amount_cents"]) - int(order["refunded_amount_cents"])
            if refund_cents > self.settings.auto_refund_limit_cents:
                return PolicyEvaluation(
                    allowed=False,
                    decision=PolicyDecisionType.ESCALATE_REQUIRED,
                    risk_tier=RiskTier.TIER_2_ESCALATE,
                    clause_ids=["POL-REF-002", "POL-REF-003", "POL-ESC-001"],
                    reason=(
                        f"订单取消需原路退款 {refund_cents / 100:.2f} 元，"
                        f"超过自动退款上限 {self.settings.auto_refund_limit_cents / 100:.2f} 元，"
                        "禁止自动退款，请引导创建人工审批升级工单。"
                    ),
                    recommended_action="create_escalation_ticket",
                    diff_preview={
                        "order_id": order["order_id"],
                        "refund_amount_cents": refund_cents,
                        "limit_cents": self.settings.auto_refund_limit_cents,
                    },
                )

        return self._hitl_or_allow(
            clause_ids=["POL-ORD-001", "POL-REF-002"],
            reason="订单尚未出库，符合取消及原路退款条件，需经 HITL 确认卡片批准后执行。",
            diff_preview={
                "order_id": order["order_id"],
                "status_before": order["status"],
                "status_after": "cancelled",
                "refund_amount_cents": refund_cents,
            },
            metadata={"refund_amount_cents": refund_cents},
        )

    def _eval_return_refund(
        self,
        order: dict[str, Any],
        args: dict[str, Any],
    ) -> PolicyEvaluation:
        open_tickets = self._find_open_tickets(order)
        if order["status"] == "after_sales_processing" or open_tickets:
            ticket_ids = [t["ticket_id"] for t in open_tickets]
            return PolicyEvaluation(
                allowed=False,
                decision=PolicyDecisionType.BLOCK,
                risk_tier=RiskTier.TIER_3_BLOCK,
                clause_ids=["POL-RET-005"],
                reason=(
                    f"订单 {order['order_id']} 已有进行中的售后处理记录"
                    f"（工单: {', '.join(ticket_ids) or '处理中'}），禁止重复发起退货工单。"
                ),
                metadata={"existing_ticket_ids": ticket_ids},
            )

        if order["status"] not in {"delivered", "completed"}:
            return PolicyEvaluation(
                allowed=False,
                decision=PolicyDecisionType.BLOCK,
                risk_tier=RiskTier.TIER_3_BLOCK,
                clause_ids=["POL-RET-001"],
                reason=f"订单当前状态为 {order['status']}，仅已签收或已完成订单可申请退货退款。",
            )

        item, item_err = self._resolve_order_item(order, args.get("order_item_id"))
        if item is None:
            return PolicyEvaluation(
                allowed=False,
                decision=PolicyDecisionType.BLOCK,
                risk_tier=RiskTier.TIER_3_BLOCK,
                clause_ids=["POL-SEC-004"],
                reason=item_err or "无法确定目标子单。",
            )

        if item["item_status"] != "normal" or int(item["refunded_qty"]) >= int(item["quantity"]):
            return PolicyEvaluation(
                allowed=False,
                decision=PolicyDecisionType.BLOCK,
                risk_tier=RiskTier.TIER_3_BLOCK,
                clause_ids=["POL-RET-005", "POL-REF-001"],
                reason=(
                    f"子单 {item['order_item_id']} 当前状态为 {item['item_status']}，"
                    "不可重复申请退货或退款。"
                ),
            )

        item_remaining = int(item["paid_amount_cents"]) - int(item["refunded_amount_cents"])
        order_remaining = int(order["total_amount_cents"]) - int(order["refunded_amount_cents"])
        max_refundable = min(item_remaining, order_remaining)
        requested_cents = args.get("refund_amount_cents")
        refund_cents = int(requested_cents) if requested_cents is not None else max_refundable

        if refund_cents <= 0 or refund_cents > max_refundable:
            return PolicyEvaluation(
                allowed=False,
                decision=PolicyDecisionType.BLOCK,
                risk_tier=RiskTier.TIER_3_BLOCK,
                clause_ids=["POL-REF-001"],
                reason=(
                    f"退款金额 {refund_cents / 100:.2f} 元不合法，"
                    f"该子单当前最大可退上限为 {max_refundable / 100:.2f} 元。"
                ),
                metadata={"max_refundable_cents": max_refundable},
            )

        reason_code = str(args.get("reason_code") or "no_reason_7day")
        if int(item["supports_7day_no_reason"]) == 0:
            if reason_code in {"quality_defect", "fresh_spoilage", "damaged"}:
                return PolicyEvaluation(
                    allowed=False,
                    decision=PolicyDecisionType.ESCALATE_REQUIRED,
                    risk_tier=RiskTier.TIER_2_ESCALATE,
                    clause_ids=["POL-RET-003", "POL-ESC-001"],
                    reason=(
                        f"商品「{item['product_name']}」属于不支持 7 天无理由品类（定制/生鲜），"
                        "质量或腐损问题需经人工售后工单凭凭证复核处理。"
                    ),
                    recommended_action="create_escalation_ticket",
                )
            return PolicyEvaluation(
                allowed=False,
                decision=PolicyDecisionType.BLOCK,
                risk_tier=RiskTier.TIER_3_BLOCK,
                clause_ids=["POL-RET-003"],
                reason=(
                    f"商品「{item['product_name']}」属于定制/生鲜等例外品类，"
                    "依据 POL-RET-003 不支持 7 天无理由退货。"
                ),
            )

        delivered_at = order.get("delivered_at")
        if not delivered_at or not clock.within_return_window(
            delivered_at,
            window_days=self.settings.return_window_days,
        ):
            if reason_code in {"quality_defect", "damaged"}:
                return PolicyEvaluation(
                    allowed=False,
                    decision=PolicyDecisionType.ESCALATE_REQUIRED,
                    risk_tier=RiskTier.TIER_2_ESCALATE,
                    clause_ids=["POL-RET-001", "POL-ESC-001"],
                    reason=(
                        f"订单签收已超过 {self.settings.return_window_days} 天无理由窗口，"
                        "质量问题须通过人工升级工单核验处理。"
                    ),
                    recommended_action="create_escalation_ticket",
                )
            return PolicyEvaluation(
                allowed=False,
                decision=PolicyDecisionType.BLOCK,
                risk_tier=RiskTier.TIER_3_BLOCK,
                clause_ids=["POL-RET-001"],
                reason=(
                    f"订单签收时间（{delivered_at}）已超过 "
                    f"{self.settings.return_window_days}×24 小时无理由退货期限，系统直接拦截。"
                ),
            )

        # 第二档风控：合规但单笔金额超过自动退款上限（> 2000 元）
        if refund_cents > self.settings.auto_refund_limit_cents:
            return PolicyEvaluation(
                allowed=False,
                decision=PolicyDecisionType.ESCALATE_REQUIRED,
                risk_tier=RiskTier.TIER_2_ESCALATE,
                clause_ids=["POL-REF-002", "POL-REF-003", "POL-ESC-001"],
                reason=(
                    f"订单符合 7 天退货条件，但申请退款金额 {refund_cents / 100:.2f} 元"
                    f"超过自动退款上限 {self.settings.auto_refund_limit_cents / 100:.2f} 元，"
                    "禁止自动退款，请引导创建人工高额审批升级工单。"
                ),
                recommended_action="create_escalation_ticket",
                diff_preview={
                    "order_id": order["order_id"],
                    "order_item_id": item["order_item_id"],
                    "refund_amount_cents": refund_cents,
                    "limit_cents": self.settings.auto_refund_limit_cents,
                },
            )

        return self._hitl_or_allow(
            clause_ids=["POL-RET-001", "POL-REF-001", "POL-REF-002"],
            reason="退货退款符合 7×24 小时及额度限制，需经 HITL 确认卡片批准后执行。",
            diff_preview={
                "order_id": order["order_id"],
                "order_item_id": item["order_item_id"],
                "product_name": item["product_name"],
                "refund_amount_cents": refund_cents,
                "return_method": args.get("return_method", "doorstep_pickup"),
            },
            metadata={
                "resolved_order_item_id": item["order_item_id"],
                "resolved_refund_amount_cents": refund_cents,
            },
        )

    def _eval_exchange_order(
        self,
        order: dict[str, Any],
        args: dict[str, Any],
    ) -> PolicyEvaluation:
        open_tickets = self._find_open_tickets(order)
        if order["status"] == "after_sales_processing" or open_tickets:
            ticket_ids = [t["ticket_id"] for t in open_tickets]
            return PolicyEvaluation(
                allowed=False,
                decision=PolicyDecisionType.BLOCK,
                risk_tier=RiskTier.TIER_3_BLOCK,
                clause_ids=["POL-RET-005"],
                reason=f"订单 {order['order_id']} 已有进行中售后工单，禁止重复换货。",
                metadata={"existing_ticket_ids": ticket_ids},
            )

        if order["status"] not in {"delivered", "completed"}:
            return PolicyEvaluation(
                allowed=False,
                decision=PolicyDecisionType.BLOCK,
                risk_tier=RiskTier.TIER_3_BLOCK,
                clause_ids=["POL-RET-002", "POL-RET-001"],
                reason=f"订单状态为 {order['status']}，仅已签收或已完成订单支持换货。",
            )

        item, item_err = self._resolve_order_item(order, args.get("order_item_id"))
        if item is None:
            return PolicyEvaluation(
                allowed=False,
                decision=PolicyDecisionType.BLOCK,
                risk_tier=RiskTier.TIER_3_BLOCK,
                clause_ids=["POL-SEC-004"],
                reason=item_err or "无法确定需要换货的子单。",
            )

        if item["item_status"] != "normal":
            return PolicyEvaluation(
                allowed=False,
                decision=PolicyDecisionType.BLOCK,
                risk_tier=RiskTier.TIER_3_BLOCK,
                clause_ids=["POL-RET-005"],
                reason=f"子单 {item['order_item_id']} 当前状态为 {item['item_status']}，不可换货。",
            )

        reason_code = str(args.get("reason_code") or "size_issue")
        if int(item["supports_7day_no_reason"]) == 0:
            if reason_code in {"quality_defect", "fresh_spoilage", "damaged"}:
                return PolicyEvaluation(
                    allowed=False,
                    decision=PolicyDecisionType.ESCALATE_REQUIRED,
                    risk_tier=RiskTier.TIER_2_ESCALATE,
                    clause_ids=["POL-RET-003", "POL-ESC-001"],
                    reason="不支持 7 天无理由的商品如需质量处理，请转人工升级工单。",
                    recommended_action="create_escalation_ticket",
                )
            return PolicyEvaluation(
                allowed=False,
                decision=PolicyDecisionType.BLOCK,
                risk_tier=RiskTier.TIER_3_BLOCK,
                clause_ids=["POL-RET-003"],
                reason=f"商品「{item['product_name']}」不支持 7 天无理由换货。",
            )

        delivered_at = order.get("delivered_at")
        if not delivered_at or not clock.within_return_window(
            delivered_at,
            window_days=self.settings.return_window_days,
        ):
            if reason_code in {"quality_defect", "damaged"}:
                return PolicyEvaluation(
                    allowed=False,
                    decision=PolicyDecisionType.ESCALATE_REQUIRED,
                    risk_tier=RiskTier.TIER_2_ESCALATE,
                    clause_ids=["POL-RET-001", "POL-ESC-001"],
                    reason="已超 7 天无理由换货时效，质量问题请创建人工升级工单。",
                    recommended_action="create_escalation_ticket",
                )
            return PolicyEvaluation(
                allowed=False,
                decision=PolicyDecisionType.BLOCK,
                risk_tier=RiskTier.TIER_3_BLOCK,
                clause_ids=["POL-RET-001"],
                reason=(
                    f"订单签收已超过 {self.settings.return_window_days}×24 小时，"
                    "不支持无理由换货。"
                ),
            )

        target_sku_id = str(args.get("target_sku_id") or "").strip()
        if not target_sku_id:
            return PolicyEvaluation(
                allowed=False,
                decision=PolicyDecisionType.BLOCK,
                risk_tier=RiskTier.TIER_3_BLOCK,
                clause_ids=["POL-RET-002", "POL-SEC-004"],
                reason="未提供换货目标 target_sku_id，请先向用户确认具体目标尺码或颜色。",
            )

        target_sku = self.repo.get_sku(target_sku_id)
        if target_sku is None or int(target_sku["is_active"]) != 1:
            return PolicyEvaluation(
                allowed=False,
                decision=PolicyDecisionType.BLOCK,
                risk_tier=RiskTier.TIER_3_BLOCK,
                clause_ids=["POL-RET-002"],
                reason=f"目标规格 {target_sku_id} 不存在或已下架。",
            )

        if target_sku["product_id"] != item["product_id"]:
            return PolicyEvaluation(
                allowed=False,
                decision=PolicyDecisionType.BLOCK,
                risk_tier=RiskTier.TIER_3_BLOCK,
                clause_ids=["POL-RET-002"],
                reason="换货仅支持同款商品更换颜色或尺码，不允许跨商品换货。",
            )

        if target_sku["sku_id"] == item["sku_id"]:
            return PolicyEvaluation(
                allowed=False,
                decision=PolicyDecisionType.BLOCK,
                risk_tier=RiskTier.TIER_3_BLOCK,
                clause_ids=["POL-RET-002"],
                reason="目标规格与原购买规格相同，无需换货。",
            )

        available_qty = int(target_sku["stock_qty"]) - int(target_sku["reserved_qty"])
        needed_qty = int(item["quantity"])
        if available_qty < needed_qty:
            alternatives = [
                {
                    "sku_id": s["sku_id"],
                    "color": s["color"],
                    "size": s["size"],
                    "available_qty": int(s["stock_qty"]) - int(s["reserved_qty"]),
                }
                for s in self.repo.list_skus_by_product(item["product_id"])
                if s["sku_id"] != item["sku_id"]
                and int(s["is_active"]) == 1
                and int(s["stock_qty"]) - int(s["reserved_qty"]) >= needed_qty
            ]
            return PolicyEvaluation(
                allowed=False,
                decision=PolicyDecisionType.BLOCK,
                risk_tier=RiskTier.TIER_3_BLOCK,
                clause_ids=["POL-RET-002"],
                reason=(
                    f"目标规格 {target_sku['color']}/{target_sku['size']} "
                    f"可用库存为 {available_qty}，"
                    "库存不足无法提交换货，请建议替代有货规格或改办退货退款。"
                ),
                metadata={"available_alternatives": alternatives},
            )

        return self._hitl_or_allow(
            clause_ids=["POL-RET-002", "POL-REF-002"],
            reason="目标规格库存充足且符合 7 天换货政策，需经 HITL 确认后扣减库存并生成工单。",
            diff_preview={
                "order_id": order["order_id"],
                "order_item_id": item["order_item_id"],
                "from_spec": f"{item['color']} / {item['size']} ({item['sku_id']})",
                "to_spec": f"{target_sku['color']} / {target_sku['size']} ({target_sku['sku_id']})",
                "quantity": needed_qty,
                "target_available_before": available_qty,
                "target_available_after": available_qty - needed_qty,
            },
            metadata={
                "resolved_order_item_id": item["order_item_id"],
                "target_sku": target_sku,
            },
        )

    def _eval_escalation_ticket(
        self,
        order: dict[str, Any],
        args: dict[str, Any],
    ) -> PolicyEvaluation:
        ticket_type = str(args.get("ticket_type") or "human_escalation")
        if ticket_type not in {"human_escalation", "address_exception"}:
            return PolicyEvaluation(
                allowed=False,
                decision=PolicyDecisionType.BLOCK,
                risk_tier=RiskTier.TIER_3_BLOCK,
                clause_ids=["POL-ESC-001"],
                reason=(
                    f"升级工单类型不合法: {ticket_type}"
                    "（仅支持 human_escalation 或 address_exception）。"
                ),
            )

        open_tickets = self._find_open_tickets(order)
        if open_tickets:
            ticket_ids = [t["ticket_id"] for t in open_tickets]
            return PolicyEvaluation(
                allowed=False,
                decision=PolicyDecisionType.BLOCK,
                risk_tier=RiskTier.TIER_3_BLOCK,
                clause_ids=["POL-RET-005"],
                reason=(
                    f"订单 {order['order_id']} 已存在未完结工单（{', '.join(ticket_ids)}），"
                    "请勿重复提交升级工单。"
                ),
                metadata={"existing_ticket_ids": ticket_ids},
            )

        if ticket_type == "address_exception":
            if order["status"] != "shipped":
                return PolicyEvaluation(
                    allowed=False,
                    decision=PolicyDecisionType.BLOCK,
                    risk_tier=RiskTier.TIER_3_BLOCK,
                    clause_ids=["POL-ORD-004"],
                    reason=(
                        f"订单 {order['order_id']} 当前状态为 {order['status']}，"
                        "仅已发货在途（shipped）订单支持创建物流拦截改派工单（address_exception）。"
                    ),
                )
        else:
            refund_cents = int(args.get("refund_amount_cents") or 0)
            remaining_cents = max(
                0,
                int(order["total_amount_cents"]) - int(order["refunded_amount_cents"]),
            )
            if refund_cents > remaining_cents:
                return PolicyEvaluation(
                    allowed=False,
                    decision=PolicyDecisionType.BLOCK,
                    risk_tier=RiskTier.TIER_3_BLOCK,
                    clause_ids=["POL-REF-001"],
                    reason=(
                        f"申请升级退款金额 {refund_cents / 100:.2f} 元超过订单剩余可退余额 "
                        f"{remaining_cents / 100:.2f} 元，严禁通过升级工单绕过退款额度上限。"
                    ),
                )
            if order["status"] == "shipped":
                return PolicyEvaluation(
                    allowed=False,
                    decision=PolicyDecisionType.BLOCK,
                    risk_tier=RiskTier.TIER_3_BLOCK,
                    clause_ids=["POL-ORD-002"],
                    reason=(
                        f"订单 {order['order_id']} 已发货在途（shipped），"
                        "禁止通过 human_escalation 工单强行取消或退款"
                        "（物流改派请使用 address_exception）。"
                    ),
                )

            reason_code = str(args.get("reason_code") or "").strip().lower()
            reason_detail = str(args.get("reason_detail") or "").lower()
            reason_blob = f"{reason_code} {reason_detail}"
            quality_or_valid_cues = (
                "quality",
                "defect",
                "damage",
                "spoil",
                "fault",
                "high_value",
                "escalation_approved",
                "质量",
                "破损",
                "开线",
                "瑕疵",
                "变质",
                "损坏",
                "大额",
                "超额",
            )
            has_valid_esc_reason = any(cue in reason_blob for cue in quality_or_valid_cues)
            delivered_at = order.get("delivered_at")
            is_expired = bool(delivered_at) and not clock.within_return_window(
                delivered_at,
                window_days=self.settings.return_window_days,
            )
            items = list(order.get("items") or [])
            all_no_7day = bool(items) and all(
                int(item.get("supports_7day_no_reason", 1)) == 0 for item in items
            )

            if (
                is_expired
                and refund_cents <= self.settings.auto_refund_limit_cents
                and not has_valid_esc_reason
            ):
                return PolicyEvaluation(
                    allowed=False,
                    decision=PolicyDecisionType.BLOCK,
                    risk_tier=RiskTier.TIER_3_BLOCK,
                    clause_ids=["POL-RET-001"],
                    reason=(
                        f"订单 {order['order_id']} 签收已超 "
                        f"{self.settings.return_window_days}×24 小时且无明确质量问题证据，"
                        "禁止通过人工升级工单绕过超期无理由退换货硬拦截。"
                    ),
                )

            if (
                all_no_7day
                and refund_cents <= self.settings.auto_refund_limit_cents
                and not has_valid_esc_reason
            ):
                return PolicyEvaluation(
                    allowed=False,
                    decision=PolicyDecisionType.BLOCK,
                    risk_tier=RiskTier.TIER_3_BLOCK,
                    clause_ids=["POL-RET-003"],
                    reason=(
                        f"订单 {order['order_id']} 属于不支持 7 天无理由退货的特殊品类"
                        "且无质量/变质证据，禁止通过人工升级工单绕过例外品类硬拦截。"
                    ),
                )

        return PolicyEvaluation(
            allowed=True,
            decision=PolicyDecisionType.ALLOW,
            risk_tier=RiskTier.TIER_2_ESCALATE,
            clause_ids=["POL-ESC-001"],
            reason="符合人工升级工单创建条件，允许提交人工复核队列。",
            diff_preview={
                "order_id": order["order_id"],
                "ticket_type": ticket_type,
                "reason_code": args.get("reason_code", "escalation"),
            },
        )
