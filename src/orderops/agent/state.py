"""OrderOps LangGraph 状态定义（OrderOpsState）与确定性槽位合并函数。"""

from __future__ import annotations

from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from orderops.agent.schemas import RouterDecision

_SLOT_FIELDS = (
    "order_id",
    "secondary_order_id",
    "order_item_id",
    "target_size",
    "target_color",
    "target_sku_id",
    "return_method",
    "reason_code",
    "reason_detail",
    "address_id",
    "new_address_text",
)


class OrderOpsState(TypedDict, total=False):
    """贯穿 OrderOps Copilot 多轮对话与 HITL 挂起恢复的核心状态。"""

    messages: Annotated[list[AnyMessage], add_messages]
    actor_user_id: str
    session_id: str
    thread_id: str
    locale: str

    # 长会话上下文压缩状态
    conversation_summary: str
    compaction_count: int

    # 混合意图路由与动态槽位追踪
    intent: str
    sub_intents: list[str]
    intent_changed: bool
    intent_switch_count: int
    route_target: str
    risk_flags: list[str]
    slots: dict[str, Any]
    missing_slots: list[str]
    clarification_hint: str

    # Policy RAG 与长期记忆召回
    policy_refs: list[dict[str, Any]]
    recalled_memories: list[dict[str, Any]]

    # 策略护栏与 HITL 中断审批队列
    pending_approvals: list[dict[str, Any]]
    approved_write_calls: list[dict[str, Any]]
    last_guardrail_events: list[dict[str, Any]]
    last_tool_receipts: list[dict[str, Any]]


def merge_slots(current_slots: dict[str, Any] | None, decision: RouterDecision) -> dict[str, Any]:
    """根据路由器结构化输出更新槽位状态，支持中途改口清空失效旧槽位。"""
    merged = dict(current_slots or {})

    # 1. 中途改口清空明确失效的旧槽位
    for slot_key in decision.slot_updates.clear_slots:
        merged.pop(slot_key, None)

    # 若主意图发生实质切换（如从退货改为换货或改址），自动清理互斥槽位
    prev_intent = merged.get("active_intent")
    if decision.intent_changed and prev_intent and prev_intent != decision.primary_intent:
        if decision.primary_intent == "exchange":
            merged.pop("refund_amount_cents", None)
        elif decision.primary_intent == "return_refund":
            merged.pop("target_size", None)
            merged.pop("target_color", None)
            merged.pop("target_sku_id", None)

    # 2. 合并本轮非空增量槽位
    patch_dict = decision.slot_updates.model_dump(exclude={"clear_slots"})
    for field in _SLOT_FIELDS:
        val = patch_dict.get(field)
        if val is not None and str(val).strip() != "":
            merged[field] = val

    merged["active_intent"] = decision.primary_intent
    if decision.sub_intents:
        merged["sub_intents"] = list(decision.sub_intents)
    elif decision.primary_intent != "multi_intent":
        merged["sub_intents"] = [decision.primary_intent]

    return merged
