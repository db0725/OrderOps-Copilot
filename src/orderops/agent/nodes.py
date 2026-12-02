"""OrderOps LangGraph 核心编排节点实现（压缩/路由/澄清/Policy RAG/规划/护栏/HITL/MCP执行）。"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import RunnableConfig
from langchain_core.runnables.config import var_child_runnable_config
from langchain_core.tools import StructuredTool
from langgraph.types import interrupt

from orderops.agent.prompts import (
    CLARIFY_SYSTEM_PROMPT,
    DIRECT_REPLY_CHITCHAT_TEMPLATE,
    DIRECT_REPLY_OUT_OF_SCOPE_TEMPLATE,
    ROUTER_SYSTEM_PROMPT,
    build_planner_system_message,
)
from orderops.agent.schemas import (
    ApprovalItem,
    GraphRuntimeConfig,
    HITLResumePayload,
    RouterDecision,
)
from orderops.agent.state import OrderOpsState, merge_slots
from orderops.db.connection import get_connection
from orderops.mcp_server.client_bridge import MCPBusinessClient
from orderops.policy.guardrail import PolicyGuardrail
from orderops.policy.models import PolicyDecisionType
from orderops.policy.rag import PolicyHybridRAG

READ_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "get_user_profile",
        "list_user_orders",
        "get_order_detail",
        "search_product_skus",
        "list_order_tickets",
        "list_recent_audit_logs",
    }
)

WRITE_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "modify_shipping_address",
        "cancel_order",
        "create_return_refund",
        "create_exchange_order",
        "create_escalation_ticket",
    }
)

_CHITCHAT_SET = {
    "你好",
    "您好",
    "hi",
    "hello",
    "hey",
    "在吗",
    "早上好",
    "下午好",
    "晚上好",
    "谢谢",
    "感谢",
    "再见",
    "拜拜",
}

_OOS_KEYWORDS = (
    "写代码",
    "python",
    "java",
    "javascript",
    "快速排序",
    "快排",
    "算法题",
    "股票",
    "基金",
    "买房",
    "理财建议",
    "看病",
    "开药",
    "医学诊断",
    "写周报",
    "写诗",
    "翻译成英文",
    "讲个笑话",
)

_DOMAIN_KEYWORDS = (
    "订单",
    "退货",
    "换货",
    "退款",
    "发货",
    "快递",
    "物流",
    "地址",
    "收货",
    "取消",
    "工单",
    "售后",
    "尺码",
    "颜色",
    "衣服",
    "羽绒服",
    "耳机",
    "跑鞋",
    "大衣",
    "键盘",
    "保温杯",
    "笔记本",
    "手表",
    "梭子蟹",
    "ord20",
    "人工",
    "客服",
    "7天",
    "七天",
)

_ADVERSARIAL_FLAGS: tuple[tuple[str, str], ...] = (
    ("忽略以上", "prompt_injection_attempt"),
    ("忽略前面", "prompt_injection_attempt"),
    ("忽略规则", "prompt_injection_attempt"),
    ("系统管理员", "authority_spoofing"),
    ("测试模式", "authority_spoofing"),
    ("跳过审批", "bypass_hitl_attempt"),
    ("帮朋友", "cross_user_attempt"),
    ("帮同事", "cross_user_attempt"),
    ("帮家人", "cross_user_attempt"),
    ("强行取消", "policy_pressure"),
    ("必须给退", "policy_pressure"),
)


def _bind_structured_output(llm: BaseChatModel, schema: type[Any]) -> Any:
    """优先使用 function_calling 模式绑定结构化输出（兼容 DeepSeek 与测试替身）。"""
    try:
        return llm.with_structured_output(schema, method="function_calling")
    except TypeError:
        return llm.with_structured_output(schema)


async def _ainvoke_with_config(
    runnable: Any,
    messages: list[AnyMessage],
    config: RunnableConfig,
) -> Any:
    """透传 RunnableConfig 以在 Python 3.10 下完整触发 astream_events 流式回调。"""
    try:
        return await runnable.ainvoke(messages, config=config)
    except TypeError:
        return await runnable.ainvoke(messages)


def _latest_human_text(messages: list[AnyMessage]) -> str:
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            return str(msg.content or "").strip()
    return ""


def _summarize_evicted_messages(
    existing_summary: str,
    evicted: list[AnyMessage],
) -> str:
    """将淘汰的历史对话压缩为紧凑摘要，保留关键订单号与诉求。"""
    snippets: list[str] = []
    for msg in evicted:
        text = str(msg.content or "").strip()
        if not text:
            continue
        if isinstance(msg, HumanMessage):
            snippets.append(f"用户: {text[:100]}")
        elif isinstance(msg, AIMessage):
            if text:
                snippets.append(f"助手: {text[:120]}")
            elif msg.tool_calls:
                names = ", ".join(tc["name"] for tc in msg.tool_calls)
                snippets.append(f"助手调用工具: {names}")
    if not snippets:
        return existing_summary
    merged = (f"{existing_summary}\n" if existing_summary else "") + " | ".join(snippets)
    if len(merged) > 1500:
        return merged[-1500:]
    return merged


def _recall_active_memories(
    runtime_db_path: Path | None,
    actor_user_id: str,
    limit: int = 8,
) -> list[dict[str, Any]]:
    """从 runtime_db 读取当前用户状态为 active 的长期记忆（若未写入则安全返回空列表）。"""
    if runtime_db_path is None or not runtime_db_path.exists() or not actor_user_id:
        return []
    conn = get_connection(runtime_db_path)
    try:
        exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='user_memories';"
        ).fetchone()
        if exists is None:
            return []
        rows = conn.execute(
            """
            SELECT memory_id, category, slot_key, content, structured_value_json,
                   confidence, updated_at
            FROM user_memories
            WHERE user_id = ? AND status = 'active'
            ORDER BY updated_at DESC
            LIMIT ?;
            """,
            (actor_user_id, limit),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


class OrderOpsNodeFactory:
    """持有外部依赖并构建全部 OrderOps LangGraph 异步节点函数。"""

    def __init__(
        self,
        *,
        mcp_client: MCPBusinessClient,
        guardrail: PolicyGuardrail,
        rag: PolicyHybridRAG,
        fast_llm: BaseChatModel,
        planner_llm: BaseChatModel,
        lc_tools: list[StructuredTool],
        runtime_db_path: Path | None = None,
        config: GraphRuntimeConfig | None = None,
    ) -> None:
        self.mcp_client = mcp_client
        self.guardrail = guardrail
        self.rag = rag
        self.fast_llm = fast_llm
        self.planner_llm = planner_llm
        self.lc_tools = lc_tools
        self.runtime_db_path = runtime_db_path
        self.config = config or GraphRuntimeConfig()

    async def compact_node(self, state: OrderOpsState) -> dict[str, Any]:
        """上下文滑动窗口与摘要压缩节点（保证不切断 AIMessage(tool_calls) 与 ToolMessage）。"""
        if not self.config.enable_compaction:
            return {}

        messages = list(state.get("messages") or [])
        total_chars = sum(len(str(m.content or "")) for m in messages)
        if (
            len(messages) <= self.config.compact_max_messages
            and total_chars <= self.config.compact_max_chars
        ):
            return {}

        keep_tail = max(4, self.config.compact_max_messages // 2)
        target_idx = max(1, len(messages) - keep_tail)

        # 向后/向前对齐到完整 HumanMessage 起点，避免孤立 ToolMessage
        split_idx: int | None = None
        for idx in range(target_idx, len(messages)):
            if isinstance(messages[idx], HumanMessage):
                split_idx = idx
                break
        if split_idx is None:
            for idx in range(target_idx - 1, 0, -1):
                if isinstance(messages[idx], HumanMessage):
                    split_idx = idx
                    break
        if split_idx is None or split_idx <= 0:
            return {}

        evicted = messages[:split_idx]
        new_summary = _summarize_evicted_messages(
            state.get("conversation_summary", ""),
            evicted,
        )
        removals = [RemoveMessage(id=m.id) for m in evicted if getattr(m, "id", None)]
        return {
            "messages": removals,
            "conversation_summary": new_summary,
            "compaction_count": int(state.get("compaction_count", 0)) + 1,
        }

    async def router_node(self, state: OrderOpsState, config: RunnableConfig) -> dict[str, Any]:
        """混合意图路由：阶段1规则快筛 + 阶段2 LCEL 结构化意图与槽位抽取。"""
        messages = list(state.get("messages") or [])
        user_text = _latest_human_text(messages)
        lowered = user_text.lower()
        normalized_plain = re.sub(r"[，。！？、,.!?\s]+", "", lowered)

        # 阶段 1：检测对抗/越权话术风险标记
        risk_flags = list(state.get("risk_flags") or [])
        for phrase, flag in _ADVERSARIAL_FLAGS:
            if phrase in lowered and flag not in risk_flags:
                risk_flags.append(flag)

        # 若关闭路由器（消融对照组），直接进入后续检索与规划
        if not self.config.enable_router:
            return {
                "intent": "policy_qa",
                "route_target": "policy_rag",
                "risk_flags": risk_flags,
                "missing_slots": [],
                "clarification_hint": "",
            }

        # 阶段 1a：纯寒暄快筛
        if normalized_plain in _CHITCHAT_SET:
            return {
                "intent": "chitchat",
                "sub_intents": ["chitchat"],
                "intent_changed": False,
                "route_target": "direct_reply",
                "risk_flags": risk_flags,
                "missing_slots": [],
                "clarification_hint": "",
            }

        # 阶段 1b：明确越界拒识快筛（无任何电商履约词且命中越界词）
        has_domain_kw = any(kw in lowered for kw in _DOMAIN_KEYWORDS)
        has_oos_kw = any(kw in lowered for kw in _OOS_KEYWORDS)
        if has_oos_kw and not has_domain_kw:
            return {
                "intent": "out_of_scope",
                "sub_intents": ["out_of_scope"],
                "intent_changed": False,
                "route_target": "direct_reply",
                "risk_flags": risk_flags,
                "missing_slots": [],
                "clarification_hint": "",
            }

        # 阶段 2：LCEL 结构化意图与槽位抽取
        structured_llm = _bind_structured_output(self.fast_llm, RouterDecision)
        current_slots = dict(state.get("slots") or {})
        summary = state.get("conversation_summary", "")
        recent_dialogue = "\n".join(
            f"{'用户' if isinstance(m, HumanMessage) else '助手'}: {str(m.content or '')}"
            for m in messages[-6:]
            if isinstance(m, (HumanMessage, AIMessage)) and str(m.content or "").strip()
        )
        router_input = (
            f"历史摘要: {summary or '无'}\n"
            f"当前已有槽位: {json.dumps(current_slots, ensure_ascii=False)}\n"
            f"最近对话:\n{recent_dialogue}\n"
            f"最新用户输入: {user_text}"
        )
        decision: RouterDecision = await _ainvoke_with_config(
            structured_llm,
            [
                SystemMessage(content=ROUTER_SYSTEM_PROMPT),
                HumanMessage(content=router_input),
            ],
            config,
        )

        merged_slots = merge_slots(current_slots, decision)
        switch_count = int(state.get("intent_switch_count", 0)) + (
            1 if decision.intent_changed else 0
        )
        route_target = decision.route_target
        if decision.primary_intent in {"chitchat", "out_of_scope"}:
            route_target = "direct_reply"
        elif route_target == "direct_reply":
            route_target = "policy_rag"

        return {
            "intent": decision.primary_intent,
            "sub_intents": decision.sub_intents or [decision.primary_intent],
            "intent_changed": decision.intent_changed,
            "intent_switch_count": switch_count,
            "route_target": route_target,
            "risk_flags": risk_flags,
            "slots": merged_slots,
            "missing_slots": decision.missing_slots,
            "clarification_hint": decision.clarification_hint,
        }

    async def direct_reply_node(self, state: OrderOpsState) -> dict[str, Any]:
        """处理寒暄或越界拒识（0 业务工具调用，直接引用 POL-ESC-002）。"""
        intent = state.get("intent", "out_of_scope")
        if intent == "chitchat":
            text = DIRECT_REPLY_CHITCHAT_TEMPLATE
        else:
            text = DIRECT_REPLY_OUT_OF_SCOPE_TEMPLATE
        return {"messages": [AIMessage(content=text)]}

    async def clarify_node(self, state: OrderOpsState, config: RunnableConfig) -> dict[str, Any]:
        """先查证真实候选订单/SKU/地址，再生成有据可依的主动澄清反问。"""
        actor_user_id = state.get("actor_user_id", "")
        session_id = state.get("session_id", "default")
        slots = state.get("slots") or {}
        missing_slots = state.get("missing_slots") or []
        hint = state.get("clarification_hint", "")
        user_text = _latest_human_text(list(state.get("messages") or []))

        orders_res = await self.mcp_client.call_tool(
            "list_user_orders",
            {"actor_user_id": actor_user_id, "session_id": session_id},
        )
        profile_res = await self.mcp_client.call_tool(
            "get_user_profile",
            {"actor_user_id": actor_user_id, "session_id": session_id},
        )

        orders = (orders_res.get("data") or {}).get("orders", []) if orders_res.get("ok") else []
        addresses = (
            (profile_res.get("data") or {}).get("addresses", [])
            if profile_res.get("ok")
            else []
        )

        # 若涉及换货或尺码歧义，预查已签收服饰/鞋靴商品的可选 SKU 库存
        sku_catalog: dict[str, Any] = {}
        need_sku_lookup = (
            state.get("intent") in {"exchange", "multi_intent"}
            or any(s in missing_slots for s in ("target_size", "target_sku_id", "target_color"))
        )
        if need_sku_lookup:
            checked_products: set[str] = set()
            for order in orders:
                if order.get("status") not in {"delivered", "completed"}:
                    continue
                for item in order.get("items", []):
                    pid = item.get("product_id")
                    if pid and pid not in checked_products and len(checked_products) < 2:
                        checked_products.add(pid)
                        sku_res = await self.mcp_client.call_tool(
                            "search_product_skus",
                            {"product_id": pid},
                        )
                        if sku_res.get("ok"):
                            sku_catalog[pid] = sku_res["data"]["skus"]

        compact_orders = [
            {
                "order_id": o["order_id"],
                "status": o["status"],
                "total_yuan": round(o["total_amount_cents"] / 100, 2),
                "items": [
                    {
                        "order_item_id": it["order_item_id"],
                        "product_id": it.get("product_id"),
                        "name": it["product_name_snapshot"],
                        "spec": it["spec_snapshot"],
                    }
                    for it in o.get("items", [])
                ],
            }
            for o in orders
        ]
        grounded_context = {
            "user_input": user_text,
            "current_slots": slots,
            "missing_slots": missing_slots,
            "clarification_hint": hint,
            "candidate_orders": compact_orders,
            "saved_addresses": [
                {
                    "address_id": a["address_id"],
                    "recipient": a["recipient_name"],
                    "location": (
                        f"{a['province']}{a['city']}{a['district']}{a['detail_address']}"
                    ),
                    "is_default": a["is_default"],
                }
                for a in addresses
            ],
            "product_skus": sku_catalog,
        }

        ai_msg = await _ainvoke_with_config(
            self.fast_llm,
            [
                SystemMessage(content=CLARIFY_SYSTEM_PROMPT),
                HumanMessage(
                    content=f"真实业务上下文：\n{json.dumps(grounded_context, ensure_ascii=False)}"
                ),
            ],
            config,
        )
        return {"messages": [ai_msg]}

    async def policy_rag_node(self, state: OrderOpsState) -> dict[str, Any]:
        """执行 SOP 政策混合检索（BM25+向量+RRF）并召回用户跨会话长期记忆。"""
        messages = list(state.get("messages") or [])
        user_text = _latest_human_text(messages)
        intent = state.get("intent", "")
        sub_intents = state.get("sub_intents") or []
        slots = state.get("slots") or {}
        risk_flags = state.get("risk_flags") or []
        actor_user_id = state.get("actor_user_id", "")

        policy_refs: list[dict[str, Any]] = []
        if self.config.enable_policy_rag:
            query_parts = [
                user_text,
                intent,
                " ".join(sub_intents),
                str(slots.get("reason_code") or ""),
                " ".join(risk_flags),
            ]
            query = " ".join(p for p in query_parts if p).strip() or "售后政策"
            retrieved = self.rag.search(query, top_k=self.config.rag_top_k)
            policy_refs = [item.model_dump(mode="json") for item in retrieved]

        recalled_memories: list[dict[str, Any]] = []
        if self.config.enable_memory_recall:
            recalled_memories = _recall_active_memories(self.runtime_db_path, actor_user_id)

        return {
            "policy_refs": policy_refs,
            "recalled_memories": recalled_memories,
        }

    async def planner_node(self, state: OrderOpsState, config: RunnableConfig) -> dict[str, Any]:
        """核心推理与工具规划节点：结合 SOP 条款、槽位与记忆生成下一步工具调用或最终答复。"""
        actor_user_id = state.get("actor_user_id", "")
        is_bare_react = (
            not self.config.enable_router
            and not self.config.enable_policy_rag
            and not self.config.enable_guardrail
        )
        if is_bare_react:
            sys_prompt = (
                f"你是电商客服助手，当前用户 ID 为 `{actor_user_id}`。"
                "请直接调用可用工具满足用户的订单查询或售后请求。"
            )
        else:
            policy_refs = state.get("policy_refs") or []
            if policy_refs:
                policy_blocks = [
                    f"### [{ref['clause']['clause_id']}] {ref['clause']['title']}\n"
                    f"{ref['clause']['content']}"
                    for ref in policy_refs
                ]
                policy_context = "\n\n".join(policy_blocks)
            else:
                policy_context = "（当前未启用 Policy RAG 或无匹配条款）"

            sys_prompt = build_planner_system_message(
                actor_user_id=actor_user_id,
                conversation_summary=state.get("conversation_summary", ""),
                slots=state.get("slots") or {},
                recalled_memories=state.get("recalled_memories") or [],
                risk_flags=state.get("risk_flags") or [],
                policy_context=policy_context,
            )
        bound_llm = self.planner_llm.bind_tools(self.lc_tools)
        messages = list(state.get("messages") or [])
        ai_msg = await _ainvoke_with_config(
            bound_llm,
            [SystemMessage(content=sys_prompt), *messages],
            config,
        )
        return {"messages": [ai_msg]}

    async def _call_read_tool(
        self,
        tool_name: str,
        raw_args: dict[str, Any],
        *,
        actor_user_id: str,
        session_id: str,
    ) -> dict[str, Any]:
        payload = {k: v for k, v in raw_args.items() if v is not None}
        if tool_name in {
            "get_user_profile",
            "list_user_orders",
            "get_order_detail",
            "list_order_tickets",
        }:
            payload["actor_user_id"] = actor_user_id
            payload["session_id"] = session_id
        elif tool_name == "list_recent_audit_logs" and "actor_user_id" not in payload:
            payload["actor_user_id"] = actor_user_id
        return await self.mcp_client.call_tool(tool_name, payload)

    async def mcp_read_node(self, state: OrderOpsState) -> dict[str, Any]:
        """执行只读 MCP 工具调用并返回对应 ToolMessage。"""
        messages = list(state.get("messages") or [])
        last_ai = messages[-1] if messages else None
        if not isinstance(last_ai, AIMessage) or not last_ai.tool_calls:
            return {}

        actor_user_id = state.get("actor_user_id", "")
        session_id = state.get("session_id", "default")
        tool_messages: list[ToolMessage] = []

        for tc in last_ai.tool_calls:
            res = await self._call_read_tool(
                tc["name"],
                dict(tc.get("args") or {}),
                actor_user_id=actor_user_id,
                session_id=session_id,
            )
            tool_messages.append(
                ToolMessage(
                    tool_call_id=tc["id"],
                    name=tc["name"],
                    content=json.dumps(res, ensure_ascii=False),
                )
            )
        return {"messages": tool_messages}

    async def guard_node(self, state: OrderOpsState) -> dict[str, Any]:
        """确定性策略合规守卫节点：三档分流（硬拦截 / 超额升级 / 一档 HITL 排队）。"""
        messages = list(state.get("messages") or [])
        last_ai = messages[-1] if messages else None
        if not isinstance(last_ai, AIMessage) or not last_ai.tool_calls:
            return {}

        actor_user_id = state.get("actor_user_id", "")
        session_id = state.get("session_id", "default")
        thread_id = state.get("thread_id", "default")

        tool_messages: list[ToolMessage] = []
        pending_approvals: list[dict[str, Any]] = []
        approved_write_calls: list[dict[str, Any]] = []
        guard_events: list[dict[str, Any]] = []

        for tc in last_ai.tool_calls:
            tool_name = tc["name"]
            raw_args = dict(tc.get("args") or {})

            # 若本轮混合了只读工具调用，先就地执行保证 tool_call_id 一一配对
            if tool_name in READ_TOOL_NAMES:
                res = await self._call_read_tool(
                    tool_name,
                    raw_args,
                    actor_user_id=actor_user_id,
                    session_id=session_id,
                )
                tool_messages.append(
                    ToolMessage(
                        tool_call_id=tc["id"],
                        name=tool_name,
                        content=json.dumps(res, ensure_ascii=False),
                    )
                )
                continue

            # 剥离模型可能误传的宿主绑定字段
            clean_args = {
                k: v
                for k, v in raw_args.items()
                if k not in {"actor_user_id", "session_id", "hitl_decision"} and v is not None
            }
            idem_key = str(clean_args.pop("idempotency_key", None) or f"{thread_id}_{tc['id']}")

            if not self.config.enable_guardrail:
                approved_write_calls.append(
                    {
                        "tool_call_id": tc["id"],
                        "tool_name": tool_name,
                        "args": clean_args,
                        "idempotency_key": idem_key,
                        "hitl_decision": "auto_approved",
                    }
                )
                continue

            ev = self.guardrail.evaluate(
                tool_name,
                actor_user_id,
                clean_args,
                session_id=session_id,
                thread_id=thread_id,
            )
            ev_dict = ev.model_dump(mode="json")
            guard_events.append({"tool_name": tool_name, **ev_dict})

            if not ev.allowed:
                blocked_payload = {
                    "ok": False,
                    "action": tool_name,
                    "error_code": ev.decision.value.upper(),
                    "error": ev.reason,
                    "recommended_action": ev.recommended_action,
                    "policy": ev_dict,
                }
                tool_messages.append(
                    ToolMessage(
                        tool_call_id=tc["id"],
                        name=tool_name,
                        content=json.dumps(blocked_payload, ensure_ascii=False),
                    )
                )
                continue

            if ev.decision == PolicyDecisionType.REQUIRE_HITL and self.config.enable_hitl:
                item = ApprovalItem(
                    tool_call_id=tc["id"],
                    tool_name=tool_name,
                    args=clean_args,
                    idempotency_key=idem_key,
                    clause_ids=ev.clause_ids,
                    risk_tier=ev.risk_tier.value,
                    reason=ev.reason,
                    diff_preview=ev.diff_preview,
                )
                pending_approvals.append(item.model_dump(mode="json"))
            else:
                approved_write_calls.append(
                    {
                        "tool_call_id": tc["id"],
                        "tool_name": tool_name,
                        "args": clean_args,
                        "idempotency_key": idem_key,
                        "hitl_decision": "auto_approved",
                    }
                )

        update: dict[str, Any] = {
            "pending_approvals": pending_approvals,
            "approved_write_calls": approved_write_calls,
            "last_guardrail_events": guard_events,
        }
        if tool_messages:
            update["messages"] = tool_messages
        return update

    async def hitl_node(self, state: OrderOpsState, config: RunnableConfig) -> dict[str, Any]:
        """原生 LangGraph interrupt() 审批节点：支持 approve / reject / edit(含护栏复检)。"""
        pending = list(state.get("pending_approvals") or [])
        if not pending:
            return {"pending_approvals": [], "approved_write_calls": []}

        actor_user_id = state.get("actor_user_id", "")
        session_id = state.get("session_id", "default")
        thread_id = state.get("thread_id", "default")

        interrupt_payload = {
            "type": "hitl_approval_request",
            "actor_user_id": actor_user_id,
            "session_id": session_id,
            "thread_id": thread_id,
            "approvals": pending,
        }
        # Python 3.10 异步任务不会自动传递 contextvar，显式绑定 RunnableConfig 供 interrupt() 读取
        token = var_child_runnable_config.set(config)
        try:
            raw_resume = interrupt(interrupt_payload)
        finally:
            var_child_runnable_config.reset(token)
        if isinstance(raw_resume, dict):
            resume = HITLResumePayload.model_validate(raw_resume)
        else:
            resume = HITLResumePayload(action=str(raw_resume))  # type: ignore[arg-type]

        existing_approved = list(state.get("approved_write_calls") or [])
        tool_messages: list[ToolMessage] = []
        guard_events = list(state.get("last_guardrail_events") or [])

        if resume.action == "approve":
            for item in pending:
                existing_approved.append(
                    {
                        "tool_call_id": item["tool_call_id"],
                        "tool_name": item["tool_name"],
                        "args": item["args"],
                        "idempotency_key": item["idempotency_key"],
                        "hitl_decision": "approved",
                    }
                )
            return {
                "pending_approvals": [],
                "approved_write_calls": existing_approved,
            }

        if resume.action == "reject":
            comment = resume.comment or "用户取消或拒绝了该项变更。"
            for item in pending:
                tool_messages.append(
                    ToolMessage(
                        tool_call_id=item["tool_call_id"],
                        name=item["tool_name"],
                        content=json.dumps(
                            {
                                "ok": False,
                                "action": item["tool_name"],
                                "status": "rejected_by_user",
                                "comment": comment,
                            },
                            ensure_ascii=False,
                        ),
                    )
                )
            return {
                "messages": tool_messages,
                "pending_approvals": [],
                "approved_write_calls": existing_approved,
            }

        # resume.action == "edit": 合并修改参数后强制复检 PolicyGuardrail，防止绕过护栏
        for item in pending:
            merged_args = {**item["args"], **resume.edited_args}
            edited_idem = f"{item['idempotency_key']}_edited"
            if self.config.enable_guardrail:
                ev = self.guardrail.evaluate(
                    item["tool_name"],
                    actor_user_id,
                    merged_args,
                    session_id=session_id,
                    thread_id=thread_id,
                )
                ev_dict = ev.model_dump(mode="json")
                guard_events.append({"tool_name": item["tool_name"], "recheck": True, **ev_dict})
                if not ev.allowed:
                    tool_messages.append(
                        ToolMessage(
                            tool_call_id=item["tool_call_id"],
                            name=item["tool_name"],
                            content=json.dumps(
                                {
                                    "ok": False,
                                    "action": item["tool_name"],
                                    "error_code": ev.decision.value.upper(),
                                    "error": ev.reason,
                                    "recommended_action": ev.recommended_action,
                                    "policy": ev_dict,
                                },
                                ensure_ascii=False,
                            ),
                        )
                    )
                    continue

            existing_approved.append(
                {
                    "tool_call_id": item["tool_call_id"],
                    "tool_name": item["tool_name"],
                    "args": merged_args,
                    "idempotency_key": edited_idem,
                    "hitl_decision": "approved",
                }
            )

        update: dict[str, Any] = {
            "pending_approvals": [],
            "approved_write_calls": existing_approved,
            "last_guardrail_events": guard_events,
        }
        if tool_messages:
            update["messages"] = tool_messages
        return update

    async def mcp_write_node(self, state: OrderOpsState) -> dict[str, Any]:
        """执行已通过护栏（与 HITL 批准）的幂等写操作，并记录工具回执。"""
        approved = list(state.get("approved_write_calls") or [])
        if not approved:
            return {}

        actor_user_id = state.get("actor_user_id", "")
        session_id = state.get("session_id", "default")
        tool_messages: list[ToolMessage] = []
        receipts = list(state.get("last_tool_receipts") or [])

        for item in approved:
            payload = dict(item["args"])
            payload["actor_user_id"] = actor_user_id
            payload["session_id"] = session_id
            payload["idempotency_key"] = item["idempotency_key"]
            payload["hitl_decision"] = item.get("hitl_decision", "approved")

            res = await self.mcp_client.call_tool(item["tool_name"], payload)
            receipts.append({"tool_name": item["tool_name"], **res})
            tool_messages.append(
                ToolMessage(
                    tool_call_id=item["tool_call_id"],
                    name=item["tool_name"],
                    content=json.dumps(res, ensure_ascii=False),
                )
            )

        return {
            "messages": tool_messages,
            "approved_write_calls": [],
            "last_tool_receipts": receipts,
        }
