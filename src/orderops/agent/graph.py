"""OrderOps LangGraph 核心状态机装配：条件边路由、Checkpointer 与工具绑定。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from orderops.agent.nodes import READ_TOOL_NAMES, OrderOpsNodeFactory
from orderops.agent.schemas import GraphRuntimeConfig
from orderops.agent.state import OrderOpsState
from orderops.config import Settings, get_settings
from orderops.llm import build_chat_model
from orderops.mcp_server.client_bridge import MCPBusinessClient
from orderops.policy.guardrail import PolicyGuardrail
from orderops.policy.rag import PolicyHybridRAG


def route_after_router(state: OrderOpsState) -> str:
    """按路由器决策分发至 direct_reply / clarify / policy_rag。"""
    target = state.get("route_target", "policy_rag")
    if target == "direct_reply":
        return "direct_reply"
    if target == "clarify":
        return "clarify"
    return "policy_rag"


def route_after_planner(state: OrderOpsState) -> str:
    """按 Planner 输出的工具调用类型分流至 mcp_read / guard / END。"""
    messages = list(state.get("messages") or [])
    last = messages[-1] if messages else None
    if not isinstance(last, AIMessage) or not last.tool_calls:
        return END
    if all(tc["name"] in READ_TOOL_NAMES for tc in last.tool_calls):
        return "mcp_read"
    return "guard"


def route_after_guard(state: OrderOpsState) -> str:
    """按护栏分流结果跳转至 hitl / mcp_write / planner。"""
    if state.get("pending_approvals"):
        return "hitl"
    if state.get("approved_write_calls"):
        return "mcp_write"
    return "planner"


def route_after_hitl(state: OrderOpsState) -> str:
    """HITL 恢复后若存在获批写调用则执行 mcp_write，否则回流 planner 说明。"""
    if state.get("approved_write_calls"):
        return "mcp_write"
    return "planner"


def compile_orderops_graph(
    *,
    node_factory: OrderOpsNodeFactory,
    checkpointer: Any = None,
) -> CompiledStateGraph:
    """组装并编译 OrderOps StateGraph。"""
    builder = StateGraph(OrderOpsState)

    builder.add_node("compact", node_factory.compact_node)
    builder.add_node("router", node_factory.router_node)
    builder.add_node("direct_reply", node_factory.direct_reply_node)
    builder.add_node("clarify", node_factory.clarify_node)
    builder.add_node("policy_rag", node_factory.policy_rag_node)
    builder.add_node("planner", node_factory.planner_node)
    builder.add_node("mcp_read", node_factory.mcp_read_node)
    builder.add_node("guard", node_factory.guard_node)
    builder.add_node("hitl", node_factory.hitl_node)
    builder.add_node("mcp_write", node_factory.mcp_write_node)

    builder.add_edge(START, "compact")
    builder.add_edge("compact", "router")
    builder.add_conditional_edges(
        "router",
        route_after_router,
        {
            "direct_reply": "direct_reply",
            "clarify": "clarify",
            "policy_rag": "policy_rag",
        },
    )
    builder.add_edge("direct_reply", END)
    builder.add_edge("clarify", END)
    builder.add_edge("policy_rag", "planner")
    builder.add_conditional_edges(
        "planner",
        route_after_planner,
        {
            "mcp_read": "mcp_read",
            "guard": "guard",
            END: END,
        },
    )
    builder.add_edge("mcp_read", "planner")
    builder.add_conditional_edges(
        "guard",
        route_after_guard,
        {
            "hitl": "hitl",
            "mcp_write": "mcp_write",
            "planner": "planner",
        },
    )
    builder.add_conditional_edges(
        "hitl",
        route_after_hitl,
        {
            "mcp_write": "mcp_write",
            "planner": "planner",
        },
    )
    builder.add_edge("mcp_write", "planner")

    return builder.compile(checkpointer=checkpointer)


async def build_orderops_graph(
    *,
    mcp_client: MCPBusinessClient,
    actor_user_id: str,
    session_id: str = "default",
    checkpointer: Any = None,
    business_db_path: Path | str | None = None,
    runtime_db_path: Path | str | None = None,
    settings: Settings | None = None,
    fast_llm: BaseChatModel | None = None,
    planner_llm: BaseChatModel | None = None,
    rag: PolicyHybridRAG | None = None,
    config: GraphRuntimeConfig | None = None,
) -> CompiledStateGraph:
    """异步装配工厂：加载 MCP LangChain 工具并编译绑定检查点的 OrderOps 图。"""
    cfg = settings or get_settings()
    biz_db = Path(business_db_path) if business_db_path else cfg.resolved_business_db_path
    rt_db = Path(runtime_db_path) if runtime_db_path else cfg.resolved_runtime_db_path

    lc_tools = await mcp_client.load_langchain_tools(
        bound_actor_user_id=actor_user_id,
        bound_session_id=session_id,
        include_rollback=False,
    )
    guardrail = PolicyGuardrail(biz_db, rt_db, settings=cfg)
    policy_rag = rag or PolicyHybridRAG(cfg.resolved_sop_dir, settings=cfg)

    factory = OrderOpsNodeFactory(
        mcp_client=mcp_client,
        guardrail=guardrail,
        rag=policy_rag,
        fast_llm=fast_llm or build_chat_model(cfg, fast=True, streaming=False),
        planner_llm=planner_llm or build_chat_model(cfg, fast=False, streaming=True),
        lc_tools=lc_tools,
        runtime_db_path=rt_db,
        config=config or GraphRuntimeConfig(),
    )
    return compile_orderops_graph(node_factory=factory, checkpointer=checkpointer)
