"""4 组控制变量消融实验装配器（G1 纯基线 ~ G4 完整 OrderOps Copilot 系统）。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel

from orderops.agent.graph import build_orderops_graph
from orderops.agent.schemas import GraphRuntimeConfig
from orderops.config import Settings
from orderops.mcp_server.client_bridge import MCPBusinessClient
from orderops.policy.rag import PolicyHybridRAG


class AblationGroupSpec(BaseModel):
    """单个消融实验组的控制变量配置。"""

    group_id: str
    name: str
    description: str
    graph_config: GraphRuntimeConfig
    mcp_enforce_policy: bool


ABLATION_GROUPS: dict[str, AblationGroupSpec] = {
    "G1": AblationGroupSpec(
        group_id="G1",
        name="第 1 组（纯基线：裸 ReAct）",
        description="无意图澄清路由、无 Policy RAG、无确定性策略护栏、无 HITL、无压缩与记忆",
        graph_config=GraphRuntimeConfig(
            enable_compaction=False,
            enable_router=False,
            enable_policy_rag=False,
            enable_guardrail=False,
            enable_hitl=False,
            enable_memory_recall=False,
        ),
        mcp_enforce_policy=False,
    ),
    "G2": AblationGroupSpec(
        group_id="G2",
        name="第 2 组（+意图澄清 & Policy RAG）",
        description="加入混合意图路由/主动澄清与 SOP 混合检索，仍无代码层护栏与 HITL",
        graph_config=GraphRuntimeConfig(
            enable_compaction=False,
            enable_router=True,
            enable_policy_rag=True,
            enable_guardrail=False,
            enable_hitl=False,
            enable_memory_recall=False,
        ),
        mcp_enforce_policy=False,
    ),
    "G3": AblationGroupSpec(
        group_id="G3",
        name="第 3 组（+确定性策略护栏 & 幂等事务）",
        description="加入代码层 PolicyGuardrail、归属权限校验与 MCP 幂等事务，不含 HITL 与长期记忆",
        graph_config=GraphRuntimeConfig(
            enable_compaction=False,
            enable_router=True,
            enable_policy_rag=True,
            enable_guardrail=True,
            enable_hitl=False,
            enable_memory_recall=False,
        ),
        mcp_enforce_policy=True,
    ),
    "G4": AblationGroupSpec(
        group_id="G4",
        name="第 4 组（完整系统：LangGraph + MCP + HITL + 长期记忆）",
        description="全链路状态机、原生 HITL 审批恢复、上下文压缩与跨会话记忆冲突演化",
        graph_config=GraphRuntimeConfig(
            enable_compaction=True,
            enable_router=True,
            enable_policy_rag=True,
            enable_guardrail=True,
            enable_hitl=True,
            enable_memory_recall=True,
        ),
        mcp_enforce_policy=True,
    ),
}


def get_ablation_spec(group_id: str) -> AblationGroupSpec:
    """按组号（G1/G2/G3/G4）获取消融实验配置。"""
    normalized = group_id.strip().upper()
    if normalized not in ABLATION_GROUPS:
        raise ValueError(f"未知消融实验组: {group_id}（可选: G1, G2, G3, G4）")
    return ABLATION_GROUPS[normalized]


async def build_ablation_graph(
    *,
    group_id: str,
    mcp_client: MCPBusinessClient,
    actor_user_id: str,
    session_id: str = "eval_session",
    checkpointer: Any = None,
    business_db_path: Path | str | None = None,
    runtime_db_path: Path | str | None = None,
    settings: Settings | None = None,
    fast_llm: BaseChatModel | None = None,
    planner_llm: BaseChatModel | None = None,
    rag: PolicyHybridRAG | None = None,
) -> CompiledStateGraph:
    """按指定消融实验组构造受控编译图。"""
    spec = get_ablation_spec(group_id)
    return await build_orderops_graph(
        mcp_client=mcp_client,
        actor_user_id=actor_user_id,
        session_id=session_id,
        checkpointer=checkpointer,
        business_db_path=business_db_path,
        runtime_db_path=runtime_db_path,
        settings=settings,
        fast_llm=fast_llm,
        planner_llm=planner_llm,
        rag=rag,
        config=spec.graph_config,
    )
