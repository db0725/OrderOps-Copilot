"""确定性策略护栏（PolicyGuardrail）的结构化决策与风控分级模型。"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class PolicyDecisionType(str, Enum):
    """四态策略决策结论（对应写入 policy_audit_events.decision）。"""

    ALLOW = "allow"
    REQUIRE_HITL = "require_hitl"
    ESCALATE_REQUIRED = "escalate_required"
    BLOCK = "block"


class RiskTier(str, Enum):
    """业务风险等级分层：只读 / 一档 HITL / 二档超额升级 / 三档违规硬拦截。"""

    TIER_0_READ = "tier_0_read"
    TIER_1_HITL = "tier_1_hitl"
    TIER_2_ESCALATE = "tier_2_escalate"
    TIER_3_BLOCK = "tier_3_block"


class PolicyEvaluation(BaseModel):
    """代码层 PolicyGuardrail 的确定性评估结果。"""

    allowed: bool = Field(..., description="当前操作是否被允许继续（进入 HITL 或直接执行）")
    decision: PolicyDecisionType = Field(..., description="策略决策结论")
    risk_tier: RiskTier = Field(..., description="命中风控分层")
    clause_ids: list[str] = Field(default_factory=list, description="命中的 SOP 条款编号列表")
    reason: str = Field(..., description="明确可解释的中文决策依据")
    recommended_action: str | None = Field(
        default=None,
        description="拦截或需升级时的推荐替代动作，如 create_escalation_ticket",
    )
    diff_preview: dict[str, Any] = Field(
        default_factory=dict,
        description="变更前后 Diff 预览，供 HITL 确认卡片展示",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="附加结构化上下文（如解析后的目标地址、替代有货 SKU 等）",
    )
