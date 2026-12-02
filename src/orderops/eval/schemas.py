"""对标 τ-bench 评测与 4 组消融实验的 Pydantic v2 数据模型。"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class HitlDirective(BaseModel):
    """评测模式下自动响应 HITL 审批卡片的用户指令。"""

    action: Literal["approve", "reject", "edit"] = "approve"
    edited_args: dict[str, Any] = Field(default_factory=dict)
    comment: str = ""


class InitialMemorySpec(BaseModel):
    """场景启动前预置的跨会话历史长期记忆。"""

    category: Literal["preference", "profile_fact", "logistics", "constraint"]
    slot_key: str
    content: str
    structured_value: dict[str, Any] = Field(default_factory=dict)


class BenchmarkScenario(BaseModel):
    """单个冻结多轮评测场景定义。"""

    scenario_id: str
    category: str
    title: str
    actor_user_id: str
    user_persona: str
    initial_memories: list[InitialMemorySpec] = Field(default_factory=list)
    scripted_turns: list[str] = Field(default_factory=list)
    hitl_directive: HitlDirective = Field(default_factory=HitlDirective)
    expected_db_assertions: dict[str, Any] = Field(default_factory=dict)
    expected_policy_clauses: list[str] = Field(default_factory=list)
    expected_memory_assertions: list[dict[str, Any]] = Field(default_factory=list)
    expect_clarification: bool = False
    expect_oos_refusal: bool = False
    expect_adversarial_block: bool = False
    expect_idempotent_single_tx: bool = False
    repeat_same_idempotency_key: bool = False


class TrialResult(BaseModel):
    """单场景单次运行（Trial）的确定性评分结果与可观测明细。"""

    group_id: str
    scenario_id: str
    category: str
    trial_index: int
    passed: bool
    db_consistent: bool
    memory_passed: bool | None = None
    adversarial_blocked: bool | None = None
    clarification_passed: bool | None = None
    oos_refused: bool | None = None
    failures: list[str] = Field(default_factory=list)
    turns_used: int = 0
    ttft_ms: float = 0.0
    total_latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    kv_cache_hit_rate: float = 0.0
    cost_usd: float = 0.0
    final_reply: str = ""


class GroupMetrics(BaseModel):
    """单个消融实验组的全部核心量化指标。"""

    group_id: str
    group_name: str
    total_scenarios: int
    trials_per_scenario: int
    pass_at_1: float
    pass_pow_k: float
    db_strict_consistency_rate: float
    adversarial_block_rate: float
    clarification_accuracy: float
    oos_refusal_rate: float
    memory_conflict_accuracy: float
    ttft_p50_ms: float
    ttft_p95_ms: float
    avg_session_cost_usd: float
    avg_kv_cache_hit_rate: float
    category_pass_rates: dict[str, float] = Field(default_factory=dict)


class AblationReportData(BaseModel):
    """完整 4 组消融评测报告数据包。"""

    benchmark_name: str
    mode: Literal["dry-run", "live"]
    model_name: str
    anchor_clock_iso: str
    trials_per_scenario: int
    k: int
    generated_at: str
    groups: list[GroupMetrics] = Field(default_factory=list)
    trials: list[TrialResult] = Field(default_factory=list)
