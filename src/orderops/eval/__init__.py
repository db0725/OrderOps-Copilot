"""OrderOps Copilot 对标 τ-bench 评测与消融实验引擎。"""

from orderops.eval.evaluator import (
    aggregate_group_metrics,
    compute_pass_at_k,
    evaluate_db_assertions,
    evaluate_memory_assertions,
)
from orderops.eval.report import render_chinese_ablation_markdown, write_ablation_artifacts
from orderops.eval.runner import load_benchmark_scenarios, run_ablation_benchmark
from orderops.eval.schemas import (
    AblationReportData,
    BenchmarkScenario,
    GroupMetrics,
    TrialResult,
)
from orderops.eval.simulator import LLMUserSimulator, ScriptedUserSimulator

__all__ = [
    "AblationReportData",
    "BenchmarkScenario",
    "GroupMetrics",
    "LLMUserSimulator",
    "ScriptedUserSimulator",
    "TrialResult",
    "aggregate_group_metrics",
    "compute_pass_at_k",
    "evaluate_db_assertions",
    "evaluate_memory_assertions",
    "load_benchmark_scenarios",
    "render_chinese_ablation_markdown",
    "run_ablation_benchmark",
    "write_ablation_artifacts",
]
