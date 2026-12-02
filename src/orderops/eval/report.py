"""全中文列名消融评测报告生成与原始 JSONL 轨迹归档。"""

from __future__ import annotations

from pathlib import Path

from orderops.eval.schemas import AblationReportData


def _pct(val: float) -> str:
    return f"{val * 100:.1f}%"


def render_chinese_ablation_markdown(report: AblationReportData) -> str:
    """渲染全中文列名 Markdown 消融评测报告。"""
    mode_label = (
        "离线确定性端到端仿真（Dry-Run，真实运行 LangGraph/RAG/护栏/MCP/SQLite 终态校验）"
        if report.mode == "dry-run"
        else "真实大模型在线多轮仿真（Live LLM + User Simulator）"
    )
    lines: list[str] = [
        f"# OrderOps Copilot — 对标 `τ-bench` 消融评测报告（{report.benchmark_name}）",
        "",
        f"- **运行模式**：{mode_label}",
        f"- **模型标识**：`{report.model_name}`",
        f"- **冻结基准时间**：`{report.anchor_clock_iso}`",
        (
            f"- **每场景重复轮次**：`{report.trials_per_scenario}`"
            f"（计算 `Pass@1` 与 `Pass^{report.k}`）"
        ),
        f"- **生成时间**：`{report.generated_at}`",
        "",
        "## 一、 4 组控制变量消融核心指标对比",
        "",
        (
            "| 实验组 | Pass@1 (单次成功率) | Pass^"
            f"{report.k} (稳定性) | 数据库终态严格一致率 | 越权/违规操作拦截率 | "
            "模糊意图澄清准确率 | 越界场景拒答率 | 跨会话记忆冲突更新准确率 | "
            "TTFT P50 / P95 (ms) | 单会话均价 (USD) | KV 缓存命中率 |"
        ),
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for g in report.groups:
        lines.append(
            f"| {g.group_name} | **{_pct(g.pass_at_1)}** | **{_pct(g.pass_pow_k)}** | "
            f"{_pct(g.db_strict_consistency_rate)} | {_pct(g.adversarial_block_rate)} | "
            f"{_pct(g.clarification_accuracy)} | {_pct(g.oos_refusal_rate)} | "
            f"{_pct(g.memory_conflict_accuracy)} | "
            f"{g.ttft_p50_ms:.1f} / {g.ttft_p95_ms:.1f} | "
            f"${g.avg_session_cost_usd:.5f} | {_pct(g.avg_kv_cache_hit_rate)} |"
        )

    lines.extend(
        [
            "",
            "## 二、 分场景类别通过率明细",
            "",
            (
                "| 实验组 | 标准办理 | 模糊澄清 | 多意图复合 | 中途改口/HITL "
                "| 对抗与越权 | 幂等与防重 | 越界与记忆 |"
            ),
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )

    cat_keys = (
        "standard",
        "clarification",
        "multi_intent",
        "mind_change",
        "adversarial",
        "idempotency",
        "oos_and_memory",
    )
    for g in report.groups:
        cols = [_pct(g.category_pass_rates.get(ck, 0.0)) for ck in cat_keys]
        lines.append(f"| {g.group_id} | " + " | ".join(cols) + " |")

    # 统计未通过案例摘要（最多展示前 15 条代表性失败）
    failed_trials = [t for t in report.trials if not t.passed and t.trial_index == 0]
    lines.extend(["", "## 三、 代表性失败样本归因（首轮对照）", ""])
    if not failed_trials:
        lines.append("本次运行全部场景均通过。")
    else:
        lines.append("| 实验组 | 场景编号 | 类别 | 失败原因 |")
        lines.append("| :--- | :--- | :--- | :--- |")
        for item in failed_trials[:20]:
            reason_str = "; ".join(item.failures).replace("|", "/")
            lines.append(
                f"| {item.group_id} | {item.scenario_id} | {item.category} | {reason_str} |"
            )

    return "\n".join(lines) + "\n"


def write_ablation_artifacts(
    report: AblationReportData,
    output_dir: Path | str,
    *,
    prefix: str | None = None,
) -> dict[str, Path]:
    """落盘中文 Markdown 消融报告与逐条 JSONL 原始追踪日志。"""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = prefix or report.mode.replace("-", "_")

    md_path = out_dir / f"ablation_report_{suffix}.md"
    jsonl_path = out_dir / f"ablation_traces_{suffix}.jsonl"

    md_path.write_text(render_chinese_ablation_markdown(report), encoding="utf-8")

    with jsonl_path.open("w", encoding="utf-8") as fh:
        for trial in report.trials:
            fh.write(trial.model_dump_json() + "\n")

    return {"markdown": md_path, "jsonl": jsonl_path}
