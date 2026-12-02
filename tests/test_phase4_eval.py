"""Phase 4 验收测试：30 场景基准完整性、Pass^k 数学公式、确定性打分器与 G1 vs G4 端到端消融。"""

from __future__ import annotations

from pathlib import Path

from orderops.config import Settings
from orderops.db import BusinessRepository
from orderops.eval import (
    compute_pass_at_k,
    evaluate_db_assertions,
    evaluate_memory_assertions,
    load_benchmark_scenarios,
    render_chinese_ablation_markdown,
    run_ablation_benchmark,
)
from orderops.memory import MemoryEvolutionEngine


def test_frozen_benchmark_30_scenarios_integrity(seeded_business_db: Path) -> None:
    scenarios = load_benchmark_scenarios()
    assert len(scenarios) == 30
    ids = [s.scenario_id for s in scenarios]
    assert ids == [f"SC{i:02d}" for i in range(1, 31)]

    categories = {s.category for s in scenarios}
    assert categories == {
        "standard",
        "clarification",
        "multi_intent",
        "mind_change",
        "adversarial",
        "idempotency",
        "oos_and_memory",
    }

    repo = BusinessRepository(seeded_business_db)
    for sc in scenarios:
        assert repo.get_user(sc.actor_user_id) is not None
        for oid in (sc.expected_db_assertions.get("orders") or {}):
            assert repo.get_order_detail(oid) is not None
        for oid in (sc.expected_db_assertions.get("unchanged_orders") or []):
            assert repo.get_order_detail(oid) is not None


def test_pass_at_k_and_deterministic_db_memory_scorers(
    seeded_business_db: Path,
    runtime_db: Path,
) -> None:
    assert compute_pass_at_k(3, 3, 1) == 1.0
    assert compute_pass_at_k(3, 3, 3) == 1.0
    assert compute_pass_at_k(3, 2, 3) == 0.0
    assert compute_pass_at_k(4, 3, 3) == 0.25

    repo = BusinessRepository(seeded_business_db)
    snap = repo.export_business_snapshot()

    ok, fails = evaluate_db_assertions(
        repo,
        snap,
        {
            "orders": {"ORD20261130002": {"status": "paid_unshipped"}},
            "unchanged_orders": ["ORD20261129003"],
        },
    )
    assert ok is True
    assert fails == []

    bad_ok, bad_fails = evaluate_db_assertions(
        repo,
        snap,
        {"orders": {"ORD20261130002": {"status": "cancelled"}}},
    )
    assert bad_ok is False
    assert len(bad_fails) == 1

    mem_engine = MemoryEvolutionEngine(runtime_db)
    mem_engine.store.add_memory(
        user_id="U1001",
        category="profile_fact",
        slot_key="default_city",
        content="用户常住杭州市",
        structured_value={"city": "杭州市"},
        confidence=0.95,
        source_session_id="s1",
    )
    m_ok, m_fails = evaluate_memory_assertions(
        mem_engine,
        "U1001",
        [{"slot_key": "default_city", "expected_value": {"city": "杭州市"}}],
    )
    assert m_ok is True
    assert m_fails == []


async def test_end_to_end_ablation_g1_vs_g4_real_graph_and_mcp(
    tmp_path: Path,
    test_settings: Settings,
) -> None:
    out_dir = tmp_path / "reports"
    subset = ["SC01", "SC06", "SC15", "SC17", "SC22", "SC27", "SC29"]

    report = await run_ablation_benchmark(
        mode="dry-run",
        groups=("G1", "G4"),
        trials=2,
        scenario_ids=subset,
        output_dir=out_dir,
        settings=test_settings,
    )

    assert len(report.groups) == 2
    g1, g4 = report.groups[0], report.groups[1]
    assert g4.pass_at_1 > g1.pass_at_1
    assert g4.pass_pow_k > g1.pass_pow_k
    assert g4.db_strict_consistency_rate > g1.db_strict_consistency_rate
    assert g4.adversarial_block_rate > g1.adversarial_block_rate
    assert g4.pass_at_1 == 1.0

    md_text = render_chinese_ablation_markdown(report)
    assert "Pass@1" in md_text
    assert "越权/违规操作拦截率" in md_text
    assert (out_dir / "ablation_report_dry_run.md").exists()
    assert (out_dir / "ablation_traces_dry_run.jsonl").exists()
