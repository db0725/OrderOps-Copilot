"""Phase 0 验收测试：配置脱敏、代理规范化、三库 DDL/约束、种子幂等、异步断点库与 SOP 解析。"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pytest

from orderops.clock import DEFAULT_SEED_NOW_ISO, clock
from orderops.config import Settings, mask_secret, normalize_proxy_url
from orderops.db import (
    BUSINESS_TABLE_NAMES,
    RUNTIME_TABLE_NAMES,
    BusinessRepository,
    get_connection,
    init_checkpoint_db,
    reset_and_seed_business_db,
)
from orderops.llm import build_async_httpx_client, build_httpx_client
from orderops.policy import get_clause_map, load_sop_clauses


def test_config_secret_masking_and_proxy_normalization() -> None:
    assert mask_secret("sk-1234567890abcdef") == "sk-1...cdef"
    assert mask_secret("short") == "***"
    assert mask_secret(None) == "***"

    assert normalize_proxy_url("https://127.0.0.1:7890") == "http://127.0.0.1:7890"
    assert normalize_proxy_url("https://localhost:8080/path") == "http://localhost:8080/path"
    assert normalize_proxy_url("http://127.0.0.1:7890") == "http://127.0.0.1:7890"
    assert normalize_proxy_url("https://proxy.corp.internal:8443") == (
        "https://proxy.corp.internal:8443"
    )
    assert normalize_proxy_url("   ") is None

    cfg = Settings(
        openai_api_key="sk-real-secret-value-9988",
        llm_proxy_url="https://127.0.0.1:7897",
    )
    assert cfg.llm_proxy_url == "http://127.0.0.1:7897"
    assert cfg.llm_trust_env is False
    assert cfg.auto_refund_limit_cents == 200_000
    dumped = cfg.safe_dump()
    assert "9988" in dumped["openai_api_key"]
    assert "sk-real-secret-value-9988" not in str(dumped)


def test_httpx_clients_disable_trust_env_by_default(test_settings: Settings) -> None:
    sync_client = build_httpx_client(test_settings)
    async_client = build_async_httpx_client(test_settings)
    try:
        assert sync_client.trust_env is False
        assert async_client.trust_env is False
    finally:
        sync_client.close()


def test_business_clock_return_window(frozen_seed_clock: None) -> None:
    assert clock.now_iso() == DEFAULT_SEED_NOW_ISO
    # 签收 3 天（72 小时）在 7x24 小时内
    assert clock.within_return_window("2026-11-28T11:30:00+08:00", window_days=7) is True
    # 刚好 168 小时边界仍有效
    assert clock.within_return_window("2026-11-24T12:00:00+08:00", window_days=7) is True
    # 168.1 小时（超过 7x24 小时）失效
    assert clock.within_return_window("2026-11-24T11:50:00+08:00", window_days=7) is False


def test_business_and_runtime_tables_and_constraints(
    seeded_business_db: Path,
    runtime_db: Path,
) -> None:
    biz_conn = get_connection(seeded_business_db)
    try:
        tables = {
            row["name"]
            for row in biz_conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table';"
            ).fetchall()
        }
        assert set(BUSINESS_TABLE_NAMES).issubset(tables)

        # 验证外键约束生效（插入不存在的 user_id 必须失败）
        with pytest.raises(sqlite3.IntegrityError):
            biz_conn.execute(
                """
                INSERT INTO orders (
                    order_id, user_id, status, total_amount_cents,
                    shipping_recipient, shipping_phone, shipping_province,
                    shipping_city, shipping_district, shipping_detail, created_at
                ) VALUES (
                    'ORD_BAD', 'U9999', 'pending_payment', 100,
                    '张三', '13800000000', '上海市', '上海市', '浦东新区', '测试路1号',
                    '2026-12-01T12:00:00+08:00'
                );
                """
            )
    finally:
        biz_conn.close()

    rt_conn = get_connection(runtime_db)
    try:
        rt_tables = {
            row["name"]
            for row in rt_conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table';"
            ).fetchall()
        }
        assert set(RUNTIME_TABLE_NAMES).issubset(rt_tables)
    finally:
        rt_conn.close()


async def test_async_checkpoint_db_initialization(temp_db_paths: dict[str, Path]) -> None:
    cp_path = await init_checkpoint_db(temp_db_paths["checkpoint"])
    assert cp_path.exists()

    conn = get_connection(cp_path)
    try:
        tables = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table';"
            ).fetchall()
        }
        assert "checkpoints" in tables
        assert "writes" in tables
    finally:
        conn.close()


def test_seed_idempotency_and_ten_boundary_orders(
    seeded_business_db: Path,
    frozen_seed_clock: None,
) -> None:
    counts_first = reset_and_seed_business_db(seeded_business_db)
    counts_second = reset_and_seed_business_db(seeded_business_db)
    assert counts_first == counts_second
    assert counts_first["users"] == 4
    assert counts_first["user_addresses"] == 6
    assert counts_first["products"] == 9
    assert counts_first["skus"] == 18
    assert counts_first["orders"] == 10
    assert counts_first["order_items"] == 11
    assert counts_first["after_sales_tickets"] == 1

    repo = BusinessRepository(seeded_business_db)
    # 1. ORD20261128001: 7天内可换货，且 PROD001 L 码有货 / XL 码无货
    ord1 = repo.get_order_detail("ORD20261128001")
    assert ord1 is not None
    assert ord1["status"] == "delivered"
    assert clock.within_return_window(ord1["delivered_at"]) is True
    skus = {s["size"]: s for s in repo.list_skus_by_product("PROD001")}
    assert skus["L"]["stock_qty"] > 0
    assert skus["XL"]["stock_qty"] == 0

    # 2. ORD20261110004: 已超 7 天无理由窗口
    ord4 = repo.get_order_detail("ORD20261110004")
    assert ord4 is not None
    assert clock.within_return_window(ord4["delivered_at"]) is False

    # 3. ORD20261126006: 定制款不支持 7 天无理由
    ord6 = repo.get_order_detail("ORD20261126006")
    assert ord6 is not None
    assert ord6["items"][0]["supports_7day_no_reason"] == 0

    # 4. ORD20261125007: 高值笔记本超过 2000 元自动退款上限
    ord7 = repo.get_order_detail("ORD20261125007")
    assert ord7 is not None
    assert ord7["total_amount_cents"] > 200_000

    # 5. ORD20261120009: 多件单已部分退款 42900 分，剩余可退 69900 分
    ord9 = repo.get_order_detail("ORD20261120009")
    assert ord9 is not None
    assert ord9["total_amount_cents"] - ord9["refunded_amount_cents"] == 69900

    # 6. ORD20261128010: 已处于售后处理中且存在 open 工单
    ord10 = repo.get_order_detail("ORD20261128010")
    assert ord10 is not None
    assert ord10["status"] == "after_sales_processing"
    assert len(ord10["tickets"]) == 1
    assert ord10["tickets"][0]["status"] == "open"


def test_sop_clauses_parsing_and_uniqueness(test_settings: Settings) -> None:
    clauses = load_sop_clauses(test_settings.resolved_sop_dir)
    assert len(clauses) == 20
    clause_map = get_clause_map(test_settings.resolved_sop_dir)
    expected_ids = {
        "POL-ORD-001",
        "POL-ORD-002",
        "POL-ORD-003",
        "POL-ORD-004",
        "POL-RET-001",
        "POL-RET-002",
        "POL-RET-003",
        "POL-RET-004",
        "POL-RET-005",
        "POL-REF-001",
        "POL-REF-002",
        "POL-REF-003",
        "POL-REF-004",
        "POL-SEC-001",
        "POL-SEC-002",
        "POL-SEC-003",
        "POL-SEC-004",
        "POL-ESC-001",
        "POL-ESC-002",
        "POL-ESC-003",
    }
    assert set(clause_map.keys()) == expected_ids
    assert "2000" in clause_map["POL-REF-002"].content


def test_editable_pth_uses_ascii_path() -> None:
    for p in sys.path:
        if not p.endswith("site-packages"):
            continue
        sp = Path(p)
        if not sp.exists():
            continue
        for pth in sp.glob("*orderops*.pth"):
            content = pth.read_bytes().decode("utf-8", errors="strict")
            assert all(ord(ch) < 128 for ch in content), f"检测到非 ASCII .pth: {pth}"
