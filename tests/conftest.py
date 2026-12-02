"""pytest 公用 fixtures：隔离临时三库路径与确定性冻结业务时钟。"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from orderops.clock import DEFAULT_SEED_NOW_ISO, clock
from orderops.config import Settings, clear_settings_cache
from orderops.db import init_business_db, init_runtime_db, reset_and_seed_business_db


@pytest.fixture(autouse=True)
def _reset_clock_and_settings() -> Iterator[None]:
    """每个测试前后重置时钟覆盖与配置缓存，防止测试间状态串扰。"""
    clock.reset()
    clear_settings_cache()
    yield
    clock.reset()
    clear_settings_cache()


@pytest.fixture()
def temp_db_paths(tmp_path: Path) -> dict[str, Path]:
    """返回隔离在临时目录中的三库路径。"""
    return {
        "business": tmp_path / "orderops_business.db",
        "runtime": tmp_path / "orderops_runtime.db",
        "checkpoint": tmp_path / "orderops_checkpoints.db",
    }


@pytest.fixture()
def seeded_business_db(temp_db_paths: dict[str, Path]) -> Path:
    """初始化并灌入确定性种子数据的临时业务库路径。"""
    db_path = temp_db_paths["business"]
    init_business_db(db_path)
    reset_and_seed_business_db(db_path)
    return db_path


@pytest.fixture()
def runtime_db(temp_db_paths: dict[str, Path]) -> Path:
    """初始化临时运行态库路径。"""
    return init_runtime_db(temp_db_paths["runtime"])


@pytest.fixture()
def test_settings(temp_db_paths: dict[str, Path]) -> Settings:
    """构造指向临时目录的 Settings 实例。"""
    return Settings(
        openai_api_key="sk-test-secret-1234567890",
        business_db_path=temp_db_paths["business"],
        runtime_db_path=temp_db_paths["runtime"],
        checkpoint_db_path=temp_db_paths["checkpoint"],
    )


@pytest.fixture()
def frozen_seed_clock() -> Iterator[None]:
    """将业务时钟冻结在基准种子时间 2026-12-01T12:00:00+08:00。"""
    with clock.freeze(DEFAULT_SEED_NOW_ISO):
        yield
