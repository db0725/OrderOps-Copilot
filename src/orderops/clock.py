"""可注入业务时钟：默认使用东八区实时时间，支持在测试与基准评测中冻结参考时间。"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone

from orderops.config import get_settings

SHANGHAI_TZ = timezone(timedelta(hours=8))
DEFAULT_SEED_NOW_ISO = "2026-12-01T12:00:00+08:00"


class BusinessClock:
    """集中管理业务时间判断，保证 7 天售后等时间敏感逻辑可确定性复现。"""

    def __init__(self) -> None:
        self._override: datetime | None = None

    @staticmethod
    def parse_iso(value: str) -> datetime:
        """解析 ISO-8601 时间字符串并统一标准化到东八区。"""
        parsed = datetime.fromisoformat(value.strip())
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=SHANGHAI_TZ)
        return parsed.astimezone(SHANGHAI_TZ)

    def set_override(self, dt_or_iso: datetime | str | None) -> None:
        """显式设置当前覆盖时间；传入 None 时清除覆盖。"""
        if dt_or_iso is None:
            self._override = None
            return
        if isinstance(dt_or_iso, str):
            self._override = self.parse_iso(dt_or_iso)
            return
        if dt_or_iso.tzinfo is None:
            self._override = dt_or_iso.replace(tzinfo=SHANGHAI_TZ)
        else:
            self._override = dt_or_iso.astimezone(SHANGHAI_TZ)

    def reset(self) -> None:
        """重置显式时间覆盖。"""
        self._override = None

    @contextmanager
    def freeze(self, dt_or_iso: datetime | str) -> Iterator[datetime]:
        """在上下文作用域内临时冻结业务时钟，退出后恢复原状。"""
        previous = self._override
        self.set_override(dt_or_iso)
        try:
            yield self.now()
        finally:
            self._override = previous

    def now(self) -> datetime:
        """获取当前业务时间（优先级：显式覆盖 -> 配置覆盖 -> 系统东八区时间）。"""
        if self._override is not None:
            return self._override
        override_iso = get_settings().clock_override_iso
        if override_iso:
            return self.parse_iso(override_iso)
        return datetime.now(tz=SHANGHAI_TZ)

    def now_iso(self) -> str:
        """返回 ISO-8601 格式的当前业务时间字符串（精确到秒）。"""
        return self.now().isoformat(timespec="seconds")

    def hours_since(self, timestamp_iso: str) -> float:
        """计算目标时间距离当前业务时间已过去的小时数。"""
        target = self.parse_iso(timestamp_iso)
        delta = self.now() - target
        return delta.total_seconds() / 3600.0

    def within_return_window(self, delivered_at_iso: str, window_days: int = 7) -> bool:
        """判断签收时间是否在 N * 24 小时退换货窗口期内。"""
        elapsed_hours = self.hours_since(delivered_at_iso)
        return 0.0 <= elapsed_hours <= float(window_days * 24)


clock = BusinessClock()
