"""应用配置管理：支持 Pydantic v2 Settings、密钥脱敏与 Windows 本地代理规范化。"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit, urlunsplit

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def normalize_proxy_url(proxy_url: str | None) -> str | None:
    """规范化代理 URL，将本地 https://127.0.0.1 或 localhost 转为 http:// 避免 TLS 异常。"""
    if proxy_url is None:
        return None
    cleaned = proxy_url.strip()
    if not cleaned:
        return None
    parsed = urlsplit(cleaned)
    host = (parsed.hostname or "").lower()
    if parsed.scheme.lower() == "https" and host in {"127.0.0.1", "localhost", "::1"}:
        return urlunsplit(("http", parsed.netloc, parsed.path, parsed.query, parsed.fragment))
    return cleaned


def mask_secret(value: str | None) -> str:
    """对敏感密钥进行脱敏展示，仅保留首尾各 4 位字符。"""
    if not value:
        return "***"
    stripped = value.strip()
    if len(stripped) <= 8:
        return "***"
    return f"{stripped[:4]}...{stripped[-4:]}"


class Settings(BaseSettings):
    """OrderOps Copilot 全局强类型配置。"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    project_root: Path = Field(default=PROJECT_ROOT)

    # OpenAI 兼容模型配置
    openai_api_key: SecretStr = Field(default=SecretStr("sk-placeholder-key"))
    openai_base_url: str = Field(default="https://api.deepseek.com")
    openai_model: str = Field(default="deepseek-flash")
    openai_fast_model: str = Field(default="deepseek-flash")
    llm_fast_thinking_enabled: bool = Field(default=False)
    llm_planner_reasoning_effort: Literal["disabled", "low", "high"] = Field(default="low")

    # HTTP 与代理配置（Windows 下默认 trust_env=False）
    llm_trust_env: bool = Field(default=False)
    llm_proxy_url: str | None = Field(default=None)
    llm_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    llm_timeout_seconds: float = Field(default=60.0, gt=0.0)

    # 检索与 Embedding 配置
    embedding_backend: Literal["tfidf", "fastembed", "openai"] = Field(default="tfidf")
    openai_embedding_model: str = Field(default="text-embedding-3-small")

    # 三库物理隔离路径
    business_db_path: Path = Field(default=Path("data/runtime/orderops_business.db"))
    runtime_db_path: Path = Field(default=Path("data/runtime/orderops_runtime.db"))
    checkpoint_db_path: Path = Field(default=Path("data/runtime/orderops_checkpoints.db"))
    sop_dir: Path = Field(default=Path("data/sop"))

    # 业务风控阈值与策略开关
    return_window_days: int = Field(default=7, ge=1)
    auto_refund_limit_cents: int = Field(default=200_000, ge=0)
    high_risk_hitl_enabled: bool = Field(default=True)
    require_identity_verification: bool = Field(default=True)

    # 可选时钟冻结（ISO-8601 字符串）
    clock_override_iso: str | None = Field(default=None)

    # Web 服务与界面语言
    api_host: str = Field(default="127.0.0.1")
    api_port: int = Field(default=8000, ge=1, le=65535)
    default_locale: Literal["zh", "en"] = Field(default="zh")

    @field_validator("llm_proxy_url", mode="before")
    @classmethod
    def _validate_proxy_url(cls, value: str | None) -> str | None:
        return normalize_proxy_url(value)

    @field_validator("clock_override_iso", mode="before")
    @classmethod
    def _validate_clock_override(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    def _resolve_path(self, raw_path: Path) -> Path:
        if raw_path.is_absolute():
            return raw_path
        return (self.project_root / raw_path).resolve()

    @property
    def resolved_business_db_path(self) -> Path:
        """解析后的业务中台 SQLite 绝对路径。"""
        return self._resolve_path(self.business_db_path)

    @property
    def resolved_runtime_db_path(self) -> Path:
        """解析后的运行态记忆/审计/Trace SQLite 绝对路径。"""
        return self._resolve_path(self.runtime_db_path)

    @property
    def resolved_checkpoint_db_path(self) -> Path:
        """解析后的 LangGraph AsyncSqliteSaver 断点库绝对路径。"""
        return self._resolve_path(self.checkpoint_db_path)

    @property
    def resolved_sop_dir(self) -> Path:
        """解析后的中文 SOP 政策文档目录绝对路径。"""
        return self._resolve_path(self.sop_dir)

    def safe_dump(self) -> dict[str, Any]:
        """导出脱敏后的配置字典，避免日志或接口泄露 API Key。"""
        data = self.model_dump()
        data["openai_api_key"] = mask_secret(self.openai_api_key.get_secret_value())
        for key in (
            "project_root",
            "business_db_path",
            "runtime_db_path",
            "checkpoint_db_path",
            "sop_dir",
        ):
            data[key] = str(data[key])
        return data


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """获取缓存的全局 Settings 实例。"""
    return Settings()


def clear_settings_cache() -> None:
    """清除配置缓存（测试或动态重载环境变量时使用）。"""
    get_settings.cache_clear()
