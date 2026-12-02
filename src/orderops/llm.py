"""OpenAI 兼容模型与 HTTP 客户端工厂（内置 Windows 代理防踩坑配置）。"""

from __future__ import annotations

import httpx
from langchain_openai import ChatOpenAI

from orderops.config import Settings, get_settings


def build_httpx_client(settings: Settings | None = None) -> httpx.Client:
    """构建同步 httpx 客户端，默认关闭 trust_env 避免 Windows 本地代理 TLS-in-TLS 错误。"""
    cfg = settings or get_settings()
    return httpx.Client(
        trust_env=cfg.llm_trust_env,
        proxy=cfg.llm_proxy_url,
        timeout=cfg.llm_timeout_seconds,
    )


def build_async_httpx_client(settings: Settings | None = None) -> httpx.AsyncClient:
    """构建异步 httpx 客户端，用于 FastAPI / LangGraph 流式异步调用。"""
    cfg = settings or get_settings()
    return httpx.AsyncClient(
        trust_env=cfg.llm_trust_env,
        proxy=cfg.llm_proxy_url,
        timeout=cfg.llm_timeout_seconds,
    )


def build_chat_model(
    settings: Settings | None = None,
    *,
    fast: bool = False,
    temperature: float | None = None,
    streaming: bool = True,
) -> ChatOpenAI:
    """构建绑定安全 httpx 客户端的 ChatOpenAI 实例（支持混合思考深度路由）。"""
    cfg = settings or get_settings()
    model_name = cfg.openai_fast_model if fast else cfg.openai_model
    effective_temp = cfg.llm_temperature if temperature is None else temperature

    extra_body: dict[str, object] | None = None
    is_deepseek = "deepseek" in cfg.openai_base_url.lower() or "deepseek" in model_name.lower()
    if is_deepseek:
        if fast:
            extra_body = (
                {"reasoning_effort": "low"}
                if cfg.llm_fast_thinking_enabled
                else {"thinking": {"type": "disabled"}}
            )
        else:
            if cfg.llm_planner_reasoning_effort == "disabled":
                extra_body = {"thinking": {"type": "disabled"}}
            else:
                extra_body = {"reasoning_effort": cfg.llm_planner_reasoning_effort}

    return ChatOpenAI(
        model=model_name,
        api_key=cfg.openai_api_key.get_secret_value(),
        base_url=cfg.openai_base_url,
        temperature=effective_temp,
        max_retries=1,
        streaming=streaming,
        stream_usage=True,
        extra_body=extra_body,
        http_client=build_httpx_client(cfg),
        http_async_client=build_async_httpx_client(cfg),
    )
