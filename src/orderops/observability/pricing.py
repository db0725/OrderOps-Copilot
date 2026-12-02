"""模型 Token 单价表、KV 缓存命中率与单轮调用成本估算。"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelPricing:
    """每百万 Token 美元单价配置（含 KV Cache 命中优惠价）。"""

    input_per_1m_usd: float
    cached_input_per_1m_usd: float
    output_per_1m_usd: float


MODEL_PRICING_TABLE: dict[str, ModelPricing] = {
    "deepseek-chat": ModelPricing(0.27, 0.07, 1.10),
    "deepseek-flash": ModelPricing(0.27, 0.07, 1.10),
    "deepseek-reasoner": ModelPricing(0.55, 0.14, 2.19),
    "gpt-4o-mini": ModelPricing(0.15, 0.075, 0.60),
    "gpt-4o": ModelPricing(2.50, 1.25, 10.00),
}

DEFAULT_PRICING = ModelPricing(0.27, 0.07, 1.10)


def get_model_pricing(model_name: str) -> ModelPricing:
    """按模型名（支持前缀模糊匹配）返回对应计费单价。"""
    normalized = (model_name or "").strip().lower()
    if normalized in MODEL_PRICING_TABLE:
        return MODEL_PRICING_TABLE[normalized]
    for key, pricing in MODEL_PRICING_TABLE.items():
        if normalized.startswith(key):
            return pricing
    return DEFAULT_PRICING


def compute_kv_cache_hit_rate(prompt_tokens: int, cached_tokens: int) -> float:
    """计算 KV 缓存命中率（0.0 ~ 1.0）。"""
    if prompt_tokens <= 0 or cached_tokens <= 0:
        return 0.0
    rate = min(cached_tokens, prompt_tokens) / float(prompt_tokens)
    return round(rate, 4)


def estimate_cost_usd(
    model_name: str,
    prompt_tokens: int,
    completion_tokens: int,
    cached_tokens: int = 0,
) -> float:
    """按输入（区分命中缓存与未命中部分）与输出 Token 数估算费用（USD）。"""
    pricing = get_model_pricing(model_name)
    safe_prompt = max(0, int(prompt_tokens))
    safe_cached = max(0, min(int(cached_tokens), safe_prompt))
    uncached_prompt = safe_prompt - safe_cached
    safe_completion = max(0, int(completion_tokens))

    cost = (
        (uncached_prompt / 1_000_000.0) * pricing.input_per_1m_usd
        + (safe_cached / 1_000_000.0) * pricing.cached_input_per_1m_usd
        + (safe_completion / 1_000_000.0) * pricing.output_per_1m_usd
    )
    return round(cost, 8)
