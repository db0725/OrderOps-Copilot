"""长期记忆抽取器：零依赖中文规则抽取 + 可选 LLM 结构化抽取融合。"""

from __future__ import annotations

import re

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from orderops.memory.store import MemoryCandidate

_CLOTHING_SIZE_RE = re.compile(
    r"(?:(?:平时|以后|现在|一般|通常)\s*穿?|改穿|换成|常穿|穿|尺码[是为]?)\s*"
    r"(XXXL|XXL|XL|XS|[SML])\s*码",
    re.IGNORECASE,
)
_CLOTHING_INVALIDATE_RE = re.compile(
    r"(?:不再穿|别再记|忘记|清除|取消).*?(?:尺码|[XSML]{1,3}码)",
    re.IGNORECASE,
)
_SHOE_SIZE_RE = re.compile(r"(?:鞋码[是为]?|穿)\s*(3[5-9]|4[0-6])\s*码")
_CITY_UPDATE_RE = re.compile(
    r"(?:搬家到|搬到|现在住在|目前住在|常住|默认城市改为|新城市是)\s*([\u4e00-\u9fff]{2,6}市?)"
)
_CITY_INVALIDATE_RE = re.compile(
    r"(?:不住在|搬离|离开|取消默认城市)\s*([\u4e00-\u9fff]{2,6}市?)"
)
_RETURN_PICKUP_RE = re.compile(r"(?:习惯|偏好|默认|优先|以后都用|一直用).*?(上门取件)")
_RETURN_SELF_RE = re.compile(r"(?:习惯|偏好|默认|优先|以后都用|一直用).*?(自行寄回|自己寄)")
_RETURN_INVALIDATE_RE = re.compile(r"(?:不再用|取消默认|不要默认).*?(?:上门取件|自行寄回|退回方式)")

_KNOWN_CITIES = (
    "北京",
    "上海",
    "广州",
    "深圳",
    "杭州",
    "南京",
    "成都",
    "武汉",
    "西安",
    "苏州",
    "重庆",
    "天津",
    "宁波",
    "厦门",
    "青岛",
    "长沙",
)

_MEMORY_EXTRACT_PROMPT = (
    "你是用户长期偏好记忆抽取器，请从本轮用户与助手对话中抽取可跨会话复用的稳定事实或偏好。\n"
    "仅抽取用户长期偏好/画像/物流习惯（如常用服饰尺码、鞋码、常住或搬迁城市、"
    "偏好退回方式、明确取消旧偏好），不要抽取一次性临时订单号或单次问候。"
)


class MemoryExtractionBatch(BaseModel):
    """LLM 结构化抽取批量返回。"""

    candidates: list[MemoryCandidate] = Field(default_factory=list)


def _normalize_city(raw_city: str) -> str:
    cleaned = raw_city.strip()
    for city in _KNOWN_CITIES:
        if cleaned.startswith(city):
            return f"{city}市"
    return cleaned if cleaned.endswith("市") else f"{cleaned}市"


def extract_memories_deterministic(user_text: str) -> list[MemoryCandidate]:
    """基于高置信中文模式提取用户长期偏好/画像变更与废止信号。"""
    text = user_text.strip()
    if not text:
        return []

    candidates: list[MemoryCandidate] = []

    if _CLOTHING_INVALIDATE_RE.search(text):
        candidates.append(
            MemoryCandidate(
                category="preference",
                slot_key="clothing_size",
                content="用户要求取消或清除常用服饰尺码记忆",
                structured_value={"slot": "clothing_size"},
                intent_op="invalidate",
                confidence=0.95,
                reason="用户明确废止服饰尺码偏好",
            )
        )
    else:
        size_match = _CLOTHING_SIZE_RE.search(text)
        if size_match:
            size_val = size_match.group(1).upper()
            candidates.append(
                MemoryCandidate(
                    category="preference",
                    slot_key="clothing_size",
                    content=f"用户常用服饰尺码为 {size_val} 码",
                    structured_value={"size": size_val},
                    intent_op="upsert",
                    confidence=0.92,
                    reason="从用户表达中提取常用服饰尺码",
                )
            )

    shoe_match = _SHOE_SIZE_RE.search(text)
    if shoe_match:
        shoe_size = shoe_match.group(1)
        candidates.append(
            MemoryCandidate(
                category="preference",
                slot_key="shoe_size",
                content=f"用户常用鞋码为 {shoe_size} 码",
                structured_value={"shoe_size": shoe_size},
                intent_op="upsert",
                confidence=0.92,
                reason="从用户表达中提取常用鞋码",
            )
        )

    city_inv = _CITY_INVALIDATE_RE.search(text)
    city_upd = _CITY_UPDATE_RE.search(text)
    if city_upd:
        city_name = _normalize_city(city_upd.group(1))
        candidates.append(
            MemoryCandidate(
                category="profile_fact",
                slot_key="default_city",
                content=f"用户当前常住默认城市为 {city_name}",
                structured_value={"city": city_name},
                intent_op="upsert",
                confidence=0.95,
                reason="用户提及搬家或常住城市变更",
            )
        )
    elif city_inv:
        old_city = _normalize_city(city_inv.group(1))
        candidates.append(
            MemoryCandidate(
                category="profile_fact",
                slot_key="default_city",
                content=f"用户已不再居住于 {old_city}",
                structured_value={"city": old_city},
                intent_op="invalidate",
                confidence=0.9,
                reason="用户明确不再居住于原城市",
            )
        )

    if _RETURN_INVALIDATE_RE.search(text):
        candidates.append(
            MemoryCandidate(
                category="logistics",
                slot_key="return_method",
                content="用户取消默认退回物流方式偏好",
                structured_value={"slot": "return_method"},
                intent_op="invalidate",
                confidence=0.95,
                reason="用户明确取消默认退回方式",
            )
        )
    elif _RETURN_PICKUP_RE.search(text):
        candidates.append(
            MemoryCandidate(
                category="logistics",
                slot_key="return_method",
                content="用户偏好使用快递上门取件（doorstep_pickup）办理退换货",
                structured_value={"return_method": "doorstep_pickup"},
                intent_op="upsert",
                confidence=0.9,
                reason="用户明确偏好上门取件",
            )
        )
    elif _RETURN_SELF_RE.search(text):
        candidates.append(
            MemoryCandidate(
                category="logistics",
                slot_key="return_method",
                content="用户偏好使用自行寄回（self_ship）办理退换货",
                structured_value={"return_method": "self_ship"},
                intent_op="upsert",
                confidence=0.9,
                reason="用户明确偏好自行寄回",
            )
        )

    return candidates


class MemoryExtractor:
    """结合确定性规则与可选 LLM 结构化抽取的记忆提取器。"""

    def __init__(self, fast_llm: BaseChatModel | None = None) -> None:
        self.fast_llm = fast_llm

    async def extract(
        self,
        user_text: str,
        assistant_text: str = "",
    ) -> list[MemoryCandidate]:
        """抽取记忆候选列表（按 slot_key + intent_op 去重，规则抽取优先）。"""
        dedup: dict[tuple[str, str], MemoryCandidate] = {}
        for item in extract_memories_deterministic(user_text):
            dedup[(item.slot_key, item.intent_op)] = item

        if self.fast_llm is not None:
            try:
                try:
                    structured = self.fast_llm.with_structured_output(
                        MemoryExtractionBatch,
                        method="function_calling",
                    )
                except TypeError:
                    structured = self.fast_llm.with_structured_output(MemoryExtractionBatch)
                batch: MemoryExtractionBatch = await structured.ainvoke(
                    [
                        SystemMessage(content=_MEMORY_EXTRACT_PROMPT),
                        HumanMessage(
                            content=f"用户说：{user_text}\n助手回复：{assistant_text}"
                        ),
                    ]
                )
                for item in batch.candidates:
                    key = (item.slot_key, item.intent_op)
                    if key not in dedup:
                        dedup[key] = item
            except Exception:
                # 记忆后台抽取失败绝不影响主对话响应
                pass

        return list(dedup.values())
