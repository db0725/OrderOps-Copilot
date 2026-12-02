"""长期记忆冲突演化引擎：基于槽位精确匹配与子词余弦相似度执行 ADD / UPDATE / INVALIDATE / NOOP。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from langchain_core.language_models.chat_models import BaseChatModel

from orderops.memory.extractor import MemoryExtractor
from orderops.memory.store import MemoryCandidate, MemoryEvent, MemoryItem, MemoryStore
from orderops.policy.rag import SubwordTfidfEmbedder


class MemoryEvolutionEngine:
    """类 Mem0 的跨会话记忆冲突检测与演化控制器。"""

    def __init__(
        self,
        runtime_db_path: Path | str,
        *,
        fast_llm: BaseChatModel | None = None,
        similarity_threshold: float = 0.55,
    ) -> None:
        self.store = MemoryStore(runtime_db_path)
        self.extractor = MemoryExtractor(fast_llm=fast_llm)
        self.similarity_threshold = similarity_threshold

    @staticmethod
    def _compute_similarity(candidate_text: str, existing_texts: list[str]) -> list[float]:
        if not existing_texts:
            return []
        embedder = SubwordTfidfEmbedder()
        matrix = embedder.fit([*existing_texts, candidate_text])
        if matrix.shape[1] == 0:
            return [0.0 for _ in existing_texts]
        doc_mat = matrix[:-1]
        cand_vec = matrix[-1]
        scores = doc_mat @ cand_vec
        return [float(np.clip(s, 0.0, 1.0)) for s in scores]

    def _find_matching_memory(
        self,
        candidate: MemoryCandidate,
        active_memories: list[MemoryItem],
    ) -> tuple[MemoryItem | None, float]:
        """优先按 slot_key 精确匹配，其次按同类别子词余弦相似度匹配冲突记忆。"""
        if not active_memories:
            return None, 0.0

        for item in active_memories:
            if item.slot_key == candidate.slot_key:
                sims = self._compute_similarity(candidate.content, [item.content])
                return item, (sims[0] if sims else 1.0)

        same_cat = [m for m in active_memories if m.category == candidate.category]
        if not same_cat:
            return None, 0.0

        sims = self._compute_similarity(candidate.content, [m.content for m in same_cat])
        best_idx = int(np.argmax(sims))
        best_sim = sims[best_idx]
        if best_sim >= self.similarity_threshold:
            return same_cat[best_idx], best_sim
        return None, best_sim

    @staticmethod
    def _values_equivalent(existing: MemoryItem, candidate: MemoryCandidate) -> bool:
        if existing.structured_value and candidate.structured_value:
            return existing.structured_value == candidate.structured_value
        return existing.content.strip() == candidate.content.strip()

    def evolve(
        self,
        user_id: str,
        candidates: list[MemoryCandidate],
        *,
        session_id: str,
    ) -> list[MemoryEvent]:
        """将候选记忆与现有 active 记忆逐条比对并执行 ADD / UPDATE / INVALIDATE / NOOP。"""
        events: list[MemoryEvent] = []
        if not user_id or not candidates:
            return events

        for candidate in candidates:
            active_memories = self.store.list_memories(user_id, include_inactive=False)
            matched, sim_score = self._find_matching_memory(candidate, active_memories)

            if candidate.intent_op == "invalidate":
                if matched is None:
                    continue
                ev = self.store.invalidate_memory(
                    matched.memory_id,
                    reason=candidate.reason or "用户主动取消或废止旧记忆",
                    source_session_id=session_id,
                    similarity_score=round(sim_score, 4),
                )
                events.append(ev)
                continue

            if matched is None:
                _, ev = self.store.add_memory(
                    user_id=user_id,
                    category=candidate.category,
                    slot_key=candidate.slot_key,
                    content=candidate.content,
                    structured_value=candidate.structured_value,
                    confidence=candidate.confidence,
                    source_session_id=session_id,
                    reason=candidate.reason or "新增用户偏好或画像事实",
                    similarity_score=0.0,
                )
                events.append(ev)
                continue

            if self._values_equivalent(matched, candidate):
                ev = self.store.record_noop(
                    memory_id=matched.memory_id,
                    user_id=user_id,
                    content=matched.content,
                    reason="记忆内容一致，跳过重复写入",
                    similarity_score=round(max(sim_score, 0.99), 4),
                    source_session_id=session_id,
                )
                events.append(ev)
                continue

            _, ev = self.store.supersede_memory(
                old_memory_id=matched.memory_id,
                user_id=user_id,
                category=candidate.category,
                slot_key=candidate.slot_key,
                content=candidate.content,
                structured_value=candidate.structured_value,
                confidence=candidate.confidence,
                source_session_id=session_id,
                reason=candidate.reason or f"检测到槽位 {candidate.slot_key} 冲突更新，覆盖旧记忆",
                similarity_score=round(sim_score, 4),
            )
            events.append(ev)

        return events

    async def extract_and_evolve(
        self,
        user_id: str,
        user_text: str,
        assistant_text: str = "",
        *,
        session_id: str,
    ) -> list[MemoryEvent]:
        """异步抽取本轮长期记忆并执行冲突演化。"""
        candidates = await self.extractor.extract(user_text, assistant_text)
        return self.evolve(user_id, candidates, session_id=session_id)

    def get_snapshot(self, user_id: str) -> dict[str, Any]:
        """导出用户当前 active/历史记忆与演化流水（供管理接口展示）。"""
        all_items = self.store.list_memories(user_id, include_inactive=True)
        events = self.store.list_events(user_id)
        return {
            "user_id": user_id,
            "active_memories": [
                m.model_dump(mode="json") for m in all_items if m.status == "active"
            ],
            "history_memories": [
                m.model_dump(mode="json") for m in all_items if m.status != "active"
            ],
            "events": [e.model_dump(mode="json") for e in events],
        }
