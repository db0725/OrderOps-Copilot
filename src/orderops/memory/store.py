"""跨会话长期记忆存储层（读写 orderops_runtime.db 中的 user_memories 与 memory_events）。"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from orderops.clock import clock
from orderops.db.connection import get_connection, transaction
from orderops.db.schema import init_runtime_db

MemoryCategory = Literal["preference", "profile_fact", "logistics", "constraint"]
MemoryStatus = Literal["active", "superseded", "invalidated"]
MemoryOp = Literal["ADD", "UPDATE", "INVALIDATE", "NOOP"]


class MemoryCandidate(BaseModel):
    """单条抽取出的用户事实或偏好候选。"""

    category: MemoryCategory = Field(..., description="记忆类别")
    slot_key: str = Field(..., description="规范化槽位键，如 clothing_size / default_city")
    content: str = Field(..., description="自然语言记忆描述")
    structured_value: dict[str, Any] = Field(
        default_factory=dict,
        description="结构化键值，用于精确冲突检测",
    )
    intent_op: Literal["upsert", "invalidate"] = Field(
        default="upsert",
        description="新增更新或明确废止旧记忆",
    )
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)
    reason: str = Field(default="", description="抽取或演化依据")


class MemoryItem(BaseModel):
    """user_memories 表持久化记录模型。"""

    memory_id: str
    user_id: str
    category: MemoryCategory
    slot_key: str
    content: str
    structured_value: dict[str, Any] = Field(default_factory=dict)
    confidence: float = 1.0
    status: MemoryStatus = "active"
    superseded_by: str | None = None
    source_session_id: str
    created_at: str
    updated_at: str


class MemoryEvent(BaseModel):
    """memory_events 表演化审计事件模型。"""

    event_id: str
    memory_id: str
    user_id: str
    operation: MemoryOp
    previous_content: str | None = None
    new_content: str | None = None
    reason: str
    similarity_score: float = 0.0
    source_session_id: str
    created_at: str


class MemoryStore:
    """SQLite 结构化长期记忆仓储，保证演化过程可追溯与可清理。"""

    def __init__(self, runtime_db_path: Path | str) -> None:
        self.runtime_db_path = Path(runtime_db_path)
        init_runtime_db(self.runtime_db_path)

    @staticmethod
    def _row_to_item(row: Any) -> MemoryItem:
        return MemoryItem(
            memory_id=row["memory_id"],
            user_id=row["user_id"],
            category=row["category"],
            slot_key=row["slot_key"],
            content=row["content"],
            structured_value=json.loads(row["structured_value_json"] or "{}"),
            confidence=float(row["confidence"]),
            status=row["status"],
            superseded_by=row["superseded_by"],
            source_session_id=row["source_session_id"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    @staticmethod
    def _row_to_event(row: Any) -> MemoryEvent:
        return MemoryEvent(
            event_id=row["event_id"],
            memory_id=row["memory_id"],
            user_id=row["user_id"],
            operation=row["operation"],
            previous_content=row["previous_content"],
            new_content=row["new_content"],
            reason=row["reason"],
            similarity_score=float(row["similarity_score"]),
            source_session_id=row["source_session_id"],
            created_at=row["created_at"],
        )

    def list_memories(
        self,
        user_id: str,
        *,
        include_inactive: bool = False,
    ) -> list[MemoryItem]:
        """列出用户长期记忆（默认仅返回 active，支持包含历史 superseded/invalidated）。"""
        conn = get_connection(self.runtime_db_path)
        try:
            if include_inactive:
                rows = conn.execute(
                    """
                    SELECT * FROM user_memories
                    WHERE user_id = ?
                    ORDER BY updated_at DESC, rowid DESC;
                    """,
                    (user_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM user_memories
                    WHERE user_id = ? AND status = 'active'
                    ORDER BY updated_at DESC, rowid DESC;
                    """,
                    (user_id,),
                ).fetchall()
            return [self._row_to_item(r) for r in rows]
        finally:
            conn.close()

    def get_memory(self, memory_id: str) -> MemoryItem | None:
        """按 memory_id 查询单条记忆。"""
        conn = get_connection(self.runtime_db_path)
        try:
            row = conn.execute(
                "SELECT * FROM user_memories WHERE memory_id = ?;",
                (memory_id,),
            ).fetchone()
            return self._row_to_item(row) if row is not None else None
        finally:
            conn.close()

    def list_events(self, user_id: str, *, limit: int = 50) -> list[MemoryEvent]:
        """列出用户长期记忆演化审计流水。"""
        safe_limit = max(1, min(int(limit), 200))
        conn = get_connection(self.runtime_db_path)
        try:
            rows = conn.execute(
                """
                SELECT * FROM memory_events
                WHERE user_id = ?
                ORDER BY created_at DESC, rowid DESC
                LIMIT ?;
                """,
                (user_id, safe_limit),
            ).fetchall()
            return [self._row_to_event(r) for r in rows]
        finally:
            conn.close()

    def add_memory(
        self,
        *,
        user_id: str,
        category: MemoryCategory,
        slot_key: str,
        content: str,
        structured_value: dict[str, Any],
        confidence: float,
        source_session_id: str,
        reason: str = "新增用户记忆",
        similarity_score: float = 0.0,
    ) -> tuple[MemoryItem, MemoryEvent]:
        """写入新 active 记忆并记录 ADD 演化事件。"""
        now_iso = clock.now_iso()
        memory_id = f"MEM_{uuid.uuid4().hex[:12].upper()}"
        event_id = f"MEV_{uuid.uuid4().hex[:12].upper()}"
        val_json = json.dumps(structured_value, ensure_ascii=False)

        conn = get_connection(self.runtime_db_path)
        try:
            with transaction(conn):
                conn.execute(
                    """
                    INSERT INTO user_memories (
                        memory_id, user_id, category, slot_key, content,
                        structured_value_json, confidence, status, superseded_by,
                        source_session_id, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 'active', NULL, ?, ?, ?);
                    """,
                    (
                        memory_id,
                        user_id,
                        category,
                        slot_key,
                        content,
                        val_json,
                        confidence,
                        source_session_id,
                        now_iso,
                        now_iso,
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO memory_events (
                        event_id, memory_id, user_id, operation,
                        previous_content, new_content, reason,
                        similarity_score, source_session_id, created_at
                    ) VALUES (?, ?, ?, 'ADD', NULL, ?, ?, ?, ?, ?);
                    """,
                    (
                        event_id,
                        memory_id,
                        user_id,
                        content,
                        reason,
                        similarity_score,
                        source_session_id,
                        now_iso,
                    ),
                )
            item = self.get_memory(memory_id)
            assert item is not None
            event = MemoryEvent(
                event_id=event_id,
                memory_id=memory_id,
                user_id=user_id,
                operation="ADD",
                previous_content=None,
                new_content=content,
                reason=reason,
                similarity_score=similarity_score,
                source_session_id=source_session_id,
                created_at=now_iso,
            )
            return item, event
        finally:
            conn.close()

    def supersede_memory(
        self,
        *,
        old_memory_id: str,
        user_id: str,
        category: MemoryCategory,
        slot_key: str,
        content: str,
        structured_value: dict[str, Any],
        confidence: float,
        source_session_id: str,
        reason: str,
        similarity_score: float,
    ) -> tuple[MemoryItem, MemoryEvent]:
        """冲突覆盖旧记忆：将旧记忆置为 superseded 并写入新 active 记忆与 UPDATE 事件。"""
        now_iso = clock.now_iso()
        new_memory_id = f"MEM_{uuid.uuid4().hex[:12].upper()}"
        event_id = f"MEV_{uuid.uuid4().hex[:12].upper()}"
        val_json = json.dumps(structured_value, ensure_ascii=False)

        conn = get_connection(self.runtime_db_path)
        try:
            with transaction(conn):
                old_row = conn.execute(
                    "SELECT content FROM user_memories WHERE memory_id = ?;",
                    (old_memory_id,),
                ).fetchone()
                if old_row is None:
                    raise ValueError(f"待覆盖旧记忆不存在: {old_memory_id}")
                prev_content = str(old_row["content"])

                conn.execute(
                    """
                    INSERT INTO user_memories (
                        memory_id, user_id, category, slot_key, content,
                        structured_value_json, confidence, status, superseded_by,
                        source_session_id, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 'active', NULL, ?, ?, ?);
                    """,
                    (
                        new_memory_id,
                        user_id,
                        category,
                        slot_key,
                        content,
                        val_json,
                        confidence,
                        source_session_id,
                        now_iso,
                        now_iso,
                    ),
                )
                conn.execute(
                    """
                    UPDATE user_memories
                    SET status = 'superseded',
                        superseded_by = ?,
                        updated_at = ?
                    WHERE memory_id = ?;
                    """,
                    (new_memory_id, now_iso, old_memory_id),
                )
                conn.execute(
                    """
                    INSERT INTO memory_events (
                        event_id, memory_id, user_id, operation,
                        previous_content, new_content, reason,
                        similarity_score, source_session_id, created_at
                    ) VALUES (?, ?, ?, 'UPDATE', ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        event_id,
                        new_memory_id,
                        user_id,
                        prev_content,
                        content,
                        reason,
                        similarity_score,
                        source_session_id,
                        now_iso,
                    ),
                )
            item = self.get_memory(new_memory_id)
            assert item is not None
            event = MemoryEvent(
                event_id=event_id,
                memory_id=new_memory_id,
                user_id=user_id,
                operation="UPDATE",
                previous_content=prev_content,
                new_content=content,
                reason=reason,
                similarity_score=similarity_score,
                source_session_id=source_session_id,
                created_at=now_iso,
            )
            return item, event
        finally:
            conn.close()

    def invalidate_memory(
        self,
        memory_id: str,
        *,
        reason: str,
        source_session_id: str,
        similarity_score: float = 1.0,
    ) -> MemoryEvent:
        """将旧记忆标记为 invalidated 并写入 INVALIDATE 审计事件。"""
        now_iso = clock.now_iso()
        event_id = f"MEV_{uuid.uuid4().hex[:12].upper()}"
        conn = get_connection(self.runtime_db_path)
        try:
            with transaction(conn):
                row = conn.execute(
                    "SELECT user_id, content FROM user_memories WHERE memory_id = ?;",
                    (memory_id,),
                ).fetchone()
                if row is None:
                    raise ValueError(f"未找到记忆记录: {memory_id}")
                user_id = str(row["user_id"])
                prev_content = str(row["content"])

                conn.execute(
                    """
                    UPDATE user_memories
                    SET status = 'invalidated', updated_at = ?
                    WHERE memory_id = ?;
                    """,
                    (now_iso, memory_id),
                )
                conn.execute(
                    """
                    INSERT INTO memory_events (
                        event_id, memory_id, user_id, operation,
                        previous_content, new_content, reason,
                        similarity_score, source_session_id, created_at
                    ) VALUES (?, ?, ?, 'INVALIDATE', ?, NULL, ?, ?, ?, ?);
                    """,
                    (
                        event_id,
                        memory_id,
                        user_id,
                        prev_content,
                        reason,
                        similarity_score,
                        source_session_id,
                        now_iso,
                    ),
                )
            return MemoryEvent(
                event_id=event_id,
                memory_id=memory_id,
                user_id=user_id,
                operation="INVALIDATE",
                previous_content=prev_content,
                new_content=None,
                reason=reason,
                similarity_score=similarity_score,
                source_session_id=source_session_id,
                created_at=now_iso,
            )
        finally:
            conn.close()

    def record_noop(
        self,
        *,
        memory_id: str,
        user_id: str,
        content: str,
        reason: str,
        similarity_score: float,
        source_session_id: str,
    ) -> MemoryEvent:
        """记录重复一致记忆的 NOOP 审计事件（不新增也不覆盖）。"""
        now_iso = clock.now_iso()
        event_id = f"MEV_{uuid.uuid4().hex[:12].upper()}"
        conn = get_connection(self.runtime_db_path)
        try:
            with transaction(conn):
                conn.execute(
                    """
                    INSERT INTO memory_events (
                        event_id, memory_id, user_id, operation,
                        previous_content, new_content, reason,
                        similarity_score, source_session_id, created_at
                    ) VALUES (?, ?, ?, 'NOOP', ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        event_id,
                        memory_id,
                        user_id,
                        content,
                        content,
                        reason,
                        similarity_score,
                        source_session_id,
                        now_iso,
                    ),
                )
            return MemoryEvent(
                event_id=event_id,
                memory_id=memory_id,
                user_id=user_id,
                operation="NOOP",
                previous_content=content,
                new_content=content,
                reason=reason,
                similarity_score=similarity_score,
                source_session_id=source_session_id,
                created_at=now_iso,
            )
        finally:
            conn.close()

    def delete_memory(self, memory_id: str) -> bool:
        """从工作台管理界面物理删除指定记忆。"""
        conn = get_connection(self.runtime_db_path)
        try:
            with transaction(conn):
                cur = conn.execute(
                    "DELETE FROM user_memories WHERE memory_id = ?;",
                    (memory_id,),
                )
                return cur.rowcount > 0
        finally:
            conn.close()
