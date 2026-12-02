"""FastAPI 网关请求与响应 Pydantic v2 模型。"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from orderops.memory.store import MemoryCategory


class ChatStreamRequest(BaseModel):
    """SSE 流式对话请求体。"""

    message: str = Field(..., min_length=1, description="用户输入消息")
    actor_user_id: str = Field(default="U1001", description="当前登录用户 ID")
    session_id: str = Field(default="web_default", description="会话 ID")
    thread_id: str = Field(default="thread_default", description="LangGraph Thread ID")
    locale: Literal["zh", "en"] = Field(default="zh", description="界面语言")


class HITLResumeRequest(BaseModel):
    """HITL 中断审批恢复请求体。"""

    actor_user_id: str = Field(default="U1001")
    session_id: str = Field(default="web_default")
    thread_id: str = Field(..., min_length=1)
    action: Literal["approve", "reject", "edit"] = Field(...)
    edited_args: dict[str, Any] = Field(default_factory=dict)
    comment: str = Field(default="")


class RollbackRequest(BaseModel):
    """工作台单步回滚请求体。"""

    reason: str = Field(default="workbench_manual_undo")
    actor_user_id: str = Field(default="admin")


class MemoryCreateRequest(BaseModel):
    """工作台手动新增/更新长期记忆请求体。"""

    category: MemoryCategory = Field(default="preference")
    slot_key: str = Field(..., min_length=1)
    content: str = Field(..., min_length=1)
    structured_value: dict[str, Any] = Field(default_factory=dict)
    confidence: float = Field(default=0.95, ge=0.0, le=1.0)
    session_id: str = Field(default="manual_workbench")


class MemoryEvolveRequest(BaseModel):
    """工作台触发一段文本的记忆抽取与冲突演化测试。"""

    text: str = Field(..., min_length=1)
    assistant_text: str = Field(default="")
    session_id: str = Field(default="workbench_evolve")


class MemoryInvalidateRequest(BaseModel):
    """废止指定记忆条目请求体。"""

    reason: str = Field(default="管理员在工作台手动废止")
    session_id: str = Field(default="manual_workbench")
