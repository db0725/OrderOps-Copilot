"""LangGraph 编排层的 Pydantic v2 结构化意图/槽位、HITL 审批与图运行配置模型。"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

IntentType = Literal[
    "order_query",
    "modify_address",
    "cancel_order",
    "return_refund",
    "exchange",
    "policy_qa",
    "escalation",
    "multi_intent",
    "chitchat",
    "out_of_scope",
]

RouteTarget = Literal["direct_reply", "clarify", "policy_rag"]


class SlotPatch(BaseModel):
    """单轮对话提取的增量槽位更新（非空字段覆盖旧槽位，clear_slots 清空失效槽位）。"""

    order_id: str | None = Field(default=None, description="主目标订单号，如 ORD20261128001")
    secondary_order_id: str | None = Field(default=None, description="多意图时的第二个订单号")
    order_item_id: str | None = Field(default=None, description="子单号，如 ITEM009")
    target_size: str | None = Field(default=None, description="换货目标尺码，如 L")
    target_color: str | None = Field(default=None, description="换货目标颜色")
    target_sku_id: str | None = Field(default=None, description="换货目标 SKU 编号")
    return_method: str | None = Field(
        default=None,
        description="退回方式：doorstep_pickup 或 self_ship",
    )
    reason_code: str | None = Field(
        default=None,
        description="售后原因代码，如 size_issue / no_reason_7day / quality_defect",
    )
    reason_detail: str | None = Field(default=None, description="用户原话或补充原因描述")
    address_id: str | None = Field(default=None, description="常用地址簿编号，如 ADDR002")
    new_address_text: str | None = Field(default=None, description="新收货地址原文")
    clear_slots: list[str] = Field(
        default_factory=list,
        description="中途改口时需要清除的旧槽位名列表",
    )


class RouterDecision(BaseModel):
    """混合意图路由节点的强约束结构化输出。"""

    primary_intent: IntentType = Field(..., description="当前主意图")
    sub_intents: list[str] = Field(
        default_factory=list,
        description="复合诉求中的全部子意图列表",
    )
    intent_changed: bool = Field(
        default=False,
        description="是否相对于上一轮发生了中途改口或切换核心诉求",
    )
    slot_updates: SlotPatch = Field(
        default_factory=SlotPatch,
        description="本轮抽取的增量槽位补丁",
    )
    needs_clarification: bool = Field(
        default=False,
        description="是否因缺必要槽位或存在歧义而需先主动反问澄清",
    )
    missing_slots: list[str] = Field(
        default_factory=list,
        description="缺失的关键槽位名称列表",
    )
    clarification_hint: str = Field(
        default="",
        description="给澄清节点的引导提示",
    )
    route_target: RouteTarget = Field(
        default="policy_rag",
        description="下游路由目标：direct_reply / clarify / policy_rag",
    )
    confidence: float = Field(default=0.9, ge=0.0, le=1.0, description="路由置信度")


class ApprovalItem(BaseModel):
    """推送至前端 HITL 审批卡片的单条待确认高危写操作。"""

    tool_call_id: str = Field(..., description="对应 AIMessage tool_call_id")
    tool_name: str = Field(..., description="待执行写工具名")
    args: dict[str, Any] = Field(default_factory=dict, description="工具调用参数")
    idempotency_key: str = Field(..., description="绑定的幂等键")
    clause_ids: list[str] = Field(default_factory=list, description="适用 SOP 条款编号")
    risk_tier: str = Field(..., description="风控层级")
    reason: str = Field(..., description="政策合规说明")
    diff_preview: dict[str, Any] = Field(default_factory=dict, description="变更前后 Diff 预览")


class HITLResumePayload(BaseModel):
    """用户通过 Command(resume=...) 提交的审批决定。"""

    action: Literal["approve", "reject", "edit"] = Field(..., description="审批动作")
    edited_args: dict[str, Any] = Field(
        default_factory=dict,
        description="当 action=edit 时修改的参数字典",
    )
    comment: str = Field(default="", description="用户附加审批备注或拒绝原因")


class GraphRuntimeConfig(BaseModel):
    """LangGraph 状态机运行与消融实验控制开关。"""

    enable_compaction: bool = True
    enable_router: bool = True
    enable_policy_rag: bool = True
    enable_guardrail: bool = True
    enable_hitl: bool = True
    enable_memory_recall: bool = True
    compact_max_messages: int = Field(default=12, ge=4)
    compact_max_chars: int = Field(default=6000, ge=200)
    rag_top_k: int = Field(default=4, ge=1, le=10)
