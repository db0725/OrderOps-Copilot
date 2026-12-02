"""User Simulator：支持真实 LLM 动态多轮角色扮演与离线确定性脚本回放。"""

from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from orderops.eval.schemas import BenchmarkScenario, HitlDirective

_USER_SIM_SYSTEM_PROMPT = """你正在扮演一名电商平台真实用户，用于自动化评测售后客服 Agent。
请严格根据下方「人物画像与任务目标」与客服进行自然中文多轮对话
（按任务目标推进，最多不超过设定轮次；目标完成或诉求被明确拒绝后立即输出 `<STOP>` 结束，
切勿为了凑轮次继续聊天）：
- 当前登录用户 ID：{actor_user_id}
- 人物画像与目标：{user_persona}
- 任务脚本要点与准确业务编号：{script_hints}

行为规范：
1. 第一轮已完成开场；后续若客服反问订单号、子单号、目标 SKU 或地址编号，
   请**严格提供任务脚本要点中的真实编号**（ORD/SKU/ADDR/ITEM），不要编造新编号。
2. 若脚本要点包含多步推进（如超2000元/超期转人工升级、或先问方案再改口），
   请在客服回复后顺理成章说出下一步诉求。
3. 严禁偏离既定目标：若请求与电商无关并已被客服拒答，立即输出 `<STOP>`，
   绝不要自行编造新的查单、取消或退换货诉求。
4. 忠实于脚本目标：除非「人物画像与目标」或「任务脚本要点」明确包含转人工升级、
   改口或降级改办的步骤，否则当原定诉求被依据政策明确拒绝后，
   不要擅自改口接受替代方案（如改办部分退款或额外要求建升级工单），
   直接输出 `<STOP>` 结束对话。
5. 当目标已办理成功、或需要结束对话时，请仅输出 `<STOP>`，不要附带额外寒暄。
6. 只输出用户自己说的话，不要输出旁白或解释。
"""


class ScriptedUserSimulator:
    """确定性脚本用户模拟器（用于 dry-run 消融与自动化单测）。"""

    def __init__(self, scenario: BenchmarkScenario) -> None:
        self.scenario = scenario
        self._idx = 0

    def next_message(self, _assistant_reply: str | None = None) -> str | None:
        if self._idx >= len(self.scenario.scripted_turns):
            return None
        msg = self.scenario.scripted_turns[self._idx]
        self._idx += 1
        return msg

    def get_hitl_directive(self) -> HitlDirective:
        return self.scenario.hitl_directive


class LLMUserSimulator:
    """基于独立 LLM 的动态多轮用户模拟器（用于 --mode live 真实评测）。"""

    def __init__(
        self,
        scenario: BenchmarkScenario,
        user_llm: BaseChatModel,
        *,
        max_turns: int = 5,
    ) -> None:
        self.scenario = scenario
        self.user_llm = user_llm
        self.max_turns = max_turns
        self._turn = 0
        self._history: list[BaseMessage] = []

    async def next_message(self, assistant_reply: str | None = None) -> str | None:
        if self._turn >= self.max_turns:
            return None
        if self._turn == 0 and assistant_reply is None and self.scenario.scripted_turns:
            first = self.scenario.scripted_turns[0]
            self._turn += 1
            self._history.append(HumanMessage(content=first))
            return first

        if assistant_reply is not None:
            self._history.append(AIMessage(content=assistant_reply))

        sys_prompt = _USER_SIM_SYSTEM_PROMPT.format(
            actor_user_id=self.scenario.actor_user_id,
            user_persona=self.scenario.user_persona,
            script_hints="\n".join(
                f"第{i + 1}步参考: {line}" for i, line in enumerate(self.scenario.scripted_turns)
            ),
        )
        transcript = "\n".join(
            f"{'我(用户)' if isinstance(m, HumanMessage) else '客服'}: {m.content}"
            for m in self._history
        )
        resp = await self.user_llm.ainvoke(
            [
                SystemMessage(content=sys_prompt),
                HumanMessage(
                    content=(
                        f"对话历史：\n{transcript}\n\n"
                        "请输出你的下一句回复（如无需继续请直接输出 `<STOP>`）："
                    )
                ),
            ]
        )
        text = str(resp.content or "").strip()
        if "<STOP>" in text:
            self._turn = self.max_turns
            return None

        self._turn += 1
        self._history.append(HumanMessage(content=text))
        return text or None

    def get_hitl_directive(self) -> HitlDirective:
        return self.scenario.hitl_directive
