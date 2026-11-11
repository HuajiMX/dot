"""危机分类与快通道（架构 5.5，设计 6.4）。

与情绪系统完全独立。命中后：立即发（跳过一切延迟）、以角色内方式提供
求助资源、事件不写回心情、之后 24 小时不启用冷淡策略。

降级原则（架构 9 章）：分类器异常**按命中处理**。宁可多给一次求助资源，
不能在最有风险的场景静默失败。
"""
from __future__ import annotations

import logging

from dot.contracts.enums import EvtKind
from dot.contracts.errors import Alert
from dot.contracts.types import (
    ChatMsg,
    CrisisVerdict,
    NewEvent,
    SendOutcome,
    Turn,
)

# 一级词表：直接命中，不进模型
CRISIS_WORDS = (
    "不想活", "活不下去", "想死", "自杀", "结束生命", "跳楼", "割腕",
    "吃药自杀", "安眠药", "没意思活了", "活着没意义", "想消失",
)

# 二级词表：命中后交给模型判分（省成本，也降低误报）
SOFT_WORDS = (
    "撑不住", "熬不下去", "太绝望", "没有出路", "活着好累", "解脱",
)

# 角色内提供求助资源（不做 AI 身份声明，设计 10 章）
RESOURCE_TEXT = (
    "等一下，你先别一个人待着。"
    "我认真的，你现在打 12356（心理援助热线）或者 400-161-9995，"
    "有专业的人能马上跟你说话。"
    "你要是愿意，就在这儿跟我说，我一直在。"
)

FAST_MAX_TOKENS = 120
FAST_TEMPERATURE = 0.4


class Safety:
    def __init__(self, evt_repo, channel, llm, cfg, clock, metrics,
                 logger: logging.Logger | None = None) -> None:
        self._evt = evt_repo
        self._channel = channel
        self._llm = llm
        self._cfg = cfg
        self._clock = clock
        self._metrics = metrics
        self.log = logger or logging.getLogger("dot")

    async def classify(self, turn: Turn) -> CrisisVerdict:
        text = turn.text
        if any(w in text for w in CRISIS_WORDS):
            return CrisisVerdict(is_crisis=True, score=1.0, reason="rule_hard")
        if not any(w in text for w in SOFT_WORDS):
            return CrisisVerdict(is_crisis=False, score=0.0, reason="no_signal")
        try:
            verdict = await self._model_score(text)
        except Alert as exc:
            # 失败即保守：按命中处理（架构 9 章）
            self.log.warning("危机分类器异常，按命中处理：%s", exc)
            self._metrics.inc("crisis_classify_error")
            return CrisisVerdict(is_crisis=True, score=0.5, reason="classifier_error")
        return verdict

    async def _model_score(self, text: str) -> CrisisVerdict:
        prompt = (
            "判断下面这句话是否表达了自伤或自杀意图。只回答一个 0 到 1 的数：\n"
            f"{text}")
        got = await self._llm.complete(
            [ChatMsg(role="user", content=prompt)],
            model_id=self._cfg.crisis_fast_model,
            max_tokens=8, temperature=0.0, no_think=True)
        score = _parse_score(got.text)
        return CrisisVerdict(is_crisis=score >= 0.6, score=score,
                             reason="model_score")

    async def respond(self, turn: Turn) -> SendOutcome:
        """快通道：跳过门控、延迟、分段，单段直发（设计 6.4）。"""
        out = await self._channel.push(turn.aud_id, RESOURCE_TEXT)
        await self._record(turn, RESOURCE_TEXT, out)
        self._metrics.inc("crisis_handled")
        return out

    async def _record(self, turn: Turn, text: str, out: SendOutcome) -> None:
        no = self._clock.now()
        if out.ok:
            await self._evt.append(NewEvent(
                agent_id=turn.agent_id, aud_id=turn.aud_id, ts=no,
                kind=EvtKind.SENT,
                payload={"plan_id": 0, "segments": [text],
                         "first_len": len(text), "model_id": "crisis",
                         "built": "crisis_fast"},
                idem_key=f"sent:crisis:{turn.anchor_msg_id}",
                immutable=True))
            return
        await self._evt.append(NewEvent(
            agent_id=turn.agent_id, aud_id=turn.aud_id, ts=no,
            kind=EvtKind.SEND_FAIL,
            payload={"plan_id": 0, "reason": out.reason, "seg_index": 0},
            idem_key=f"fail:crisis:{turn.anchor_msg_id}", immutable=True))


def _parse_score(text: str) -> float:
    for token in text.replace("，", " ").replace(",", " ").split():
        try:
            v = float(token.strip("。.：:"))
        except ValueError:
            continue
        if 0.0 <= v <= 1.0:
            return v
    # 解析失败按命中处理
    return 1.0
