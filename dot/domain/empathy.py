"""共情模式与禁则（设计 6.3，规格 5 章 empathy）。

判据是事情可不可控，不是心情好坏（设计 6.3）：
- 不可控的事（被裁员、亲人出事）不给建议，给了就是站着说话不腰疼；
- 可控且对方明确问了，给一条就够，不给是敷衍。

禁则代码（must_not）直接进 prompt 第 7 段，生成后再由 clean 正则兜底。
"""
from __future__ import annotations

from dot.contracts.enums import AffectLabel, EmpathyMode
from dot.contracts.types import Empathy, StateView, UserAffect

# 禁则代号：advice 给建议 / probe 追问 / defend 辩解 / cheer_up 找积极面 / escalate 拱火
ADVICE = "advice"
PROBE = "probe"
DEFEND = "defend"
CHEER_UP = "cheer_up"
ESCALATE = "escalate"
BLAME = "blame"

# 冷淡轮（被冒犯当轮）的回复字数上限：第一版最小版冲突修复（设计 7）
COLD_MAX_WORDS = 12


def decide(affect: UserAffect, state: StateView) -> Empathy:
    label = affect.label

    if state.relationship.cold_rounds > 0:
        # 被冒犯当轮冷淡：不辩解、不追问、不拱火，句子短（设计 7）
        return Empathy(
            mode=EmpathyMode.BOUNDARY,
            must_not=(DEFEND, PROBE, ESCALATE, ADVICE, CHEER_UP),
            max_words=COLD_MAX_WORDS,
        )

    if label is AffectLabel.ANGRY_AT_BOT:
        # 对方生 bot 的气：不辩解、不举证、不反问（设计 6.3 禁则表）
        return Empathy(EmpathyMode.BOUNDARY,
                       must_not=(DEFEND, PROBE, ESCALATE, CHEER_UP), max_words=40)

    if label is AffectLabel.BORED:
        # 对方敷衍、想收：不追问「怎么啦」、不硬拉话头
        return Empathy(EmpathyMode.NONE,
                       must_not=(PROBE, CHEER_UP, ADVICE), max_words=20)

    if label is AffectLabel.ASKING:
        # 可控且明确问了：给一条，不给是敷衍
        if affect.topic_controllable is False:
            return Empathy(EmpathyMode.LISTEN,
                           must_not=(ADVICE, CHEER_UP, PROBE), max_words=60)
        return Empathy(EmpathyMode.ANSWER, must_not=(PROBE,), max_words=120)

    if label is AffectLabel.LOW:
        # 低落：事情不可控给倾听，可控给一条克制的回应，都不许找积极面
        if affect.topic_controllable is True:
            return Empathy(EmpathyMode.COMFORT,
                           must_not=(CHEER_UP, PROBE), max_words=80)
        return Empathy(EmpathyMode.LISTEN,
                       must_not=(ADVICE, CHEER_UP, PROBE), max_words=60)

    if label is AffectLabel.ANGRY_AT_OTHER:
        # 生别人的气：不替对方说话、不劝冷静、不拱火（设计 6.3 禁则表）
        return Empathy(EmpathyMode.COMFORT,
                       must_not=(ADVICE, CHEER_UP, ESCALATE, BLAME), max_words=60)

    if label is AffectLabel.HIGH:
        return Empathy(EmpathyMode.NONE, must_not=(), max_words=120)

    return Empathy(EmpathyMode.NONE, must_not=(), max_words=None)
