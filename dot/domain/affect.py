"""读用户情绪：规则层（设计 6.2，规格 5 章 affect）。

覆盖约 80% 场景，1 毫秒内。拿不准（confidence < 0.5）由 pipeline 投后台
补判，结果只影响下一轮（架构 6.1）。

五条规则照设计 6.2：
    长度骤降 + 只回「嗯/哦/行」   → BORED
    感叹号、重复、短句连发         → HIGH
    省略号、深夜突然发长文         → LOW
    明确的求建议句式               → ASKING
    点名 bot 并带指责              → ANGRY_AT_BOT
另加「生别人的气」一条：抱怨第三方，用于共情禁则的「替对方说话」。
"""
from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

from dot.contracts.enums import AffectLabel
from dot.contracts.types import Turn, UserAffect

# 敷衍类短回复
BRUSH_OFF = ("嗯", "哦", "行", "好", "嗯嗯", "哦哦", "好吧", "行吧", "随便")

# 求建议句式
ADVICE_SEEKING = (
    "怎么办", "该不该", "要不要", "你觉得", "你说我", "该选", "怎么处理",
    "有什么建议", "咋办", "怎么搞",
)

# 冲 bot 来的指责
BLAME_BOT = ("你根本", "你总是", "你怎么这样", "你什么意思", "你敷衍",
             "你是不是机器人", "你骗我", "不想跟你说了")

# 生别人的气
ANGRY_AT_OTHER = ("我妈", "我爸", "我同事", "我领导", "我老板", "他居然",
                   "她居然", "他凭什么", "她凭什么", "气死我了")

# 深夜
NIGHT_HOURS = range(0, 6)

# 可控 / 不可控判定词（设计 6.3：判据是事情可不可控）
UNCONTROLLABLE = ("被裁", "裁员", "去世", "走了", "生病", "住院", "癌",
                   "分手", "离婚", "出轨", "车祸", "欠债", "被骗")
CONTROLLABLE = ("面试", "考试", "加班", "减肥", "健身", "学车", "考证",
                 "跳槽", "搬家", "装修", "存钱")

# 语音轮次降权（规格 5 章 affect：语音转写质量差，误读概率高）
VOICE_PENALTY = 0.7


def _label(label: AffectLabel, intensity: float, confidence: float,
           controllable: bool | None) -> UserAffect:
    return UserAffect(label=label, intensity=intensity,
                      confidence=confidence, topic_controllable=controllable)


def read(turn: Turn, recent: Sequence[Turn], now: datetime) -> UserAffect:
    """规则层读情绪。recent 是最近若干话轮（不含本轮），用于「长度骤降」。"""
    text = turn.text.strip()
    if not text:
        return _label(AffectLabel.NEUTRAL, 0.0, 0.3, None)

    penalty = VOICE_PENALTY if turn.is_voice else 1.0
    controllable = topic_controllable(text)

    # 1 冲 bot 来的：优先级最高，共情禁则完全不同
    if any(w in text for w in BLAME_BOT):
        return _label(AffectLabel.ANGRY_AT_BOT, 0.8 * penalty, 0.85 * penalty, controllable)

    # 2 敷衍或想收：短回复且与上轮比长度骤降（不足上一轮 30%）
    if text in BRUSH_OFF or (
            len(text) <= 3 and recent and len(recent[-1].text) >= 8):
        return _label(AffectLabel.BORED, 0.6 * penalty, 0.8 * penalty, controllable)

    # 3 求助：明确句式
    if any(w in text for w in ADVICE_SEEKING):
        return _label(AffectLabel.ASKING, 0.7 * penalty, 0.8 * penalty, controllable)

    # 4 低落：省略号，或深夜突然长文
    night_long = now.hour in NIGHT_HOURS and len(text) >= 80
    if "..." in text or "……" in text or night_long:
        return _label(AffectLabel.LOW, 0.7 * penalty, 0.7 * penalty, controllable)

    # 5 高涨：感叹号多于一个，或重复字符，或短句连发
    burst = len(recent) >= 2 and all(len(t.text) <= 6 for t in recent[-2:])
    if text.count("!") + text.count("！") >= 2 or _repeated(text) or burst:
        return _label(AffectLabel.HIGH, 0.6 * penalty, 0.65 * penalty, controllable)

    # 6 生别人的气
    if any(w in text for w in ANGRY_AT_OTHER) and (
            "气" in text or "烦" in text or "过分" in text):
        return _label(AffectLabel.ANGRY_AT_OTHER, 0.7 * penalty, 0.7 * penalty, controllable)

    # 7 弱信号：出现不可控词但无其他特征，按低落低置信处理（触发补判）
    if controllable is False:
        return _label(AffectLabel.LOW, 0.5 * penalty, 0.45 * penalty, False)

    return _label(AffectLabel.NEUTRAL, 0.2, 0.5, controllable)


def _repeated(text: str) -> bool:
    """重复字符：同一字符连续出现 3 次以上，或整句重复一遍。"""
    if any(text[i] == text[i + 1] == text[i + 2] for i in range(len(text) - 2)):
        return True
    half = len(text) // 2
    return len(text) >= 4 and text[:half] == text[half:]


def topic_controllable(text: str) -> bool | None:
    """事情可不可控：None 表示规则判不出，按不可控处理（设计 6.3）。"""
    if any(w in text for w in UNCONTROLLABLE):
        return False
    if any(w in text for w in CONTROLLABLE):
        return True
    return None
