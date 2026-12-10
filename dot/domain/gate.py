"""门控：回不回、轮次类型、理由（架构 5.1，规格 5 章 gate）。

私聊第一版两条门控（规格 5 章）：
1. 会话阶段为「结束」且对方没开新话题 → DEFER（等对方开新话题）；
2. 其余一律 REPLY（延迟由 delay.attach 决定）。

潜水观察期在私聊只收紧风格、不阻断回复（架构 14.1），``dive_silent``
默认 False，留给群聊阶段。危机分流在 pipeline 上游，不在这里判断。
"""
from __future__ import annotations

import random
from datetime import datetime, timedelta

from dot.contracts.enums import Action, SessionStage, TurnKind
from dot.contracts.types import Decision, GateConfig, PersonaProfile, StateView, Turn

# 情感/冲突词表：命中即按情感轮次走高档模型
EMOTIONAL_WORDS = (
    "难受", "难过", "烦死", "好烦", "崩溃", "生气", "讨厌", "吵架", "分手",
    "离职", "被裁", "失业", "哭", "委屈", "焦虑", "失眠", "压力大", "撑不住",
    "无语", "恶心", "心累", "绝望", "孤独", "想不通",
)

# 「开新话题」的最低长度：太短的接续词在结束阶段不回
NEW_TOPIC_MIN_LEN = 6


def classify(turn: Turn, cfg: GateConfig) -> TurnKind:
    """轮次类型：情感词优先，其次短句闲聊，其余正常对话。"""
    text = turn.text
    if any(w in text for w in EMOTIONAL_WORDS):
        return TurnKind.EMOTIONAL
    if len(text) <= cfg.short_reply_len and not _has_question(text):
        return TurnKind.CHITCHAT
    return TurnKind.NORMAL


def opens_new_topic(text: str) -> bool:
    """结束阶段判定：够长或带疑问，算对方重新开了话头。"""
    t = text.strip()
    if len(t) >= NEW_TOPIC_MIN_LEN:
        return True
    return _has_question(t)


def _has_question(text: str) -> bool:
    return any(ch in text for ch in ("?", "？")) or text.endswith(
        ("吗", "呢", "么", "吧", "呗"))


def decide(turn: Turn, state: StateView, profile: PersonaProfile,
           cfg: GateConfig, now: datetime,
           rng: random.Random | None = None) -> Decision:
    """返回 REPLY / SILENT / DEFER 与理由。

    群聊判定（v1，见 GateConfig 注释）：@ 必回；其余按概率插嘴——
    自己刚发言过（``last_bot_sent_at`` 在窗口内）用高概率，否则低概率。
    ``rng`` 由调用方注入（装配层的确定性随机源），测试传可控值。
    """
    kind = classify(turn, cfg)

    if turn.is_group:
        return _decide_group(turn, state, kind, cfg, now, rng)

    _ = (profile, now)  # 签名占位：群聊阶段按人设与作息改判，当前不需要

    # 潜水静默：仅群聊阶段会打开，私聊配置恒 False（架构 14.1）
    if cfg.dive_silent and state.peer_msg_count < cfg.dive_observe_msgs:
        return Decision(Action.SILENT, kind, "dive_silent")

    # 会话已结束：对方只是收尾式短句，不回；否则当作新话头正常回
    if state.stage is SessionStage.ENDED and not opens_new_topic(turn.text):
        return Decision(Action.DEFER, kind, "ended_no_new_topic")

    return Decision(Action.REPLY, kind, _reason_of(kind))


def _decide_group(turn: Turn, state: StateView, kind: TurnKind,
                  cfg: GateConfig, now: datetime,
                  rng: random.Random | None) -> Decision:
    """群聊三分支：@ 必回 → 刚发言过高概率 → 平时低概率。"""
    if turn.is_at:
        return Decision(Action.REPLY, kind, "group_at")

    # D2：随机源必须由调用方注入；缺失时按「永不插嘴」处理（fail-safe 静默）
    roll = rng.random() if rng is not None else 1.0

    followup = (state.last_bot_sent_at is not None
                and now - state.last_bot_sent_at
                <= timedelta(seconds=cfg.group_followup_window_s))
    if followup and roll < cfg.group_followup_rate:
        return Decision(Action.REPLY, kind, "group_followup")
    if not followup and roll < cfg.group_interject_rate:
        return Decision(Action.REPLY, kind, "group_interject")
    return Decision(Action.SILENT, kind,
                    "group_followup_roll" if followup else "group_idle_roll")


def _reason_of(kind: TurnKind) -> str:
    if kind is TurnKind.EMOTIONAL:
        return "emotional_turn"
    if kind is TurnKind.CHITCHAT:
        return "chitchat_turn"
    return "normal_turn"
