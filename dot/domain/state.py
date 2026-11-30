"""状态折叠与衰减（纯计算，设计第 2 章、架构 14.5）。

事件驱动 + 读时惰性衰减：不跑定时器，读状态时按时间差补衰减。
``project`` 是重算路径（缓存 miss、每日对账），缓存命中时走增量。

stage 只在跨过边界时变化，且变化会作为 STATE 事件落库（pipeline 负责写）。
"""
from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta

from dot.contracts.enums import EvtKind, SessionStage
from dot.contracts.types import EvtRow, GateConfig, RelationshipView, StateConfig, StateView

# 会话阶段判定阈值（设计 3.4）
QUIET_GAP = timedelta(hours=6)
ENDED_GAP = timedelta(hours=12)
OPENING_MSGS = 3

# 关系演化步长（设计 7：三个数各有升降路径；第一版最小版）
INTIMACY_STEP = 0.01
TRUST_STEP = 0.005
INITIATIVE_STEP = 0.05

EPS = 0.05  # 对账容差（设计 2 章：情绪值跳变 ≤ 0.05）


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def decay(view: StateView, now: datetime, cfg: StateConfig) -> StateView:
    """惰性衰减：社交电量按小时线性下降，下限 0.1。"""
    hours = max((now - view.updated_at).total_seconds() / 3600.0, 0.0)
    if hours <= 0:
        return view
    energy = _clamp(view.energy - cfg.energy_decay_per_hour * hours, 0.1, 1.0)
    return StateView(
        stage=view.stage, energy=energy, mood=view.mood,
        relationship=view.relationship,
        peer_msg_count=view.peer_msg_count,
        silence_streak=view.silence_streak,
        last_bot_sent_at=view.last_bot_sent_at,
        updated_at=now,
    )


def project(last: StateView, events: Sequence[EvtRow], now: datetime,
            cfg: StateConfig, gate_cfg: GateConfig | None = None) -> StateView:
    """从基准状态折叠一串事件，得到当前状态。

    ``events`` 必须按 seq_aud 升序、且时间不晚于 now。基准状态一般是
    ``last``（缓存里的旧值）或初始状态（缓存清空后的重算）。
    """
    gcfg = gate_cfg or GateConfig()
    view = decay(last, events[0].ts if events else now, cfg)

    for e in events:
        view = _apply(view, e, cfg, gcfg)

    view = decay(view, now, cfg)
    return _stage_of(view, now, view.last_bot_sent_at, gcfg)


def _apply(view: StateView, e: EvtRow, cfg: StateConfig,
           gcfg: GateConfig) -> StateView:
    kind = e.kind
    if kind is EvtKind.RECV:
        text = str(e.payload.get("text", ""))
        short = len(text) <= gcfg.short_reply_len
        asks = any(ch in text for ch in ("?", "？"))
        streak = view.silence_streak + 1 if (short and not asks) else 0
        rel = view.relationship
        new_rel = RelationshipView(
            intimacy=_clamp(rel.intimacy + INTIMACY_STEP, 0.0, 1.0),
            trust=rel.trust,
            initiative=_clamp(rel.initiative - INITIATIVE_STEP, -1.0, 1.0),
            cold_rounds=max(rel.cold_rounds - 1, 0),
        )
        count = view.peer_msg_count + max(len(e.payload.get("msg_ids", []) or [1]), 1)
        return StateView(
            stage=view.stage, energy=view.energy, mood=view.mood,
            relationship=new_rel, peer_msg_count=count,
            silence_streak=streak,
            last_bot_sent_at=view.last_bot_sent_at, updated_at=e.ts,
        )

    if kind is EvtKind.SENT:
        rel = view.relationship
        new_rel = RelationshipView(
            intimacy=rel.intimacy, trust=rel.trust,
            initiative=_clamp(rel.initiative + INITIATIVE_STEP, -1.0, 1.0),
            cold_rounds=rel.cold_rounds,
        )
        return StateView(
            stage=SessionStage.HOT, energy=view.energy, mood=view.mood,
            relationship=new_rel, peer_msg_count=view.peer_msg_count,
            silence_streak=view.silence_streak,
            last_bot_sent_at=e.ts, updated_at=e.ts,
        )

    if kind is EvtKind.STATE:
        # 离散跳变：payload {field, from, to, cause}
        field = str(e.payload.get("field", ""))
        to = e.payload.get("to")
        if field == "stage" and isinstance(to, str):
            try:
                stage = SessionStage(to)
            except ValueError:
                return view
            return StateView(
                stage=stage, energy=view.energy, mood=view.mood,
                relationship=view.relationship, peer_msg_count=view.peer_msg_count,
                silence_streak=view.silence_streak,
                last_bot_sent_at=view.last_bot_sent_at, updated_at=e.ts)
        if field == "cold_rounds" and isinstance(to, int):
            r = view.relationship
            return StateView(
                stage=view.stage, energy=view.energy, mood=view.mood,
                relationship=RelationshipView(r.intimacy, r.trust, r.initiative, to),
                peer_msg_count=view.peer_msg_count,
                silence_streak=view.silence_streak,
                last_bot_sent_at=view.last_bot_sent_at, updated_at=e.ts)
        return view

    if kind is EvtKind.DECISION:
        # 沉默决策不改数值，只说明这一轮没接话
        return StateView(
            stage=view.stage, energy=view.energy, mood=view.mood,
            relationship=view.relationship, peer_msg_count=view.peer_msg_count,
            silence_streak=view.silence_streak,
            last_bot_sent_at=view.last_bot_sent_at, updated_at=e.ts)

    return view


def _stage_of(view: StateView, now: datetime, last_activity: datetime | None,
              gcfg: GateConfig) -> StateView:
    """按沉默时长与轮数推进会话阶段（设计 3.4）。"""
    gap = now - last_activity if last_activity else None
    streak_cooling = view.silence_streak >= gcfg.cooling_after_rounds

    if streak_cooling and view.peer_msg_count >= OPENING_MSGS:
        stage = SessionStage.COOLING
    elif gap is not None and gap >= ENDED_GAP:
        stage = SessionStage.ENDED
    elif gap is not None and gap >= QUIET_GAP:
        stage = SessionStage.QUIET
    elif view.peer_msg_count <= OPENING_MSGS:
        stage = SessionStage.OPENING
    else:
        stage = SessionStage.HOT

    if stage is view.stage:
        return view
    return StateView(
        stage=stage, energy=view.energy, mood=view.mood,
        relationship=view.relationship, peer_msg_count=view.peer_msg_count,
        silence_streak=view.silence_streak,
        last_bot_sent_at=view.last_bot_sent_at, updated_at=view.updated_at)


def initial(now: datetime,
            relationship: RelationshipView | None = None) -> StateView:
    """冷启动状态：关系从零起步；``relationship`` 传入预设关系（熟人直启）。"""
    rel = relationship or RelationshipView(intimacy=0.0, trust=0.3,
                                           initiative=0.0, cold_rounds=0)
    return StateView(
        stage=SessionStage.QUIET, energy=1.0, mood=0.0,
        relationship=rel,
        peer_msg_count=0, silence_streak=0,
        last_bot_sent_at=None, updated_at=now)


def drifted(a: StateView, b: StateView, eps: float = EPS) -> tuple[str, ...]:
    """对账：列出两个状态不一致的字段名（容差 eps）。"""
    out = []
    if a.stage is not b.stage:
        out.append("stage")
    if abs(a.energy - b.energy) > eps:
        out.append("energy")
    if abs(a.mood - b.mood) > eps:
        out.append("mood")
    if a.peer_msg_count != b.peer_msg_count:
        out.append("peer_msg_count")
    if a.silence_streak != b.silence_streak:
        out.append("silence_streak")
    r1, r2 = a.relationship, b.relationship
    if abs(r1.intimacy - r2.intimacy) > eps or abs(r1.trust - r2.trust) > eps \
            or abs(r1.initiative - r2.initiative) > eps:
        out.append("relationship")
    return tuple(out)


def max_delta(a: StateView, b: StateView) -> float:
    """对账：最大数值偏差。"""
    vals = [abs(a.energy - b.energy), abs(a.mood - b.mood),
            abs(a.relationship.intimacy - b.relationship.intimacy),
            abs(a.relationship.trust - b.relationship.trust),
            abs(a.relationship.initiative - b.relationship.initiative)]
    return max(vals) if vals else 0.0


def mark_cold(view: StateView, rounds: int = 1) -> StateView:
    """被冒犯当轮冷淡（设计 7 最小版）：写 cold_rounds。"""
    r = view.relationship
    return StateView(
        stage=view.stage, energy=view.energy, mood=view.mood,
        relationship=RelationshipView(r.intimacy, r.trust, r.initiative,
                                      max(r.cold_rounds, rounds)),
        peer_msg_count=view.peer_msg_count,
        silence_streak=view.silence_streak,
        last_bot_sent_at=view.last_bot_sent_at,
        updated_at=view.updated_at)
