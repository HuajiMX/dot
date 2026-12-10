"""测试构造器：统一造 Turn / StateView / PersonaProfile 等，避免每个测试重复。"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from dot.contracts.enums import AffectLabel, EvtKind, PlanStatus, SessionStage, Tier, TurnKind
from dot.contracts.types import (
    BehaviorHints,
    DialogueLine,
    EvtRow,
    Expression,
    InboundMsg,
    Instruction,
    MemoryHit,
    PersonaProfile,
    PromptInput,
    RelationshipView,
    StateView,
    StoredPlan,
    StyleProfile,
    Turn,
    UserAffect,
)

UTC = timezone.utc
T0 = datetime(2026, 11, 11, 20, 0, tzinfo=UTC)


def turn(text: str = "在干嘛呢", *, ts: datetime | None = None,
         aud: str = "wx:u1", agent: str = "wx:me",
         anchor: str = "m1", msg_ids: tuple[str, ...] | None = None,
         is_voice: bool = False, is_group: bool = False,
         is_at: bool = False,
         speakers: tuple[str, ...] = ()) -> Turn:
    t = ts or T0
    return Turn(agent_id=agent, aud_id=aud, anchor_msg_id=anchor,
                msg_ids=msg_ids or (anchor,), ts=t, text=text,
                is_voice=is_voice, seq_from=1, seq_to=1,
                is_group=is_group, is_at=is_at, speakers=speakers)


def style(**kw: object) -> StyleProfile:
    base: dict[str, object] = dict(
        formality=0.4, humor=0.6, verbosity=0.5, fragment_ratio=0.4,
        emoji_rate=0.3, net_slang=0.5, directness=0.6, warmth=0.7,
        verbal_tics=(), omit_final_period=True, max_reply_chars=200)
    base.update(kw)
    return StyleProfile(**base)  # type: ignore[arg-type]


def persona(**kw: object) -> PersonaProfile:
    base: dict[str, object] = dict(
        version=1, name="小林", background=("在杭州做设计", "养了只猫叫豆豆"),
        hard_facts=("职业是设计师", "住在杭州"), unfamiliar=("股票",),
        rules=("句子短", "不用书面语"), style=style(),
        packed="小林，杭州设计师")
    base.update(kw)
    return PersonaProfile(**base)  # type: ignore[arg-type]


def state(**kw: object) -> StateView:
    base: dict[str, object] = dict(
        stage=SessionStage.HOT, energy=0.8, mood=0.0,
        relationship=RelationshipView(0.5, 0.5, 0.0, 0),
        peer_msg_count=10, silence_streak=0,
        last_bot_sent_at=None, updated_at=T0)
    base.update(kw)
    return StateView(**base)  # type: ignore[arg-type]


def rel(**kw: object) -> RelationshipView:
    base: dict[str, object] = dict(intimacy=0.5, trust=0.5,
                                   initiative=0.0, cold_rounds=0)
    base.update(kw)
    return RelationshipView(**base)  # type: ignore[arg-type]


def evt(seq: int, kind: EvtKind, *, payload: dict | None = None,
        ts: datetime | None = None, retracted: bool = False) -> EvtRow:
    t = ts or T0 + timedelta(seconds=seq)
    return EvtRow(agent_id="wx:me", aud_id="wx:u1", seq_aud=seq, ts=t,
                  day_local=t.date(), kind=kind, payload=payload or {},
                  idem_key=f"k{seq}", visibility="private", immutable=False,
                  retracted=retracted)


def hit(mid: int = 1, content: str = "换工作了", *, score: float = 0.8,
        tier: Tier | None = None, ts: datetime | None = None) -> MemoryHit:
    return MemoryHit(id=mid, content=content, ts=ts or T0,
                     score=score, tier=tier or Tier.ASSERT,
                     source_aud="wx:u1", immutable=False)


def prompt_input(**kw: object) -> PromptInput:
    base: dict[str, object] = dict(
        profile=persona(), expression=Expression("看着说", True, ()),
        relationship=RelationshipView(0.5, 0.5, 0.0, 0),
        behavior=BehaviorHints(60, 1, True, None),
        hits=(hit(),), recent=(DialogueLine("对方", "在干嘛呢"),),
        instruction=Instruction("自然接话", (), (), ()),
        packed_profile="小林")
    base.update(kw)
    return PromptInput(**base)  # type: ignore[arg-type]


def inbound(text: str = "在干嘛呢", *, mid: str = "m1",
            ts: datetime | None = None, aud: str = "wx:u1") -> InboundMsg:
    return InboundMsg(agent_id="wx:me", aud_id=aud, message_id=mid,
                      sender_id="u1", ts=ts or T0, text=text)


def plan(pid: int = 1, *, aud: str = "wx:u1", kind: TurnKind = TurnKind.NORMAL,
         status: PlanStatus = PlanStatus.PENDING, base_ms: int = 5000,
         fire_at: datetime | None = None, anchor: str = "m1") -> StoredPlan:
    return StoredPlan(id=pid, agent_id="wx:me", aud_id=aud, anchor_msg_id=anchor,
                      kind=kind, base_ms=base_ms, fire_at=fire_at or T0,
                      status=status, created_at=T0, updated_at=T0)


def affect(label: AffectLabel = AffectLabel.NEUTRAL, *, intensity: float = 0.5,
           confidence: float = 0.8,
           controllable: bool | None = None) -> UserAffect:
    return UserAffect(label=label, intensity=intensity,
                      confidence=confidence, topic_controllable=controllable)
