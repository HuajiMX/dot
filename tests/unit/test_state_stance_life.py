"""state 折叠与对账、stance 滤镜、life_rules 三道检查单测。"""
from dataclasses import replace
from datetime import date, timedelta

from dot.contracts.enums import EvtKind, SessionStage
from dot.contracts.types import (
    AudienceFilter,
    Fact,
    GateConfig,
    LifeItem,
    RelationshipView,
    Stance,
    StanceView,
    StateConfig,
    default_settings,
)
from dot.domain import life_rules, stance
from dot.domain import state as state_mod
from dot.infra.service_state import StateService
from tests.fixtures.builders import T0, evt, state

SCFG = StateConfig()
GCFG = GateConfig()


def recv(seq: int, text: str = "在干嘛", *, ts=None) -> object:
    return evt(seq, EvtKind.RECV, payload={"text": text, "msg_ids": [f"m{seq}"]},
               ts=ts)


class TestProject:
    def test_recv_increments_count(self):
        base = state(peer_msg_count=0, silence_streak=0, stage=SessionStage.OPENING)
        out = state_mod.project(base, [recv(1, "在干嘛")], T0 + timedelta(seconds=1), SCFG)
        assert out.peer_msg_count == 1
        assert out.relationship.intimacy > 0

    def test_short_reply_builds_silence_streak(self):
        base = state(peer_msg_count=5, silence_streak=0)
        events = [recv(1, "嗯"), recv(2, "哦")]
        out = state_mod.project(base, events, T0 + timedelta(seconds=3), SCFG)
        assert out.silence_streak == 2

    def test_question_resets_streak(self):
        base = state(peer_msg_count=5, silence_streak=2)
        out = state_mod.project(base, [recv(1, "你今天忙吗？")],
                                T0 + timedelta(seconds=1), SCFG)
        assert out.silence_streak == 0

    def test_cooling_when_streak_reaches_threshold(self):
        base = state(peer_msg_count=10, silence_streak=0)
        events = [recv(1, "嗯"), recv(2, "哦")]
        out = state_mod.project(base, events, T0 + timedelta(seconds=3), SCFG, GCFG)
        assert out.stage is SessionStage.COOLING

    def test_sent_sets_last_bot_time(self):
        base = state()
        ts = T0 + timedelta(seconds=5)
        out = state_mod.project(base, [evt(1, EvtKind.SENT, payload={}, ts=ts)], ts, SCFG)
        assert out.last_bot_sent_at == ts
        assert out.stage is SessionStage.HOT

    def test_sent_raises_initiative(self):
        base = state(relationship=RelationshipView(0.5, 0.5, -0.5, 0))
        out = state_mod.project(base, [evt(1, EvtKind.SENT)], T0, SCFG)
        assert out.relationship.initiative > -0.5

    def test_state_event_writes_cold_rounds(self):
        # stage 由重算决定（evt 是唯一真源）；STATE 事件里能落的是数值字段
        base = state()
        e = evt(1, EvtKind.STATE, payload={"field": "cold_rounds", "from": 0,
                                           "to": 2, "cause": "offended"})
        out = state_mod.project(base, [e], T0, SCFG)
        assert out.relationship.cold_rounds == 2

    def test_stage_is_recomputed_not_taken_from_event(self):
        # 事件说 cooling，但实际 streak 与间隔都不满足 → 重算结果为准
        base = state(stage=SessionStage.HOT, silence_streak=0)
        e = evt(1, EvtKind.STATE, payload={"field": "stage", "from": "hot",
                                           "to": "cooling", "cause": "stale"})
        out = state_mod.project(base, [e], T0, SCFG, GCFG)
        assert out.stage is SessionStage.HOT

    def test_long_gap_ends_session(self):
        base = state(stage=SessionStage.HOT, last_bot_sent_at=T0)
        later = T0 + timedelta(hours=13)
        out = state_mod.project(base, [], later, SCFG, GCFG)
        assert out.stage is SessionStage.ENDED

    def test_decay_lowers_energy(self):
        base = state(energy=1.0)
        later = T0 + timedelta(hours=5)
        out = state_mod.project(base, [], later, SCFG)
        assert out.energy < 1.0
        assert out.energy > 0.1

    def test_energy_floor(self):
        base = state(energy=0.2)
        later = T0 + timedelta(hours=200)
        out = state_mod.project(base, [], later, SCFG)
        assert out.energy == 0.1

    def test_decay_monotonic_over_time(self):
        base = state(energy=1.0)
        a = state_mod.project(base, [], T0 + timedelta(hours=1), SCFG)
        b = state_mod.project(base, [], T0 + timedelta(hours=2), SCFG)
        assert b.energy < a.energy


class TestReconcile:
    def test_identical_is_clean(self):
        a = state()
        assert state_mod.drifted(a, a) == ()
        assert state_mod.max_delta(a, a) == 0.0

    def test_detects_energy_drift(self):
        a = state(energy=0.9)
        b = state(energy=0.5)
        assert "energy" in state_mod.drifted(a, b)
        assert state_mod.max_delta(a, b) == 0.4

    def test_tolerance_005(self):
        a = state(energy=0.90)
        b = state(energy=0.94)
        assert state_mod.drifted(a, b) == ()  # 容差内不算漂移

    def test_detects_stage_drift(self):
        a = state(stage=SessionStage.HOT)
        b = state(stage=SessionStage.ENDED)
        assert "stage" in state_mod.drifted(a, b)

    def test_initial_is_quiet(self):
        v = state_mod.initial(T0)
        assert v.stage is SessionStage.QUIET
        assert v.peer_msg_count == 0

    def test_initial_accepts_preset_relationship(self):
        """预设熟人：冷启动关系直接用传入值，不从 0/0.3 起步。"""
        rel = RelationshipView(intimacy=0.85, trust=0.9,
                               initiative=0.0, cold_rounds=0)
        v = state_mod.initial(T0, rel)
        assert v.stage is SessionStage.QUIET
        assert v.relationship.intimacy == 0.85
        assert v.relationship.trust == 0.9


class TestPresetLookup:
    """service_state 的预设关系命中逻辑（QQ 号包含匹配）。"""

    def _svc(self, presets: tuple) -> StateService:
        cfg = replace(default_settings(), preset_relationships=presets)
        return StateService(cache=None, evt_repo=None, clock=None, cfg=cfg)

    def test_matching_qq_gets_preset(self):
        svc = self._svc((("123456", 0.85, 0.9),))
        v = svc._initial_for("aiocqhttp:FriendChat:123456", T0)
        assert v.relationship.intimacy == 0.85
        assert v.relationship.trust == 0.9

    def test_stranger_keeps_default(self):
        svc = self._svc((("123456", 0.85, 0.9),))
        v = svc._initial_for("aiocqhttp:FriendChat:999999", T0)
        assert v.relationship.intimacy == 0.0
        assert v.relationship.trust == 0.3

    def test_no_presets_is_untouched_default(self):
        svc = self._svc(())
        v = svc._initial_for("aiocqhttp:FriendChat:123456", T0)
        assert v.relationship.intimacy == 0.0


class TestStance:
    def _view(self) -> StanceView:
        return StanceView(stances={
            "换工作": Stance("换工作", "该谨慎，别裸辞", 0.8),
            "猫": Stance("猫", "喜欢", 0.4),
        })

    def test_close_friend_gets_direct_instruction(self):
        e = stance.express(self._view(), AudienceFilter("wx:u1", 0.8, 0.2))
        assert "直说" in e.instruction
        assert "换工作" in e.instruction
        assert e.allow_deny is False

    def test_stranger_softens(self):
        e = stance.express(self._view(), AudienceFilter("wx:u2", 0.2, 0.8))
        assert "软着说" in e.instruction
        assert e.allow_deny is True

    def test_high_face_saving_withholds_strong_topics(self):
        e = stance.express(self._view(), AudienceFilter("wx:u2", 0.2, 0.8))
        assert "换工作" in e.topics_withheld

    def test_weak_stance_not_written(self):
        e = stance.express(self._view(), AudienceFilter("wx:u9", 0.3, 0.3))
        assert "猫" not in e.instruction

    def test_no_stance(self):
        e = stance.express(StanceView(stances={}),
                           AudienceFilter("wx:u1", 0.5, 0.5))
        assert "顺着对方" in e.instruction


class TestLifeRules:
    def _item(self, content: str, entities=("张三",), day=None) -> LifeItem:
        return LifeItem(day=day or date(2026, 11, 11), content=content,
                        entities=tuple(entities), arc_id=None, source="template")

    def test_entity_gap_violation(self):
        item = self._item("张三今天加班到十点")
        seen = {"张三": date(2026, 11, 8)}  # 3 天前
        v = life_rules.check_entity_gap(item, seen)
        assert v is not None and v.code == "entity_gap"

    def test_entity_gap_ok_after_seven_days(self):
        item = self._item("张三今天加班到十点")
        seen = {"张三": date(2026, 11, 1)}  # 10 天前
        assert life_rules.check_entity_gap(item, seen) is None

    def test_entity_gap_ignores_unknown_entity(self):
        item = self._item("李四来串门", entities=("李四",))
        assert life_rules.check_entity_gap(item, {"张三": date(2026, 11, 10)}) is None

    def test_graph_self_conflict(self):
        facts = [Fact("张三", "职业", "程序员"), Fact("张三", "职业", "厨师")]
        v = life_rules.check_hard_conflict(self._item("张三今天上班"), facts)
        assert v is not None and v.code == "conflict"

    def test_reversal_words_conflict(self):
        facts = [Fact("张三", "职业", "程序员")]
        v = life_rules.check_hard_conflict(self._item("张三不再当程序员了"), facts)
        assert v is not None and "改写硬事实" in v.detail

    def test_consistent_item_passes(self):
        facts = [Fact("张三", "职业", "程序员")]
        assert life_rules.check_hard_conflict(self._item("张三今天又加班"), facts) is None

    def test_duplicate_threshold(self):
        assert life_rules.is_duplicate(0.95) is True
        assert life_rules.is_duplicate(0.5) is False

    def test_accept_order(self):
        facts = [Fact("张三", "职业", "程序员")]
        item = self._item("张三不再当程序员了")
        v = life_rules.accept(item, facts, {}, max_sim=0.1)
        assert v is not None and v.code == "conflict"
        assert life_rules.accept(self._item("张三今天又加班"), facts, {}, 0.1) is None
        assert life_rules.accept(self._item("张三今天又加班"), facts, {}, 0.99).code == "duplicate"
