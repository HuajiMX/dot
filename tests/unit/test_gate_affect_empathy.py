"""gate / affect / empathy 单测。"""

from dot.contracts.enums import Action, AffectLabel, EmpathyMode, SessionStage, TurnKind
from dot.contracts.types import GateConfig, RelationshipView
from dot.domain import affect as affect_mod
from dot.domain import empathy as empathy_mod
from dot.domain import gate
from tests.fixtures.builders import T0, affect, persona, state, turn

CFG = GateConfig()


class TestGateClassify:
    def test_emotional_word_wins(self):
        assert gate.classify(turn("今天被裁员了，好崩溃"), CFG) is TurnKind.EMOTIONAL

    def test_short_statement_is_chitchat(self):
        assert gate.classify(turn("哈哈"), CFG) is TurnKind.CHITCHAT

    def test_short_question_is_not_chitchat(self):
        assert gate.classify(turn("在吗？"), CFG) is TurnKind.NORMAL

    def test_long_text_is_normal(self):
        assert gate.classify(turn("今天下午开完会又被拉去改方案"), CFG) is TurnKind.NORMAL


class TestGateDecide:
    def test_default_reply(self):
        d = gate.decide(turn("今天下午开完会又被拉去改方案"), state(), persona(), CFG, T0)
        assert d.action is Action.REPLY
        assert d.reason == "normal_turn"
        assert d.delay is None  # 延迟由 delay.attach 挂

    def test_ended_with_short_filler_defers(self):
        st = state(stage=SessionStage.ENDED)
        d = gate.decide(turn("嗯"), st, persona(), CFG, T0)
        assert d.action is Action.DEFER
        assert d.reason == "ended_no_new_topic"

    def test_ended_with_new_topic_replies(self):
        st = state(stage=SessionStage.ENDED)
        d = gate.decide(turn("对了你上次说的那家店叫什么"), st, persona(), CFG, T0)
        assert d.action is Action.REPLY

    def test_dive_silent_only_when_configured(self):
        st = state(peer_msg_count=2)
        cfg = GateConfig(dive_silent=True, dive_observe_msgs=30)
        d = gate.decide(turn("在吗"), st, persona(), cfg, T0)
        assert d.action is Action.SILENT
        assert d.reason == "dive_silent"

    def test_dive_silent_off_in_private(self):
        st = state(peer_msg_count=2)
        d = gate.decide(turn("在吗"), st, persona(), CFG, T0)
        assert d.action is Action.REPLY


class TestGateGroup:
    """群聊三分支（v1）：@ 必回 → 刚发言过高概率 → 平时低概率。"""

    def _decide(self, *, is_at: bool = False, last_sent: object = None,
                roll: float = 0.5, cfg: GateConfig = CFG):
        class _Rng:
            def __init__(self, v: float) -> None:
                self.v = v

            def random(self) -> float:
                return self.v

        st = state(last_bot_sent_at=last_sent)  # type: ignore[arg-type]
        t = turn("今天食堂好难吃", is_group=True, is_at=is_at)
        return gate.decide(t, st, persona(), cfg, T0, rng=_Rng(roll))  # type: ignore[arg-type]

    def test_at_always_replies(self):
        d = self._decide(is_at=True, roll=0.99)
        assert d.action is Action.REPLY
        assert d.reason == "group_at"

    def test_followup_window_uses_high_rate(self):
        from datetime import timedelta
        recent = T0 - timedelta(seconds=60)  # 窗口 300s 内
        assert self._decide(last_sent=recent, roll=0.40).action is Action.REPLY
        assert self._decide(last_sent=recent, roll=0.60).action is Action.SILENT

    def test_idle_uses_low_rate(self):
        # 未发言过：0.06 概率，0.5 的骰子不中
        assert self._decide(roll=0.5).action is Action.SILENT
        assert self._decide(roll=0.01).action is Action.REPLY
        assert self._decide(roll=0.01).reason == "group_interject"

    def test_followup_expired_back_to_low_rate(self):
        from datetime import timedelta
        stale = T0 - timedelta(seconds=600)  # 超出窗口
        assert self._decide(last_sent=stale, roll=0.4).action is Action.SILENT

    def test_custom_rates_respected(self):
        from datetime import timedelta
        cfg = GateConfig(group_interject_rate=0.8, group_followup_rate=0.1)
        recent = T0 - timedelta(seconds=10)
        assert self._decide(roll=0.7, cfg=cfg).action is Action.REPLY
        assert self._decide(last_sent=recent, roll=0.2,
                            cfg=cfg).action is Action.SILENT


class TestAffect:
    def test_bored_on_brush_off_after_long_turn(self):
        a = affect_mod.read(turn("嗯"), [turn("我今天跟你说个事，特别长的一段话")], T0)
        assert a.label is AffectLabel.BORED

    def test_high_on_exclamations(self):
        a = affect_mod.read(turn("太好了！！"), [], T0)
        assert a.label is AffectLabel.HIGH

    def test_low_on_ellipsis(self):
        a = affect_mod.read(turn("算了……"), [], T0)
        assert a.label is AffectLabel.LOW

    def test_low_on_late_night_long_text(self):
        night = T0.replace(hour=2)
        a = affect_mod.read(turn("不知道" * 50, ts=night), [], night)
        assert a.label is AffectLabel.LOW

    def test_asking(self):
        a = affect_mod.read(turn("你说我该不该换工作"), [], T0)
        assert a.label is AffectLabel.ASKING

    def test_angry_at_bot_beats_everything(self):
        a = affect_mod.read(turn("你根本不听我说话！"), [], T0)
        assert a.label is AffectLabel.ANGRY_AT_BOT

    def test_angry_at_other(self):
        a = affect_mod.read(turn("我同事居然把我方案改了，气死我了"), [], T0)
        assert a.label is AffectLabel.ANGRY_AT_OTHER

    def test_uncontrollable_topic_marked(self):
        a = affect_mod.read(turn("公司今天宣布裁员，我被裁了"), [], T0)
        assert a.label is AffectLabel.LOW
        assert a.topic_controllable is False

    def test_controllable_topic_marked(self):
        a = affect_mod.read(turn("明天有个面试，你觉得我该准备什么"), [], T0)
        assert a.topic_controllable is True

    def test_voice_penalty_lowers_confidence(self):
        a1 = affect_mod.read(turn("哈哈！！"), [], T0)
        a2 = affect_mod.read(turn("哈哈！！", is_voice=True), [], T0)
        assert a2.confidence < a1.confidence

    def test_neutral_fallback(self):
        a = affect_mod.read(turn("今天下午三点开会"), [], T0)
        assert a.label is AffectLabel.NEUTRAL


class TestEmpathy:
    def test_low_uncontrollable_listens_no_advice(self):
        e = empathy_mod.decide(affect(AffectLabel.LOW, controllable=False), state())
        assert e.mode is EmpathyMode.LISTEN
        assert "advice" in e.must_not
        assert "cheer_up" in e.must_not

    def test_low_controllable_comfort(self):
        e = empathy_mod.decide(affect(AffectLabel.LOW, controllable=True), state())
        assert e.mode is EmpathyMode.COMFORT
        assert "advice" not in e.must_not  # 可控可给一条

    def test_asking_gets_answer(self):
        e = empathy_mod.decide(affect(AffectLabel.ASKING, controllable=True), state())
        assert e.mode is EmpathyMode.ANSWER
        assert "probe" in e.must_not

    def test_bored_no_probe(self):
        e = empathy_mod.decide(affect(AffectLabel.BORED), state())
        assert e.mode is EmpathyMode.NONE
        assert "probe" in e.must_not

    def test_angry_at_bot_no_defend(self):
        e = empathy_mod.decide(affect(AffectLabel.ANGRY_AT_BOT), state())
        assert e.mode is EmpathyMode.BOUNDARY
        assert "defend" in e.must_not and "escalate" in e.must_not

    def test_angry_at_other_no_escalate(self):
        e = empathy_mod.decide(affect(AffectLabel.ANGRY_AT_OTHER), state())
        assert "escalate" in e.must_not
        assert "blame" in e.must_not

    def test_cold_rounds_shrink_reply(self):
        st = state(relationship=RelationshipView(0.5, 0.5, 0.0, 1))
        e = empathy_mod.decide(affect(AffectLabel.NEUTRAL), st)
        assert e.mode is EmpathyMode.BOUNDARY
        assert e.max_words == empathy_mod.COLD_MAX_WORDS

    def test_high_no_bans(self):
        e = empathy_mod.decide(affect(AffectLabel.HIGH), state())
        assert e.must_not == ()


class TestTopicControllable:
    def test_unknown_is_none(self):
        assert affect_mod.topic_controllable("今天天气不错") is None

    def test_uncontrollable_word(self):
        assert affect_mod.topic_controllable("我妈住院了") is False

    def test_controllable_word(self):
        assert affect_mod.topic_controllable("下个月要考试") is True
