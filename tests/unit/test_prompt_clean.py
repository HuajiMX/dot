"""prompt 七段组装与裁剪、clean 清洗与分段单测。"""
import pytest

from dot.contracts.enums import EmpathyMode, Tier
from dot.contracts.types import (
    DialogueLine,
    Draft,
    Empathy,
    Expression,
    SplitConfig,
)
from dot.domain import clean as clean_mod
from dot.domain import prompt as prompt_mod
from tests.fixtures.builders import T0, affect, hit, prompt_input, state, style, turn


class CharCounter:
    """固定口径的 token 计数器：1 字 = 1 token，便于断言预算行为。"""

    def count(self, text: str, model_id: str) -> int:
        return len(text)


COUNTER = CharCounter()


class TestPromptStructure:
    def test_seven_parts_in_order(self):
        pack = prompt_mod.build(prompt_input(), 8000, COUNTER, now=T0)
        assert [p.idx for p in pack.parts] == [1, 2, 3, 4, 5, 6, 7]
        assert pack.parts[0].name == "平台与安全规则"
        assert pack.parts[6].name == "本轮指令与示例"

    def test_platform_never_mentions_mood(self):
        pack = prompt_mod.build(prompt_input(), 8000, COUNTER, now=T0)
        text = pack.parts[0].text
        assert "不承认自己是 AI" in text
        assert "心情" not in text

    def test_memory_has_tier_words(self):
        hits = (hit(1, "换工作了", tier=Tier.ASSERT),
                hit(2, "好像提过猫", tier=Tier.VAGUE, score=0.5))
        pack = prompt_mod.build(prompt_input(hits=hits), 8000, COUNTER, now=T0)
        mem = pack.parts[4].text
        assert "确信" in mem and "记不太清" in mem
        assert "换工作了" in mem

    def test_memory_ids_recorded(self):
        hits = (hit(11, "a"), hit(22, "b"))
        pack = prompt_mod.build(prompt_input(hits=hits), 8000, COUNTER, now=T0)
        assert pack.memory_ids == (11, 22)

    def test_packed_profile_in_last_part(self):
        pack = prompt_mod.build(prompt_input(), 8000, COUNTER, now=T0)
        assert "小林" in pack.parts[6].text


class TestPromptTrim:
    # 记忆 30 条 + 10 轮对话，总量约 1250 token（1 字 = 1 token）
    HITS = tuple(hit(i, f"记忆{i}" * 4, score=1 - i * 0.01) for i in range(30))
    RECENT = tuple(DialogueLine("对方", f"第{i}条很长的消息内容占位" * 2)
                   for i in range(10))
    # TIGHT 必须大于「身份核+平台规则」的固定成本（607，含小表情清单），
    # 否则触发预算不足报错而不是按序裁剪
    TIGHT = 800

    def _inp(self):
        return prompt_input(hits=self.HITS, recent=self.RECENT)

    def test_memory_trimmed_first_to_min(self):
        pack = prompt_mod.build(self._inp(), self.TIGHT, COUNTER, now=T0)
        assert len(pack.memory_ids) == prompt_mod.MIN_MEMORIES
        assert pack.dropped[0] == "memory"

    def test_trim_order_follows_design(self):
        # 记忆 → 状态 → 关系 → 示例 → 最早轮次，一条不许颠倒
        pack = prompt_mod.build(self._inp(), self.TIGHT, COUNTER, now=T0)
        seq = [d for d in ("memory", "state", "relation", "examples", "oldest_turns")
               if d in pack.dropped]
        order = [pack.dropped.index(d) for d in seq]
        assert order == sorted(order)
        assert "state" in pack.dropped
        assert "oldest_turns" in pack.dropped

    def test_never_trims_platform_or_persona(self):
        pack = prompt_mod.build(self._inp(), self.TIGHT, COUNTER, now=T0)
        by_idx = {p.idx: p for p in pack.parts}
        assert by_idx[1].text != prompt_mod.EMPTY_TEXT
        assert by_idx[2].text != prompt_mod.EMPTY_TEXT
        assert "小林" in by_idx[2].text

    def test_trims_oldest_turns_from_head(self):
        pack = prompt_mod.build(self._inp(), self.TIGHT, COUNTER, now=T0)
        recent_text = {p.idx: p.text for p in pack.parts}[6]
        assert "第0条" not in recent_text
        assert "第9条" in recent_text

    def test_budget_impossible_raises(self):
        with pytest.raises(ValueError):
            prompt_mod.build(prompt_input(hits=()), 10, COUNTER, now=T0)

    def test_no_trim_when_budget_is_loose(self):
        pack = prompt_mod.build(prompt_input(), 20000, COUNTER, now=T0)
        assert pack.dropped == ()
        assert pack.total_tokens <= 20000


class TestHints:
    def test_behavior_no_mood_words(self):
        st = state(peer_msg_count=3)
        emp = Empathy(EmpathyMode.LISTEN, ("advice",), 60)
        b = prompt_mod.behavior_from(emp, st)
        assert b.max_words == 60
        assert b.emoji_allowed is False
        assert "短" in (b.pace_hint or "")

    def test_instruction_carries_bans(self):
        emp = Empathy(EmpathyMode.LISTEN, ("advice", "cheer_up"), 60)
        ins = prompt_mod.instruction_from(
            emp, affect(), turn(), Expression("", True, ()))
        assert "advice" in ins.must_not
        assert "接住情绪" in ins.goal


class TestClean:
    def test_removes_bold_and_list(self):
        out = clean_mod.clean("- **重点一**\n- 重点二", style())
        assert "**" not in out
        assert "- " not in out

    def test_removes_summary(self):
        out = clean_mod.clean("今天挺累的\n总之早点睡吧", style())
        assert "总之" not in out
        assert "今天挺累的" in out

    def test_omit_final_period(self):
        out = clean_mod.clean("就是这样。", style(omit_final_period=True))
        assert "。" not in out

    def test_keeps_question_mark(self):
        out = clean_mod.clean("你去吗？", style())
        assert "？" in out

    def test_truncate_to_max(self):
        out = clean_mod.clean("啊" * 300, style(max_reply_chars=50))
        assert len(out) <= 51

    def test_clean_report_lists_rules(self):
        text, rules = clean_mod.clean_report("**粗体**\n今天很累。\n总之算了。", style())
        assert "bold" in rules and "summary" in rules and "period" in rules
        assert text == "粗体\n今天很累"


class TestPickBest:
    def test_prefers_length_near_target(self):
        drafts = [Draft("好" * 200, "m", 0.0, "stop"),
                  Draft("好", "m", 0.0, "stop")]
        best = clean_mod.pick_best(drafts, style(verbosity=0.5, max_reply_chars=100))
        assert best.text == "好"

    def test_penalizes_lists(self):
        drafts = [Draft("- 一\n- 二", "m", 0.0, "stop"),
                  Draft("一，二", "m", 0.0, "stop")]
        best = clean_mod.pick_best(drafts, style())
        assert best.text == "一，二"


class TestSplit:
    def test_segments_are_whole_sentences(self):
        """一条消息是完整句子，绝不把句子或词从中间切开。"""
        text = "今天下午开会开到六点。回来路上买了点菜。晚上想早点睡。"
        segs = clean_mod.split(text, style(), SplitConfig())
        assert 1 < len(segs) <= 3
        assert segs[0].endswith("。")           # 句末封口，不是字数封口
        assert all(len(sg) <= 22 + 8 for sg in segs)  # 单句超限时并条，宽限一段句长
        assert "".join(segs) == text

    def test_max_segments(self):
        text = "。".join([f"这是第{i}句话" for i in range(20)]) + "。"
        segs = clean_mod.split(text, style(), SplitConfig(max_segments=3))
        assert len(segs) == 3

    def test_short_text_single_segment(self):
        segs = clean_mod.split("嗯嗯", style(), SplitConfig())
        assert len(segs) == 1

    def test_empty_text(self):
        assert clean_mod.split("   ", style(), SplitConfig()) == ()

    def test_all_content_preserved(self):
        text = "今天下雨了，没带伞。淋了一路。回来赶紧洗了个澡。"
        segs = clean_mod.split(text, style(), SplitConfig())
        joined = "".join(segs)
        for ch in "今天下雨了没带伞淋一路回来赶紧洗个澡":
            assert ch in joined

    def test_comma_chain_is_one_message(self):
        """回归（真机 11-30）：逗号链不按字数剁。

        「没干嘛，刚下班能不加的班还是加了，烦肚子疼就喝点热水吧」
        被旧版剁成两条，第一条还挂着尾逗号。新语义：模型没换行
        就是想说一条，整链一条发。
        """
        text = "没干嘛，刚下班能不加的班还是加了，烦肚子疼就喝点热水吧"
        segs = clean_mod.split(text, style(), SplitConfig())
        assert segs == (text,)

    def test_model_newlines_drive_segments(self):
        """模型换行 = 消息边界：一行一条，不做二次加工。"""
        segs = clean_mod.split("在干嘛\n刚下班，加了会班\n累死了",
                               style(), SplitConfig())
        assert segs == ("在干嘛", "刚下班，加了会班", "累死了")

    def test_newline_segment_trailing_comma_stripped(self):
        """分条末尾不留顿逗：真人不会把「，」挂在句尾当一条发。"""
        segs = clean_mod.split("刚下班，\n好累", style(), SplitConfig())
        assert segs == ("刚下班", "好累")

    def test_newline_segments_capped_and_merged(self):
        """超过 max_segments 并进最后一条，不丢字。"""
        text = "\n".join(f"第{i}条" for i in range(6))
        segs = clean_mod.split(text, style(), SplitConfig(max_segments=3))
        assert len(segs) == 3
        assert "".join(segs) == text.replace("\n", "")

    def test_single_message_mode_flattens_newlines(self):
        segs = clean_mod.split("在干嘛\n刚下班", style(),
                               SplitConfig(max_segments=1))
        assert segs == ("在干嘛刚下班",)

    def test_long_line_without_sentence_end_not_chopped(self):
        """无句末标点的长逗号链也不剁：宁可一条长，不切语义。"""
        text = "，".join(f"第{i}件事有点烦" for i in range(8))
        segs = clean_mod.split(text, style(), SplitConfig())
        assert segs == (text,)


class TestCurrentTurnIsSeparated:
    """第 6 段是历史、第 7 段是本轮原话。

    回归：早期实现第 6 段只有 ``对方：<text>`` 且包含本轮消息，第 7 段
    也不点出本轮说了什么，模型就把最近几条历史一起重答，串成胡话。
    """

    def test_recent_marks_who_spoke(self):
        lines = (DialogueLine("对方", "在干嘛"), DialogueLine("你", "在改图"))
        pack = prompt_mod.build(
            prompt_input(recent=lines, current="豆豆是谁"), 8000, COUNTER, now=T0)
        recent = pack.parts[5].text
        assert "对方：在干嘛" in recent
        assert "你：在改图" in recent
        assert pack.dialogue == lines

    def test_instruction_points_at_last_line(self):
        pack = prompt_mod.build(
            prompt_input(current="豆豆是谁"), 8000, COUNTER, now=T0)
        ins = pack.parts[6].text
        assert "只回对方最后那条消息" in ins
        assert pack.current == "豆豆是谁"

    def test_no_current_means_no_hint(self):
        pack = prompt_mod.build(prompt_input(), 8000, COUNTER, now=T0)
        assert "只回对方最后那条消息" not in pack.parts[6].text


def test_history_expands_to_real_turns():
    """历史必须展开成 user/assistant 交替的消息轮次，最后一条 user 是本轮。

    历史压成一条 user 文本时，模型分不清「聊过的」和「待回答的」，
    每轮把历史逐条重答拼成一段（deepseek 实测必现）。
    """
    from dot.pipeline.reply import _to_messages

    recent = (DialogueLine("对方", "在干嘛"), DialogueLine("你", "在改图"),
              DialogueLine("对方", "豆豆是谁"))
    pack = prompt_mod.build(prompt_input(recent=recent, current="睡不着"),
                            8000, COUNTER, now=T0)
    msgs = _to_messages(pack)
    assert [m.role for m in msgs] == ["system", "user", "assistant", "user", "user"]
    assert msgs[-1].content == "睡不着"
    assert msgs[1].content == "在干嘛"


def test_word_cap_never_exceeds_reply_cap():
    """情绪段给的字数不能超过人设上限，否则模型按大的写、被截成半句。"""
    emp = Empathy(mode=EmpathyMode.LISTEN, max_words=60, must_not=())
    hints = prompt_mod.behavior_from(emp, state(), max_chars=45)
    assert hints.max_words == 45


def test_word_cap_keeps_smaller_empathy_value():
    emp = Empathy(mode=EmpathyMode.LISTEN, max_words=12, must_not=())
    hints = prompt_mod.behavior_from(emp, state(), max_chars=45)
    assert hints.max_words == 12


def test_persona_background_is_capped():
    """背景 50 条全量进 system 会稀释关键指令，弱模型注意力漂移。"""
    from dataclasses import replace

    from tests.fixtures.builders import persona
    prof = replace(persona(),
                   background=tuple(f"背景条目{i}" for i in range(50)))
    pack = prompt_mod.build(prompt_input(profile=prof), 8000, COUNTER, now=T0)
    text = pack.parts[1].text
    assert "背景条目15" in text
    assert "背景条目16" not in text
