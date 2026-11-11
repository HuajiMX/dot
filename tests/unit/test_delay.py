"""delay 专项单测（架构 5.1：post_gen_wait_ms 必须覆盖四种情况）。

铁律：涉及随机的注入固定种子，涉及时间的注入假时间；
post_gen_wait_ms 两者都不需要——elapsed_ms 是入参。
"""
import random
from datetime import datetime, timedelta, timezone

from dot.contracts.enums import Action, TurnKind
from dot.contracts.types import Decision, DelayConfig, StyleProfile, Turn
from dot.domain import delay as delay_mod

UTC = timezone.utc
NOW = datetime(2026, 11, 11, 12, 0, tzinfo=UTC)

CFG = DelayConfig()  # read=80/char, type=60/char, wander_mean=5000, cap=180000, fuse=1500

STYLE = StyleProfile(
    formality=0.4, humor=0.6, verbosity=0.5, fragment_ratio=0.4,
    emoji_rate=0.3, net_slang=0.5, directness=0.6, warmth=0.7,
    verbal_tics=(), omit_final_period=True, max_reply_chars=200,
)


def _turn(text: str) -> Turn:
    return Turn(
        agent_id="wx:me", aud_id="wx:u1", anchor_msg_id="m1",
        msg_ids=("m1",), ts=NOW, text=text, is_voice=False,
        seq_from=1, seq_to=1,
    )


def _reply_decision() -> Decision:
    return Decision(action=Action.REPLY, kind=TurnKind.NORMAL, reason="normal_turn")


class TestPostGenWaitMs:
    """四种情况：elapsed < base / == base / > base / > fuse。"""

    def test_elapsed_below_base(self):
        # 管道快：等待 = base + typing - elapsed
        # base=8000, typing=30*60=1800, elapsed=1200 → 8600
        got = delay_mod.post_gen_wait_ms(8000, 30, 1200, CFG)
        assert got == 8000 + 30 * 60 - 1200

    def test_elapsed_equals_base(self):
        # elapsed == base：等待 = typing 段（fuse 已远被超过）
        got = delay_mod.post_gen_wait_ms(8000, 30, 8000, CFG)
        assert got == 30 * 60

    def test_elapsed_above_base(self):
        # 管道已超过 base，但还没把打字段耗完 → 只补打字剩余
        # base=8000, typing=1800, elapsed=9000 → 800
        got = delay_mod.post_gen_wait_ms(8000, 30, 9000, CFG)
        assert got == 800

    def test_elapsed_above_everything(self):
        # 管道比目标总延迟还慢 → 0，绝不追加等待
        got = delay_mod.post_gen_wait_ms(8000, 30, 30000, CFG)
        assert got == 0

    def test_fuse_only_when_target_below_fuse(self):
        # 保险丝分支：目标总耗时(800) < fuse(1500)，elapsed=400 → 等 1100
        # 语义是总耗时下限：总耗时 = 400 + 1100 = 1500，不是 2.9 秒
        got = delay_mod.post_gen_wait_ms(500, 5, 400, CFG)
        assert got == CFG.fuse_ms - 400
        assert 400 + got == CFG.fuse_ms

    def test_fuse_never_inflates_when_slower(self):
        # elapsed 已超 fuse 且超目标 → 0（保险丝不是拖慢器）
        got = delay_mod.post_gen_wait_ms(500, 5, 2000, CFG)
        assert got == 0

    def test_zero_reply_len(self):
        got = delay_mod.post_gen_wait_ms(8000, 0, 0, CFG)
        assert got == 8000


class TestAttach:
    def test_deterministic_with_seed(self):
        # 固定种子 → 相同 base_ms（回归测试可断言）
        def run() -> Decision:
            rng = random.Random(42)
            return delay_mod.attach(_reply_decision(), _turn("干嘛呢"), STYLE, CFG, rng, NOW)

        d1, d2 = run(), run()
        assert d1.delay is not None and d2.delay is not None
        assert d1.delay.base_ms == d2.delay.base_ms
        assert d1.fire_at == d2.fire_at

    def test_fire_at_is_now_plus_base(self):
        rng = random.Random(7)
        d = delay_mod.attach(_reply_decision(), _turn("干嘛呢"), STYLE, CFG, rng, NOW)
        assert d.delay is not None
        assert d.fire_at == NOW + timedelta(milliseconds=d.delay.base_ms)

    def test_base_contains_read_segment(self):
        # 3 个字 × 80ms = 240ms 读段；提问文本砍走神 → base 恰为读段
        rng = random.Random(1)
        d = delay_mod.attach(_reply_decision(), _turn("在吗？"), STYLE, CFG, rng, NOW)
        assert d.delay is not None
        assert d.delay.base_ms == 3 * CFG.read_ms_per_char

    def test_question_skips_wander(self):
        # 同一 rng：提问文本的 base < 陈述文本的 base（走了神）
        text_q, text_s = "你吃饭了吗？", "我吃饭了呀哈"  # 等长：6 字
        assert len(text_q) == len(text_s)
        # 指数分布可能抽到 0ms 走神（int 截断），先筛一个 ≥1ms 的种子
        seed = next(s for s in range(1000)
                    if delay_mod.wander_ms(random.Random(s), CFG, skip=False) >= 1)
        rng = random.Random(seed)
        dq = delay_mod.attach(_reply_decision(), _turn(text_q), STYLE, CFG, rng, NOW)
        rng = random.Random(seed)
        ds = delay_mod.attach(_reply_decision(), _turn(text_s), STYLE, CFG, rng, NOW)
        assert dq.delay is not None and ds.delay is not None
        assert dq.delay.base_ms < ds.delay.base_ms
        assert dq.delay.base_ms == len(text_q) * CFG.read_ms_per_char  # 提问=纯读段

    def test_non_reply_decision_untouched(self):
        d = Decision(action=Action.SILENT, kind=TurnKind.CHITCHAT, reason="boring")
        out = delay_mod.attach(d, _turn("在吗"), STYLE, CFG, random.Random(0), NOW)
        assert out is d and out.delay is None

    def test_wander_capped(self):
        class HugeWanderRng(random.Random):
            def expovariate(self, lambd):
                return 10_000_000.0  # 永远走神十分钟以上

        d = delay_mod.attach(_reply_decision(), _turn("嗯"), STYLE, CFG,
                             HugeWanderRng(0), NOW)
        assert d.delay is not None
        assert d.delay.base_ms == 1 * CFG.read_ms_per_char + CFG.wander_cap_ms

    def test_fuse_recorded(self):
        rng = random.Random(3)
        d = delay_mod.attach(_reply_decision(), _turn("嗯"), STYLE, CFG, rng, NOW)
        assert d.delay is not None
        assert d.delay.fuse_ms == CFG.fuse_ms


class TestIsQuestion:
    @staticmethod
    def _mark_cases():
        return ["在吗？", "你吃了吗", "几点了呢", "是吧", "去不去呗",
                "你说谁来了", "怎么突然不说话"]

    def test_marks_detected(self):
        for text in self._mark_cases():
            assert delay_mod.is_question(text), text

    def test_statements_not_detected(self):
        for text in ["今天下雨了", "我刚到家", "嗯", "哦这样", "晚安"]:
            assert not delay_mod.is_question(text), text

    def test_empty(self):
        assert not delay_mod.is_question("")
        assert not delay_mod.is_question("   ")
