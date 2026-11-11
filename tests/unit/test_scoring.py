"""scoring 单测：加权、时间衰减、四档分档、分位数标定。"""
from datetime import timedelta

from dot.contracts.enums import Tier
from dot.contracts.types import RawHit, ScoreConfig, TierCut
from dot.domain import scoring
from tests.fixtures.builders import T0

CFG = ScoreConfig()
COLD = TierCut.cold_start()


def raw(sim: float = 0.9, salience: float = 0.5, related: float = 0.5,
        *, immutable: bool = False, age_h: float = 0.0) -> RawHit:
    return RawHit(id=1, content="换工作了", ts=T0 - timedelta(hours=age_h),
                  sim=sim, salience=salience, related=related,
                  source_aud="wx:u1", immutable=immutable)


class TestRecency:
    def test_now_is_one(self):
        assert scoring.recency(T0, T0, 168.0) == 1.0

    def test_half_life(self):
        got = scoring.recency(T0 - timedelta(hours=168), T0, 168.0)
        assert abs(got - 0.5) < 1e-9

    def test_future_ts_clamped(self):
        assert scoring.recency(T0 + timedelta(hours=5), T0, 168.0) == 1.0


class TestScore:
    def test_full_weights(self):
        s = scoring.score(raw(sim=1.0, salience=1.0, related=1.0, age_h=0.0),
                          T0, CFG)
        assert abs(s - 1.0) < 1e-9

    def test_weights_sum(self):
        # 四项全 0（时间也是 0 才可能；这里用极高 age）
        s = scoring.score(raw(sim=0, salience=0, related=0, age_h=168 * 40),
                          T0, CFG)
        assert s < 0.01

    def test_lower_sim_lowers_score(self):
        hi = scoring.score(raw(sim=0.9), T0, CFG)
        lo = scoring.score(raw(sim=0.3), T0, CFG)
        assert lo < hi


class TestTier:
    def test_cut_boundaries(self):
        assert scoring.tier_of(0.70, COLD) is Tier.ASSERT
        assert scoring.tier_of(0.69, COLD) is Tier.WEAK
        assert scoring.tier_of(0.45, COLD) is Tier.WEAK
        assert scoring.tier_of(0.44, COLD) is Tier.VAGUE
        assert scoring.tier_of(0.24, COLD) is Tier.SKIP

    def test_cold_start_immutable_is_assert(self):
        # 承诺、日期、敏感事实：冷启动也要断言
        h = scoring.to_hit(raw(sim=0.05, salience=0.0, related=0.0,
                               immutable=True, age_h=9999), T0, CFG, COLD)
        assert h.tier is Tier.ASSERT

    def test_cold_start_others_are_vague(self):
        h = scoring.to_hit(raw(sim=0.05, salience=0.0, related=0.0, age_h=9999),
                           T0, CFG, COLD)
        assert h.tier is Tier.VAGUE

    def test_calibrated_uses_cut(self):
        cut = TierCut(assert_at=0.9, weak_at=0.6, vague_at=0.3, calibrated=True)
        h = scoring.to_hit(raw(sim=0.2, salience=0, related=0, age_h=9999),
                           T0, CFG, cut)
        assert h.tier is Tier.SKIP


class TestCalibration:
    def test_too_few_samples_returns_cold_start(self):
        cut = scoring.cut_from_history([0.9] * 199)
        assert cut.calibrated is False
        assert cut.assert_at == 0.70

    def test_enough_samples_uses_quantiles(self):
        scores = [i / 1000 for i in range(1000)]  # 0.000~0.999
        cut = scoring.cut_from_history(scores)
        assert cut.calibrated is True
        assert abs(cut.assert_at - 0.70) < 0.01
        assert abs(cut.weak_at - 0.45) < 0.01
        assert abs(cut.vague_at - 0.25) < 0.01
        assert cut.assert_at > cut.weak_at > cut.vague_at


class TestToHits:
    def test_sorted_desc(self):
        raws = [raw(sim=0.3), raw(sim=0.9), raw(sim=0.6)]
        hits = scoring.to_hits(raws, T0, CFG, COLD)
        assert [h.score for h in hits] == sorted([h.score for h in hits], reverse=True)
