"""记忆打分与确信度分档（设计 4.1，规格 5 章 memory）。

打分 = 相似度 0.40 + 时间远近 0.30 + 重要性 0.15 + 相关性 0.15。

切点用历史分数分位数标定（约七成、四成五、二成五分位），不写死常数；
冷启动用 (0.70, 0.45, 0.25)（架构 14.3）。样本不足 200 条时：
``immutable``（承诺、日期、敏感事实）一律按 ASSERT，其余按 VAGUE。
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import datetime

from dot.contracts.enums import Tier
from dot.contracts.types import MemoryHit, RawHit, ScoreConfig, TierCut

# 标定所需的最小样本数（架构 14.3）
CALIBRATION_MIN_SAMPLES = 200


def recency(ts: datetime, now: datetime, half_life_h: float) -> float:
    """时间因子：半衰期指数衰减，0~1。"""
    age_h = max((now - ts).total_seconds() / 3600.0, 0.0)
    if half_life_h <= 0:
        return 1.0
    return math.pow(0.5, age_h / half_life_h)


def score(raw: RawHit, now: datetime, cfg: ScoreConfig) -> float:
    """加权分。先按可见范围过滤（仓储做），再打分（这里）。"""
    r = recency(raw.ts, now, cfg.recency_half_life_h)
    s = (cfg.w_sim * raw.sim
         + cfg.w_recency * r
         + cfg.w_salience * raw.salience
         + cfg.w_related * raw.related)
    return float(max(0.0, min(1.0, s)))


def tier_of(score_value: float, cut: TierCut) -> Tier:
    if score_value >= cut.assert_at:
        return Tier.ASSERT
    if score_value >= cut.weak_at:
        return Tier.WEAK
    if score_value >= cut.vague_at:
        return Tier.VAGUE
    return Tier.SKIP


def to_hit(raw: RawHit, now: datetime, cfg: ScoreConfig, cut: TierCut) -> MemoryHit:
    """RawHit → MemoryHit。未标定时不可错事实一律断言（架构 14.3）。"""
    s = score(raw, now, cfg)
    tier = tier_of(s, cut)
    if not cut.calibrated:
        # 冷启动：不可错事实一律断言，其余一律模糊（不给「不提」）
        tier = Tier.ASSERT if raw.immutable else Tier.VAGUE
    return MemoryHit(id=raw.id, content=raw.content, ts=raw.ts, score=s,
                     tier=tier, source_aud=raw.source_aud,
                     immutable=raw.immutable, visibility=raw.visibility)


def to_hits(raws: Sequence[RawHit], now: datetime, cfg: ScoreConfig,
            cut: TierCut) -> tuple[MemoryHit, ...]:
    """全量转换并按分数降序。"""
    hits = [to_hit(r, now, cfg, cut) for r in raws]
    hits.sort(key=lambda h: h.score, reverse=True)
    return tuple(hits)


def cut_from_history(scores: Sequence[float]) -> TierCut:
    """用历史分数分位数标定四档切点：七成、四成五、二成五分位。

    样本不足 200 条返回 cold_start()（calibrated=False），调用方据此
    决定是否启用 immutable 兜底。
    """
    if len(scores) < CALIBRATION_MIN_SAMPLES:
        return TierCut.cold_start()
    ordered = sorted(scores)

    def pct(p: float) -> float:
        idx = min(int(len(ordered) * p), len(ordered) - 1)
        return ordered[idx]

    return TierCut(assert_at=pct(0.70), weak_at=pct(0.45),
                   vague_at=pct(0.25), calibrated=True)
