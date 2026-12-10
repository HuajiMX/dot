"""Settings 解析与启动校验（架构 3 章 infra/settings.py）。

只从 AstrBot 插件配置读，禁止模块内 os.getenv（架构 12 章）。
校验不过抛 Fatal 拒载（ProviderMissing / ConfigInvalid / SchemaMismatch）。
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from dot.contracts.errors import ConfigInvalid
from dot.contracts.types import (
    DelayConfig,
    GateConfig,
    ScoreConfig,
    Settings,
    SplitConfig,
    StateConfig,
    TierCut,
)

# 必填键（缺失即拒载）
#
# ``redis_url`` 与 ``embedding_provider`` 不在其中：两者都有设计内的降级路径
# （架构 9 章降级矩阵）——Redis 缺席时走 PG 直查并节流，embedding 缺席时
# 检索退化为「时间 + 重要性」两因子。留空表示「明确不要」，配了错值仍会校验。
REQUIRED_KEYS = (
    "pg_dsn",
    "provider_small", "provider_mid", "provider_high",
    "crisis_fast_model",
)


def parse(raw: Mapping[str, Any] | None) -> Settings:
    """把 AstrBot 的配置 dict 转成 Settings。缺失必填项抛 ConfigInvalid。"""
    cfg = dict(raw or {})
    missing = [k for k in REQUIRED_KEYS if not str(cfg.get(k, "")).strip()]
    if missing:
        raise ConfigInvalid("缺少必填配置：" + "、".join(missing))

    return Settings(
        pg_dsn=str(cfg["pg_dsn"]).strip(),
        redis_url=str(cfg.get("redis_url") or "").strip(),
        provider_small=str(cfg["provider_small"]).strip(),
        provider_mid=str(cfg["provider_mid"]).strip(),
        provider_high=str(cfg["provider_high"]).strip(),
        embedding_provider=str(cfg.get("embedding_provider") or "").strip(),
        embedding_dim=_int(cfg.get("embedding_dim"), 1024, minimum=8),
        persona_version=_int(cfg.get("persona_version"), 1, minimum=1),
        prompt_budget_tokens=_int(cfg.get("prompt_budget_tokens"), 8000, minimum=1500),
        gate=_gate(cfg.get("gate")),
        delay=_delay(cfg.get("delay")),
        score=_score(cfg.get("score")),
        split=_split(cfg.get("split")),
        state=_state(cfg.get("state")),
        tier_cut_default=TierCut(
            assert_at=_float(cfg.get("tier_cut_assert"), 0.70),
            weak_at=_float(cfg.get("tier_cut_weak"), 0.45),
            vague_at=_float(cfg.get("tier_cut_vague"), 0.25),
            calibrated=False,
        ),
        rate_limit_per_min=_int(cfg.get("rate_limit_per_min"), 20, minimum=1),
        proactive_per_week=_int(cfg.get("proactive_per_week"), 2, minimum=0),
        crisis_fast_model=str(cfg["crisis_fast_model"]).strip(),
        daily_content_enabled=_bool(cfg.get("daily_content_enabled"), True),
        verify_delivery_by_reply=_bool(cfg.get("verify_delivery_by_reply"), False),
        stale_sending_minutes=_int(cfg.get("stale_sending_minutes"), 5, minimum=1),
        gen_concurrency=_int(cfg.get("gen_concurrency"), 8, minimum=1),
        worker_queue_max=_int(cfg.get("worker_queue_max"), 1000, minimum=10),
        trace_sample_rate=_float(cfg.get("trace_sample_rate"), 0.1),
        rng_seed=_opt_int(cfg.get("rng_seed")),
        reply_max_chars=_int(cfg.get("reply_max_chars"), 45, minimum=10),
        preset_relationships=_presets(cfg.get("preset_relationships")),
    )


def check_providers(settings: Settings, resolver: Any) -> None:
    """四个 provider ID 必须能解析（架构 6.1 启动校验，风险 A4）。

    ``resolver`` 是一个 ``(provider_id) -> object | None`` 的可调用对象，
    由 runtime/bootstrap 传 AstrBot 的 get_provider_by_id 包装。

    用 ``not resolver(pid)`` 而不是 ``resolver(pid) is None``：实际传入的
    ``AstrbotLlmPort.can_resolve`` 返回 bool，``False is None`` 恒为假，
    这道校验会静默失效（配错 provider 直到发消息才炸）。

    ``embedding_provider`` 留空表示不启用向量检索（走两因子降级），不参与校验。
    """
    ids = [settings.provider_small, settings.provider_mid,
           settings.provider_high, settings.crisis_fast_model]
    if settings.embedding_provider:
        ids.append(settings.embedding_provider)
    missing = [pid for pid in ids if pid and not resolver(pid)]
    if missing:
        from dot.contracts.errors import ProviderMissing
        raise ProviderMissing("provider 无法解析：" + "、".join(sorted(set(missing))))


def _presets(v: Any) -> tuple[tuple[str, float, float], ...]:
    """preset_relationships：JSON 串 ``{"QQ号": {"intimacy": 0.85, "trust": 0.9}}``。

    配了但解析失败直接拒载（ConfigInvalid）：静默忽略会让「为什么他还是
    陌生人」变成无从排查的悬案。
    """
    raw = str(v or "").strip()
    if not raw:
        return ()
    try:
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("顶层必须是 JSON 对象")
        out: list[tuple[str, float, float]] = []
        for k, rel in data.items():
            qq = str(k).strip()
            if not qq:
                raise ValueError("QQ 号不能为空")
            r = dict(rel or {})
            out.append((qq, float(r.get("intimacy", 0.0)),
                        float(r.get("trust", 0.3))))
        return tuple(out)
    except (ValueError, TypeError) as exc:
        raise ConfigInvalid(
            f"preset_relationships 格式错误（{exc}）：应为 "
            '{"QQ号": {"intimacy": 0.85, "trust": 0.9}}') from exc


def _int(v: Any, default: int, minimum: int | None = None) -> int:
    try:
        n = int(v) if v is not None else default
    except (TypeError, ValueError):
        n = default
    if minimum is not None and n < minimum:
        n = minimum
    return n


def _opt_int(v: Any) -> int | None:
    if v is None or v == "":
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def _float(v: Any, default: float) -> float:
    try:
        return float(v) if v is not None else default
    except (TypeError, ValueError):
        return default


def _bool(v: Any, default: bool) -> bool:
    if v is None:
        return default
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in ("1", "true", "yes", "on")


def _sub(raw: Any, key: str) -> Mapping[str, Any]:
    """配置既支持扁平点号键，也支持嵌套 dict。"""
    if isinstance(raw, Mapping):
        return raw
    return {}


def _gate(raw: Any) -> GateConfig:
    m = _sub(raw, "gate")
    return GateConfig(
        dive_observe_msgs=_int(m.get("dive_observe_msgs"), 30, minimum=0),
        dive_silent=_bool(m.get("dive_silent"), False),
        short_reply_len=_int(m.get("short_reply_len"), 8, minimum=1),
        cooling_after_rounds=_int(m.get("cooling_after_rounds"), 2, minimum=1),
        group_interject_rate=_rate(m.get("group_interject_rate"), 0.06),
        group_followup_rate=_rate(m.get("group_followup_rate"), 0.45),
        group_followup_window_s=_int(m.get("group_followup_window_s"), 300,
                                     minimum=10),
    )


def _rate(v: Any, default: float) -> float:
    """0~1 的概率值，出界取默认（配错宁可回到保守值）。"""
    try:
        got = float(v)
    except (TypeError, ValueError):
        return default
    return got if 0.0 <= got <= 1.0 else default


def _delay(raw: Any) -> DelayConfig:
    m = _sub(raw, "delay")
    return DelayConfig(
        read_ms_per_char=_int(m.get("read_ms_per_char"), 80, minimum=1),
        type_ms_per_char=_int(m.get("type_ms_per_char"), 60, minimum=1),
        wander_mean_ms=_int(m.get("wander_mean_ms"), 5000, minimum=0),
        wander_cap_ms=_int(m.get("wander_cap_ms"), 180000, minimum=1000),
        fuse_ms=_int(m.get("fuse_ms"), 1500, minimum=0),
        ask_skip_wander=_bool(m.get("ask_skip_wander"), True),
    )


def _score(raw: Any) -> ScoreConfig:
    m = _sub(raw, "score")
    return ScoreConfig(
        w_sim=_float(m.get("w_sim"), 0.40),
        w_recency=_float(m.get("w_recency"), 0.30),
        w_salience=_float(m.get("w_salience"), 0.15),
        w_related=_float(m.get("w_related"), 0.15),
        recency_half_life_h=_float(m.get("recency_half_life_h"), 168.0),
    )


def _split(raw: Any) -> SplitConfig:
    m = _sub(raw, "split")
    return SplitConfig(
        first_min=_int(m.get("first_min"), 8, minimum=1),
        first_max=_int(m.get("first_max"), 22, minimum=6),
        max_segments=_int(m.get("max_segments"), 3, minimum=1),
        gap_min_ms=_int(m.get("gap_min_ms"), 1000, minimum=0),
        gap_max_ms=_int(m.get("gap_max_ms"), 2000, minimum=0),
    )


def _state(raw: Any) -> StateConfig:
    m = _sub(raw, "state")
    hours = m.get("active_hours", "8,24")
    try:
        start, end = str(hours).split(",")
        active = (int(start), int(end))
    except (ValueError, TypeError):
        active = (8, 24)
    return StateConfig(
        energy_decay_per_hour=_float(m.get("energy_decay_per_hour"), 0.08),
        silence_decay_per_hour=_float(m.get("silence_decay_per_hour"), 0.05),
        active_hours=active,
    )
