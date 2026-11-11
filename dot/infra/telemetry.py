"""Tracer 与 Metrics（架构 10 章，规格 5 章）。

trace 回答「为什么这句话这么长、为什么隔了 10 秒」，是唯一依据。
采样照设计 12.3：正常轮次 10%，异常与高价值轮次全存（由调用方置
``force=True``）。metrics 只做进程内计数与分位，不引第三方。
"""
from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import Mapping
from contextlib import AbstractContextManager
from datetime import datetime, timezone
from typing import Any

from dot.contracts.types import StoredPlan


class RoundTraceImpl:
    """一次 ``on_fire`` 的记录器。"""

    def __init__(self, plan: StoredPlan) -> None:
        self.id = uuid.uuid4().hex[:16]
        self.plan = plan
        self._t0 = time.monotonic()
        self.notes: dict[str, Any] = {}
        self.decision_payload: dict[str, Any] = {}
        self.ts = datetime.now(timezone.utc)

    def elapsed_ms(self) -> int:
        return int((time.monotonic() - self._t0) * 1000)

    def note(self, key: str, value: Any) -> None:
        self.notes[key] = value

    def decision(self, payload: Mapping[str, Any]) -> None:
        self.decision_payload.update(dict(payload))


class NullRound:
    """测试与降级用：照常记录，但不落库。"""

    id = "null"

    def elapsed_ms(self) -> int:
        return 0

    def note(self, key: str, value: Any) -> None:
        pass

    def decision(self, payload: Mapping[str, Any]) -> None:
        pass


class _NullCtx(AbstractContextManager[NullRound]):
    def __init__(self) -> None:
        self._r = NullRound()

    def __enter__(self) -> NullRound:
        return self._r

    def __exit__(self, *exc: object) -> None:
        return None


class NullTracer:
    def round(self, plan: StoredPlan) -> AbstractContextManager[NullRound]:
        return _NullCtx()


class _RoundCtx(AbstractContextManager[RoundTraceImpl]):
    def __init__(self, tracer: PgTracer, plan: StoredPlan) -> None:
        self._tracer = tracer
        self._trace = RoundTraceImpl(plan)

    def __enter__(self) -> RoundTraceImpl:
        return self._trace

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self._tracer.finish(self._trace, error=exc is not None)
        return None


class PgTracer:
    """写 trace 表。采样率由 Settings.trace_sample_rate 控制。"""

    def __init__(self, db: Any, sample_rate: float = 0.1,
                 logger: logging.Logger | None = None) -> None:
        self._db = db
        self._rate = sample_rate
        self.log = logger or logging.getLogger("dot")

    def round(self, plan: StoredPlan) -> AbstractContextManager[RoundTraceImpl]:
        return _RoundCtx(self, plan)

    def finish(self, tr: RoundTraceImpl, *, error: bool = False) -> None:
        keep = error or tr.plan.kind.value == "emotional" or self._sample()
        if not keep:
            return
        payload = dict(tr.decision_payload)
        payload.setdefault("elapsed_ms", tr.elapsed_ms())
        payload.update(tr.notes)
        try:
            import asyncio
            asyncio.create_task(self._write(tr, payload))
        except RuntimeError:  # 没有事件循环（测试）
            self.log.debug("无事件循环，trace 丢弃：%s", tr.id)

    def _sample(self) -> bool:
        # 采样只影响 trace 留存率，用 time 的随机源是安全的（不影响业务语义）
        return (time.monotonic_ns() % 1000) / 1000.0 < self._rate

    async def _write(self, tr: RoundTraceImpl, payload: Mapping[str, Any]) -> None:
        sql = ("INSERT INTO trace (id, ts, aud_id, prompt_hash, model_id, decision_json) "
               "VALUES ($1,$2,$3,$4,$5,$6) ON CONFLICT (id) DO NOTHING")
        try:
            await self._db.pool.execute(
                sql, tr.id, tr.ts, tr.plan.aud_id,
                payload.get("prompt_hash"), payload.get("model_id"),
                json.dumps(payload, ensure_ascii=False, default=str))
        except Exception as exc:  # noqa: BLE001 - 观测失败不影响主链路
            self.log.warning("trace 写入失败：%s", exc)


class InProcMetrics:
    """进程内计数器与分位。够第一版看板用。"""

    def __init__(self) -> None:
        self.counters: dict[str, int] = {}
        self.values: dict[str, list[float]] = {}

    def inc(self, name: str, **labels: str) -> None:
        self.counters[self._key(name, labels)] = \
            self.counters.get(self._key(name, labels), 0) + 1

    def observe(self, name: str, value: float, **labels: str) -> None:
        self.values.setdefault(self._key(name, labels), []).append(float(value))

    def quantile(self, name: str, q: float, **labels: str) -> float:
        vals = sorted(self.values.get(self._key(name, labels), []))
        if not vals:
            return 0.0
        idx = min(int(len(vals) * q), len(vals) - 1)
        return vals[idx]

    def snapshot(self) -> dict[str, Any]:
        return {
            "counters": dict(self.counters),
            "p50": {k: self.quantile(k, 0.5) for k in self.values},
            "p95": {k: self.quantile(k, 0.95) for k in self.values},
        }

    def sec_reply_ratio(self) -> float:
        """秒回率：普通轮次里 2 秒内首段的占比（G7，快通道不计入）。

        ``observe("first_seg_ms", ...)`` 记录首段耗时，分母是普通轮次数。
        """
        normal = self.counters.get("round_sent{fast=false}", 0)
        if normal == 0:
            return 0.0
        vals = sorted(self.values.get("first_seg_ms{fast=false}", []))
        fast = sum(1 for v in vals if v < 2000)
        return fast / normal

    @staticmethod
    def _key(name: str, labels: Mapping[str, str]) -> str:
        if not labels:
            return name
        body = ",".join(f"{k}={v}" for k, v in sorted(labels.items()))
        return f"{name}{{{body}}}"
