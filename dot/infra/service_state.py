"""StatePort 实现（架构 5.3，规格 5 章 state）。

读时惰性衰减 + 事件驱动折叠（架构 14.5）：不跑定时器。
缓存 miss 从 evt 重折叠；`apply` 只做增量更新，失败无所谓（下次读重算）。
每日对账用 ``reconcile``：重算 vs 缓存，不一致以 evt 为准。
"""
from __future__ import annotations

import logging
from datetime import datetime

from dot.contracts.errors import CacheUnavailable
from dot.contracts.types import (
    EvtRow,
    NewEvent,
    ReconcileReport,
    RelationshipView,
    Settings,
    StateView,
)
from dot.domain import state as state_domain


class StateService:
    """StatePort 协议实现。"""

    def __init__(self, cache, evt_repo, clock, cfg: Settings,
                 logger: logging.Logger | None = None) -> None:
        self._cache = cache
        self._evt = evt_repo
        self._clock = clock
        self._cfg = cfg
        self.log = logger or logging.getLogger("dot")

    async def get(self, agent_id: str, aud_id: str) -> StateView:
        now = self._clock.now()
        cached = await self._read_cache(agent_id, aud_id)
        if cached is not None:
            # 命中也要按时间差补衰减（否则电量永远停在写入那一刻）
            return state_domain.decay(cached, now, self._cfg.state)
        return await self._rebuild(agent_id, aud_id, now)

    async def _read_cache(self, agent_id: str, aud_id: str) -> StateView | None:
        try:
            return await self._cache.get_state(agent_id, aud_id)
        except CacheUnavailable as exc:
            self.log.warning("状态缓存不可用：%s", exc)
            return None

    def _initial_for(self, aud_id: str, now: datetime) -> StateView:
        """冷启动基线：preset_relationships 命中 aud_id（含 QQ 号）则用预设。

        匹配用包含判断而非全等：aud_id 是平台相关串（如
        ``aiocqhttp:FriendChat:123456``），用户配置里写的只是 QQ 号。
        """
        for qq, intimacy, trust in self._cfg.preset_relationships:
            if qq and qq in aud_id:
                return state_domain.initial(now, RelationshipView(
                    intimacy=intimacy, trust=trust,
                    initiative=0.0, cold_rounds=0))
        return state_domain.initial(now)

    async def _rebuild(self, agent_id: str, aud_id: str,
                       now: datetime) -> StateView:
        events = await self._evt.recent(agent_id, aud_id, limit=200)
        view = state_domain.project(
            self._initial_for(aud_id, now), events, now,
            self._cfg.state, self._cfg.gate)
        await self._write_cache(agent_id, aud_id, view)
        return view

    async def _write_cache(self, agent_id: str, aud_id: str,
                           v: StateView) -> None:
        try:
            await self._cache.put_state_for(agent_id, aud_id, v)
        except CacheUnavailable:
            pass
        except NotImplementedError:
            pass

    async def apply(self, e: NewEvent) -> None:
        """写事件后同步缓存。失败无所谓，读时 miss 重算。"""
        cached = await self._read_cache(e.agent_id, e.aud_id)
        if cached is None:
            return
        row = EvtRow(agent_id=e.agent_id, aud_id=e.aud_id, seq_aud=0, ts=e.ts,
                     day_local=e.ts.date(), kind=e.kind, payload=e.payload,
                     idem_key=e.idem_key, visibility=e.visibility,
                     immutable=e.immutable, retracted=False)
        view = state_domain.project(cached, [row], e.ts, self._cfg.state,
                                    self._cfg.gate)
        await self._write_cache(e.agent_id, e.aud_id, view)

    async def reconcile(self, agent_id: str, aud_id: str) -> ReconcileReport:
        now = self._clock.now()
        cached = await self._read_cache(agent_id, aud_id)
        events = await self._evt.recent(agent_id, aud_id, limit=200)
        recomputed = state_domain.project(
            self._initial_for(aud_id, now), events, now,
            self._cfg.state, self._cfg.gate)
        if cached is None:
            await self._write_cache(agent_id, aud_id, recomputed)
            return ReconcileReport(agent_id=agent_id, aud_id=aud_id,
                                   drifted=(), max_delta=0.0, repaired_plans=0)
        drifted = state_domain.drifted(cached, recomputed)
        delta = state_domain.max_delta(cached, recomputed)
        if drifted:
            self.log.warning("状态对账不一致 aud=%s 字段=%s 最大偏差=%.3f",
                             aud_id, ",".join(drifted), delta)
            await self._write_cache(agent_id, aud_id, recomputed)
        return ReconcileReport(agent_id=agent_id, aud_id=aud_id,
                               drifted=drifted, max_delta=delta,
                               repaired_plans=0)
