"""启动恢复、每日对账、卡死计划回收（架构 5.5、8.3）。

三件事顺序固定：
① 重建唤醒索引（pending_send → dot:sched）
② 回收卡死计划（T6）：sending 超时 → failed，写 SEND_FAIL 平账
③ 补跑最近 24 小时没有 extracted 标记的轮次（上限 200）

``nightly`` 另加每日压缩与状态对账（含索引与 PG 的差集补齐）。
"""
from __future__ import annotations

import logging
from datetime import date, timedelta

from dot.contracts.enums import PlanStatus
from dot.contracts.ports import Deps
from dot.contracts.types import (
    EvtRow,
    NewEvent,
    ReconcileReport,
    RecoveryReport,
    Turn,
)
from dot.pipeline.memory_ops import MemoryOps

BACKFILL_HOURS = 24
BACKFILL_LIMIT = 200


class Recovery:
    def __init__(self, d: Deps, agent_id: str) -> None:
        self.d = d
        self.agent = agent_id
        self.memops = MemoryOps(d)
        self.log = logging.getLogger("dot")

    async def on_startup(self) -> RecoveryReport:
        rebuilt = await self._rebuild_index()
        stale = await self._reclaim_stale()
        backfilled = await self._backfill_extract()
        if rebuilt or stale or backfilled:
            self.log.info("启动恢复：索引 %d 条，卡死计划 %d 条，补跑抽取 %d 轮",
                          rebuilt, stale, backfilled)
        return RecoveryReport(rebuilt_indexes=rebuilt, stale_plans=stale,
                              backfilled_extractions=backfilled, drift=())

    async def nightly(self) -> RecoveryReport:
        rebuilt = await self._rebuild_index()
        stale = await self._reclaim_stale()
        backfilled = await self._backfill_extract()
        await self._compress_yesterday()
        drift = await self._reconcile()
        return RecoveryReport(rebuilt_indexes=rebuilt, stale_plans=stale,
                              backfilled_extractions=backfilled,
                              drift=tuple(drift))

    # ---- ① 重建唤醒索引 ----
    async def _rebuild_index(self) -> int:
        fn = getattr(self.d.plan, "all_pending", None)
        rebuild = getattr(self.d.cache, "rebuild_sched", None)
        if fn is None or rebuild is None:
            return 0
        try:
            pending = await fn()
            items = [(p.id, p.aud_id, p.agent_id, p.fire_at) for p in pending]
            return int(await rebuild(items))
        except Exception as exc:  # noqa: BLE001 - 索引可丢，不阻断启动
            self.log.warning("唤醒索引重建失败：%s", exc)
            return 0

    # ---- ② 回收卡死计划 ----
    async def _reclaim_stale(self) -> int:
        cutoff = self.d.clock.now() - timedelta(
            minutes=self.d.cfg.stale_sending_minutes)
        try:
            stale = await self.d.plan.stale_sending(cutoff)
        except Exception as exc:  # noqa: BLE001
            self.log.warning("卡死计划查询失败：%s", exc)
            return 0
        n = 0
        for p in stale:
            if await self.d.plan.transit(p.id, PlanStatus.SENDING,
                                         PlanStatus.FAILED):
                await self.d.evt.append(NewEvent.send_fail(p, "stale", -1))
                self.d.metrics.inc("send_fail", reason="stale")
                n += 1
        if n:
            self.log.warning("回收卡死计划 %d 条", n)
        return n

    # ---- ③ 补跑抽取 ----
    async def _backfill_extract(self) -> int:
        fn_conv = getattr(self.d.evt, "conversations", None)
        fn_un = getattr(self.d.evt, "unextracted", None)
        if fn_conv is None or fn_un is None:
            return 0
        since = self.d.clock.now() - timedelta(hours=BACKFILL_HOURS)
        total = 0
        try:
            convs = await fn_conv(self.agent)
        except Exception as exc:  # noqa: BLE001
            self.log.warning("补跑抽取列会话失败：%s", exc)
            return 0
        for aud in convs:
            if total >= BACKFILL_LIMIT:
                break
            try:
                rows = await fn_un(self.agent, aud, since,
                                   BACKFILL_LIMIT - total)
            except Exception as exc:  # noqa: BLE001
                self.log.warning("补跑抽取查行失败 aud=%s：%s", aud, exc)
                continue
            for r in rows:
                if total >= BACKFILL_LIMIT:
                    break
                try:
                    await self.memops.extract(_turn_of(r), "")
                    total += 1
                except Exception as exc:  # noqa: BLE001
                    self.log.warning("补跑抽取失败 seq=%s：%s", r.seq_aud, exc)
        return total

    # ---- 每日压缩 ----
    async def _compress_yesterday(self) -> None:
        fn = getattr(self.d.evt, "conversations", None)
        if fn is None:
            return
        try:
            convs = await fn(self.agent)
        except Exception:  # noqa: BLE001
            return
        day: date = (self.d.clock.now() - timedelta(days=1)).date()
        start = self.d.clock.now().replace(year=day.year, month=day.month,
                                           day=day.day, hour=0, minute=0,
                                           second=0, microsecond=0)
        for aud in convs:
            try:
                await self.memops.compress_daily(self.agent, aud, start)
            except Exception as exc:  # noqa: BLE001
                self.log.warning("每日压缩失败 aud=%s：%s", aud, exc)

    # ---- 对账 ----
    async def _reconcile(self) -> list[ReconcileReport]:
        fn = getattr(self.d.evt, "conversations", None)
        if fn is None:
            return []
        try:
            convs = await fn(self.agent)
        except Exception:  # noqa: BLE001
            return []
        out: list[ReconcileReport] = []
        for aud in convs:
            try:
                rep = await self.d.state.reconcile(self.agent, aud)
            except Exception as exc:  # noqa: BLE001
                self.log.warning("对账失败 aud=%s：%s", aud, exc)
                continue
            if rep.drifted:
                out.append(rep)
                self.d.metrics.inc("reconcile_drift")
        return out


def _turn_of(r: EvtRow) -> Turn:
    return Turn(agent_id=r.agent_id, aud_id=r.aud_id,
                anchor_msg_id=r.idem_key,
                msg_ids=tuple(r.payload.get("msg_ids") or [r.idem_key]),
                ts=r.ts, text=str(r.payload.get("text", "")),
                is_voice=bool(r.payload.get("is_voice")),
                seq_from=int(r.seq_aud), seq_to=int(r.seq_aud))
