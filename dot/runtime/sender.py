"""计划消费、会话排队、取消标记（架构 5.6、6.1）。

三步顺序不能换（先 put 再 supersede 再 index）：反过来会在两步之间给
tick 一个窗口，把旧计划当成有效项消费掉。

取消不用 asyncio.Event，用「最新计划号」：新计划登记时覆盖
``latest_plan``，``on_fire`` 每段发送前问 ``cancelled``。
"""
from __future__ import annotations

import asyncio
import logging
import weakref
from datetime import datetime, timedelta

from dot.contracts.enums import PlanStatus
from dot.contracts.errors import CacheUnavailable
from dot.contracts.ports import Deps
from dot.contracts.types import Decision, StoredPlan, Turn

# 每次 tick 最多处理的计划数（架构 7 章）
TICK_BATCH = 64

# Redis 不可用时的 PG 扫描节流（架构 7 章）
PG_SCAN_INTERVAL = timedelta(seconds=10)


class LockRegistry:
    """SessionLocks 协议实现：按 aud_id 懒创建，弱引用自动回收。"""

    def __init__(self) -> None:
        self._locks: weakref.WeakValueDictionary[str, asyncio.Lock] = \
            weakref.WeakValueDictionary()

    def lock(self, aud_id: str) -> asyncio.Lock:
        got = self._locks.get(aud_id)
        if got is None:
            got = asyncio.Lock()
            self._locks[aud_id] = got
        return got


class Sender:
    def __init__(self, d: Deps, orchestrator,
                 logger: logging.Logger | None = None) -> None:
        self.d = d
        self.o = orchestrator
        self.latest_plan: dict[str, int] = {}
        self.inflight: set[str] = set()
        self._last_pg_scan: datetime | None = None
        self.log = logger or logging.getLogger("dot")

    async def schedule(self, turn: Turn, decision: Decision) -> int:
        """落库 → 覆盖旧计划 → 写唤醒索引。返回新计划号。"""
        if decision.fire_at is None or decision.delay is None:
            raise ValueError("REPLY 决策必须带 delay 与 fire_at（先跑 delay.attach）")
        now = self.d.clock.now()
        plan = StoredPlan(
            id=0, agent_id=turn.agent_id, aud_id=turn.aud_id,
            anchor_msg_id=turn.anchor_msg_id, kind=decision.kind,
            base_ms=decision.delay.base_ms, fire_at=decision.fire_at,
            status=PlanStatus.PENDING, created_at=now, updated_at=now)
        new_id = await self.d.plan.put(plan)          # ① 先拿到真 id
        self.latest_plan[turn.aud_id] = new_id
        await self.d.plan.supersede(turn.aud_id, new_id)  # ② T2
        try:
            await self.d.cache.index_plan(            # ③ 唤醒索引
                new_id, turn.aud_id, plan.fire_at, turn.agent_id)
        except CacheUnavailable as exc:
            # 索引可丢：tick 会回落 PG 扫描
            self.log.warning("唤醒索引写入失败，靠 PG 扫描兜底：%s", exc)
        return new_id

    def cancelled(self, aud_id: str, plan_id: int) -> bool:
        return plan_id < self.latest_plan.get(aud_id, 0)

    async def tick(self, now: datetime) -> None:
        plans = await self._due(now)
        for plan in plans[:TICK_BATCH]:
            if plan.aud_id in self.inflight:
                continue
            if not await self.d.plan.transit(plan.id, PlanStatus.PENDING,
                                             PlanStatus.SENDING):
                continue  # 已被别的路径处理
            self.inflight.add(plan.aud_id)
            asyncio.create_task(self._run(plan))

    async def _due(self, now: datetime) -> list[StoredPlan]:
        """优先读唤醒索引；Redis 不可用时 PG 扫描并节流。"""
        if self._last_pg_scan is None or \
                now - self._last_pg_scan >= PG_SCAN_INTERVAL:
            try:
                pairs = await self.d.cache.due_plans(now, limit=TICK_BATCH)
                if pairs:
                    out = []
                    for pid, _aud in pairs:
                        p = await self.d.plan.get(pid)
                        if p is not None and p.status is PlanStatus.PENDING:
                            out.append(p)
                    if out:
                        return out
            except CacheUnavailable:
                self._last_pg_scan = now
        self._last_pg_scan = now
        return await self.d.plan.due(now, limit=TICK_BATCH)

    async def _run(self, plan: StoredPlan) -> None:
        try:
            res = await self.o.on_fire(
                plan, lambda pid, aud=plan.aud_id: self.cancelled(aud, pid))
            self.d.metrics.inc("round_total", status=res.status)
            if res.status == "sent":
                # 秒回率只统计普通轮次（G7：快通道不计入）
                fast = "true" if plan.kind.value == "emotional" else "false"
                self.d.metrics.inc("round_sent", fast=fast)
        except Exception as exc:  # noqa: BLE001 - 单轮失败不拖垮 ticker
            self.log.exception("发送失败 plan=%s：%s", plan.id, exc)
            self.d.metrics.inc("round_total", status="error")
            await self.d.plan.transit(plan.id, PlanStatus.SENDING,
                                      PlanStatus.FAILED)
        finally:
            self.inflight.discard(plan.aud_id)

    def handoff(self, plan_id: int) -> None:
        """测试与命令用：直接在内存里放弃某计划。"""
        for aud, pid in list(self.latest_plan.items()):
            if pid == plan_id:
                self.latest_plan.pop(aud, None)
