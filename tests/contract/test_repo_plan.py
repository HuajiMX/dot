"""pending_send 仓储契约：状态机六条迁移、条件更新、按到期取。"""
from __future__ import annotations

from datetime import timedelta

import pytest

from dot.contracts.enums import PlanStatus
from dot.infra.repo_plan import PgPlanRepo
from tests.fixtures.builders import T0, plan

AUD = "wx:u1"


@pytest.fixture
def repo(db):
    return PgPlanRepo(db)


async def test_put_then_get_roundtrip(repo):
    pid = await repo.put(plan(0))
    assert pid > 0
    got = await repo.get(pid)
    assert got is not None
    assert got.anchor_msg_id == "m1"
    assert got.status is PlanStatus.PENDING
    assert got.kind is plan(0).kind


async def test_transit_is_conditional(repo):
    pid = await repo.put(plan(0))
    assert await repo.transit(pid, PlanStatus.PENDING,
                              PlanStatus.SENDING) is True
    # 同一个迁移再来一次必须失败（并发重复消费靠这条挡住）
    assert await repo.transit(pid, PlanStatus.PENDING,
                              PlanStatus.SENDING) is False
    got = await repo.get(pid)
    assert got is not None and got.status is PlanStatus.SENDING


async def test_transit_to_sent_and_failed(repo):
    ok = await repo.put(plan(0))
    fail = await repo.put(plan(0, anchor="m2"))
    assert await repo.transit(ok, PlanStatus.PENDING, PlanStatus.SENDING)
    assert await repo.transit(ok, PlanStatus.SENDING, PlanStatus.SENT)
    assert await repo.transit(fail, PlanStatus.PENDING, PlanStatus.SENDING)
    assert await repo.transit(fail, PlanStatus.SENDING, PlanStatus.FAILED)
    assert (await repo.get(ok)).status is PlanStatus.SENT  # type: ignore[union-attr]
    assert (await repo.get(fail)).status is PlanStatus.FAILED  # type: ignore[union-attr]


async def test_supersede_touches_only_pending(repo):
    p1 = await repo.put(plan(0, anchor="m1"))
    p2 = await repo.put(plan(0, anchor="m2"))
    sending = await repo.put(plan(0, anchor="m3"))
    assert await repo.transit(sending, PlanStatus.PENDING,
                              PlanStatus.SENDING)

    n = await repo.supersede(AUD, keep_id=p2)
    assert n == 1
    assert (await repo.get(p1)).status is PlanStatus.SUPERSEDED  # type: ignore[union-attr]
    assert (await repo.get(p2)).status is PlanStatus.PENDING  # type: ignore[union-attr]
    # sending 不能被 supersede 动
    assert (await repo.get(sending)).status is PlanStatus.SENDING  # type: ignore[union-attr]


async def test_due_returns_pending_before_now(repo):
    await repo.put(plan(0, anchor="soon", fire_at=T0))
    await repo.put(plan(0, anchor="later", fire_at=T0 + timedelta(hours=1)))
    got = await repo.due(T0 + timedelta(minutes=1), limit=64)
    assert [p.anchor_msg_id for p in got] == ["soon"]


async def test_due_skips_non_pending(repo):
    pid = await repo.put(plan(0))
    await repo.transit(pid, PlanStatus.PENDING, PlanStatus.SENDING)
    assert await repo.due(T0 + timedelta(hours=1), limit=64) == []


async def test_stale_sending(repo):
    pid = await repo.put(plan(0))
    await repo.transit(pid, PlanStatus.PENDING, PlanStatus.SENDING)
    # updated_at 由 NOW() 写，取「未来」一定命中
    got = await repo.stale_sending(T0 + timedelta(days=3650))
    assert [p.id for p in got] == [pid]


async def test_counts_by_status(repo):
    a = await repo.put(plan(0, anchor="m1"))
    await repo.put(plan(0, anchor="m2"))
    await repo.transit(a, PlanStatus.PENDING, PlanStatus.SENDING)
    counts = await repo.counts_by_status()
    assert counts.get(PlanStatus.PENDING.value) == 1
    assert counts.get(PlanStatus.SENDING.value) == 1


async def test_all_pending_and_purge(repo):
    await repo.put(plan(0, anchor="m1"))
    await repo.put(plan(0, anchor="m2"))
    assert len(await repo.all_pending()) == 2
    assert await repo.purge_aud(AUD) == 2
    assert await repo.all_pending() == []
