"""Redis 缓存契约：序列号、状态快照、唤醒索引与重建。"""
from __future__ import annotations

from datetime import timedelta

import pytest

from dot.infra.cache import SCHED_KEY, dump_state, load_state
from tests.fixtures.builders import T0, state

AGENT = "wx:me"
AUD = "wx:u1"


async def test_next_seq_is_monotonic(cache):
    a = await cache.next_seq(AGENT, AUD)
    b = await cache.next_seq(AGENT, AUD)
    assert (a, b) == (1, 2)
    # 会话之间独立
    assert await cache.next_seq(AGENT, "wx:u2") == 1


async def test_state_roundtrip(cache):
    v = state()
    await cache.put_state_for(AGENT, AUD, v)
    got = await cache.get_state(AGENT, AUD)
    assert got == v
    assert got is not None and got.stage is v.stage


async def test_state_miss_returns_none(cache):
    assert await cache.get_state(AGENT, "谁也没存过") is None


async def test_dirty_state_is_treated_as_miss(cache):
    await cache.r.hset(f"dot:state:{AGENT}:{AUD}", "v", "{不是 json")
    assert await cache.get_state(AGENT, AUD) is None


async def test_drop_state(cache):
    await cache.put_state_for(AGENT, AUD, state())
    await cache.drop_state(AGENT, AUD)
    assert await cache.get_state(AGENT, AUD) is None


async def test_put_state_without_ids_raises(cache):
    """StateView 不含会话标识，旧签名必须显式失败而不是写错键。"""
    with pytest.raises(NotImplementedError):
        await cache.put_state(state())


async def test_index_due_and_remove(cache):
    at = T0 + timedelta(seconds=10)
    await cache.index_plan(7, AUD, at, agent_id=AGENT)

    assert await cache.due_plans(T0) == []
    assert await cache.due_plans(T0 + timedelta(seconds=30)) == [(7, AUD)]
    assert await cache.pending(AGENT, AUD) == [f"7:{AUD}"]

    await cache.drop_plan(7, AUD, agent_id=AGENT)
    assert await cache.due_plans(T0 + timedelta(seconds=30)) == []
    assert await cache.pending(AGENT, AUD) == []


async def test_due_plans_respects_limit(cache):
    for pid in range(1, 4):
        await cache.index_plan(pid, AUD, T0, agent_id=AGENT)
    got = await cache.due_plans(T0 + timedelta(seconds=1), limit=2)
    assert len(got) == 2


async def test_rebuild_sched_replaces_index(cache):
    await cache.index_plan(99, AUD, T0, agent_id=AGENT)
    await cache.rebuild_sched([
        (1, AUD, AGENT, T0),
        (2, "wx:u2", AGENT, T0 + timedelta(seconds=5)),
    ])
    got = await cache.due_plans(T0 + timedelta(seconds=10))
    assert sorted(got) == [(1, AUD), (2, "wx:u2")]
    # 旧索引已清掉
    assert (99, AUD) not in got
    assert await cache.pending(AGENT, AUD) == [f"1:{AUD}"]


async def test_wake_index_survives_flush(cache, db):
    """清空 Redis 后唤醒索引可重建（设计验收：不计丢失，只延迟）。"""
    from dot.infra.repo_plan import PgPlanRepo
    from tests.fixtures.builders import plan

    plans = PgPlanRepo(db)
    pid = await plans.put(plan(0, fire_at=T0 + timedelta(seconds=5)))
    await cache.index_plan(pid, AUD, T0 + timedelta(seconds=5), agent_id=AGENT)

    await cache.r.flushdb()
    assert await cache.due_plans(T0 + timedelta(seconds=30)) == []

    pending = await plans.all_pending()
    await cache.rebuild_sched([
        (p.id, p.aud_id, p.agent_id, p.fire_at) for p in pending])
    assert await cache.due_plans(T0 + timedelta(seconds=30)) == [(pid, AUD)]


def test_dump_load_state_is_symmetric():
    v = state()
    assert load_state(dump_state(v)) == v
    assert load_state(None) is None


def test_sched_key_namespace():
    assert SCHED_KEY == "dot:sched"
