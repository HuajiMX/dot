"""evt 仓储契约：序列号、幂等、撤回、窗口查询、抽取标记。"""
from __future__ import annotations

from datetime import timedelta

import pytest

from dot.contracts.enums import EvtKind
from dot.contracts.types import NewEvent
from dot.infra.repo_evt import PgEventRepo
from tests.fixtures.builders import T0, inbound, turn

AGENT = "wx:me"
AUD = "wx:u1"


def _recv(mid: str, at=None, text: str = "在干嘛"):
    return NewEvent.recv(inbound(text, mid=mid, ts=at or T0))


@pytest.fixture
def repo(db, cache):
    return PgEventRepo(db, cache)


async def test_append_assigns_monotonic_seq(repo):
    a = await repo.append(_recv("m1"))
    b = await repo.append(_recv("m2", T0 + timedelta(seconds=1)))
    assert 0 < a < b


async def test_append_same_idem_key_is_idempotent(repo):
    first = await repo.append(_recv("m1"))
    again = await repo.append(_recv("m1", T0 + timedelta(seconds=9)))
    assert again == first
    assert await repo.max_seq(AGENT, AUD) == first


async def test_append_falls_back_to_pg_when_cache_down(db):
    """Redis 挂了也要能落库：序列号回落 SELECT max+1。"""

    class DeadCache:
        async def next_seq(self, agent_id: str, aud_id: str) -> int:
            raise RuntimeError("redis 挂了")

    repo = PgEventRepo(db, DeadCache())
    first = await repo.append(_recv("m1"))
    second = await repo.append(_recv("m2", T0 + timedelta(seconds=1)))
    assert second == first + 1


async def test_recent_returns_ascending_and_respects_limit(repo):
    for i in range(1, 6):
        await repo.append(_recv(f"m{i}", T0 + timedelta(seconds=i)))
    got = await repo.recent(AGENT, AUD, limit=3)
    assert [r.idem_key for r in got] == ["m3", "m4", "m5"]
    assert [r.seq_aud for r in got] == sorted(r.seq_aud for r in got)


async def test_window_filters_by_time_and_kind(repo):
    await repo.append(_recv("m1", T0))
    await repo.append(_recv("m2", T0 + timedelta(seconds=10)))
    await repo.append(NewEvent.silence(turn(), "boring"))

    got = await repo.window(AGENT, AUD, T0, T0 + timedelta(seconds=5),
                            [EvtKind.RECV])
    assert [r.idem_key for r in got] == ["m1"]


async def test_after_returns_only_later_seq(repo):
    await repo.append(_recv("m1"))
    await repo.append(_recv("m2", T0 + timedelta(seconds=1)))
    rows = await repo.recent(AGENT, AUD, limit=10)
    got = await repo.after(AGENT, AUD, rows[0].seq_aud, [EvtKind.RECV])
    assert [r.idem_key for r in got] == ["m2"]


async def test_mark_retracted(repo):
    await repo.append(_recv("m1"))
    assert await repo.mark_retracted(AGENT, AUD, "m1") is True
    rows = await repo.recent(AGENT, AUD, limit=10)
    assert rows[0].retracted is True
    assert await repo.mark_retracted(AGENT, AUD, "不存在的消息") is False


async def test_scan_since_seq(repo):
    seqs = [await repo.append(_recv(f"m{i}", T0 + timedelta(seconds=i)))
            for i in range(1, 4)]
    got = await repo.scan(AGENT, AUD, since_seq=seqs[0], limit=100)
    assert [r.idem_key for r in got] == ["m2", "m3"]


async def test_conversations_lists_distinct_aud(repo):
    await repo.append(_recv("m1"))
    await repo.append(NewEvent.recv(inbound("在吗", mid="n1", aud="wx:u2")))
    assert await repo.conversations(AGENT) == ["wx:u1", "wx:u2"]


async def test_unextracted_then_mark_extracted(repo):
    await repo.append(_recv("m1"))
    got = await repo.unextracted(AGENT, AUD, since=T0 - timedelta(hours=1))
    assert [r.idem_key for r in got] == ["m1"]

    await repo.mark_extracted(AGENT, AUD, got[0].seq_aud)
    assert await repo.unextracted(AGENT, AUD,
                                  since=T0 - timedelta(hours=1)) == []
