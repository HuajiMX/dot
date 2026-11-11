"""commitment 契约：到期、状态、以及「上次没回绝不追加」的判定。"""
from __future__ import annotations

from datetime import timedelta

import pytest

from dot.contracts.types import NewCommitment
from dot.infra.repo_commitment import PgCommitmentRepo
from tests.fixtures.builders import T0

AGENT = "wx:me"
AUD = "wx:u1"


def _c(content: str = "问他面试结果", *, due_at=None, aud: str = AUD):
    return NewCommitment(agent_id=AGENT, aud_id=aud, content=content,
                         due_at=due_at or T0, source_seq=3)


@pytest.fixture
def repo(db):
    return PgCommitmentRepo(db)


async def test_add_and_due(repo):
    cid = await repo.add(_c(due_at=T0))
    assert cid > 0
    got = await repo.due(T0 + timedelta(minutes=1))
    assert [c.content for c in got] == ["问他面试结果"]
    assert got[0].status == "pending"
    # 未到期不取
    assert await repo.due(T0 - timedelta(minutes=1)) == []


async def test_mark_status_leaves_queue(repo):
    cid = await repo.add(_c())
    await repo.mark(cid, "done")
    assert await repo.due(T0 + timedelta(days=1)) == []
    assert await repo.pending_for(AUD) == []


async def test_pending_for(repo):
    await repo.add(_c("问他面试结果", due_at=T0))
    await repo.add(_c("周末约饭", due_at=T0 + timedelta(days=1)))
    got = await repo.pending_for(AUD)
    assert [c.content for c in got] == ["问他面试结果", "周末约饭"]


async def test_unanswered_detects_silence(repo):
    cid = await repo.add(_c(due_at=T0))
    await repo.mark(cid, "sent")
    # 没有任何对方消息 → 上次那条还悬着
    got = await repo.recent_unanswered(AUD)
    assert got is not None and got.id == cid


async def test_unanswered_clears_after_reply(db, cache):
    from dot.contracts.types import NewEvent
    from dot.infra.repo_evt import PgEventRepo
    from tests.fixtures.builders import inbound

    repo = PgCommitmentRepo(db)
    evt = PgEventRepo(db, cache)
    cid = await repo.add(_c(due_at=T0))
    await repo.mark(cid, "sent")

    # 对方在承诺之后回了话 → 不再算「没回」
    await evt.append(NewEvent.recv(
        inbound("面试过了", mid="m1", ts=T0 + timedelta(minutes=5))))
    assert await repo.recent_unanswered(AUD) is None


async def test_purge_aud(repo):
    await repo.add(_c())
    assert await repo.purge_aud(AUD) == 1
    assert await repo.pending_for(AUD) == []
