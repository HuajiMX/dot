"""memory 仓储契约：向量检索、可见范围、两因子降级、级联删除。"""
from __future__ import annotations

from datetime import timedelta

import pytest

from dot.contracts.types import MemoryQuery, NewEvent, NewMemory
from dot.infra.repo_evt import PgEventRepo
from dot.infra.repo_memory import PgMemoryRepo
from tests.contract.conftest import BrokenEmbed, StubEmbed
from tests.fixtures.builders import T0, inbound

AGENT = "wx:me"
AUD = "wx:u1"


def _mem(content: str, *, aud: str = AUD, at=None, salience: float = 0.5,
         visibility: str = "private", immutable: bool = False) -> NewMemory:
    return NewMemory(agent_id=AGENT, aud_id=aud, content=content,
                     ts=at or T0, salience=salience, immutable=immutable,
                     visibility=visibility, source_seq=1, embedding=None)


def _q(text: str = "工作", aud: str = AUD) -> MemoryQuery:
    return MemoryQuery(agent_id=AGENT, aud_id=aud, text=text, now=T0,
                       limit=10)


@pytest.fixture
def repo(db):
    return PgMemoryRepo(db, StubEmbed())


async def test_add_then_search(repo):
    assert await repo.add([_mem("换工作了，在设计公司"), _mem("养了只猫")]) == 2
    hits = await repo.search(_q("工作"))
    assert len(hits) == 2
    assert all(0.0 <= h.sim <= 1.0 for h in hits)


async def test_search_prefers_same_direction_vector(db):
    """同文本的向量夹角最小，必须排第一。"""
    llm = StubEmbed()
    r = PgMemoryRepo(db, llm)
    vecs = await llm.embed(["换工作了", "今天下雨了"])
    await r.add([
        NewMemory(agent_id=AGENT, aud_id=AUD, content="换工作了", ts=T0,
                  salience=0.5, immutable=False, visibility="private",
                  source_seq=1, embedding=tuple(vecs[0])),
        NewMemory(agent_id=AGENT, aud_id=AUD, content="今天下雨了", ts=T0,
                  salience=0.5, immutable=False, visibility="private",
                  source_seq=1, embedding=tuple(vecs[1])),
    ])
    hits = await r.search(_q("换工作了"))
    assert hits[0].content == "换工作了"
    assert hits[0].sim > hits[1].sim


async def test_visibility_blocks_other_conversation(repo):
    await repo.add([_mem("A 的秘密", aud="wx:u2", visibility="private"),
                    _mem("通用设定", aud="wx:u2", visibility="global")])
    got = {h.content for h in await repo.search(_q("秘密", aud=AUD))}
    assert "A 的秘密" not in got
    assert "通用设定" in got


async def test_related_is_one_only_for_same_aud(db):
    r = PgMemoryRepo(db, StubEmbed())
    await r.add([_mem("换工作了"), _mem("通用设定", aud="wx:u2",
                                       visibility="global")])
    hits = await r.search(_q("工作", aud=AUD))
    by_content = {h.content: h for h in hits}
    assert by_content["换工作了"].related == 1.0
    assert by_content["通用设定"].related < 1.0


async def test_fallback_when_embedding_down(db):
    """embedding 挂了退化成两因子：不报错，按 ts + salience 排。"""
    r = PgMemoryRepo(db, BrokenEmbed())
    await r.add([
        _mem("旧的高重要性", at=T0 - timedelta(days=3), salience=0.9),
        _mem("新的低重要性", at=T0, salience=0.1),
    ])
    hits = await r.search(_q("随便"))
    assert [h.content for h in hits] == ["新的低重要性", "旧的高重要性"]
    assert all(h.sim == 0.0 for h in hits)


async def test_purge_is_cascading(db, cache):
    evt = PgEventRepo(db, cache)
    r = PgMemoryRepo(db, StubEmbed())
    await evt.append(NewEvent.recv(inbound("在干嘛", mid="m1")))
    await r.add([_mem("换工作了")])

    report = await r.purge(AGENT, AUD)
    assert report.evt == 1
    assert report.memory == 1
    assert await r.count(AGENT, AUD) == 0
    assert await evt.recent(AGENT, AUD, limit=10) == []


async def test_recent_summaries(db):
    r = PgMemoryRepo(db, StubEmbed())
    await r.add([_mem("随便")])
    assert await r.recent_summaries(AGENT, AUD) == []


async def test_all_salience(db):
    r = PgMemoryRepo(db, StubEmbed())
    await r.add([_mem("一", salience=0.3), _mem("二", salience=0.7)])
    # salience 列是 REAL，取回来带 float32 误差，断言要按近似比
    assert sorted(await r.all_salience(AGENT, AUD)) == pytest.approx([0.3, 0.7])


async def test_add_from_event(db):
    r = PgMemoryRepo(db, StubEmbed())
    await r.add_from_event(AGENT, AUD, "对方在准备换工作", T0, 0.8, False, 3)
    hits = await r.search(_q("工作"))
    assert hits and hits[0].content == "对方在准备换工作"
