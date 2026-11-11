"""story_arc / life_entity / life_shortlist 契约：剧情线、图谱、当日小事。"""
from __future__ import annotations

from datetime import timedelta

import pytest

from dot.contracts.types import LifeItem
from dot.infra.repo_life import PgLifeRepo
from tests.fixtures.builders import T0

DAY = T0.date()


@pytest.fixture
def repo(db):
    return PgLifeRepo(db)


def _item(content: str = "今天把阳台的花搬进屋", *, day=None,
          entities: tuple[str, ...] = ("花",), source: str = "template",
          arc_id: int | None = None) -> LifeItem:
    return LifeItem(day=day or DAY, content=content, entities=entities,
                    arc_id=arc_id, source=source)


async def test_arc_upsert_and_active(repo):
    aid = await repo.upsert_arc("搬家", ["看房"], T0)
    same = await repo.upsert_arc("搬家", ["看房", "签合同"], T0)
    assert same == aid

    arcs = await repo.active_arcs()
    assert len(arcs) == 1
    assert arcs[0]["beats"] == ["看房", "签合同"]


async def test_advance_arc_done(repo):
    aid = await repo.upsert_arc("搬家", ["看房"], T0)
    await repo.advance_arc(aid, ["看房", "搬完"], done=True)
    assert await repo.active_arcs() == []


async def test_entity_upsert_is_keyed_by_type_and_name(repo):
    a = await repo.upsert_entity("person", "阿哲", {"职业": "产品"})
    b = await repo.upsert_entity("person", "阿哲", {"职业": "产品经理"})
    assert a == b
    facts = {f.obj for f in await repo.facts()}
    assert facts == {"产品经理"}
    assert await repo.entity_names() == ["阿哲"]


async def test_today_item(repo):
    assert await repo.today_item(DAY) is None
    await repo.add_shortlist(_item())
    got = await repo.today_item(DAY)
    assert got is not None
    assert got.content == "今天把阳台的花搬进屋"
    assert got.entities == ("花",)
    # 别的日子取不到
    assert await repo.today_item(DAY + timedelta(days=1)) is None


async def test_recent_contents_and_last_seen(repo):
    await repo.add_shortlist(_item("搬花", entities=("花",)))
    await repo.add_shortlist(_item("洗被子", entities=("被子",),
                                   day=DAY - timedelta(days=1)))
    assert len(await repo.recent_contents(days=30)) == 2
    assert await repo.last_seen("花", DAY) == DAY
    assert await repo.last_seen("没出现过的东西", DAY) is None


async def test_recent_used(repo):
    await repo.add_shortlist(_item("一"))
    await repo.add_shortlist(_item("二"))
    got = await repo.recent_used()
    assert got == ["二", "一"]
