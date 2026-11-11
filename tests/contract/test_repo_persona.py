"""persona_version 与 said_log 契约：版本化人格、说法台账。"""
from __future__ import annotations

from datetime import timedelta

import pytest

from dot.infra.repo_persona import PgPersonaRepo
from tests.fixtures.builders import T0


@pytest.fixture
def repo(db):
    return PgPersonaRepo(db)


async def test_upsert_and_latest(repo):
    assert await repo.latest_version() == 0
    await repo.upsert(1, {"name": "小林"}, {"view": "温和"}, T0)
    await repo.upsert(2, {"name": "小林 v2"}, {"view": "直接"}, T0)
    assert await repo.latest_version() == 2

    card, stance = await repo.get()  # type: ignore[misc]
    assert card["name"] == "小林 v2"
    assert stance["view"] == "直接"


async def test_get_specific_version(repo):
    await repo.upsert(1, {"name": "旧"}, {}, T0)
    await repo.upsert(2, {"name": "新"}, {}, T0)
    card, _ = await repo.get(1)  # type: ignore[misc]
    assert card["name"] == "旧"


async def test_upsert_same_version_overwrites(repo):
    await repo.upsert(1, {"name": "一版"}, {}, T0)
    await repo.upsert(1, {"name": "改过的一版"}, {}, T0)
    assert await repo.latest_version() == 1
    card, _ = await repo.get(1)  # type: ignore[misc]
    assert card["name"] == "改过的一版"


async def test_get_missing_returns_none(repo):
    assert await repo.get(99) is None


async def test_said_log_roundtrip(repo):
    await repo.add_said("wx:u1", "要不要换工作", "不该换", "再想想吧",
                        T0 - timedelta(days=1))
    await repo.add_said("wx:u1", "养猫", "别再养了", "养一只挺好的", T0)
    await repo.add_said("wx:u2", "别人家的", "随便", "随便", T0)

    got = await repo.recent_said("wx:u1")
    assert [r["topic"] for r in got] == ["养猫", "要不要换工作"]
    assert await repo.said_count("wx:u1") == 2


async def test_purge_aud(repo):
    await repo.add_said("wx:u1", "话题", "真的", "说的", T0)
    assert await repo.purge_aud("wx:u1") == 1
    assert await repo.said_count("wx:u1") == 0
