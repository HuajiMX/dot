"""story_arc / life_entity / life_shortlist（架构 5.2，设计第 5 章）。

剧情线（周级）、人物小图谱（实体 + 事实）、当日小事候选队。
今天要用的那条小事按 day 取；没有就用模板现填一条（service_life）。
"""
from __future__ import annotations

import json
import logging
from datetime import date, timedelta
from typing import Any

from dot.contracts.types import Fact, LifeItem


class PgLifeRepo:
    """生活三层结构的数据存取。不是端口，由 service_life 使用。"""

    def __init__(self, db, logger: logging.Logger | None = None) -> None:
        self._db = db
        self.log = logger or logging.getLogger("dot")

    # ---- 剧情线 ----
    async def active_arcs(self, limit: int = 5) -> list[dict]:
        sql = ("SELECT id, title, status, beats_json, started_at FROM story_arc "
               "WHERE status='active' ORDER BY id LIMIT $1")
        async with self._db.pool.acquire() as conn:
            rows = await conn.fetch(sql, limit)
        return [{"id": int(r["id"]), "title": r["title"], "status": r["status"],
                 "beats": _json(r["beats_json"]), "started_at": r["started_at"]}
                for r in rows]

    async def upsert_arc(self, title: str, beats: list[str],
                         started_at) -> int:
        async with self._db.pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT id FROM story_arc WHERE title=$1", title)
            if row:
                await conn.execute(
                    "UPDATE story_arc SET beats_json=$2::jsonb WHERE id=$1",
                    int(row["id"]), json.dumps(beats, ensure_ascii=False))
                return int(row["id"])
            return int(await conn.fetchval(
                "INSERT INTO story_arc (title, status, beats_json, started_at) "
                "VALUES ($1,'active',$2::jsonb,$3) RETURNING id",
                title, json.dumps(beats, ensure_ascii=False), started_at))

    async def advance_arc(self, arc_id: int, beats: list[str],
                          done: bool = False) -> None:
        async with self._db.pool.acquire() as conn:
            await conn.execute(
                "UPDATE story_arc SET beats_json=$2::jsonb, status=$3, "
                "ended_at=CASE WHEN $3='done' THEN NOW() ELSE ended_at END "
                "WHERE id=$1",
                arc_id, json.dumps(beats, ensure_ascii=False),
                "done" if done else "active")

    # ---- 人物关系小图谱 ----
    async def upsert_entity(self, etype: str, name: str, facts: dict) -> int:
        sql = ("INSERT INTO life_entity (type, name, facts_json) "
               "VALUES ($1,$2,$3::jsonb) "
               "ON CONFLICT (type, name) DO UPDATE SET facts_json=$3::jsonb "
               "RETURNING id")
        async with self._db.pool.acquire() as conn:
            return int(await conn.fetchval(
                sql, etype, name, json.dumps(facts, ensure_ascii=False)))

    async def facts(self) -> list[Fact]:
        """图谱 → (subject, predicate, obj) 三元组。"""
        async with self._db.pool.acquire() as conn:
            rows = await conn.fetch("SELECT name, facts_json FROM life_entity")
        out: list[Fact] = []
        for r in rows:
            for k, v in _json_dict(r["facts_json"]).items():
                out.append(Fact(subject=r["name"], predicate=str(k),
                                obj=str(v)))
        return out

    async def entity_names(self) -> list[str]:
        async with self._db.pool.acquire() as conn:
            rows = await conn.fetch("SELECT name FROM life_entity")
        return [r["name"] for r in rows]

    # ---- 当日小事 ----
    async def today_item(self, day: date) -> LifeItem | None:
        sql = ("SELECT day, content, source, checks_json FROM life_shortlist "
               "WHERE day=$1 ORDER BY id LIMIT 1")
        async with self._db.pool.acquire() as conn:
            r = await conn.fetchrow(sql, day)
        return _item(r) if r else None

    async def add_shortlist(self, item: LifeItem, checks: dict | None = None) -> int:
        sql = ("INSERT INTO life_shortlist (day, content, source, checks_json) "
               "VALUES ($1,$2,$3,$4::jsonb) RETURNING id")
        payload = dict(checks or {})
        payload.setdefault("entities", list(item.entities))
        async with self._db.pool.acquire() as conn:
            return int(await conn.fetchval(
                sql, item.day, item.content, item.source,
                json.dumps(payload, ensure_ascii=False)))

    async def recent_contents(self, days: int = 30) -> list[str]:
        sql = ("SELECT content FROM life_shortlist "
               "WHERE day >= CURRENT_DATE - $1::int ORDER BY id")
        async with self._db.pool.acquire() as conn:
            rows = await conn.fetch(sql, days)
        return [r["content"] for r in rows]

    async def last_seen(self, entity: str, since: date) -> date | None:
        sql = ("SELECT MAX(day) AS d FROM life_shortlist "
               "WHERE day >= $1 AND checks_json->'entities' ? $2")
        async with self._db.pool.acquire() as conn:
            got = await conn.fetchval(sql, since - timedelta(days=60), entity)
        return got

    async def recent_used(self, limit: int = 200) -> list[str]:
        """近 30 天内容，供语义去重。"""
        sql = ("SELECT content FROM life_shortlist ORDER BY id DESC LIMIT $1")
        async with self._db.pool.acquire() as conn:
            rows = await conn.fetch(sql, limit)
        return [r["content"] for r in rows]


def _json(v: object) -> Any:
    """jsonb 列 → Python 值。

    jsonb 列既能存数组（剧情线的 beats）也能存对象（facts / checks），
    统一按原样解析，具体形状由调用方自己校验。
    """
    if v is None:
        return None
    if isinstance(v, (str, bytes, bytearray)):
        try:
            return json.loads(v)
        except (ValueError, TypeError):
            return None
    return v


def _json_dict(v: object) -> dict:
    got = _json(v)
    return got if isinstance(got, dict) else {}


def _item(r: object) -> LifeItem:
    d = dict(r)  # type: ignore[arg-type]
    checks = _json_dict(d.get("checks_json"))
    return LifeItem(day=d["day"], content=d["content"],
                    entities=tuple(checks.get("entities", ())),
                    arc_id=checks.get("arc_id"), source=d["source"])
