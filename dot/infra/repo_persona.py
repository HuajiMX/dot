"""persona_version 与 said_log（架构 5.2，设计第 8 章）。

人格档案本体是 JSON（card + stance），版本化存储；回滚即切版本号。
说法台账（said_log）记录偏离真实立场的说法：对象、时间、说了什么。
"""
from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import Any

COLS = "version, card_json, stance_json, created_at"


class PgPersonaRepo:
    """人格与说法台账的存取。不是端口，由 service_persona 使用。"""

    def __init__(self, db, logger: logging.Logger | None = None) -> None:
        self._db = db
        self.log = logger or logging.getLogger("dot")

    async def get(self, version: int | None = None) -> tuple[dict, dict] | None:
        async with self._db.pool.acquire() as conn:
            if version:
                row = await conn.fetchrow(
                    f"SELECT {COLS} FROM persona_version WHERE version=$1",
                    version)
            else:
                row = await conn.fetchrow(
                    f"SELECT {COLS} FROM persona_version ORDER BY version DESC LIMIT 1")
        if not row:
            return None
        return _json(row["card_json"]), _json(row["stance_json"])

    async def upsert(self, version: int, card: dict, stance: dict,
                     now: datetime) -> None:
        sql = ("INSERT INTO persona_version (version, card_json, stance_json, created_at) "
               "VALUES ($1,$2::jsonb,$3::jsonb,$4) "
               "ON CONFLICT (version) DO UPDATE SET card_json=$2::jsonb, "
               "stance_json=$3::jsonb")
        async with self._db.pool.acquire() as conn:
            await conn.execute(sql, version,
                               json.dumps(card, ensure_ascii=False),
                               json.dumps(stance, ensure_ascii=False), now)

    async def latest_version(self) -> int:
        async with self._db.pool.acquire() as conn:
            v = await conn.fetchval("SELECT MAX(version) FROM persona_version")
        return int(v or 0)

    async def add_said(self, aud_id: str, topic: str, true_stance: str,
                       told: str, ts: datetime) -> int:
        sql = ("INSERT INTO said_log (aud_id, topic, true_stance, told, ts) "
               "VALUES ($1,$2,$3,$4,$5) RETURNING id")
        async with self._db.pool.acquire() as conn:
            return int(await conn.fetchval(sql, aud_id, topic, true_stance,
                                           told, ts))

    async def recent_said(self, aud_id: str, limit: int = 20) -> list[dict]:
        sql = ("SELECT topic, true_stance, told, ts FROM said_log "
               "WHERE aud_id=$1 ORDER BY ts DESC LIMIT $2")
        async with self._db.pool.acquire() as conn:
            rows = await conn.fetch(sql, aud_id, limit)
        return [dict(r) for r in rows]

    async def said_count(self, aud_id: str) -> int:
        async with self._db.pool.acquire() as conn:
            return int(await conn.fetchval(
                "SELECT COUNT(*) FROM said_log WHERE aud_id=$1", aud_id))

    async def purge_aud(self, aud_id: str) -> int:
        async with self._db.pool.acquire() as conn:
            tag = await conn.execute("DELETE FROM said_log WHERE aud_id=$1", aud_id)
        try:
            return int(str(tag).rsplit(" ", 1)[-1])
        except (ValueError, IndexError):
            return 0


def _json(v: Any) -> dict:
    if isinstance(v, str):
        return dict(json.loads(v))
    return dict(v or {})
