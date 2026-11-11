"""commitment（承诺与约定）存取（架构 5.2，设计第 7 章）。

约定是一等对象，带到期时间，是第一版主动消息的唯一来源（设计 3.5）。
「上次没回，绝不追加」的判定在这里：最近一条主动承诺已发且此后无回复。
"""
from __future__ import annotations

import logging
from datetime import datetime

from dot.contracts.types import Commitment, NewCommitment

COLS = "id, agent_id, aud_id, content, due_at, status"


def _row(r: object) -> Commitment:
    d = dict(r)  # type: ignore[arg-type]
    return Commitment(id=int(d["id"]), agent_id=d["agent_id"],
                      aud_id=d["aud_id"], content=d["content"],
                      due_at=d["due_at"], status=d["status"])


class PgCommitmentRepo:
    """CommitmentRepo 协议实现。"""

    def __init__(self, db, logger: logging.Logger | None = None) -> None:
        self._db = db
        self.log = logger or logging.getLogger("dot")

    async def add(self, c: NewCommitment) -> int:
        sql = ("INSERT INTO commitment (agent_id, aud_id, content, due_at, "
               "status, created_from_seq) VALUES ($1,$2,$3,$4,'pending',$5) "
               "RETURNING id")
        async with self._db.pool.acquire() as conn:
            return int(await conn.fetchval(sql, c.agent_id, c.aud_id,
                                           c.content, c.due_at, c.source_seq))

    async def due(self, now: datetime) -> list[Commitment]:
        sql = (f"SELECT {COLS} FROM commitment WHERE status='pending' "
               "AND due_at <= $1 ORDER BY due_at")
        async with self._db.pool.acquire() as conn:
            rows = await conn.fetch(sql, now)
        return [_row(r) for r in rows]

    async def mark(self, cid: int, status: str) -> None:
        async with self._db.pool.acquire() as conn:
            await conn.execute(
                "UPDATE commitment SET status=$1 WHERE id=$2", status, cid)

    async def recent_unanswered(self, aud_id: str) -> Commitment | None:
        """上次主动消息没被回，就不再追加（设计 3.5）。

        判据：最近一条已发承诺的时间晚于该会话最后一条对方消息。
        """
        sql = (f"SELECT {COLS} FROM commitment WHERE aud_id=$1 "
               "AND status='sent' ORDER BY due_at DESC LIMIT 1")
        async with self._db.pool.acquire() as conn:
            r = await conn.fetchrow(sql, aud_id)
            if r is None:
                return None
            last_recv = await conn.fetchval(
                "SELECT MAX(ts) FROM evt WHERE aud_id=$1 AND kind=1", aud_id)
        if last_recv is None or (r["due_at"] and r["due_at"] > last_recv):
            return _row(r)
        return None

    async def pending_for(self, aud_id: str) -> list[Commitment]:
        sql = (f"SELECT {COLS} FROM commitment WHERE aud_id=$1 "
               "AND status='pending' ORDER BY due_at")
        async with self._db.pool.acquire() as conn:
            rows = await conn.fetch(sql, aud_id)
        return [_row(r) for r in rows]

    async def purge_aud(self, aud_id: str) -> int:
        async with self._db.pool.acquire() as conn:
            tag = await conn.execute("DELETE FROM commitment WHERE aud_id=$1", aud_id)
        try:
            return int(str(tag).rsplit(" ", 1)[-1])
        except (ValueError, IndexError):
            return 0
