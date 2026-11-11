"""pending_send 读写与状态迁移（架构 5.2、8.2）。

状态机只有六条迁移（T1~T6），全部走 ``transit`` 条件更新：
``UPDATE ... WHERE id=$1 AND status=$2``。并发下重复消费同一计划会被
自然挡住，不需要额外锁。禁止绕过 transit 直接改 status（架构 12 章）。
"""
from __future__ import annotations

import logging
from datetime import datetime

from dot.contracts.enums import PlanStatus, TurnKind
from dot.contracts.types import StoredPlan

COLS = ("id, agent_id, aud_id, anchor_msg_id, kind, base_ms, fire_at, "
        "status, created_at, updated_at")


def to_plan(r: object) -> StoredPlan:
    d = dict(r)  # type: ignore[arg-type]
    return StoredPlan(
        id=int(d["id"]), agent_id=d["agent_id"], aud_id=d["aud_id"],
        anchor_msg_id=d["anchor_msg_id"],
        kind=TurnKind(d["kind"]), base_ms=int(d["base_ms"]),
        fire_at=d["fire_at"], status=PlanStatus(d["status"]),
        created_at=d["created_at"], updated_at=d["updated_at"],
    )


class PgPlanRepo:
    """PlanRepo 协议实现。"""

    def __init__(self, db, logger: logging.Logger | None = None) -> None:
        self._db = db
        self.log = logger or logging.getLogger("dot")

    async def put(self, p: StoredPlan) -> int:
        async with self._db.pool.acquire() as conn:
            if p.id == 0:
                sql = ("INSERT INTO pending_send "
                       "(agent_id, aud_id, anchor_msg_id, kind, base_ms, fire_at, "
                       " status, created_at, updated_at) "
                       "VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9) RETURNING id")
                return int(await conn.fetchval(
                    sql, p.agent_id, p.aud_id, p.anchor_msg_id, p.kind.value,
                    p.base_ms, p.fire_at, p.status.value,
                    p.created_at, p.updated_at))
            sql = ("UPDATE pending_send SET kind=$2, base_ms=$3, fire_at=$4, "
                   "status=$5, updated_at=$6 WHERE id=$1")
            await conn.execute(sql, p.id, p.kind.value, p.base_ms, p.fire_at,
                               p.status.value, p.updated_at)
            return p.id

    async def get(self, plan_id: int) -> StoredPlan | None:
        async with self._db.pool.acquire() as conn:
            r = await conn.fetchrow(
                f"SELECT {COLS} FROM pending_send WHERE id=$1", plan_id)
        return to_plan(r) if r else None

    async def supersede(self, aud_id: str, keep_id: int) -> int:
        """T2：同会话新计划到达，只动 pending，不动 sending。"""
        sql = ("UPDATE pending_send SET status=$1, updated_at=NOW() "
               "WHERE aud_id=$2 AND status=$3 AND id <> $4")
        async with self._db.pool.acquire() as conn:
            status = await conn.execute(sql, PlanStatus.SUPERSEDED.value,
                                        aud_id, PlanStatus.PENDING.value, keep_id)
        return _affected(status)

    async def transit(self, plan_id: int, frm: PlanStatus,
                      to: PlanStatus) -> bool:
        sql = ("UPDATE pending_send SET status=$1, updated_at=NOW() "
               "WHERE id=$2 AND status=$3")
        async with self._db.pool.acquire() as conn:
            tag = await conn.execute(sql, to.value, plan_id, frm.value)
        return _affected(tag) > 0

    async def due(self, now: datetime, *, limit: int) -> list[StoredPlan]:
        sql = (f"SELECT {COLS} FROM pending_send WHERE status=$1 AND fire_at <= $2 "
               "ORDER BY fire_at LIMIT $3")
        async with self._db.pool.acquire() as conn:
            rows = await conn.fetch(sql, PlanStatus.PENDING.value, now, limit)
        return [to_plan(r) for r in rows]

    async def stale_sending(self, older_than: datetime) -> list[StoredPlan]:
        sql = (f"SELECT {COLS} FROM pending_send WHERE status=$1 "
               "AND updated_at < $2 ORDER BY updated_at")
        async with self._db.pool.acquire() as conn:
            rows = await conn.fetch(sql, PlanStatus.SENDING.value, older_than)
        return [to_plan(r) for r in rows]

    async def pending_for_aud(self, aud_id: str) -> list[StoredPlan]:
        sql = (f"SELECT {COLS} FROM pending_send WHERE aud_id=$1 "
               "AND status=$2 ORDER BY id")
        async with self._db.pool.acquire() as conn:
            rows = await conn.fetch(sql, aud_id, PlanStatus.PENDING.value)
        return [to_plan(r) for r in rows]

    async def all_pending(self, limit: int = 5000) -> list[StoredPlan]:
        """启动重建唤醒索引用。"""
        sql = (f"SELECT {COLS} FROM pending_send WHERE status=$1 "
               "ORDER BY fire_at LIMIT $2")
        async with self._db.pool.acquire() as conn:
            rows = await conn.fetch(sql, PlanStatus.PENDING.value, limit)
        return [to_plan(r) for r in rows]

    async def purge_aud(self, aud_id: str) -> int:
        sql = "DELETE FROM pending_send WHERE aud_id=$1"
        async with self._db.pool.acquire() as conn:
            tag = await conn.execute(sql, aud_id)
        return _affected(tag)

    async def counts_by_status(self) -> dict[str, int]:
        sql = "SELECT status, COUNT(*) AS n FROM pending_send GROUP BY status"
        async with self._db.pool.acquire() as conn:
            rows = await conn.fetch(sql)
        return {r["status"]: int(r["n"]) for r in rows}


def _affected(tag: str) -> int:
    """asyncpg 的 execute 返回 'UPDATE 3' 这类字符串。"""
    try:
        return int(str(tag).rsplit(" ", 1)[-1])
    except (ValueError, IndexError):
        return 0
