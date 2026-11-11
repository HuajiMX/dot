"""evt 读写、序列号、撤回（架构 5.2，规格 4.1）。

三条实现约定：
- 序列号先取 Redis INCR，失败回落 ``SELECT max(seq_aud)+1``（记 cache_fallback）；
- 幂等靠唯一键 (agent_id, aud_id, idem_key)，撞键当作「已存在」返回原 seq；
- 序号允许空洞，主键只要求单调。
"""
from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from datetime import datetime

from dot.contracts.enums import EvtKind
from dot.contracts.types import EvtRow, NewEvent

EVT_COLS = ("agent_id, aud_id, seq_aud, ts, day_local, kind, payload, "
            "idem_key, visibility, immutable, retracted")


def _row(r: object) -> EvtRow:
    d = dict(r)  # type: ignore[arg-type]
    payload = d["payload"]
    if isinstance(payload, str):
        payload = json.loads(payload)
    return EvtRow(
        agent_id=d["agent_id"], aud_id=d["aud_id"], seq_aud=int(d["seq_aud"]),
        ts=d["ts"], day_local=d["day_local"], kind=EvtKind(int(d["kind"])),
        payload=payload, idem_key=d["idem_key"], visibility=d["visibility"],
        immutable=bool(d["immutable"]), retracted=bool(d["retracted"]),
    )


class PgEventRepo:
    """EventRepo 协议实现。"""

    def __init__(self, db, cache, metrics=None,
                 logger: logging.Logger | None = None) -> None:
        self._db = db
        self._cache = cache
        self._metrics = metrics
        self.log = logger or logging.getLogger("dot")

    async def append(self, e: NewEvent) -> int:
        seq = await self._next_seq(e.agent_id, e.aud_id)
        sql = (f"INSERT INTO evt ({EVT_COLS}) "
               "VALUES ($1,$2,$3,$4,$5,$6,$7::jsonb,$8,$9,$10,$11) "
               "ON CONFLICT (agent_id, aud_id, idem_key) DO NOTHING "
               "RETURNING seq_aud")
        async with self._db.pool.acquire() as conn:
            got = await conn.fetchval(
                sql, e.agent_id, e.aud_id, seq, e.ts, e.ts.date(), int(e.kind),
                json.dumps(e.payload, ensure_ascii=False, default=str),
                e.idem_key, e.visibility, e.immutable, False)
            if got is not None:
                return int(got)
            # 撞键：返回已存在那条的 seq（幂等语义）
            existing = await conn.fetchval(
                "SELECT seq_aud FROM evt WHERE agent_id=$1 AND aud_id=$2 "
                "AND idem_key=$3", e.agent_id, e.aud_id, e.idem_key)
            return int(existing) if existing is not None else seq

    async def _next_seq(self, agent_id: str, aud_id: str) -> int:
        try:
            return await self._cache.next_seq(agent_id, aud_id)
        except Exception as exc:  # noqa: BLE001 - Recoverable 降级
            self.log.warning("序列号回落 PG：%s", exc)
            if self._metrics is not None:
                self._metrics.inc("cache_fallback")
            return await self.max_seq(agent_id, aud_id) + 1

    async def recent(self, agent_id: str, aud_id: str, *,
                     limit: int) -> list[EvtRow]:
        sql = (f"SELECT {EVT_COLS} FROM evt WHERE agent_id=$1 AND aud_id=$2 "
               "ORDER BY seq_aud DESC LIMIT $3")
        async with self._db.pool.acquire() as conn:
            rows = await conn.fetch(sql, agent_id, aud_id, limit)
        return [_row(r) for r in reversed(rows)]

    async def window(self, agent_id: str, aud_id: str, start: datetime,
                     end: datetime, kinds: Sequence[EvtKind]) -> list[EvtRow]:
        sql = (f"SELECT {EVT_COLS} FROM evt WHERE agent_id=$1 AND aud_id=$2 "
               "AND ts >= $3 AND ts <= $4 AND kind = ANY($5::smallint[]) "
               "ORDER BY seq_aud")
        async with self._db.pool.acquire() as conn:
            rows = await conn.fetch(sql, agent_id, aud_id, start, end,
                                    [int(k) for k in kinds])
        return [_row(r) for r in rows]

    async def after(self, agent_id: str, aud_id: str, seq: int,
                    kinds: Sequence[EvtKind]) -> list[EvtRow]:
        sql = (f"SELECT {EVT_COLS} FROM evt WHERE agent_id=$1 AND aud_id=$2 "
               "AND seq_aud > $3 AND kind = ANY($4::smallint[]) ORDER BY seq_aud")
        async with self._db.pool.acquire() as conn:
            rows = await conn.fetch(sql, agent_id, aud_id, seq,
                                    [int(k) for k in kinds])
        return [_row(r) for r in rows]

    async def mark_retracted(self, agent_id: str, aud_id: str,
                             msg_id: str) -> bool:
        sql = ("UPDATE evt SET retracted = TRUE WHERE agent_id=$1 AND aud_id=$2 "
               "AND idem_key=$3 AND kind=$4 RETURNING 1")
        async with self._db.pool.acquire() as conn:
            got = await conn.fetchval(sql, agent_id, aud_id, msg_id,
                                      int(EvtKind.RECV))
        return got is not None

    async def max_seq(self, agent_id: str, aud_id: str) -> int:
        sql = "SELECT COALESCE(MAX(seq_aud), 0) FROM evt WHERE agent_id=$1 AND aud_id=$2"
        async with self._db.pool.acquire() as conn:
            return int(await conn.fetchval(sql, agent_id, aud_id))

    async def scan(self, agent_id: str, aud_id: str, *,
                   since_seq: int = 0, limit: int = 1000) -> list[EvtRow]:
        """重算与对账用：按序列升序批量读。"""
        sql = (f"SELECT {EVT_COLS} FROM evt WHERE agent_id=$1 AND aud_id=$2 "
               "AND seq_aud > $3 ORDER BY seq_aud LIMIT $4")
        async with self._db.pool.acquire() as conn:
            rows = await conn.fetch(sql, agent_id, aud_id, since_seq, limit)
        return [_row(r) for r in rows]

    async def conversations(self, agent_id: str) -> list[str]:
        """启动重建索引用：列出全部会话。"""
        sql = ("SELECT DISTINCT aud_id FROM evt WHERE agent_id=$1 "
               "ORDER BY aud_id")
        async with self._db.pool.acquire() as conn:
            rows = await conn.fetch(sql, agent_id)
        return [r["aud_id"] for r in rows]

    async def unextracted(self, agent_id: str, aud_id: str,
                          since: datetime, limit: int = 200) -> list[EvtRow]:
        """补跑抽取：最近窗口内没有 extracted 标记的 RECV 轮次。"""
        sql = (f"SELECT {EVT_COLS} FROM evt WHERE agent_id=$1 AND aud_id=$2 "
               "AND kind=$3 AND ts >= $4 "
               "AND COALESCE((payload->>'extracted')::boolean, FALSE) = FALSE "
               "ORDER BY seq_aud LIMIT $5")
        async with self._db.pool.acquire() as conn:
            rows = await conn.fetch(sql, agent_id, aud_id, int(EvtKind.RECV),
                                    since, limit)
        return [_row(r) for r in rows]

    async def mark_extracted(self, agent_id: str, aud_id: str,
                             seq_aud: int) -> None:
        sql = ("UPDATE evt SET payload = jsonb_set(payload, '{extracted}', 'true') "
               "WHERE agent_id=$1 AND aud_id=$2 AND seq_aud=$3")
        async with self._db.pool.acquire() as conn:
            await conn.execute(sql, agent_id, aud_id, seq_aud)
