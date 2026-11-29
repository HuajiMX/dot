"""memory 读写与向量检索（架构 5.2，规格 5 章 memory）。

检索：先按可见范围过滤（global 或本会话），再算相似度。打分在
``domain/scoring`` 里做，仓储只搬运（D6）。

embedding 不可用时退化为「时间 + 重要性」两因子：sim 置 0，排序按
ts 与 salience 加权，用户感知是"回忆变笨"，不报错（架构 9 章降级矩阵）。
"""
from __future__ import annotations

import logging
from collections.abc import Sequence
from datetime import datetime, timedelta

from dot.contracts.types import (
    MemoryQuery,
    NewMemory,
    PurgeReport,
    RawHit,
)
from dot.infra.db import to_vec

MEM_COLS = "id, agent_id, aud_id, content, ts, salience, visibility, immutable"


class PgMemoryRepo:
    """MemoryRepo 协议实现。"""

    def __init__(self, db, llm, logger: logging.Logger | None = None) -> None:
        self._db = db
        self._llm = llm
        self.log = logger or logging.getLogger("dot")

    async def search(self, q: MemoryQuery) -> list[RawHit]:
        vec = await self._embed_one(q.text)
        if vec is not None:
            return await self._search_vector(q, vec)
        return await self._search_fallback(q)

    async def _embed_one(self, text: str) -> list[float] | None:
        try:
            got = await self._llm.embed([text])
            if got and got[0]:
                return list(got[0])
        except Exception as exc:  # noqa: BLE001 - 降级为两因子
            self.log.warning("embedding 不可用，检索降级：%s", exc)
        return None

    async def _search_vector(self, q: MemoryQuery,
                             vec: list[float]) -> list[RawHit]:
        # 不能写 ``embedding IS NOT NULL``：embedding provider 上线前写入的旧记忆
        # 没有向量，一旦过滤就永远回忆不起来。NULL 距离排到最后，按时间兜底。
        sql = (
            "SELECT id, content, ts, "
            "COALESCE(1 - (embedding <=> $1::vector), 0.0) AS sim, "
            "salience, aud_id, immutable, visibility FROM memory "
            "WHERE agent_id = $2 AND (visibility = 'global' OR aud_id = $3) "
            "ORDER BY embedding <=> $1::vector NULLS LAST, ts DESC LIMIT $4")
        async with self._db.pool.acquire() as conn:
            rows = await conn.fetch(sql, to_vec(vec), q.agent_id, q.aud_id,
                                    q.limit)
        return [self._hit(r, q.aud_id) for r in rows]

    async def _search_fallback(self, q: MemoryQuery) -> list[RawHit]:
        sql = (
            "SELECT id, content, ts, 0.0 AS sim, salience, aud_id, immutable, "
            "visibility FROM memory WHERE agent_id = $1 "
            "AND (visibility = 'global' OR aud_id = $2) "
            "ORDER BY ts DESC, salience DESC LIMIT $3")
        async with self._db.pool.acquire() as conn:
            rows = await conn.fetch(sql, q.agent_id, q.aud_id, q.limit)
        return [self._hit(r, q.aud_id) for r in rows]

    @staticmethod
    def _hit(r: object, cur_aud: str) -> RawHit:
        d = dict(r)  # type: ignore[arg-type]
        same = d["aud_id"] == cur_aud
        return RawHit(
            id=int(d["id"]), content=d["content"], ts=d["ts"],
            sim=max(0.0, min(1.0, float(d["sim"]))),
            salience=float(d["salience"]),
            related=1.0 if same else 0.3,
            source_aud=d["aud_id"], immutable=bool(d["immutable"]),
            visibility=d.get("visibility", "private"),
        )

    async def add(self, items: Sequence[NewMemory]) -> int:
        if not items:
            return 0
        sql = ("INSERT INTO memory (agent_id, aud_id, content, ts, salience, "
               "visibility, immutable, source_seq, embedding) "
               "VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9::vector)")
        async with self._db.pool.acquire() as conn:
            async with conn.transaction():
                for it in items:
                    await conn.execute(
                        sql, it.agent_id, it.aud_id, it.content, it.ts,
                        it.salience, it.visibility, it.immutable,
                        it.source_seq, to_vec(it.embedding))
        return len(items)

    async def purge(self, agent_id: str, aud_id: str) -> PurgeReport:
        """级联删除：事件、记忆、说法台账、计划、摘要全清（设计 4.4）。"""
        async with self._db.pool.acquire() as conn:
            async with conn.transaction():
                summaries = int(await conn.fetchval(
                    "SELECT COUNT(*) FROM evt WHERE agent_id=$1 AND aud_id=$2 "
                    "AND kind=$3", agent_id, aud_id, 6))
                mem = await conn.execute(
                    "DELETE FROM memory WHERE agent_id=$1 AND aud_id=$2",
                    agent_id, aud_id)
                said = await conn.execute(
                    "DELETE FROM said_log WHERE aud_id=$1", aud_id)
                plans = await conn.execute(
                    "DELETE FROM pending_send WHERE aud_id=$1", aud_id)
                # commitment 也一并删，但不计入 PurgeReport 的五个字段
                await conn.execute(
                    "DELETE FROM commitment WHERE aud_id=$1", aud_id)
                evt = await conn.execute(
                    "DELETE FROM evt WHERE agent_id=$1 AND aud_id=$2",
                    agent_id, aud_id)
        return PurgeReport(evt=_n(evt), memory=_n(mem), said_log=_n(said),
                           plans=_n(plans), summaries=summaries)

    async def recent_summaries(self, agent_id: str, aud_id: str,
                               days: int = 30,
                               now: datetime | None = None) -> list[str]:
        since = (now or datetime.now()) - timedelta(days=days)
        sql = ("SELECT payload->>'summary' AS s FROM evt "
               "WHERE agent_id=$1 AND aud_id=$2 AND kind=$3 AND ts >= $4 "
               "ORDER BY seq_aud DESC")
        async with self._db.pool.acquire() as conn:
            rows = await conn.fetch(sql, agent_id, aud_id, 6, since)
        return [r["s"] for r in rows if r["s"]]

    async def count(self, agent_id: str, aud_id: str) -> int:
        sql = "SELECT COUNT(*) FROM memory WHERE agent_id=$1 AND aud_id=$2"
        async with self._db.pool.acquire() as conn:
            return int(await conn.fetchval(sql, agent_id, aud_id))

    async def all_salience(self, agent_id: str, aud_id: str,
                           limit: int = 500) -> list[float]:
        """分位数标定用：取最近若干条的 salience 作代理分数。"""
        sql = ("SELECT salience FROM memory WHERE agent_id=$1 AND aud_id=$2 "
               "ORDER BY ts DESC LIMIT $3")
        async with self._db.pool.acquire() as conn:
            rows = await conn.fetch(sql, agent_id, aud_id, limit)
        return [float(r["salience"]) for r in rows]

    async def add_from_event(self, agent_id: str, aud_id: str, content: str,
                             ts: datetime, salience: float, immutable: bool,
                             source_seq: int, visibility: str = "private",
                             embedding: Sequence[float] | None = None) -> int:
        """写一条记忆。调用方没给向量就自己算；算不出来照样写（NULL 可检索）。"""
        vec = tuple(embedding) if embedding else None
        if vec is None:
            got = await self._embed_one(content)
            vec = tuple(got) if got else None
        return await self.add([NewMemory(
            agent_id=agent_id, aud_id=aud_id, content=content, ts=ts,
            salience=salience, immutable=immutable, visibility=visibility,
            source_seq=source_seq, embedding=vec)])


def _n(tag: str) -> int:
    try:
        return int(str(tag).rsplit(" ", 1)[-1])
    except (ValueError, IndexError):
        return 0

