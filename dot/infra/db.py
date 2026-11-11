"""连接池、建表、迁移版本（架构 3 章 infra/db.py）。

十张业务表 + 一张元信息表。``embedding_dim`` 由配置注入，不写死（规格 4.2）。
向量列以文本形式传参（``$1::vector``），不硬依赖 pgvector Python 包；
装了 pgvector 时自动注册更高效的编解码。
"""
from __future__ import annotations

import logging

try:  # 可选依赖：装了就用原生编解码
    from pgvector.asyncpg import register_vector
except Exception:  # pragma: no cover - 缺包时走文本编码
    register_vector = None

SCHEMA_VERSION = 1

DDL_META = """
CREATE TABLE IF NOT EXISTS dot_meta (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
)
"""

DDL_EVT = """
CREATE TABLE IF NOT EXISTS evt (
  agent_id   TEXT        NOT NULL,
  aud_id     TEXT        NOT NULL,
  seq_aud    BIGINT      NOT NULL,
  ts         TIMESTAMPTZ NOT NULL,
  day_local  DATE        NOT NULL,
  kind       SMALLINT    NOT NULL,
  payload    JSONB       NOT NULL,
  idem_key   TEXT        NOT NULL,
  visibility TEXT        NOT NULL DEFAULT 'private',
  immutable  BOOLEAN     NOT NULL DEFAULT FALSE,
  retracted  BOOLEAN     NOT NULL DEFAULT FALSE,
  PRIMARY KEY (agent_id, aud_id, seq_aud),
  UNIQUE (agent_id, aud_id, idem_key)
);
CREATE INDEX IF NOT EXISTS evt_day_kind ON evt (agent_id, aud_id, day_local, kind);
"""

DDL_PLAN = """
CREATE TABLE IF NOT EXISTS pending_send (
  id         BIGSERIAL PRIMARY KEY,
  agent_id   TEXT        NOT NULL,
  aud_id     TEXT        NOT NULL,
  anchor_msg_id TEXT     NOT NULL,
  kind       TEXT        NOT NULL,
  base_ms    INTEGER     NOT NULL,
  fire_at    TIMESTAMPTZ NOT NULL,
  status     TEXT        NOT NULL,
  created_at TIMESTAMPTZ NOT NULL,
  updated_at TIMESTAMPTZ NOT NULL
);
CREATE INDEX IF NOT EXISTS plan_due ON pending_send (status, fire_at);
CREATE INDEX IF NOT EXISTS plan_aud ON pending_send (aud_id, status);
"""

DDL_PERSONA = """
CREATE TABLE IF NOT EXISTS persona_version (
  version    INTEGER PRIMARY KEY,
  card_json  JSONB   NOT NULL,
  stance_json JSONB  NOT NULL,
  created_at TIMESTAMPTZ NOT NULL
);
CREATE TABLE IF NOT EXISTS said_log (
  id BIGSERIAL PRIMARY KEY,
  aud_id TEXT NOT NULL,
  topic TEXT NOT NULL,
  true_stance TEXT NOT NULL,
  told TEXT NOT NULL,
  ts TIMESTAMPTZ NOT NULL
);
CREATE INDEX IF NOT EXISTS said_aud ON said_log (aud_id, ts DESC);
"""

DDL_LIFE = """
CREATE TABLE IF NOT EXISTS story_arc (
  id BIGSERIAL PRIMARY KEY,
  title TEXT NOT NULL,
  status TEXT NOT NULL,
  beats_json JSONB NOT NULL,
  started_at TIMESTAMPTZ NOT NULL,
  ended_at TIMESTAMPTZ
);
CREATE TABLE IF NOT EXISTS life_entity (
  id BIGSERIAL PRIMARY KEY,
  type TEXT NOT NULL,
  name TEXT NOT NULL,
  facts_json JSONB NOT NULL,
  UNIQUE (type, name)
);
CREATE TABLE IF NOT EXISTS life_shortlist (
  id BIGSERIAL PRIMARY KEY,
  day DATE NOT NULL,
  content TEXT NOT NULL,
  source TEXT NOT NULL,
  checks_json JSONB NOT NULL
);
CREATE INDEX IF NOT EXISTS shortlist_day ON life_shortlist (day);
"""

DDL_COMMITMENT = """
CREATE TABLE IF NOT EXISTS commitment (
  id BIGSERIAL PRIMARY KEY,
  agent_id TEXT NOT NULL,
  aud_id TEXT NOT NULL,
  content TEXT NOT NULL,
  due_at TIMESTAMPTZ NOT NULL,
  status TEXT NOT NULL,
  created_from_seq BIGINT NOT NULL
);
CREATE INDEX IF NOT EXISTS commit_due ON commitment (status, due_at);
"""

DDL_TRACE = """
CREATE TABLE IF NOT EXISTS trace (
  id TEXT PRIMARY KEY,
  ts TIMESTAMPTZ NOT NULL,
  aud_id TEXT NOT NULL,
  prompt_hash TEXT,
  model_id TEXT,
  decision_json JSONB NOT NULL
);
CREATE INDEX IF NOT EXISTS trace_ts ON trace (ts DESC);
"""


def memory_ddl(dim: int) -> str:
    """memory 表的向量维度来自配置（规格 4.2：不写死 1024）。"""
    if not isinstance(dim, int) or dim < 8 or dim > 8192:
        raise ValueError(f"embedding_dim 非法：{dim}")
    return f"""
CREATE TABLE IF NOT EXISTS memory (
  id BIGSERIAL PRIMARY KEY,
  agent_id TEXT NOT NULL,
  aud_id TEXT NOT NULL,
  content TEXT NOT NULL,
  ts TIMESTAMPTZ NOT NULL,
  salience REAL NOT NULL,
  visibility TEXT NOT NULL DEFAULT 'private',
  immutable BOOLEAN NOT NULL DEFAULT FALSE,
  source_seq BIGINT NOT NULL DEFAULT 0,
  embedding vector({dim})
);
CREATE INDEX IF NOT EXISTS memory_aud ON memory (agent_id, aud_id, ts DESC);
"""


class Db:
    """asyncpg 连接池的唯一持有者。"""

    def __init__(self, dsn: str, embedding_dim: int,
                 logger: logging.Logger | None = None) -> None:
        self._dsn = dsn
        self._dim = embedding_dim
        self._pool = None
        self.log = logger or logging.getLogger("dot")

    @property
    def pool(self):  # type: ignore[no-untyped-def]
        if self._pool is None:
            raise RuntimeError("Db.connect() 尚未调用")
        return self._pool

    async def connect(self) -> None:  # pragma: no cover - 需要真 PG
        import asyncpg
        self._pool = await asyncpg.create_pool(self._dsn, min_size=1, max_size=8)
        if register_vector is not None:
            async with self._pool.acquire() as conn:
                try:
                    await register_vector(conn)
                except Exception:
                    self.log.warning("register_vector 失败，回落到文本编码")

    async def close(self) -> None:  # pragma: no cover
        if self._pool is not None:
            await self._pool.close()
            self._pool = None

    async def ensure_schema(self) -> None:  # pragma: no cover - 需要真 PG
        """建表 + 版本校验 + 扩展检查。不匹配抛 SchemaMismatch（Fatal）。"""
        from dot.contracts.errors import SchemaMismatch

        async with self.pool.acquire() as conn:
            try:
                await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            except Exception as exc:
                raise SchemaMismatch(f"pgvector 扩展不可用：{exc}") from exc

            for ddl in (DDL_META, DDL_EVT, DDL_PLAN, DDL_PERSONA, DDL_LIFE,
                        DDL_COMMITMENT, DDL_TRACE, memory_ddl(self._dim)):
                await conn.execute(ddl)

            row = await conn.fetchrow(
                "SELECT value FROM dot_meta WHERE key = 'schema_version'")
            if row is None:
                await conn.execute(
                    "INSERT INTO dot_meta (key, value) VALUES ('schema_version', $1)",
                    str(SCHEMA_VERSION))
            elif int(row["value"]) != SCHEMA_VERSION:
                raise SchemaMismatch(
                    f"建表版本 {row['value']} 与代码 {SCHEMA_VERSION} 不一致")

            # 向量维度与配置一致性
            got = await conn.fetchval(
                "SELECT atttypmod FROM pg_attribute "
                "WHERE attrelid = 'memory'::regclass AND attname = 'embedding'")
            if got is not None and got != self._dim:
                raise SchemaMismatch(
                    f"memory.embedding 维度 {got} 与配置 {self._dim} 不一致")


def to_vec(values: list[float] | tuple[float, ...] | None) -> str | None:
    """list[float] → pgvector 文本形式。"""
    if values is None:
        return None
    return "[" + ",".join(f"{float(v):.6f}" for v in values) + "]"


def from_vec(text: str | None) -> tuple[float, ...] | None:
    """pgvector 文本形式 → tuple[float]。"""
    if not text:
        return None
    body = text.strip()
    if body.startswith("["):
        body = body[1:]
    if body.endswith("]"):
        body = body[:-1]
    if not body.strip():
        return ()
    return tuple(float(x) for x in body.split(","))
