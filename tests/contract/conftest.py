"""契约测试的公共夹具：真 PG（pgvector）+ 真 Redis。

这两者是外部依赖，本机没起容器时全部跳过（单测与集成测试不依赖它们）：

    docker compose up -d
    python -m pytest tests/contract -q

连接串可用环境变量覆盖（CI 里指向别的主机）：

    DOT_TEST_PG_DSN      默认 postgresql://dot:dot@127.0.0.1:5432/dot
    DOT_TEST_REDIS_URL   默认 redis://127.0.0.1:6379/15

每个测试前清空业务表与测试用 Redis 库，测试之间互不影响。
"""
from __future__ import annotations

import asyncio
import os
import socket
from collections.abc import AsyncIterator
from urllib.parse import urlsplit

import pytest

from dot.infra.cache import RedisCache
from dot.infra.db import Db

# 库名必须是 dot_test，不能落到插件生产库上：本目录按 DIM=8 建表，
# 建到生产库里会让 memory.embedding 变成 vector(8)，插件随即拒载
PG_DSN = os.getenv("DOT_TEST_PG_DSN", "postgresql://dot@127.0.0.1:5432/dot_test")
REDIS_URL = os.getenv("DOT_TEST_REDIS_URL", "redis://127.0.0.1:6379/15")

# 向量维度取最小值，跑得快；真实部署由配置注入
DIM = 8

# 每次测试前清空的业务表（dot_meta 是建表版本，不能动）
TABLES = ("evt", "pending_send", "memory", "said_log", "persona_version",
          "story_arc", "life_entity", "life_shortlist", "commitment", "trace")

CONNECT_TIMEOUT_S = 5.0


def _tcp_ok(url: str, default_port: int) -> bool:
    parts = urlsplit(url)
    host = parts.hostname or "127.0.0.1"
    port = parts.port or default_port
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


@pytest.fixture(scope="session")
def pg_ready() -> None:
    """PG 端口探活，一次就够；不通只跳过依赖 PG 的用例。"""
    if not _tcp_ok(PG_DSN, 5432):
        pytest.skip(f"PG 不可用（{PG_DSN}）；python tools/dev_db.py exec -- ...")


@pytest.fixture(scope="session")
def redis_ready() -> None:
    """Redis 端口探活。Redis 在设计里可降级，缺了不该拖累 PG 那部分。"""
    if not _tcp_ok(REDIS_URL, 6379):
        pytest.skip(f"Redis 不可用（{REDIS_URL}）")


@pytest.fixture
async def db(pg_ready: None) -> AsyncIterator[Db]:
    d = Db(PG_DSN, DIM)
    try:
        await asyncio.wait_for(d.connect(), CONNECT_TIMEOUT_S)
        await d.ensure_schema()
    except (OSError, asyncio.TimeoutError) as exc:
        pytest.skip(f"连不上 PG：{exc}")
    async with d.pool.acquire() as conn:
        await conn.execute(f"TRUNCATE {', '.join(TABLES)} RESTART IDENTITY")
    try:
        yield d
    finally:
        await d.close()


@pytest.fixture
async def cache(redis_ready: None) -> AsyncIterator[RedisCache]:
    c = RedisCache(REDIS_URL)
    try:
        await asyncio.wait_for(c.connect(), CONNECT_TIMEOUT_S)
        await c.r.ping()
        await c.r.flushdb()
    except (OSError, asyncio.TimeoutError) as exc:
        pytest.skip(f"连不上 Redis：{exc}")
    try:
        yield c
    finally:
        await c.close()


class StubEmbed:
    """固定维度、确定性的假 embedding，只用来验证向量读写路径。"""

    def __init__(self, dim: int = DIM) -> None:
        self.dim = dim

    async def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for t in texts:
            vec = [0.0] * self.dim
            # 用字符编码铺满维度：同文本得同向量，不同文本方向不同
            for i, ch in enumerate(t.encode("utf-8")):
                vec[i % self.dim] += float(ch)
            norm = sum(x * x for x in vec) ** 0.5 or 1.0
            out.append([x / norm for x in vec])
        return out


class BrokenEmbed:
    """embedding 不可用：仓储应退化为两因子检索而不是抛错。"""

    async def embed(self, texts: list[str]) -> list[list[float]]:
        raise RuntimeError("embedding provider 挂了")
