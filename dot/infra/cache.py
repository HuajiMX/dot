"""Redis 缓存与唤醒索引（架构 5.4，规格 4.3）。

全部键可丢，任何 miss 返回 None，由上层重算，不抛业务异常之外的错误；
连接层异常统一包成 ``CacheUnavailable``（Recoverable），调用方降级。

键：
    dot:state:{agent}:{aud}   HASH   状态快照（单字段 json）
    dot:pend:{agent}:{aud}    ZSET   会话发送唤醒索引，score=fire_at
    dot:sched                 ZSET   全局发送唤醒索引，member="plan:aud"
    dot:seq:{agent}:{aud}     INCR   会话序列号
无 TTL，孤儿键由每日对账清理（规格 4.3）。
"""
from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import Any

from dot.contracts.errors import CacheUnavailable
from dot.contracts.types import RelationshipView, SessionStage, StateView

STATE_TTL_NONE = None  # 规格：无 TTL

NS = "dot"


def _state_key(agent: str, aud: str) -> str:
    return f"{NS}:state:{agent}:{aud}"


def _pend_key(agent: str, aud: str) -> str:
    return f"{NS}:pend:{agent}:{aud}"


def _seq_key(agent: str, aud: str) -> str:
    return f"{NS}:seq:{agent}:{aud}"


SCHED_KEY = f"{NS}:sched"


def dump_state(v: StateView) -> str:
    return json.dumps({
        "stage": v.stage.value,
        "energy": v.energy,
        "mood": v.mood,
        "relationship": {
            "intimacy": v.relationship.intimacy,
            "trust": v.relationship.trust,
            "initiative": v.relationship.initiative,
            "cold_rounds": v.relationship.cold_rounds,
        },
        "peer_msg_count": v.peer_msg_count,
        "silence_streak": v.silence_streak,
        "last_bot_sent_at": v.last_bot_sent_at.isoformat()
        if v.last_bot_sent_at else None,
        "updated_at": v.updated_at.isoformat(),
    })


def load_state(raw: str | bytes | None) -> StateView | None:
    if not raw:
        return None
    data: Any = json.loads(raw)
    rel = data.get("relationship", {})
    last = data.get("last_bot_sent_at")
    return StateView(
        stage=SessionStage(data["stage"]),
        energy=float(data["energy"]),
        mood=float(data["mood"]),
        relationship=RelationshipView(
            intimacy=float(rel.get("intimacy", 0.0)),
            trust=float(rel.get("trust", 0.3)),
            initiative=float(rel.get("initiative", 0.0)),
            cold_rounds=int(rel.get("cold_rounds", 0)),
        ),
        peer_msg_count=int(data.get("peer_msg_count", 0)),
        silence_streak=int(data.get("silence_streak", 0)),
        last_bot_sent_at=datetime.fromisoformat(last) if last else None,
        updated_at=datetime.fromisoformat(data["updated_at"]),
    )


class RedisCache:
    """Cache 协议实现。所有方法在连接异常时抛 CacheUnavailable。"""

    def __init__(self, url: str, logger: logging.Logger | None = None) -> None:
        self._url = url
        self._r = None
        self.log = logger or logging.getLogger("dot")

    async def connect(self) -> None:  # pragma: no cover - 需要真 Redis
        """连接 Redis。``url`` 留空表示不启用缓存，全部操作走 CacheUnavailable。

        没有 Redis 不是故障：唤醒索引退化为 PG 扫描，状态缓存退化为每次读事件表
        （架构 9 章降级矩阵）。
        """
        if not self._url.strip():
            self.log.info("未配置 redis_url，不启用缓存：唤醒索引与状态缓存走 PG 回落")
            self._r = None
            return
        import redis.asyncio as aioredis
        self._r = aioredis.from_url(self._url, decode_responses=True)

    async def close(self) -> None:  # pragma: no cover
        if self._r is not None:
            await self._r.aclose()
            self._r = None

    @property
    def r(self):  # type: ignore[no-untyped-def]
        if self._r is None:
            raise CacheUnavailable("缓存未连接")
        return self._r

    def _guard(self, exc: Exception) -> CacheUnavailable:
        return CacheUnavailable(f"redis 不可用：{exc}")

    async def next_seq(self, agent_id: str, aud_id: str) -> int:
        try:
            n = await self.r.incr(_seq_key(agent_id, aud_id))
            return int(n)
        except Exception as exc:  # noqa: BLE001 - 连接层异常统一降级
            raise self._guard(exc) from exc

    async def get_state(self, agent_id: str, aud_id: str) -> StateView | None:
        try:
            raw = await self.r.hget(_state_key(agent_id, aud_id), "v")
        except Exception as exc:  # noqa: BLE001
            raise self._guard(exc) from exc
        try:
            return load_state(raw)
        except (ValueError, KeyError) as exc:
            # 脏数据按 miss 处理，重算即可
            self.log.warning("状态缓存解析失败，按 miss 处理：%s", exc)
            return None

    async def put_state(self, v: StateView) -> None:
        """协议占位：StateView 不含 agent/aud，无法拼缓存键。"""
        raise NotImplementedError(
            "StateView 不含会话标识，请调用 put_state_for(agent_id, aud_id, v)")

    async def put_state_for(self, agent_id: str, aud_id: str,
                            v: StateView) -> None:
        """StateView 不含 id，缓存键需要调用方给出会话标识。"""
        try:
            await self.r.hset(_state_key(agent_id, aud_id), "v", dump_state(v))
        except Exception as exc:  # noqa: BLE001
            raise self._guard(exc) from exc

    async def drop_state(self, agent_id: str, aud_id: str) -> None:
        try:
            await self.r.delete(_state_key(agent_id, aud_id))
            await self.r.delete(_pend_key(agent_id, aud_id))
        except Exception as exc:  # noqa: BLE001
            raise self._guard(exc) from exc

    async def index_plan(self, plan_id: int, aud_id: str,
                         fire_at: datetime, agent_id: str = "") -> None:
        score = fire_at.timestamp()
        member = f"{plan_id}:{aud_id}"
        try:
            pipe = self.r.pipeline()
            pipe.zadd(SCHED_KEY, {member: score})
            if agent_id:
                pipe.zadd(_pend_key(agent_id, aud_id), {member: score})
            await pipe.execute()
        except Exception as exc:  # noqa: BLE001
            raise self._guard(exc) from exc

    async def drop_plan(self, plan_id: int, aud_id: str,
                        agent_id: str = "") -> None:
        member = f"{plan_id}:{aud_id}"
        try:
            pipe = self.r.pipeline()
            pipe.zrem(SCHED_KEY, member)
            if agent_id:
                pipe.zrem(_pend_key(agent_id, aud_id), member)
            await pipe.execute()
        except Exception as exc:  # noqa: BLE001
            raise self._guard(exc) from exc

    async def due_plans(self, now: datetime, *,
                        limit: int = 64) -> list[tuple[int, str]]:
        try:
            rows = await self.r.zrangebyscore(
                SCHED_KEY, "-inf", now.timestamp(), start=0, num=limit)
        except Exception as exc:  # noqa: BLE001
            raise self._guard(exc) from exc
        out: list[tuple[int, str]] = []
        for m in rows:
            pid, _, aud = str(m).partition(":")
            try:
                out.append((int(pid), aud))
            except ValueError:
                self.log.warning("唤醒索引脏 member：%s", m)
        return out

    async def zrem(self, member: str) -> None:
        try:
            await self.r.zrem(SCHED_KEY, member)
        except Exception as exc:  # noqa: BLE001
            raise self._guard(exc) from exc

    async def rebuild_sched(self, items: list[tuple[int, str, str, datetime]]) -> int:
        """重建全局唤醒索引：items = (plan_id, aud_id, agent_id, fire_at)。"""
        try:
            pipe = self.r.pipeline()
            pipe.delete(SCHED_KEY)
            if items:
                pipe.zadd(SCHED_KEY, {
                    f"{pid}:{aud}": at.timestamp() for pid, aud, _a, at in items})
                for pid, aud, agent, at in items:
                    pipe.zadd(_pend_key(agent, aud), {f"{pid}:{aud}": at.timestamp()})
            await pipe.execute()
            return len(items)
        except Exception as exc:  # noqa: BLE001
            raise self._guard(exc) from exc

    async def pending(self, agent_id: str, aud_id: str) -> list[str]:
        """调试用：某会话的索引项。"""
        try:
            return await self.r.zrange(_pend_key(agent_id, aud_id), 0, -1)
        except Exception as exc:  # noqa: BLE001
            raise self._guard(exc) from exc
