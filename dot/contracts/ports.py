"""端口定义（架构 5.2、5.3、10.1）。

十三个接口协议 + Deps。``pipeline`` 只依赖这里的协议，不依赖 ``infra``
的具体实现（D3）。观测协议（Tracer / Metrics / RoundTrace）也定义在此，
``Deps`` 引用它们不会和 ``runtime`` 形成循环 import。
"""
from __future__ import annotations

import random
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Protocol, runtime_checkable

from .enums import EvtKind, PlanStatus
from .types import (
    AudienceFilter,
    ChatMsg,
    Commitment,
    Completion,
    EvtRow,
    LifeItem,
    MemoryQuery,
    NewCommitment,
    NewEvent,
    NewMemory,
    NightlyReport,
    PersonaProfile,
    PurgeReport,
    RawHit,
    ReconcileReport,
    SendOutcome,
    Settings,
    StanceView,
    StateView,
    StoredPlan,
    TokenCounter,
    Turn,
)

# ---------------------------------------------------------------------------
# 5.2 基础端口（十三个）
# ---------------------------------------------------------------------------


@runtime_checkable
class EventRepo(Protocol):
    async def append(self, e: NewEvent) -> int:
        """内部完成序列号分配与幂等撞键处理，返回 seq_aud。"""
        ...

    async def recent(self, agent_id: str, aud_id: str, *,
                     limit: int) -> list[EvtRow]: ...

    async def window(self, agent_id: str, aud_id: str,
                     start: datetime, end: datetime,
                     kinds: Sequence[EvtKind]) -> list[EvtRow]: ...

    async def after(self, agent_id: str, aud_id: str, seq: int,
                    kinds: Sequence[EvtKind]) -> list[EvtRow]: ...

    async def mark_retracted(self, agent_id: str, aud_id: str,
                             msg_id: str) -> bool: ...

    async def max_seq(self, agent_id: str, aud_id: str) -> int: ...


@runtime_checkable
class PlanRepo(Protocol):
    async def put(self, p: StoredPlan) -> int:
        """落库，返回真实 id（入参 id=0 表示尚未落库）。"""
        ...

    async def get(self, plan_id: int) -> StoredPlan | None: ...

    async def supersede(self, aud_id: str, keep_id: int) -> int:
        """同会话新计划到达：pending → superseded，只动 pending，不动 sending。"""
        ...

    async def transit(self, plan_id: int, frm: PlanStatus,
                      to: PlanStatus) -> bool:
        """条件更新（UPDATE ... WHERE status = frm），返回是否成功。"""
        ...

    async def due(self, now: datetime, *, limit: int) -> list[StoredPlan]: ...

    async def stale_sending(self, older_than: datetime) -> list[StoredPlan]: ...


@runtime_checkable
class MemoryRepo(Protocol):
    async def search(self, q: MemoryQuery) -> list[RawHit]: ...

    async def add(self, items: Sequence[NewMemory]) -> int: ...

    async def purge(self, agent_id: str, aud_id: str) -> PurgeReport: ...


@runtime_checkable
class CommitmentRepo(Protocol):
    async def add(self, c: NewCommitment) -> int: ...

    async def due(self, now: datetime) -> list[Commitment]: ...

    async def mark(self, cid: int, status: str) -> None: ...

    async def recent_unanswered(self, aud_id: str) -> Commitment | None: ...


@runtime_checkable
class LlmPort(Protocol):
    async def complete(self, messages: Sequence[ChatMsg], *, model_id: str,
                       max_tokens: int, temperature: float,
                       no_think: bool = True,
                       image_urls: Sequence[str] = ()) -> Completion: ...

    async def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


@runtime_checkable
class ReplyChannel(Protocol):
    async def push(self, aud_id: str, text: str) -> SendOutcome:
        """异常转 SendOutcome(ok=False)，不向上抛（发送失败是正常分支）。"""
        ...


@runtime_checkable
class Cache(Protocol):
    async def next_seq(self, agent_id: str, aud_id: str) -> int: ...

    async def get_state(self, agent_id: str, aud_id: str) -> StateView | None: ...

    async def put_state(self, v: StateView) -> None:
        """StateView 不含会话标识，实现方应抛 NotImplementedError；
        实际写入用 put_state_for（新增于 W1，接口只增不改）。"""
        ...

    async def put_state_for(self, agent_id: str, aud_id: str,
                            v: StateView) -> None: ...

    async def index_plan(self, plan_id: int, aud_id: str,
                         fire_at: datetime) -> None: ...

    async def drop_plan(self, plan_id: int, aud_id: str) -> None: ...

    async def due_plans(self, now: datetime, *,
                        limit: int) -> list[tuple[int, str]]: ...


@runtime_checkable
class Clock(Protocol):
    def now(self) -> datetime: ...

    async def sleep_ms(self, ms: int) -> None: ...

    async def sleep_until(self, t: datetime) -> None: ...


@runtime_checkable
class JobQueue(Protocol):
    def submit(self, name: str,
               factory: Callable[[], Awaitable[None]]) -> bool:
        """队列满返回 False；调用方不重试。"""
        ...


@runtime_checkable
class SessionLocks(Protocol):
    def lock(self, aud_id: str) -> AbstractAsyncContextManager[None]:
        """按 aud_id 懒创建的会话锁。实现见 runtime/sender.py 的 LockRegistry。"""
        ...


# ---------------------------------------------------------------------------
# 5.3 三个服务端口
# ---------------------------------------------------------------------------


@runtime_checkable
class StatePort(Protocol):
    async def get(self, agent_id: str, aud_id: str) -> StateView: ...

    async def apply(self, e: NewEvent) -> None:
        """写事件后同步缓存（失败无所谓，读时 miss 重算）。"""
        ...

    async def reconcile(self, agent_id: str, aud_id: str) -> ReconcileReport: ...


@runtime_checkable
class PersonaPort(Protocol):
    async def load(self, agent_id: str) -> PersonaProfile: ...

    async def stance_view(self, agent_id: str) -> StanceView: ...

    async def filter_for(self, agent_id: str, aud_id: str) -> AudienceFilter: ...

    async def check_divergence(self, turn: Turn, reply: str) -> None: ...


@runtime_checkable
class LifePort(Protocol):
    async def today(self, agent_id: str, day: date) -> LifeItem | None: ...

    async def support(self, agent_id: str, question: str) -> list[str]:
        """被追问生活细节时的兜底：查图谱与事实表，查不到返回空列表。"""
        ...

    async def nightly(self, agent_id: str, tomorrow: date) -> NightlyReport: ...


# ---------------------------------------------------------------------------
# 10.1 观测
# ---------------------------------------------------------------------------


@runtime_checkable
class RoundTrace(Protocol):
    id: str

    def elapsed_ms(self) -> int: ...

    def note(self, key: str, value: Any) -> None: ...

    def decision(self, payload: Mapping[str, Any]) -> None: ...


@runtime_checkable
class Tracer(Protocol):
    def round(self, plan: StoredPlan) -> AbstractAsyncContextManager[RoundTrace]: ...


@runtime_checkable
class Metrics(Protocol):
    def inc(self, name: str, **labels: str) -> None: ...

    def observe(self, name: str, value: float, **labels: str) -> None: ...


# ---------------------------------------------------------------------------
# Deps：装全部依赖，避免十几个位置参数
# ---------------------------------------------------------------------------


@dataclass
class Deps:
    evt: EventRepo
    plan: PlanRepo
    mem: MemoryRepo
    commit: CommitmentRepo
    state: StatePort
    persona: PersonaPort
    life: LifePort
    llm: LlmPort
    channel: ReplyChannel
    clock: Clock
    cache: Cache
    cfg: Settings
    tracer: Tracer
    metrics: Metrics
    counter: TokenCounter
    jobs: JobQueue
    locks: SessionLocks
    rng: random.Random
