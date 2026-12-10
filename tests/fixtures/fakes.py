"""测试用 Fake 集合（架构 11 章）。

十三协议 + Tracer / Metrics / TokenCounter 全实现。四个必须有真行为：
``FakeEventRepo``（唯一键 + kind 过滤）、``FakeLlmPort``（按轮次返回预设、
可注入超时）、``FakeChannel``（记录每段文本、可注入第 N 段失败）、
``FakeClock``（手动推进、sleep 立即返回）。

其余打桩即可——它们的真实语义由 contract 测试覆盖。
"""
from __future__ import annotations

import random
from collections.abc import Awaitable, Callable, Sequence
from contextlib import AbstractContextManager
from datetime import datetime, timedelta, timezone

from dot.contracts.enums import EvtKind, PlanStatus
from dot.contracts.errors import ProviderTimeout
from dot.contracts.types import (
    ChatMsg,
    Commitment,
    Completion,
    EvtRow,
    InboundMsg,
    LifeItem,
    MemoryQuery,
    NewCommitment,
    NewEvent,
    NewMemory,
    NightlyReport,
    PersonaProfile,
    PurgeReport,
    RawHit,
    SendOutcome,
    Settings,
    StanceView,
    StateView,
    StoredPlan,
    default_settings,
)
from tests.fixtures.builders import T0, persona

UTC = timezone.utc


# ---------------------------------------------------------------------------
# 事件与计划
# ---------------------------------------------------------------------------


class FakeEventRepo:
    """内存事件表：唯一键校验 + 按 kind 过滤 + 序列号单调。"""

    def __init__(self) -> None:
        self.rows: list[EvtRow] = []
        self._keys: dict[tuple[str, str, str], int] = {}
        self._seq: dict[tuple[str, str], int] = {}

    async def append(self, e: NewEvent) -> int:
        key = (e.agent_id, e.aud_id, e.idem_key)
        if key in self._keys:
            return self._keys[key]
        k2 = (e.agent_id, e.aud_id)
        seq = self._seq.get(k2, 0) + 1
        self._seq[k2] = seq
        row = EvtRow(agent_id=e.agent_id, aud_id=e.aud_id, seq_aud=seq,
                     ts=e.ts, day_local=e.ts.date(), kind=e.kind,
                     payload=dict(e.payload), idem_key=e.idem_key,
                     visibility=e.visibility, immutable=e.immutable,
                     retracted=False)
        self.rows.append(row)
        self._keys[key] = seq
        return seq

    async def recent(self, agent_id: str, aud_id: str, *,
                     limit: int) -> list[EvtRow]:
        got = [r for r in self.rows
               if r.agent_id == agent_id and r.aud_id == aud_id]
        return got[-limit:]

    async def window(self, agent_id: str, aud_id: str, start: datetime,
                     end: datetime, kinds: Sequence[EvtKind]) -> list[EvtRow]:
        want = set(kinds)
        return [r for r in self.rows
                if r.agent_id == agent_id and r.aud_id == aud_id
                and start <= r.ts <= end and r.kind in want]

    async def after(self, agent_id: str, aud_id: str, seq: int,
                    kinds: Sequence[EvtKind]) -> list[EvtRow]:
        want = set(kinds)
        return [r for r in self.rows
                if r.agent_id == agent_id and r.aud_id == aud_id
                and r.seq_aud > seq and r.kind in want]

    async def mark_retracted(self, agent_id: str, aud_id: str,
                             msg_id: str) -> bool:
        for i, r in enumerate(self.rows):
            if r.agent_id == agent_id and r.aud_id == aud_id \
                    and r.idem_key == msg_id and r.kind is EvtKind.RECV:
                self.rows[i] = _replace(r, retracted=True)
                return True
        return False

    async def max_seq(self, agent_id: str, aud_id: str) -> int:
        return self._seq.get((agent_id, aud_id), 0)

    async def conversations(self, agent_id: str) -> list[str]:
        return sorted({r.aud_id for r in self.rows if r.agent_id == agent_id})

    async def unextracted(self, agent_id: str, aud_id: str, since: datetime,
                          limit: int = 200) -> list[EvtRow]:
        return [r for r in self.rows
                if r.agent_id == agent_id and r.aud_id == aud_id
                and r.kind is EvtKind.RECV and r.ts >= since
                and not bool(r.payload.get("extracted"))][:limit]

    async def mark_extracted(self, agent_id: str, aud_id: str,
                             seq_aud: int) -> None:
        for i, r in enumerate(self.rows):
            if r.agent_id == agent_id and r.aud_id == aud_id \
                    and r.seq_aud == seq_aud:
                payload = dict(r.payload)
                payload["extracted"] = True
                self.rows[i] = _replace(r, payload=payload)
                return

    def of_kind(self, kind: EvtKind, aud_id: str | None = None) -> list[EvtRow]:
        return [r for r in self.rows if r.kind is kind
                and (aud_id is None or r.aud_id == aud_id)]


class FakePlanRepo:
    def __init__(self) -> None:
        self.plans: dict[int, StoredPlan] = {}
        self._next = 1

    async def put(self, p: StoredPlan) -> int:
        pid = p.id or self._next
        self._next = max(self._next, pid) + 1
        self.plans[pid] = _with_id(p, pid)
        return pid

    async def get(self, plan_id: int) -> StoredPlan | None:
        return self.plans.get(plan_id)

    async def supersede(self, aud_id: str, keep_id: int) -> int:
        n = 0
        for pid, p in list(self.plans.items()):
            if p.aud_id == aud_id and p.status is PlanStatus.PENDING \
                    and pid != keep_id:
                self.plans[pid] = _with_status(p, PlanStatus.SUPERSEDED)
                n += 1
        return n

    async def transit(self, plan_id: int, frm: PlanStatus,
                      to: PlanStatus) -> bool:
        p = self.plans.get(plan_id)
        if p is None or p.status is not frm:
            return False
        self.plans[plan_id] = _with_status(p, to)
        return True

    async def due(self, now: datetime, *, limit: int) -> list[StoredPlan]:
        got = [p for p in self.plans.values()
               if p.status is PlanStatus.PENDING and p.fire_at <= now]
        return sorted(got, key=lambda p: p.fire_at)[:limit]

    async def stale_sending(self, older_than: datetime) -> list[StoredPlan]:
        return [p for p in self.plans.values()
                if p.status is PlanStatus.SENDING and p.updated_at < older_than]

    async def all_pending(self, limit: int = 5000) -> list[StoredPlan]:
        got = [p for p in self.plans.values() if p.status is PlanStatus.PENDING]
        return got[:limit]

    async def counts_by_status(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for p in self.plans.values():
            out[p.status.value] = out.get(p.status.value, 0) + 1
        return out


# ---------------------------------------------------------------------------
# 记忆、承诺、人格、生活
# ---------------------------------------------------------------------------


class FakeMemoryRepo:
    def __init__(self) -> None:
        self.items: list[NewMemory] = []

    async def search(self, q: MemoryQuery) -> list[RawHit]:
        out: list[RawHit] = []
        for i, m in enumerate(self.items):
            if m.agent_id != q.agent_id:
                continue
            if m.visibility != "global" and m.aud_id != q.aud_id:
                continue
            sim = 0.9 if q.text and q.text[:2] in m.content else 0.5
            out.append(RawHit(id=i + 1, content=m.content, ts=m.ts, sim=sim,
                              salience=m.salience,
                              related=1.0 if m.aud_id == q.aud_id else 0.3,
                              source_aud=m.aud_id, immutable=m.immutable,
                              visibility=m.visibility))
        return out[:q.limit]

    async def add(self, items: Sequence[NewMemory]) -> int:
        self.items.extend(items)
        return len(items)

    async def purge(self, agent_id: str, aud_id: str) -> PurgeReport:
        keep = [m for m in self.items
                if not (m.agent_id == agent_id and m.aud_id == aud_id)]
        removed = len(self.items) - len(keep)
        self.items = keep
        return PurgeReport(evt=0, memory=removed, said_log=0, plans=0,
                           summaries=0)

    def seed(self, content: str, aud_id: str = "wx:u1",
             visibility: str = "private", salience: float = 0.8) -> None:
        self.items.append(NewMemory(
            agent_id="wx:me", aud_id=aud_id, content=content, ts=T0,
            salience=salience, immutable=False, visibility=visibility,
            source_seq=1, embedding=None))


class FakeCommitmentRepo:
    def __init__(self) -> None:
        self.items: dict[int, Commitment] = {}
        self._next = 1

    async def add(self, c: NewCommitment) -> int:
        cid = self._next
        self._next += 1
        self.items[cid] = Commitment(id=cid, agent_id=c.agent_id,
                                     aud_id=c.aud_id, content=c.content,
                                     due_at=c.due_at, status="pending")
        return cid

    async def due(self, now: datetime) -> list[Commitment]:
        return [c for c in self.items.values()
                if c.status == "pending" and c.due_at <= now]

    async def mark(self, cid: int, status: str) -> None:
        c = self.items.get(cid)
        if c is not None:
            self.items[cid] = Commitment(c.id, c.agent_id, c.aud_id,
                                         c.content, c.due_at, status)

    async def recent_unanswered(self, aud_id: str) -> Commitment | None:
        sent = [c for c in self.items.values()
                if c.aud_id == aud_id and c.status == "sent"]
        return sent[-1] if sent else None

    async def purge_aud(self, aud_id: str) -> int:
        keep = {k: v for k, v in self.items.items() if v.aud_id != aud_id}
        n = len(self.items) - len(keep)
        self.items = keep
        return n


class FakePersona:
    """PersonaPort：默认人格 + 空立场，可指定立场与滤镜。"""

    def __init__(self, profile: PersonaProfile | None = None,
                 stances: StanceView | None = None) -> None:
        self._profile = profile or persona()
        self._stances = stances or StanceView(stances={})
        self.divergence_calls: list[tuple[str, str]] = []

    async def load(self, agent_id: str) -> PersonaProfile:
        return self._profile

    async def stance_view(self, agent_id: str) -> StanceView:
        return self._stances

    async def filter_for(self, agent_id: str, aud_id: str):
        from dot.contracts.types import AudienceFilter
        return AudienceFilter(aud_id=aud_id, closeness=0.5, face_saving=0.5)

    async def check_divergence(self, turn, reply: str) -> None:
        self.divergence_calls.append((turn.text, reply))


class FakeLife:
    def __init__(self) -> None:
        self.items: dict[str, LifeItem] = {}

    async def today(self, agent_id: str, day) -> LifeItem | None:
        return self.items.get(day.isoformat())

    async def support(self, agent_id: str, question: str) -> list[str]:
        return [v.content for v in self.items.values() if question[:2] in v.content]

    async def nightly(self, agent_id: str, tomorrow) -> NightlyReport:
        return NightlyReport(generated=0, accepted=0, rejected=(),
                             arcs_advanced=0)

    async def ensure_arcs(self, agent_id: str) -> int:
        return 2


# ---------------------------------------------------------------------------
# 模型、通道、时钟、缓存、队列、锁、观测
# ---------------------------------------------------------------------------


class FakeLlm:
    """按轮次类型返回预设文本；可注入超时；记录调用。"""

    def __init__(self, reply: str = "嗯嗯，我在听") -> None:
        self.reply = reply
        self.calls: list[list[ChatMsg]] = []
        self.models: list[str] = []
        self.image_urls: list[list[str]] = []
        self.timeout_models: set[str] = set()
        self.extract_lines: list[str] = []
        self._seq = 0

    async def complete(self, messages: Sequence[ChatMsg], *, model_id: str,
                       max_tokens: int = 512, temperature: float = 0.8,
                       no_think: bool = True,
                       image_urls: Sequence[str] = ()) -> Completion:
        self.calls.append(list(messages))
        self.models.append(model_id)
        self.image_urls.append(list(image_urls))
        if model_id in self.timeout_models:
            raise ProviderTimeout(f"{model_id} 超时（注入）")
        self._seq += 1
        text = self._reply_for(messages)
        return Completion(text=text, model_id=model_id,
                          tokens_in=100, tokens_out=len(text), cost=0.001,
                          finish_reason="stop")

    def _reply_for(self, messages: Sequence[ChatMsg]) -> str:
        joined = "\n".join(m.content for m in messages)
        if "提取" in joined and "事实" in joined:
            return "\n".join(self.extract_lines) if self.extract_lines else ""
        if "压缩" in joined:
            return "今天聊了会儿，还行"
        return self.reply

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [[0.1] * 8 for _ in texts]


class FakeChannel:
    """记录每段发出的文本；可注入第 N 段失败（0 起）。"""

    def __init__(self) -> None:
        self.sent: list[tuple[str, str]] = []
        self.fail_at: set[int] = set()
        self._n = 0

    async def push(self, aud_id: str, text: str) -> SendOutcome:
        idx = self._n
        self._n += 1
        if idx in self.fail_at:
            return SendOutcome(ok=False, reason="injected")
        self.sent.append((aud_id, text))
        return SendOutcome(ok=True, platform_msg_id=f"p{idx}")

    def text_of(self, aud_id: str | None = None) -> str:
        return "".join(t for a, t in self.sent
                       if aud_id is None or a == aud_id)


class FakeClock:
    def __init__(self, start: datetime = T0) -> None:
        self.t = start
        self.sleeps: list[int] = []

    def now(self) -> datetime:
        return self.t

    async def sleep_ms(self, ms: int) -> None:
        self.sleeps.append(ms)
        if ms > 0:
            self.t = self.t + timedelta(milliseconds=ms)

    async def sleep_until(self, t: datetime) -> None:
        if t > self.t:
            self.t = t

    def advance(self, **kw: float) -> None:
        self.t = self.t + timedelta(**kw)


class FakeCache:
    def __init__(self) -> None:
        self.states: dict[tuple[str, str], StateView] = {}
        self.seqs: dict[tuple[str, str], int] = {}
        self.index: dict[int, tuple[str, datetime]] = {}

    async def next_seq(self, agent_id: str, aud_id: str) -> int:
        k = (agent_id, aud_id)
        self.seqs[k] = self.seqs.get(k, 0) + 1
        return self.seqs[k]

    async def get_state(self, agent_id: str, aud_id: str) -> StateView | None:
        return self.states.get((agent_id, aud_id))

    async def put_state(self, v: StateView) -> None:
        raise NotImplementedError("用 put_state_for")

    async def put_state_for(self, agent_id: str, aud_id: str,
                            v: StateView) -> None:
        self.states[(agent_id, aud_id)] = v

    async def index_plan(self, plan_id: int, aud_id: str, fire_at: datetime,
                         agent_id: str = "") -> None:
        self.index[plan_id] = (aud_id, fire_at)

    async def drop_plan(self, plan_id: int, aud_id: str,
                        agent_id: str = "") -> None:
        self.index.pop(plan_id, None)

    async def due_plans(self, now: datetime, *,
                        limit: int = 64) -> list[tuple[int, str]]:
        got = [(pid, aud) for pid, (aud, at) in self.index.items() if at <= now]
        return got[:limit]

    async def drop_state(self, agent_id: str, aud_id: str) -> None:
        self.states.pop((agent_id, aud_id), None)

    async def rebuild_sched(self, items) -> int:
        self.index = {pid: (aud, at) for pid, aud, _a, at in items}
        return len(items)


class FakeJobs:
    """记录后台任务，测试用 ``await flush()`` 按登记顺序真跑一遍。"""

    def __init__(self) -> None:
        self.names: list[str] = []
        self.pending: list[Callable[[], Awaitable[None]]] = []

    def submit(self, name: str, factory: Callable[[], Awaitable[None]]) -> bool:
        self.names.append(name)
        self.pending.append(factory)
        return True

    async def flush(self) -> None:
        pending, self.pending = self.pending, []
        for factory in pending:
            await factory()


class FakeLocks:
    def __init__(self) -> None:
        import asyncio
        self._locks: dict[str, asyncio.Lock] = {}

    def lock(self, aud_id: str):  # type: ignore[no-untyped-def]
        import asyncio
        got = self._locks.get(aud_id)
        if got is None:
            got = asyncio.Lock()
            self._locks[aud_id] = got
        return got


class RecordingTrace:
    id = "trace-test"

    def __init__(self) -> None:
        self.notes: dict[str, object] = {}
        self.decision_payload: dict[str, object] = {}
        self._ms = 0

    def elapsed_ms(self) -> int:
        self._ms += 100
        return self._ms

    def note(self, key: str, value: object) -> None:
        self.notes[key] = value

    def decision(self, payload) -> None:  # type: ignore[no-untyped-def]
        self.decision_payload.update(dict(payload))


class _Ctx(AbstractContextManager[RecordingTrace]):
    def __init__(self, tr: RecordingTrace) -> None:
        self.tr = tr

    def __enter__(self) -> RecordingTrace:
        return self.tr

    def __exit__(self, *exc: object) -> None:
        return None


class RecordingTracer:
    def __init__(self) -> None:
        self.rounds: list[RecordingTrace] = []

    def round(self, plan: StoredPlan) -> AbstractContextManager[RecordingTrace]:
        tr = RecordingTrace()
        self.rounds.append(tr)
        return _Ctx(tr)

    @property
    def last(self) -> RecordingTrace:
        return self.rounds[-1]


class CharCounter:
    def count(self, text: str, model_id: str) -> int:
        return len(text)


class FakeMetrics:
    def __init__(self) -> None:
        from dot.infra.telemetry import InProcMetrics
        self._inner = InProcMetrics()

    def inc(self, name: str, **labels: str) -> None:
        self._inner.inc(name, **labels)

    def observe(self, name: str, value: float, **labels: str) -> None:
        self._inner.observe(name, value, **labels)

    @property
    def counters(self) -> dict[str, int]:
        return self._inner.counters


# ---------------------------------------------------------------------------
# 装配
# ---------------------------------------------------------------------------


def build_fake_deps(*, reply: str = "嗯嗯，我在听",
                    cfg: Settings | None = None,
                    persona_port: FakePersona | None = None,
                    seed_memory: Sequence[tuple[str, str]] = (),
                    seed_all: bool = True) -> tuple[object, object]:
    """返回 (Deps, 组件包)。组件包里有各 Fake，方便断言。

    用真实 StateService 拼装状态（缓存 + 事件折叠），其余全 Fake。
    """
    from dot.infra.service_state import StateService

    settings = cfg or default_settings()
    clock = FakeClock()
    cache = FakeCache()
    evt = FakeEventRepo()
    plan = FakePlanRepo()
    mem = FakeMemoryRepo()
    commit = FakeCommitmentRepo()
    llm = FakeLlm(reply)
    channel = FakeChannel()
    jobs = FakeJobs()
    locks = FakeLocks()
    tracer = RecordingTracer()
    metrics = FakeMetrics()
    state_service = StateService(cache, evt, clock, settings)

    for content, aud in seed_memory:
        mem.seed(content, aud)

    from dot.contracts.ports import Deps
    deps = Deps(
        evt=evt, plan=plan, mem=mem, commit=commit,
        state=state_service, persona=persona_port or FakePersona(),
        life=FakeLife(), llm=llm, channel=channel, clock=clock, cache=cache,
        cfg=settings, tracer=tracer, metrics=metrics, counter=CharCounter(),
        jobs=jobs, locks=locks, rng=random.Random(42),
    )

    class Bundle:
        pass

    b = Bundle()
    b.deps = deps
    b.evt = evt
    b.plan = plan
    b.mem = mem
    b.commit = commit
    b.llm = llm
    b.channel = channel
    b.clock = clock
    b.cache = cache
    b.jobs = jobs
    b.tracer = tracer
    b.metrics = metrics
    b.cfg = settings
    b.persona = deps.persona
    b.seed_all = seed_all
    return deps, b


def _replace(r: EvtRow, **kw: object) -> EvtRow:
    from dataclasses import replace
    return replace(r, **kw)  # type: ignore[arg-type]


def _with_id(p: StoredPlan, pid: int) -> StoredPlan:
    from dataclasses import replace
    return replace(p, id=pid)


def _with_status(p: StoredPlan, st: PlanStatus) -> StoredPlan:
    from dataclasses import replace
    return replace(p, status=st)


def inbound(text: str = "在干嘛呢", mid: str = "m1",
            ts: datetime | None = None, aud: str = "wx:u1",
            images: tuple[str, ...] | list[str] = (),
            is_group: bool = False, is_at: bool = False,
            sender_name: str = "") -> InboundMsg:
    return InboundMsg(agent_id="wx:me", aud_id=aud, message_id=mid,
                      sender_id="u1", ts=ts or T0, text=text,
                      images=tuple(images), is_group=is_group, is_at=is_at,
                      sender_name=sender_name)


__all__ = [
    "FakeEventRepo", "FakePlanRepo", "FakeMemoryRepo", "FakeCommitmentRepo",
    "FakePersona", "FakeLife", "FakeLlm", "FakeChannel", "FakeClock",
    "FakeCache", "FakeJobs", "FakeLocks", "RecordingTracer", "CharCounter",
    "FakeMetrics", "build_fake_deps", "inbound",
]
