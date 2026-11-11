"""依赖装配（架构 6.1）。

两段式：
- ``assemble(deps, agent_id)`` 只吃已经建好的端口，构造全部编排组件。
  集成测试用 fake Deps 直接调它，不需要 PG/Redis/AstrBot。
- ``build(context, raw_cfg)`` 建连接、装适配、再调 assemble；启动时做三项
  校验（provider 可解析、建表版本、向量维度），任一不过抛 Fatal 拒载。

本文件不 import astrbot（adapter 内部才碰），所以能在无 AstrBot 的环境里测。
"""
from __future__ import annotations

import logging
import random
from dataclasses import dataclass, field
from typing import Any

from dot.contracts.ports import Deps
from dot.contracts.types import Settings
from dot.infra.astrbot_channel import AstrbotChannel
from dot.infra.cache import RedisCache
from dot.infra.clock import SystemClock
from dot.infra.db import Db
from dot.infra.llm import AstrbotLlmPort
from dot.infra.repo_commitment import PgCommitmentRepo
from dot.infra.repo_evt import PgEventRepo
from dot.infra.repo_life import PgLifeRepo
from dot.infra.repo_memory import PgMemoryRepo
from dot.infra.repo_persona import PgPersonaRepo
from dot.infra.repo_plan import PgPlanRepo
from dot.infra.service_life import LifeService
from dot.infra.service_persona import PersonaService
from dot.infra.service_state import StateService
from dot.infra.settings import check_providers, parse
from dot.infra.telemetry import InProcMetrics, PgTracer
from dot.pipeline.ingest import Ingest
from dot.pipeline.recovery import Recovery
from dot.pipeline.reply import ReplyOrchestrator
from dot.pipeline.safety import Safety
from dot.runtime.scheduler import Scheduler
from dot.runtime.sender import LockRegistry, Sender
from dot.runtime.ticker import Ticker
from dot.runtime.workers import WorkerPool

log = logging.getLogger("dot")


@dataclass
class Components:
    """装配完成后交给 DotPlugin 的一整套组件。"""

    deps: Deps
    orchestrator: ReplyOrchestrator
    ingest: Ingest
    safety: Safety
    sender: Sender
    ticker: Ticker
    workers: Any
    recovery: Recovery
    scheduler: Scheduler
    life: LifeService
    agent_id: str
    db: Any = None
    cache: Any = None
    last_affect_confidence: float = 1.0
    _started: bool = field(default=False, repr=False)

    async def start(self) -> None:
        if self._started:
            return
        starter = getattr(self.workers, "start", None)
        if starter is not None:
            await starter()
        await self.recovery.on_startup()
        try:
            await self.life.ensure_arcs(self.agent_id)
        except Exception as exc:  # noqa: BLE001 - 生活内容失败不阻断启动
            log.warning("剧情线初始化失败：%s", exc)
        self.scheduler.register()
        self.ticker.start()
        self._started = True

    async def stop(self) -> None:
        await self.ticker.drain()
        # 在途轮次先收尾，再关连接：否则关库之后还有协程在写
        await self.sender.drain()
        drainer = getattr(self.workers, "drain", None)
        if drainer is not None:
            await drainer()
        if self.cache is not None:
            await self.cache.close()
        if self.db is not None:
            await self.db.close()
        self._started = False


def assemble(deps: Deps, agent_id: str, *, db: Any = None,
             cache: Any = None, life: Any = None,
             workers: Any = None) -> Components:
    """纯装配：只依赖 Deps，便于集成测试。"""
    orchestrator = ReplyOrchestrator(deps)
    ingest = Ingest(deps.evt, deps.cfg, deps.clock)
    safety = Safety(deps.evt, deps.channel, deps.llm, deps.cfg, deps.clock,
                    deps.metrics)
    sender = Sender(deps, orchestrator)
    ticker = Ticker()
    worker_impl = workers if workers is not None else deps.jobs
    recovery = Recovery(deps, agent_id)
    life_service = life
    if life_service is None:
        life_service = _NullLife()
    scheduler = Scheduler(deps, ticker, sender, recovery, life_service,
                          agent_id)
    return Components(
        deps=deps, orchestrator=orchestrator, ingest=ingest, safety=safety,
        sender=sender, ticker=ticker, workers=worker_impl,
        recovery=recovery, scheduler=scheduler, life=life_service,
        agent_id=agent_id, db=db, cache=cache)


class _NullLife:
    """assemble 时没有生活服务（测试）用的空实现。"""

    async def today(self, agent_id: str, day: Any) -> None:
        return None

    async def support(self, agent_id: str, question: str) -> list[str]:
        return []

    async def nightly(self, agent_id: str, tomorrow: Any) -> Any:
        from dot.contracts.types import NightlyReport
        return NightlyReport(generated=0, accepted=0, rejected=(),
                             arcs_advanced=0)

    async def ensure_arcs(self, agent_id: str) -> int:
        return 0


async def build(context: Any, raw_cfg: dict | None = None) -> Components:
    """生产装配：建连接 → 装适配 → 三项启动校验 → assemble。"""
    cfg: Settings = parse(raw_cfg)
    clock = SystemClock()
    metrics = InProcMetrics()

    db = Db(cfg.pg_dsn, cfg.embedding_dim, log)
    await db.connect()
    await db.ensure_schema()          # 建表版本 + 向量维度校验

    cache = RedisCache(cfg.redis_url, log)
    await cache.connect()

    llm = AstrbotLlmPort(context, cfg.embedding_provider, log)
    channel = AstrbotChannel(context, log)

    # 启动校验：四个 provider ID 必须能解析（风险 A4）
    check_providers(cfg, llm.can_resolve)

    evt = PgEventRepo(db, cache, metrics, log)
    plan = PgPlanRepo(db, log)
    mem = PgMemoryRepo(db, llm, log)
    commit = PgCommitmentRepo(db, log)
    persona_repo = PgPersonaRepo(db, log)
    life_repo = PgLifeRepo(db, log)

    state_service = StateService(cache, evt, clock, cfg, log)
    persona_service = PersonaService(persona_repo, state_service, cfg, clock, log)
    life_service = LifeService(life_repo, evt, llm, cfg, clock,
                               random.Random(cfg.rng_seed), log)

    # agent_id 是会话与记忆的分组键：配置写死的最准，其次平台 self_id
    agent_id = str((raw_cfg or {}).get("agent_id", "")
                   or getattr(context, "self_id", "") or "")
    if not agent_id:
        log.warning("未取到 agent_id，退回 default：多实例会共用记忆分组，"
                    "建议在插件配置里显式填写")
        agent_id = "default"
    rng = random.Random(cfg.rng_seed)

    deps = Deps(
        evt=evt, plan=plan, mem=mem, commit=commit,
        state=state_service, persona=persona_service, life=life_service,
        llm=llm, channel=channel, clock=clock, cache=cache, cfg=cfg,
        tracer=PgTracer(db, cfg.trace_sample_rate, log), metrics=metrics,
        counter=_CharCounter(), jobs=WorkerPool(cfg.worker_queue_max, 2,
                                                metrics, log),
        locks=LockRegistry(), rng=rng,
    )

    try:
        await persona_service.load(agent_id)
    except Exception as exc:  # noqa: BLE001 - 首次启动写默认人格可能失败
        log.warning("身份核预载失败（下次读时重试）：%s", exc)

    return assemble(deps, agent_id, db=db, cache=cache, life=life_service,
                    workers=deps.jobs)


class _CharCounter:
    """TokenCounter 的近似实现：中文 1 字 1 token，其余按 4 字符。

    AstrBot provider 没暴露统一 tokenizer，这里保守高估 5%，让裁剪偏严。
    """

    def count(self, text: str, model_id: str) -> int:
        cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
        other = len(text) - cjk
        return int((cjk + other / 4.0) * 1.05) + 1
