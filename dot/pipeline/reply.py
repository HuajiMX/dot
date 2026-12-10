"""一轮回复的完整编排（架构 5.5、6.2，设计第 9 章）。

这个文件有两个组件：
- ``Generator``：分级生成（闲聊 small / 正常 mid / 情感 high 三候选），
  清洗与分段交给 domain/clean；
- ``ReplyOrchestrator``：``on_fire`` 是第 ⑦~⑪ 步的唯一实现，步骤顺序写死；
  ``sender`` 只负责「什么时候调它」和「这轮要不要取消」，不实现任何步骤。

出口校验（设计底线 9）在 ``build_prompt`` 末尾立刻做：装配完就查，
不给中间态留窗口。
"""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Sequence
from datetime import timedelta

from dot.contracts.enums import EvtKind, PlanStatus, Tier, TurnKind
from dot.contracts.errors import Alert, LeakDetected
from dot.contracts.ports import Deps
from dot.contracts.types import (
    ChatMsg,
    DialogueLine,
    Draft,
    MemoryHit,
    MemoryQuery,
    NewEvent,
    PromptPack,
    RecheckResult,
    RoundResult,
    StateView,
    StoredPlan,
    Turn,
    UserAffect,
)
from dot.domain import affect as affect_domain
from dot.domain import clean as clean_domain
from dot.domain import delay as delay_domain
from dot.domain import empathy as empathy_domain
from dot.domain import prompt as prompt_domain
from dot.domain import scoring, stance
from dot.pipeline import ingest
from dot.pipeline.memory_ops import MemoryOps

# 最近对话轮数上限（第 6 段预算内由 prompt 裁剪决定实际条数）
RECENT_TURNS = 8

# 情感轮次的候选数（设计 9.2：只限高价值轮次）
EMOTIONAL_CANDIDATES = 3


def _model_of(kind: TurnKind, cfg) -> str:  # type: ignore[no-untyped-def]
    if kind is TurnKind.CHITCHAT:
        return cfg.provider_small
    if kind is TurnKind.EMOTIONAL:
        return cfg.provider_high
    return cfg.provider_mid


class Generator:
    """生成策略。不是纯函数（要调模型），也不是适配（要选档与降级）。"""

    def __init__(self, llm, cfg, counter, metrics=None,
                 logger: logging.Logger | None = None) -> None:
        self._llm = llm
        self._cfg = cfg
        self._counter = counter
        self._metrics = metrics
        self._sem = asyncio.Semaphore(cfg.gen_concurrency)
        self.log = logger or logging.getLogger("dot")

    async def produce(self, pack: PromptPack, kind: TurnKind, style,  # type: ignore[no-untyped-def]
                      images: Sequence[str] = ()) -> Draft:
        model_id = _model_of(kind, self._cfg)
        messages = _to_messages(pack)
        candidates = EMOTIONAL_CANDIDATES if kind is TurnKind.EMOTIONAL else 1
        try:
            drafts = await self._generate(messages, model_id, style, candidates,
                                          images)
        except Alert:
            if kind is not TurnKind.EMOTIONAL:
                raise
            # 大模型超时：降级中模型单候选（架构 9 章降级矩阵）
            self.log.warning("高档模型失败，降级中模型单候选")
            if self._metrics is not None:
                self._metrics.inc("gen_degraded")
            drafts = await self._generate(messages, self._cfg.provider_mid,
                                          style, 1, images)
        return clean_domain.pick_best(drafts, style)

    async def _generate(self, messages: Sequence[ChatMsg], model_id: str,
                        style, n: int,  # type: ignore[no-untyped-def]
                        images: Sequence[str] = ()) -> list[Draft]:
        async def one() -> Draft:
            async with self._sem:
                kwargs: dict = {}
                if images:
                    # 只随本轮 user 消息传图（deepseek 要求图在 user 侧，
                    # AstrBot text_chat 的 image_urls 会拼进 prompt 那条）
                    kwargs["image_urls"] = list(images)
                got = await self._llm.complete(
                    messages, model_id=model_id,
                    # 中文一字约 1.5~2 token；换行分条最多三条，
                    # 按单条字数的五倍留余量，卡上限会把话截半
                    max_tokens=max(style.max_reply_chars * 5, 160),
                    temperature=0.9, no_think=True, **kwargs)
            return Draft(text=got.text, model_id=got.model_id,
                         cost=got.cost, finish_reason=got.finish_reason)

        if n == 1:
            return [await one()]
        results = await asyncio.gather(*(one() for _ in range(n)),
                                       return_exceptions=True)
        ok = [r for r in results if isinstance(r, Draft)]
        if not ok:
            first = next((r for r in results if isinstance(r, BaseException)), None)
            raise Alert(f"全部候选失败：{first}")
        return ok


def _to_messages(pack: PromptPack) -> list[ChatMsg]:
    """七段 → system + 多轮对话。

    历史必须展开成 user/assistant 交替的真实消息轮次，最后一轮 user 是
    本轮原话。把历史压成一条 user 文本时，模型分不清「聊过的」和「待
    回答的」，每轮都把历史逐条重答再拼成一段——deepseek 必现，strong
    模型也只能靠猜。

    第 6 段渲染文本只用于 token 预算和 trace，不进 messages。
    """
    by_idx = {p.idx: p for p in pack.parts}
    system = "\n\n".join(
        by_idx[i].text for i in range(1, 10)
        if i in by_idx and i != 6)
    msgs = [ChatMsg(role="system", content=system)]
    for ln in pack.dialogue:
        msgs.append(ChatMsg(
            role="assistant" if ln.role == "你" else "user",
            content=ln.text))
    if pack.current:
        msgs.append(ChatMsg(role="user", content=pack.current))
    elif not pack.dialogue:
        # 没有结构化历史也没有本轮原话（理论上不该发生）：退回单 user
        msgs.append(ChatMsg(role="user",
                            content=by_idx.get(6).text if 6 in by_idx else ""))
    return msgs


class ReplyOrchestrator:
    """`on_fire` 的唯一实现。"""

    def __init__(self, d: Deps) -> None:
        self.d = d
        self.gen = Generator(d.llm, d.cfg, d.counter, d.metrics)
        self.memops = MemoryOps(d)
        self.log = logging.getLogger("dot")

    # ---- 到点发送 ----
    async def on_fire(self, plan: StoredPlan,
                      is_cancelled: Callable[[int], bool] = lambda _p: False
                      ) -> RoundResult:
        with self.d.tracer.round(plan) as tr:
            rc = await self.recheck(plan)
            if not rc.proceed or rc.turn is None:
                await self._close(plan, PlanStatus.SUPERSEDED)
                return RoundResult("skipped", tr.id)
            if is_cancelled(plan.id):
                await self._close(plan, PlanStatus.SUPERSEDED)
                return RoundResult("skipped", tr.id)

            turn = rc.turn
            now = self.d.clock.now()
            state = await self.d.state.get(plan.agent_id, plan.aud_id)
            profile = await self.d.persona.load(plan.agent_id)
            recent = await self.recent_turns(plan.agent_id, plan.aud_id)
            affect = affect_domain.read(turn, recent, now)

            try:
                pack = await self.build_prompt(plan, turn, state, affect, profile)
            except LeakDetected as exc:
                # 出口校验失败：丢弃本轮，不发送（架构 9 章）
                self.log.error("出口校验拦截 aud=%s：%s", plan.aud_id, exc)
                self.d.metrics.inc("leak_detected")
                await self._close(plan, PlanStatus.FAILED)
                return RoundResult("leaked", tr.id)

            try:
                draft = await self.gen.produce(pack, plan.kind, profile.style,
                                               images=turn.images)
            except Alert as exc:
                self.log.warning("生成失败 aud=%s：%s", plan.aud_id, exc)
                await self._close(plan, PlanStatus.FAILED)
                return RoundResult("failed", tr.id)

            text, rules = clean_domain.clean_report(draft.text, profile.style)
            segs = clean_domain.split(text, profile.style, self.d.cfg.split)
            if not segs:
                await self._close(plan, PlanStatus.FAILED)
                return RoundResult("failed", tr.id)

            wait = delay_domain.post_gen_wait_ms(
                plan.base_ms, len(text), tr.elapsed_ms(), self.d.cfg.delay)
            await self.d.clock.sleep_ms(wait)

            res = await self._send(plan, segs, is_cancelled, tr)
            self._trace(plan, tr, affect, pack, draft, text, segs,
                        wait, rules)
            if res.status in ("sent", "cancelled"):
                self._post_jobs(turn, text)
            return res

    async def _send(self, plan: StoredPlan, segs: Sequence[str],
                    is_cancelled: Callable[[int], bool], tr) -> RoundResult:  # type: ignore[no-untyped-def]
        """首段 → SENT 记账 → 后续段（段间可取消）。"""
        out = await self.d.channel.push(plan.aud_id, segs[0])
        if not out.ok:
            await self.d.evt.append(NewEvent.send_fail(plan, out.reason, 0))
            await self._close(plan, PlanStatus.FAILED)
            return RoundResult("failed", tr.id)

        # 首段成功即置 SENT 并记账（架构 6.2：已经开始对外说话）
        await self.d.plan.transit(plan.id, PlanStatus.SENDING, PlanStatus.SENT)
        await self.d.evt.append(NewEvent.sent(plan, segs))

        cancelled = False
        for i, seg in enumerate(segs[1:], start=1):
            if is_cancelled(plan.id):
                cancelled = True
                tr.note("cancelled_at", i)
                break
            gap = self.d.rng.randint(self.d.cfg.split.gap_min_ms,
                                     self.d.cfg.split.gap_max_ms)
            await self.d.clock.sleep_ms(gap)
            res = await self.d.channel.push(plan.aud_id, seg)
            if not res.ok:
                # 后续段失败只记账，主状态保持 SENT（用户已看到前半句）
                await self.d.evt.append(NewEvent.send_fail(plan, res.reason, i))
                break

        return RoundResult("cancelled" if cancelled else "sent", tr.id,
                           len(segs), 0)

    async def _close(self, plan: StoredPlan, to: PlanStatus) -> None:
        await self.d.plan.transit(plan.id, PlanStatus.SENDING, to)

    def _post_jobs(self, turn: Turn, text: str) -> None:
        """抽取与立场比对投后台（不影响用户看到什么）。"""
        self.d.jobs.submit("extract", lambda: self.memops.extract(turn, text))
        self.d.jobs.submit("divergence",
                           lambda: self.d.persona.check_divergence(turn, text))

    # ---- 重查 ----
    async def recheck(self, plan: StoredPlan) -> RecheckResult:
        """撤回、新消息、话轮是否还在（架构 5.5）。任意一条命中就不发。"""
        turn = await self._load_turn(plan)
        if turn is None:
            return RecheckResult(False, "retracted", None)

        newer = await self.d.evt.after(plan.agent_id, plan.aud_id,
                                       turn.seq_to, [EvtKind.RECV])
        if newer:
            return RecheckResult(False, "newer_msg", turn)
        return RecheckResult(True, "ok", turn)

    async def _load_turn(self, plan: StoredPlan) -> Turn | None:
        """重建计划对应的那个话轮。

        话轮在**计划创建时刻冻结**：创建之后到达的消息属于更新的消息，
        不能吸进本计划的窗口，否则 recheck 永远看不到「更新的消息」。
        """
        rows = await self.d.evt.recent(plan.agent_id, plan.aud_id, limit=200)
        recv = [r for r in rows if r.kind is EvtKind.RECV]
        anchor = next((r for r in recv if r.idem_key == plan.anchor_msg_id), None)
        if anchor is None or anchor.retracted:
            return None

        end = max(plan.created_at, anchor.ts)
        window = [r for r in ingest.burst_of(recv, anchor)
                  if r.ts <= end and not r.retracted]
        if not window:
            return None
        return _turn_of(window, plan.anchor_msg_id)

    async def recent_turns(self, agent_id: str, aud_id: str,
                           limit: int = RECENT_TURNS) -> list[Turn]:
        rows = await self.d.evt.recent(agent_id, aud_id, limit=limit * 3)
        recv = [r for r in rows if r.kind is EvtKind.RECV and not r.retracted]
        turns = _aggregate(recv)
        return turns[-limit:]

    async def dialogue_lines(self, agent_id: str, aud_id: str, *,
                             before_seq: int | None = None,
                             limit: int = RECENT_TURNS,
                             ) -> tuple[DialogueLine, ...]:
        """第 6 段的素材：带角色的对话历史（含自己发过的话）。

        必须包含「你」的行：只给对方的消息，模型不知道哪些已经回过了，
        每轮都会把历史里最近几条一起重答，串成一段胡话。

        ``before_seq`` 用来排除本轮（含本轮之后）的事件——当前这句话由
        第 7 段单独点出，不能又说它是「历史」。
        """
        rows = await self.d.evt.recent(agent_id, aud_id, limit=limit * 6)
        if before_seq is not None:
            rows = [r for r in rows if int(r.seq_aud) < before_seq]
        recv = [r for r in rows if r.kind is EvtKind.RECV and not r.retracted]
        sent = [r for r in rows if r.kind is EvtKind.SENT and not r.retracted]

        items: list[tuple[int, DialogueLine]] = []
        if recv and any(bool(r.payload.get("is_group")) for r in recv):
            # 群聊逐行带昵称：一次连发可能混着多个人，按话轮合会张冠李戴
            for r in recv:
                text = str(r.payload.get("text", "")).strip()
                if not text:
                    continue
                name = str(r.payload.get("sender_name", "") or "").strip()
                role = f"对方·{name}" if name else "对方"
                items.append((int(r.seq_aud), DialogueLine(role, text)))
        else:
            items.extend(
                (int(t.seq_to), DialogueLine("对方", t.text))
                for t in _aggregate(recv) if t.text)
        for r in sent:
            segs = r.payload.get("segments") or []
            # 多条消息按原样换行还原：模型看到自己过去就是一行一条，
            # 才会延续这个格式（换行=分条，prompt 平台规则第 3 条）
            text = "\n".join(str(s) for s in segs if str(s).strip()).strip()
            if text:
                items.append((int(r.seq_aud), DialogueLine("你", text)))
        items.sort(key=lambda x: x[0])
        return tuple(line for _, line in items[-limit:])

    # ---- prompt ----
    async def build_prompt(self, plan: StoredPlan, turn: Turn, state: StateView,
                           affect: UserAffect, profile) -> PromptPack:  # type: ignore[no-untyped-def]
        now = self.d.clock.now()
        raw = await self.d.mem.search(MemoryQuery(
            agent_id=plan.agent_id, aud_id=plan.aud_id,
            text=turn.text, now=now))
        cut = self.d.cfg.tier_cut_default
        hits = scoring.to_hits(raw, now, self.d.cfg.score, cut)
        kept = tuple(h for h in hits if h.tier is not Tier.SKIP)[:8]

        emp = empathy_domain.decide(affect, state)
        expr = stance.express(await self.d.persona.stance_view(plan.agent_id),
                              await self.d.persona.filter_for(
                                  plan.agent_id, plan.aud_id))
        dialogue = await self.dialogue_lines(plan.agent_id, plan.aud_id,
                                             before_seq=turn.seq_from)
        pack = prompt_domain.build(
            prompt_input(profile, expr, state, emp, kept, dialogue,
                         affect, turn),
            self.d.cfg.prompt_budget_tokens, self.d.counter, now=now)
        assert_no_leak(pack, kept, plan.aud_id)
        return pack

    async def recheck_affect(self, turn: Turn) -> None:
        """低置信情绪的后台补判：结果只影响下一轮（设计 6.2）。"""
        recent = await self.recent_turns(turn.agent_id, turn.aud_id)
        got = affect_domain.read(turn, recent, self.d.clock.now())
        self.d.metrics.inc("affect_recheck",
                           confidence="low" if got.confidence < 0.5 else "ok")

    # ---- trace ----
    def _trace(self, plan: StoredPlan, tr, affect: UserAffect,
               pack: PromptPack, draft: Draft, text: str,
               segs: Sequence[str], wait: int,
               rules: Sequence[str]) -> None:  # type: ignore[no-untyped-def]
        try:
            tr.decision({
                "action": "reply", "kind": plan.kind.value,
                "reason": affect.label.value,
                "pipe_ms": tr.elapsed_ms(), "waited_ms": wait,
                "target_total_ms": plan.base_ms + len(text) * self.d.cfg.delay.type_ms_per_char,
                "segments": len(segs), "first_seg_len": len(segs[0]),
                "memory_ids": list(pack.memory_ids),
                "tiers": [h.tier.name.lower() for h in pack.memories],
                "dropped": list(pack.dropped),
                "clean_rules": list(rules),
                "model_id": draft.model_id, "cost": draft.cost,
                "reply_len": len(text),
            })
        except Exception as exc:  # noqa: BLE001 - 观测失败不影响发送
            self.log.warning("trace 记录失败：%s", exc)


def _aggregate(rows: Sequence) -> list[Turn]:  # type: ignore[type-arg]
    """把 RECV 行按 5 秒窗口聚合成话轮（读取侧视图）。"""
    turns: list[Turn] = []
    cur: list = []  # type: ignore[type-arg]
    for r in rows:
        if cur and (r.ts - cur[-1].ts) > timedelta(seconds=5):
            turns.append(_turn_of(cur))
            cur = []
        cur.append(r)
    if cur:
        turns.append(_turn_of(cur))
    return turns


def _turn_of(rows: Sequence, anchor_msg_id: str | None = None) -> Turn:  # type: ignore[type-arg]
    first = rows[0]
    speakers: list[str] = []
    for r in rows:
        name = str(r.payload.get("sender_name", "") or "").strip()
        if name and name not in speakers:
            speakers.append(name)
    return Turn(
        agent_id=first.agent_id, aud_id=first.aud_id,
        anchor_msg_id=anchor_msg_id or first.idem_key,
        msg_ids=tuple(mid for r in rows
                      for mid in (r.payload.get("msg_ids") or [r.idem_key])),
        ts=first.ts,
        text="".join(str(r.payload.get("text", "")) for r in rows),
        is_voice=any(bool(r.payload.get("is_voice")) for r in rows),
        seq_from=min(int(r.seq_aud) for r in rows),
        seq_to=max(int(r.seq_aud) for r in rows),
        images=tuple(str(u) for r in rows
                     for u in (r.payload.get("images") or [])),
        is_group=any(bool(r.payload.get("is_group")) for r in rows),
        is_at=any(bool(r.payload.get("is_at")) for r in rows),
        speakers=tuple(speakers),
    )


def prompt_input(profile, expr, state: StateView, emp, hits: Sequence[MemoryHit],  # type: ignore[no-untyped-def]
                 recent: Sequence[DialogueLine], affect: UserAffect,
                 turn: Turn):  # type: ignore[no-untyped-def]
    """组装 PromptInput。放在这里而不是 domain，是因为它要把多个领域输出拼一起。"""
    from dot.contracts.types import PromptInput
    # 群聊：本轮原话带上说话人昵称，模型才知道这条是谁发的
    current = turn.text
    if turn.is_group and turn.speakers:
        current = f"{turn.speakers[-1]}：{turn.text}"
    return PromptInput(
        profile=profile, expression=expr,
        relationship=state.relationship,
        behavior=prompt_domain.behavior_from(
            emp, state, profile.style.max_reply_chars),
        hits=tuple(hits), recent=tuple(recent),
        instruction=prompt_domain.instruction_from(emp, affect, turn, expr),
        packed_profile=profile.packed,
        current=current,
    )


def assert_no_leak(pack: PromptPack, hits: Sequence[MemoryHit],
                   aud_id: str) -> None:
    """出口校验（设计底线 9）：任一记忆不属于当前会话即抛 LeakDetected。

    在 build_prompt 末尾调用：组装完立刻查，不给中间态留窗口。
    """
    by_id = {h.id: h for h in hits}
    for mid in pack.memory_ids:
        h = by_id.get(mid)
        if h is None:
            continue
        if h.source_aud != aud_id and h.visibility != "global":
            raise LeakDetected(
                f"记忆 {h.id} 来自 {h.source_aud}，不应出现在 {aud_id} 的 prompt")


__all__ = ["Generator", "ReplyOrchestrator", "assert_no_leak"]
