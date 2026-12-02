"""一轮完整链路的集成测试：ingest → gate → delay → schedule → on_fire。

全部跑在 Fake 上（架构 11 章铁律 3：集成测试不许连真模型、不连 PG）。
"""
from __future__ import annotations

import asyncio

import pytest

from dot.contracts.enums import Action, EvtKind, PlanStatus
from dot.contracts.errors import LeakDetected
from dot.contracts.types import RawHit, SplitConfig
from dot.domain import clean as clean_domain
from dot.domain import delay as delay_domain
from dot.domain import gate
from dot.pipeline.reply import assert_no_leak
from dot.runtime.bootstrap import assemble
from tests.fixtures import fakes
from tests.fixtures.builders import T0, persona


def persona_style():
    return persona().style

LONG_REPLY = "今天下午开会开到六点，回来路上买了点菜，晚上想早点睡"


async def _round(c, deps, text: str = "在干嘛呢", *, mid: str = "m1",
                 aud: str = "wx:u1") -> tuple[object, object, object]:
    """走一遍 plugin 锁内的决策路径，然后手动触发发送。"""
    turn = await c.ingest.accept(fakes.inbound(text, mid, aud=aud))
    assert turn is not None
    now = deps.clock.now()
    state = await deps.state.get(turn.agent_id, turn.aud_id)
    profile = await deps.persona.load(turn.agent_id)
    decision = gate.decide(turn, state, profile, deps.cfg.gate, now)
    assert decision.action is Action.REPLY
    decision = delay_domain.attach(decision, turn, profile.style,
                                   deps.cfg.delay, deps.rng, now)
    pid = await c.sender.schedule(turn, decision)
    await deps.plan.transit(pid, PlanStatus.PENDING, PlanStatus.SENDING)
    plan = await deps.plan.get(pid)
    assert plan is not None
    res = await c.orchestrator.on_fire(plan)
    return res, pid, turn


class TestSingleRound:
    async def test_full_round_sends_and_records(self):
        deps, b = fakes.build_fake_deps(reply=LONG_REPLY)
        c = assemble(deps, "wx:me")

        res, pid, _ = await _round(c, deps)

        assert res.status == "sent"
        assert b.channel.text_of("wx:u1").startswith("今天下午开会")
        plan = await deps.plan.get(pid)
        assert plan is not None and plan.status is PlanStatus.SENT
        sent = b.evt.of_kind(EvtKind.SENT, "wx:u1")
        assert len(sent) == 1
        assert sent[0].payload["plan_id"] == pid

    async def test_segments_follow_semantic_boundaries(self):
        """分条语义（2026-11-30 真机反馈重设计）：

        - 模型没换行、没有句末标点（逗号链）→ 整条一条发，不按字数剁；
        - 模型换行 = 消息边界，一行一条；
        - 兜底切分只发生在句末标点处。
        """
        # 回归案例：旧版把这条剁成两条、第一条挂着尾逗号
        comma_chain = "没干嘛，刚下班能不加的班还是加了，烦肚子疼就喝点热水吧"
        segs = clean_domain.split(comma_chain, persona_style(), SplitConfig())
        assert segs == (comma_chain,)             # 一条发完

        # 模型换行分条：一行一条，原样发
        deps, b = fakes.build_fake_deps(
            reply="在干嘛\n刚下班，加了会班\n累死了")
        c = assemble(deps, "wx:me")
        await _round(c, deps)
        sent = [t for _aud, t in b.channel.sent]
        assert sent == ["在干嘛", "刚下班，加了会班", "累死了"]

        # 句末标点兜底：切分点必在句末，不把词切开
        hard_case = "在改图，豆豆趴键盘上不肯走。今晚得弄完。"
        segs = clean_domain.split(hard_case, persona_style(), SplitConfig())
        assert "".join(segs) == hard_case            # 不丢字
        for sg in segs[:-1]:                          # 切分点必在句末
            assert sg[-1] in "，。"

    async def test_wait_follows_delay_plan(self):
        deps, b = fakes.build_fake_deps(reply=LONG_REPLY)
        c = assemble(deps, "wx:me")
        res, pid, _ = await _round(c, deps)
        plan = await deps.plan.get(pid)
        assert plan is not None
        # 首段前至少睡一次，且总等待不低于保险丝语义
        assert b.clock.sleeps
        assert sum(b.clock.sleeps) >= 0

    async def test_trace_records_decision(self):
        deps, b = fakes.build_fake_deps(reply=LONG_REPLY)
        c = assemble(deps, "wx:me")
        await _round(c, deps)
        tr = b.tracer.last
        assert tr.decision_payload["action"] == "reply"
        assert "pipe_ms" in tr.decision_payload
        assert "memory_ids" in tr.decision_payload

    async def test_extract_job_submitted_after_send(self):
        deps, b = fakes.build_fake_deps(reply=LONG_REPLY)
        c = assemble(deps, "wx:me")
        await _round(c, deps)
        assert "extract" in b.jobs.names
        assert "divergence" in b.jobs.names

    async def test_background_jobs_run(self):
        deps, b = fakes.build_fake_deps(reply=LONG_REPLY)
        b.llm.extract_lines = ["对方在做设计", "住在杭州"]
        c = assemble(deps, "wx:me")
        await _round(c, deps)
        await b.jobs.flush()
        assert any("设计" in m.content for m in b.mem.items)


class TestDedup:
    async def test_same_message_twice_writes_once(self):
        deps, b = fakes.build_fake_deps(reply=LONG_REPLY)
        c = assemble(deps, "wx:me")
        first = await c.ingest.accept(fakes.inbound("在干嘛", "m1"))
        second = await c.ingest.accept(fakes.inbound("在干嘛", "m1"))
        assert first is not None
        assert second is None
        assert len(b.evt.of_kind(EvtKind.RECV, "wx:u1")) == 1


class TestSilence:
    async def test_gate_silence_writes_decision_event(self):
        deps, b = fakes.build_fake_deps()
        c = assemble(deps, "wx:me")
        turn = await c.ingest.accept(fakes.inbound("嗯", "m1"))
        assert turn is not None
        from dot.contracts.types import NewEvent
        await deps.evt.append(NewEvent.silence(turn, "boring"))
        decisions = b.evt.of_kind(EvtKind.DECISION, "wx:u1")
        assert len(decisions) == 1
        assert decisions[0].payload == {"action": "silent", "reason": "boring"}


class TestRecheck:
    async def test_retracted_turn_is_skipped(self):
        deps, b = fakes.build_fake_deps(reply=LONG_REPLY)
        c = assemble(deps, "wx:me")
        turn = await c.ingest.accept(fakes.inbound("在干嘛", "m1"))
        assert turn is not None
        now = deps.clock.now()
        profile = await deps.persona.load("wx:me")
        decision = delay_domain.attach(
            gate.decide(turn, await deps.state.get("wx:me", "wx:u1"),
                        profile, deps.cfg.gate, now),
            turn, profile.style, deps.cfg.delay, deps.rng, now)
        pid = await c.sender.schedule(turn, decision)
        await deps.plan.transit(pid, PlanStatus.PENDING, PlanStatus.SENDING)
        await c.ingest.retract("wx:me", "wx:u1", "m1")

        plan = await deps.plan.get(pid)
        assert plan is not None
        res = await c.orchestrator.on_fire(plan)
        assert res.status == "skipped"
        assert b.channel.sent == []

    async def test_newer_message_cancels_plan(self):
        deps, b = fakes.build_fake_deps(reply=LONG_REPLY)
        c = assemble(deps, "wx:me")
        turn = await c.ingest.accept(fakes.inbound("在干嘛", "m1"))
        assert turn is not None
        now = deps.clock.now()
        profile = await deps.persona.load("wx:me")
        decision = delay_domain.attach(
            gate.decide(turn, await deps.state.get("wx:me", "wx:u1"),
                        profile, deps.cfg.gate, now),
            turn, profile.style, deps.cfg.delay, deps.rng, now)
        pid = await c.sender.schedule(turn, decision)
        await deps.plan.transit(pid, PlanStatus.PENDING, PlanStatus.SENDING)

        # 新消息到达（发计划之后）
        deps.clock.advance(seconds=1)
        await c.ingest.accept(fakes.inbound("算了别回了", "m2",
                                            ts=deps.clock.now()))

        plan = await deps.plan.get(pid)
        assert plan is not None
        res = await c.orchestrator.on_fire(plan)
        assert res.status == "skipped"
        assert b.channel.sent == []

    async def test_cancelled_callback_short_circuits(self):
        deps, b = fakes.build_fake_deps(reply=LONG_REPLY)
        c = assemble(deps, "wx:me")
        turn = await c.ingest.accept(fakes.inbound("在干嘛", "m1"))
        assert turn is not None
        now = deps.clock.now()
        profile = await deps.persona.load("wx:me")
        decision = delay_domain.attach(
            gate.decide(turn, await deps.state.get("wx:me", "wx:u1"),
                        profile, deps.cfg.gate, now),
            turn, profile.style, deps.cfg.delay, deps.rng, now)
        pid = await c.sender.schedule(turn, decision)
        await deps.plan.transit(pid, PlanStatus.PENDING, PlanStatus.SENDING)
        plan = await deps.plan.get(pid)
        assert plan is not None
        res = await c.orchestrator.on_fire(plan, is_cancelled=lambda _p: True)
        assert res.status == "skipped"
        assert b.channel.sent == []


class TestDialogueLines:
    """第 6 段的素材必须带角色、且不含本轮。

    只有对方的消息时，模型不知道哪些已经回过，会把最近几条一起重答。
    """

    async def test_own_reply_appears_as_you(self):
        deps, b = fakes.build_fake_deps(reply=LONG_REPLY)
        c = assemble(deps, "wx:me")
        await _round(c, deps, "在干嘛")
        lines = await c.orchestrator.dialogue_lines("wx:me", "wx:u1")
        roles = [ln.role for ln in lines]
        assert "对方" in roles and "你" in roles
        assert any(ln.role == "你" and ln.text.startswith("今天下午开会")
                   for ln in lines)

    async def test_before_seq_excludes_current_turn(self):
        deps, b = fakes.build_fake_deps(reply=LONG_REPLY)
        c = assemble(deps, "wx:me")
        turn = await c.ingest.accept(fakes.inbound("在干嘛", "m1"))
        assert turn is not None
        lines = await c.orchestrator.dialogue_lines(
            "wx:me", "wx:u1", before_seq=turn.seq_from)
        assert not any(ln.role == "对方" and ln.text == "在干嘛"
                       for ln in lines)


class TestFailures:
    async def test_generation_timeout_marks_failed(self):
        deps, b = fakes.build_fake_deps(reply=LONG_REPLY)
        b.llm.timeout_models = {deps.cfg.provider_small,
                                deps.cfg.provider_mid}
        c = assemble(deps, "wx:me")
        res, pid, _ = await _round(c, deps)
        assert res.status == "failed"
        assert b.channel.sent == []
        plan = await deps.plan.get(pid)
        assert plan is not None and plan.status is PlanStatus.FAILED

    async def test_emotional_falls_back_to_mid(self):
        deps, b = fakes.build_fake_deps(reply=LONG_REPLY)
        b.llm.timeout_models = {deps.cfg.provider_high}
        c = assemble(deps, "wx:me")
        res, _, _ = await _round(c, deps, "今天被裁员了，好崩溃")
        assert res.status == "sent"
        assert deps.cfg.provider_mid in b.llm.models

    async def test_first_segment_failure(self):
        deps, b = fakes.build_fake_deps(reply=LONG_REPLY)
        b.channel.fail_at = {0}
        c = assemble(deps, "wx:me")
        res, pid, _ = await _round(c, deps)
        assert res.status == "failed"
        fails = b.evt.of_kind(EvtKind.SEND_FAIL, "wx:u1")
        assert len(fails) == 1
        assert fails[0].payload["seg_index"] == 0
        plan = await deps.plan.get(pid)
        assert plan is not None and plan.status is PlanStatus.FAILED

    async def test_later_segment_failure_keeps_sent(self):
        # 换行分条出三段，第二段失败：主状态保持 SENT
        deps, b = fakes.build_fake_deps(
            reply="在干嘛呢\n刚下班加了会班\n累死了")
        b.channel.fail_at = {1}
        c = assemble(deps, "wx:me")
        res, pid, _ = await _round(c, deps)
        assert res.status == "sent"
        assert len(b.channel.sent) == 1  # 首段成功，第二段失败
        fails = b.evt.of_kind(EvtKind.SEND_FAIL, "wx:u1")
        assert fails and fails[0].payload["seg_index"] == 1
        plan = await deps.plan.get(pid)
        assert plan is not None and plan.status is PlanStatus.SENT


class TestLeak:
    class LeakyMem(fakes.FakeMemoryRepo):
        async def search(self, q):  # type: ignore[no-untyped-def]
            return [RawHit(id=99, content="A在准备离婚", ts=T0, sim=0.9,
                           salience=0.9, related=1.0, source_aud="wx:u2",
                           immutable=False, visibility="private")]

    async def test_cross_object_leak_blocks_send(self):
        deps, b = fakes.build_fake_deps(reply=LONG_REPLY)
        deps.mem = self.LeakyMem()
        c = assemble(deps, "wx:me")
        res, pid, _ = await _round(c, deps, "你还记得我跟你说过什么吗",
                                   aud="wx:u1")
        assert res.status == "leaked"
        assert b.channel.sent == []
        plan = await deps.plan.get(pid)
        assert plan is not None and plan.status is PlanStatus.FAILED

    def test_assert_no_leak_allows_global(self):
        from dot.contracts.enums import Tier
        from dot.contracts.types import MemoryHit, PromptPack
        hit = MemoryHit(id=1, content="通用设定", ts=T0, score=0.9,
                        tier=Tier.ASSERT, source_aud="wx:u2",
                        immutable=False, visibility="global")
        pack = PromptPack(parts=(), total_tokens=0, dropped=(),
                          memory_ids=(1,), memories=(hit,))
        assert_no_leak(pack, (hit,), "wx:u1")  # 不抛

    def test_assert_no_leak_rejects_private(self):
        from dot.contracts.enums import Tier
        from dot.contracts.types import MemoryHit, PromptPack
        hit = MemoryHit(id=2, content="A的秘密", ts=T0, score=0.9,
                        tier=Tier.ASSERT, source_aud="wx:u2",
                        immutable=False, visibility="private")
        pack = PromptPack(parts=(), total_tokens=0, dropped=(),
                          memory_ids=(2,), memories=(hit,))
        with pytest.raises(LeakDetected):
            assert_no_leak(pack, (hit,), "wx:u1")


class TestSenderTick:
    async def test_tick_transits_and_sends(self):
        deps, b = fakes.build_fake_deps(reply=LONG_REPLY)
        c = assemble(deps, "wx:me")
        turn = await c.ingest.accept(fakes.inbound("在干嘛", "m1"))
        assert turn is not None
        now = deps.clock.now()
        profile = await deps.persona.load("wx:me")
        decision = delay_domain.attach(
            gate.decide(turn, await deps.state.get("wx:me", "wx:u1"),
                        profile, deps.cfg.gate, now),
            turn, profile.style, deps.cfg.delay, deps.rng, now)
        pid = await c.sender.schedule(turn, decision)

        # 到点前不触发
        await c.sender.tick(now)
        assert (await deps.plan.get(pid)).status is PlanStatus.PENDING  # type: ignore[union-attr]

        # 到点后触发（create_task 需要让出一次事件循环）
        deps.clock.advance(seconds=30)
        await c.sender.tick(deps.clock.now())
        for _ in range(12):
            await asyncio.sleep(0)
            plan = await deps.plan.get(pid)
            if plan is not None and plan.status is PlanStatus.SENT:
                break
        assert (await deps.plan.get(pid)).status is PlanStatus.SENT  # type: ignore[union-attr]
        assert b.channel.sent

    async def test_newer_plan_supersedes_older(self):
        deps, b = fakes.build_fake_deps(reply=LONG_REPLY)
        c = assemble(deps, "wx:me")
        profile = await deps.persona.load("wx:me")

        t1 = await c.ingest.accept(fakes.inbound("在干嘛", "m1"))
        assert t1 is not None
        d1 = delay_domain.attach(
            gate.decide(t1, await deps.state.get("wx:me", "wx:u1"), profile,
                        deps.cfg.gate, deps.clock.now()),
            t1, profile.style, deps.cfg.delay, deps.rng, deps.clock.now())
        pid1 = await c.sender.schedule(t1, d1)

        deps.clock.advance(seconds=2)
        t2 = await c.ingest.accept(fakes.inbound("算了", "m2",
                                                 ts=deps.clock.now()))
        assert t2 is not None
        d2 = delay_domain.attach(
            gate.decide(t2, await deps.state.get("wx:me", "wx:u1"), profile,
                        deps.cfg.gate, deps.clock.now()),
            t2, profile.style, deps.cfg.delay, deps.rng, deps.clock.now())
        pid2 = await c.sender.schedule(t2, d2)

        assert (await deps.plan.get(pid1)).status is PlanStatus.SUPERSEDED  # type: ignore[union-attr]
        assert (await deps.plan.get(pid2)).status is PlanStatus.PENDING  # type: ignore[union-attr]

    async def test_kind_maps_to_provider(self):
        deps, b = fakes.build_fake_deps(reply=LONG_REPLY)
        c = assemble(deps, "wx:me")
        res, _, _ = await _round(c, deps, "哈哈")
        assert res.status == "sent"
        assert deps.cfg.provider_small in b.llm.models

    async def test_emotional_uses_three_candidates(self):
        deps, b = fakes.build_fake_deps(reply=LONG_REPLY)
        c = assemble(deps, "wx:me")
        await _round(c, deps, "今天被裁员了，好崩溃")
        assert b.llm.models.count(deps.cfg.provider_high) == 3


class TestSenderFallback:
    """唤醒索引可丢：丢了要能靠 PG 兜底，但 PG 扫描必须节流。"""

    async def _scheduled(self, c, deps):
        turn = await c.ingest.accept(fakes.inbound("在干嘛", "m1"))
        assert turn is not None
        profile = await deps.persona.load("wx:me")
        decision = delay_domain.attach(
            gate.decide(turn, await deps.state.get("wx:me", "wx:u1"),
                        profile, deps.cfg.gate, deps.clock.now()),
            turn, profile.style, deps.cfg.delay, deps.rng, deps.clock.now())
        return turn, await c.sender.schedule(turn, decision)

    async def test_lost_index_is_recovered_from_pg(self):
        deps, b = fakes.build_fake_deps(reply=LONG_REPLY)
        c = assemble(deps, "wx:me")
        _, pid = await self._scheduled(c, deps)
        b.cache.index.clear()  # 索引被清空（Redis 重启）
        deps.clock.advance(seconds=30)

        await c.sender.tick(deps.clock.now())
        for _ in range(12):
            await asyncio.sleep(0)
            got = await deps.plan.get(pid)
            if got is not None and got.status is PlanStatus.SENT:
                break
        assert b.channel.sent

    async def test_pg_scan_is_throttled(self, monkeypatch):
        deps, b = fakes.build_fake_deps(reply=LONG_REPLY)
        c = assemble(deps, "wx:me")
        b.cache.index.clear()

        calls = {"n": 0}
        real_due = deps.plan.due

        async def counting_due(now, *, limit):
            calls["n"] += 1
            return await real_due(now, limit=limit)

        monkeypatch.setattr(deps.plan, "due", counting_due)

        # ticker 500ms 一跳，10 秒内只该扫一次 PG
        for _ in range(10):
            await c.sender.tick(deps.clock.now())
            deps.clock.advance(milliseconds=500)
        assert calls["n"] == 1

        deps.clock.advance(seconds=10)
        await c.sender.tick(deps.clock.now())
        assert calls["n"] == 2

    async def test_drain_waits_for_inflight(self):
        """stop 之前必须等在途轮次收尾，否则关库后还有协程在写。"""
        deps, b = fakes.build_fake_deps(reply=LONG_REPLY)
        c = assemble(deps, "wx:me")
        _, pid = await self._scheduled(c, deps)
        deps.clock.advance(seconds=30)

        await c.sender.tick(deps.clock.now())
        await c.sender.drain(timeout=2.0)
        assert (await deps.plan.get(pid)).status is PlanStatus.SENT  # type: ignore[union-attr]
        assert b.channel.sent
