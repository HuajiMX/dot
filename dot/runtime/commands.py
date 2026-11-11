"""三个指令（架构 12 章，规格 6.5）。

- ``/dot_memory``：回最近 10 条记忆摘要；
- ``/dot_forget``：先回确认提示，``/dot_forget confirm`` 二次确认后级联删除；
- ``/dot_status``：管理员看队列长度、计划状态分布、计数器。

AstrBot 的 command 是无状态的，确认靠两轮参数，不在内存里挂状态。
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # 只做类型用，避免循环 import
    from astrbot.api.event import AstrMessageEvent

    from dot.runtime.bootstrap import Components

log = logging.getLogger("dot")

FORGET_CONFIRM = (
    "这会把这边的全部聊天记录、记忆、约定和摘要都删掉，删了找不回来。\n"
    "确认要删就发 /dot_forget confirm")

FORGET_DONE = "删干净了：事件 {evt} 条、记忆 {memory} 条、说法 {said} 条、计划 {plans} 条。"


async def _reply(event: AstrMessageEvent, text: str) -> None:
    """回复指令结果。优先 event.send，退回 context.send_message。"""
    sender = getattr(event, "send", None)
    if sender is not None:
        try:
            await sender(text)
            return
        except Exception as exc:  # noqa: BLE001
            log.warning("指令回复失败（event.send）：%s", exc)
    plain = getattr(event, "plain_result", None)
    if plain is not None:
        try:
            await event.send(plain(text))
            return
        except Exception as exc:  # noqa: BLE001
            log.warning("指令回复失败（plain_result）：%s", exc)


def _aud_of(event: AstrMessageEvent) -> str:
    return str(getattr(event, "unified_msg_origin", "") or "")


async def memory(event: AstrMessageEvent, c: Components) -> None:
    aud = _aud_of(event)
    d = c.deps
    from dot.contracts.types import MemoryQuery
    try:
        raw = await d.mem.search(MemoryQuery(
            agent_id=c.agent_id, aud_id=aud, text="最近说过的事",
            now=d.clock.now(), limit=30))
    except Exception as exc:  # noqa: BLE001
        await _reply(event, f"记忆查询失败：{exc}")
        return
    from dot.domain import scoring
    hits = scoring.to_hits(raw, d.clock.now(), d.cfg.score,
                           d.cfg.tier_cut_default)[:10]
    if not hits:
        await _reply(event, "这边还没记下什么。")
        return
    lines = [f"· {h.content}" for h in hits]
    await _reply(event, "最近记着的：\n" + "\n".join(lines))


async def forget(event: AstrMessageEvent, c: Components,
                 arg: str = "") -> None:
    aud = _aud_of(event)
    if arg.strip().lower() != "confirm":
        await _reply(event, FORGET_CONFIRM)
        return
    from dot.pipeline.memory_ops import MemoryOps
    ops = MemoryOps(c.deps)
    try:
        rep = await ops.delete_cascade(c.agent_id, aud)
    except Exception as exc:  # noqa: BLE001
        await _reply(event, f"删除失败：{exc}")
        return
    await _reply(event, FORGET_DONE.format(
        evt=rep.evt, memory=rep.memory, said=rep.said_log, plans=rep.plans))


async def status(event: AstrMessageEvent, c: Components) -> None:
    d = c.deps
    parts = [f"agent={c.agent_id}"]
    try:
        counts = await d.plan.counts_by_status()  # type: ignore[attr-defined]
        parts.append("计划：" + "、".join(f"{k}={v}" for k, v in counts.items()))
    except Exception as exc:  # noqa: BLE001
        parts.append(f"计划统计失败：{exc}")
    jobs = getattr(d.jobs, "size", None)
    if callable(jobs):
        parts.append(f"后台队列：{jobs()}")
    snap = getattr(d.metrics, "snapshot", None)
    if callable(snap):
        data = snap()
        counters = data.get("counters", {})
        top = list(counters.items())[:8]
        parts.append("计数：" + ("、".join(f"{k}={v}" for k, v in top) or "空"))
        ratio = getattr(d.metrics, "sec_reply_ratio", None)
        if callable(ratio):
            parts.append(f"秒回率：{ratio():.1%}")
    await _reply(event, "\n".join(parts))
