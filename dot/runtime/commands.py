"""三个指令（架构 12 章，规格 6.5）。

- ``/dot_memory``：回最近 10 条记忆摘要；
- ``/dot_forget``：先回确认提示，``/dot_forget confirm`` 二次确认后级联删除；
- ``/dot_status``：管理员看队列长度、计划状态分布、计数器。

AstrBot 的 command 是无状态的，确认靠两轮参数，不在内存里挂状态。
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from dot.contracts.types import MemoryQuery
from dot.domain import scoring
from dot.pipeline.memory_ops import MemoryOps

if TYPE_CHECKING:  # 只做类型用，避免运行时依赖 AstrBot
    from astrbot.api.event import AstrMessageEvent

    from dot.runtime.bootstrap import Components

log = logging.getLogger("dot")

FORGET_CONFIRM = (
    "这会把这边的全部聊天记录、记忆、约定和摘要都删掉，删了找不回来。\n"
    "确认要删就发 /dot_forget confirm")

FORGET_DONE = "删干净了：事件 {evt} 条、记忆 {memory} 条、说法 {said} 条、计划 {plans} 条。"


def _aud_of(event: AstrMessageEvent) -> str:
    return str(getattr(event, "unified_msg_origin", "") or "")


async def _reply(event: AstrMessageEvent, c: Components, text: str) -> None:
    """回复指令结果：先试平台原生 send，退不回来就走自己的发送通道。"""
    sender = getattr(event, "send", None)
    if callable(sender):
        try:
            await sender(text)
            return
        except Exception as exc:  # noqa: BLE001 - 平台接口各版本不一，退到通道
            log.warning("指令回复失败（event.send）：%s", exc)
    await c.deps.channel.push(_aud_of(event), text)


async def memory(event: AstrMessageEvent, c: Components) -> None:
    aud = _aud_of(event)
    d = c.deps
    try:
        raw = await d.mem.search(MemoryQuery(
            agent_id=c.agent_id, aud_id=aud, text="最近说过的事",
            now=d.clock.now(), limit=30))
    except Exception as exc:  # noqa: BLE001 - 指令失败不能把插件带崩
        await _reply(event, c, f"记忆查询失败：{exc}")
        return

    hits = scoring.to_hits(raw, d.clock.now(), d.cfg.score,
                           d.cfg.tier_cut_default)[:10]
    if not hits:
        await _reply(event, c, "这边还没记下什么。")
        return
    lines = [f"· {h.content}" for h in hits]
    await _reply(event, c, "最近记着的：\n" + "\n".join(lines))


async def forget(event: AstrMessageEvent, c: Components,
                 arg: str = "") -> None:
    aud = _aud_of(event)
    if arg.strip().lower() != "confirm":
        await _reply(event, c, FORGET_CONFIRM)
        return
    try:
        rep = await MemoryOps(c.deps).delete_cascade(c.agent_id, aud)
    except Exception as exc:  # noqa: BLE001
        await _reply(event, c, f"删除失败：{exc}")
        return
    await _reply(event, c, FORGET_DONE.format(
        evt=rep.evt, memory=rep.memory, said=rep.said_log, plans=rep.plans))


async def status(event: AstrMessageEvent, c: Components) -> None:
    d = c.deps
    parts = [f"agent={c.agent_id}"]

    counts_of = getattr(d.plan, "counts_by_status", None)
    if callable(counts_of):
        try:
            counts = await counts_of()
            parts.append("计划：" + "、".join(
                f"{k}={v}" for k, v in counts.items()))
        except Exception as exc:  # noqa: BLE001
            parts.append(f"计划统计失败：{exc}")

    size = getattr(d.jobs, "size", None)
    if callable(size):
        parts.append(f"后台队列：{size()}")

    snap = getattr(d.metrics, "snapshot", None)
    if callable(snap):
        counters = snap().get("counters", {})
        top = list(counters.items())[:8]
        parts.append("计数：" + ("、".join(f"{k}={v}" for k, v in top) or "空"))
        ratio = getattr(d.metrics, "sec_reply_ratio", None)
        if callable(ratio):
            parts.append(f"秒回率：{ratio():.1%}")

    await _reply(event, c, "\n".join(parts))
