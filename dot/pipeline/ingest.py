"""入站：幂等、话轮聚合、写 evt（架构 5.5，规格 5 章 ingest）。

逐条落库（架构 14.2）：``idem_key = message_id``；5 秒窗口内的连续多条
在**读取时**聚合成一个 Turn（不是一行存储）。撤回按 message_id 精确剔除，
剔除后为空则 ``load_turn`` 返回 None，按「对方已撤回」处理。
"""
from __future__ import annotations

import logging
from collections.abc import Sequence
from datetime import timedelta

from dot.contracts.enums import EvtKind
from dot.contracts.types import EvtRow, InboundMsg, NewEvent, Turn

# 连发聚合窗口（规格 4.1：5 秒）
MERGE_WINDOW = timedelta(seconds=5)

# 判重时的回看窗口
DEDUP_WINDOW = timedelta(minutes=3)


def burst_of(recv: Sequence[EvtRow], anchor: EvtRow) -> list[EvtRow]:
    """取 anchor 所在的那次连发（读完侧视图，不改存储）。

    先从 anchor 往回找连发的起点（相邻间隔 ≤ 5 秒），再从起点按 5 秒窗口
    往后扩。``recv`` 必须按 seq 升序（``EventRepo.recent`` 的约定）。
    """
    ids = [i for i, r in enumerate(recv) if r.idem_key == anchor.idem_key]
    if not ids:
        return [anchor]
    i = ids[0]
    while i > 0 and recv[i].ts - recv[i - 1].ts <= MERGE_WINDOW:
        i -= 1
    start = recv[i].ts
    end = start + MERGE_WINDOW
    j = i
    while j + 1 < len(recv) and recv[j + 1].ts <= end:
        j += 1
    return list(recv[i:j + 1])


class Ingest:
    def __init__(self, evt_repo, cfg, clock,
                 logger: logging.Logger | None = None) -> None:
        self._evt = evt_repo
        self._cfg = cfg
        self._clock = clock
        self.log = logger or logging.getLogger("dot")

    async def accept(self, msg: InboundMsg) -> Turn | None:
        """幂等入库并返回聚合后的话轮。重复投递返回 None。"""
        if await self._seen(msg):
            self.log.debug("重复投递 aud=%s msg=%s", msg.aud_id, msg.message_id)
            return None
        await self._evt.append(NewEvent.recv(msg))
        return await self.load_turn(msg.agent_id, msg.aud_id, msg.message_id)

    async def _seen(self, msg: InboundMsg) -> bool:
        # 最近 50 条足够覆盖重复投递（同一条消息不会隔几百条再来一次）
        rows = await self._evt.recent(msg.agent_id, msg.aud_id, limit=50)
        return any(r.kind is EvtKind.RECV and r.idem_key == msg.message_id
                   for r in rows)

    async def load_turn(self, agent_id: str, aud_id: str,
                        anchor_msg_id: str) -> Turn | None:
        """按锚聚合话轮。全撤回或不存在返回 None。

        锚不一定是连发的第一句：新消息进来时要回溯到这次连发的起点，
        否则「在干嘛」+「算了」会被算成两个话轮，机器人只看到后半句。
        """
        rows = await self._evt.recent(agent_id, aud_id, limit=200)
        recv = [r for r in rows if r.kind is EvtKind.RECV]
        anchor = next((r for r in recv if r.idem_key == anchor_msg_id), None)
        if anchor is None or anchor.retracted:
            return None

        burst = burst_of(recv, anchor)
        live = [r for r in burst if not r.retracted]
        if not live:
            return None

        texts = [str(r.payload.get("text", "")) for r in live]
        msg_ids = tuple(
            mid for r in live for mid in (r.payload.get("msg_ids") or [r.idem_key]))
        return Turn(
            agent_id=agent_id, aud_id=aud_id,
            anchor_msg_id=live[0].idem_key,
            msg_ids=msg_ids, ts=live[0].ts,
            text="".join(texts),
            is_voice=any(bool(r.payload.get("is_voice")) for r in live),
            seq_from=min(int(r.seq_aud) for r in live),
            seq_to=max(int(r.seq_aud) for r in live),
            images=tuple(str(u) for r in live
                         for u in (r.payload.get("images") or [])),
            is_group=any(bool(r.payload.get("is_group")) for r in live),
            is_at=any(bool(r.payload.get("is_at")) for r in live),
            speakers=_speakers_of(live),
        )


    async def retract(self, agent_id: str, aud_id: str, msg_id: str) -> bool:
        """撤回：标记 retracted，同时把该消息移出记忆（设计 4.4）。"""
        ok = await self._evt.mark_retracted(agent_id, aud_id, msg_id)
        if not ok:
            self.log.debug("撤回未命中 aud=%s msg=%s", aud_id, msg_id)
        return ok


def _speakers_of(rows: Sequence[EvtRow]) -> tuple[str, ...]:
    """话轮内说话人昵称（去重保序）；全部匿名为空。"""
    seen: list[str] = []
    for r in rows:
        name = str(r.payload.get("sender_name", "") or "").strip()
        if name and name not in seen:
            seen.append(name)
    return tuple(seen)
