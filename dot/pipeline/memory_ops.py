"""抽取、承诺登记、压缩、删除级联（架构 5.5，规格 5 章 memory）。

四件事都走后台小模型或 SQL，不进主链路。抽取失败不写 extracted 标记，
由 Recovery 每日补跑（架构 8.4）：少写一条记忆最多延迟一天，不会永久丢。
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta

from dot.contracts.enums import EvtKind
from dot.contracts.ports import Deps
from dot.contracts.types import (
    ChatMsg,
    NewCommitment,
    NewEvent,
    NewMemory,
    PurgeReport,
    Turn,
)

# 抽取结果每行上限（防止模型话多把记忆撑爆）
MAX_EXTRACT_LINES = 8

# 承诺句式（设计 3.5 的唯一主动消息来源）
COMMITMENT_MARKERS = ("记得提醒我", "明天提醒我", "记得问我", "到时候问我",
                      "周五提醒我", "回头提醒我", "别让我忘了")

# 需要永不衰减的事实类型（设计 4.2）
IMMUTABLE_MARKERS = ("答应", "约好", "承诺", "记着", "面试", "生日", "复查",
                     "还钱", "见面", "体检")

EXTRACT_PROMPT = (
    "从下面这段聊天里提取「关于对方、值得长期记住」的事实，一行一条，"
    "不超过 8 条。只写事实，不写评价，不写解释。没有就输出空。\n"
    "聊天：\n{text}")
COMPRESS_PROMPT = (
    "把今天的聊天压缩成两三句近况，第一人称，只写发生了什么，不加评价：\n"
    "{text}")


class MemoryOps:
    def __init__(self, d: Deps) -> None:
        self.d = d
        self.log = logging.getLogger("dot")

    async def extract(self, turn: Turn, reply: str) -> int:
        """从一轮对话抽事实入 memory。返回写入条数。"""
        try:
            lines = await self._extract_lines(turn, reply)
        except Exception as exc:  # noqa: BLE001 - 抽取失败留待补跑
            self.log.warning("抽取失败 aud=%s：%s", turn.aud_id, exc)
            return 0
        if not lines:
            await self._mark_extracted(turn)
            return 0

        try:
            vecs = await self.d.llm.embed(lines)
        except Exception:  # noqa: BLE001 - 向量不可用时仍写记忆（检索退化）
            vecs = [None] * len(lines)  # type: ignore[list-item]

        items = [
            NewMemory(
                agent_id=turn.agent_id, aud_id=turn.aud_id, content=line,
                ts=turn.ts, salience=0.6,
                immutable=any(w in line for w in IMMUTABLE_MARKERS),
                visibility="private", source_seq=turn.seq_to,
                embedding=tuple(vecs[i]) if vecs[i] else None,
            )
            for i, line in enumerate(lines)
        ]
        n = await self.d.mem.add(items)
        await self._mark_extracted(turn)
        return n

    async def _extract_lines(self, turn: Turn, reply: str) -> list[str]:
        prompt = EXTRACT_PROMPT.format(
            text=f"对方：{turn.text}\n我：{reply}")
        got = await self.d.llm.complete(
            [ChatMsg(role="user", content=prompt)],
            model_id=self.d.cfg.provider_small, max_tokens=200,
            temperature=0.2, no_think=True)
        out = []
        for raw in got.text.splitlines():
            line = raw.strip(" -·*#\t")
            if 2 <= len(line) <= 40:
                out.append(line)
        return out[:MAX_EXTRACT_LINES]

    async def _mark_extracted(self, turn: Turn) -> None:
        fn = getattr(self.d.evt, "mark_extracted", None)
        if fn is None:
            return
        try:
            await fn(turn.agent_id, turn.aud_id, turn.seq_to)
        except Exception as exc:  # noqa: BLE001
            self.log.warning("标记 extracted 失败：%s", exc)

    async def register_commitment(self, turn: Turn) -> int:
        """承诺句式 → commitment（设计 7：约定是一等对象）。"""
        text = turn.text
        if not any(m in text for m in COMMITMENT_MARKERS):
            return 0
        due = _guess_due(text, turn.ts)
        content = text[:60]
        try:
            cid = await self.d.commit.add(NewCommitment(
                agent_id=turn.agent_id, aud_id=turn.aud_id, content=content,
                due_at=due, source_seq=turn.seq_to))
        except Exception as exc:  # noqa: BLE001
            self.log.warning("承诺登记失败：%s", exc)
            return 0
        return cid

    async def compress_daily(self, agent_id: str, aud_id: str,
                             day: datetime) -> str:
        """当天经历压成两三句，写 DAILY 事件（设计 4.4）。"""
        rows = await self.d.evt.window(agent_id, aud_id, day,
                                       day + timedelta(days=1),
                                       [EvtKind.RECV, EvtKind.SENT])
        if not rows:
            return ""
        body = "\n".join(_line_of(r) for r in rows)[-2000:]
        try:
            got = await self.d.llm.complete(
                [ChatMsg(role="user", content=COMPRESS_PROMPT.format(text=body))],
                model_id=self.d.cfg.provider_small, max_tokens=160,
                temperature=0.3, no_think=True)
            summary = got.text.strip()
        except Exception as exc:  # noqa: BLE001 - 压缩失败不阻断对账
            self.log.warning("每日压缩失败：%s", exc)
            return ""
        if summary:
            await self.d.evt.append(NewEvent(
                agent_id=agent_id, aud_id=aud_id, ts=self.d.clock.now(),
                kind=EvtKind.DAILY,
                payload={"summary": summary,
                         "covered_from": day.isoformat(),
                         "covered_to": (day + timedelta(days=1)).isoformat()},
                idem_key=f"daily:{day.date().isoformat()}"))
        return summary

    async def delete_cascade(self, agent_id: str, aud_id: str) -> PurgeReport:
        """删除全链路（设计 4.4、10 章）：事件、记忆、台账、计划、缓存。"""
        report = await self.d.mem.purge(agent_id, aud_id)
        drop = getattr(self.d.cache, "drop_state", None)
        if drop is not None:
            try:
                await drop(agent_id, aud_id)
            except Exception as exc:  # noqa: BLE001
                self.log.warning("删除后清缓存失败：%s", exc)
        self.d.metrics.inc("purge_done")
        return report


def _line_of(r) -> str:  # type: ignore[no-untyped-def]
    if r.kind is EvtKind.RECV:
        return f"对方：{r.payload.get('text', '')}"
    segs = r.payload.get("segments") or []
    return "我：" + "".join(segs)


def _guess_due(text: str, now: datetime) -> datetime:
    """粗判到期时间：明天/周五/三天后，默认 24 小时。"""
    if "明天" in text:
        return now + timedelta(days=1)
    if "后天" in text:
        return now + timedelta(days=2)
    if "周五" in text:
        ahead = (4 - now.weekday()) % 7 or 7
        return now + timedelta(days=ahead)
    if "周末" in text:
        ahead = (5 - now.weekday()) % 7 or 7
        return now + timedelta(days=ahead)
    return now + timedelta(days=1)
