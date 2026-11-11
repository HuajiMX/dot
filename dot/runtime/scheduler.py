"""定期任务注册（架构 5.6，规格 5 章 scheduler）。

三个任务：
- 发送唤醒（500 毫秒，走 sender.tick）
- 约定到期（每分钟扫一次 due commitment，发主动消息）
- 每日维护（每天一次：压缩、对账、生活内容生成）
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta

from dot.contracts.ports import Deps
from dot.runtime.ticker import Ticker

TICK_SEND_MS = 500
TICK_COMMIT_MS = 60_000
TICK_NIGHTLY_MS = 3_600_000  # 每小时检查一次，到了「凌晨」才真跑

# 每日维护的触发小时（本地凌晨 4 点；第一版用 UTC 偏移近似）
NIGHTLY_HOUR = 4


class Scheduler:
    def __init__(self, d: Deps, ticker: Ticker, sender, recovery,
                 life, agent_id: str,
                 logger: logging.Logger | None = None) -> None:
        self.d = d
        self.ticker = ticker
        self.sender = sender
        self.recovery = recovery
        self.life = life
        self.agent = agent_id
        self.log = logger or logging.getLogger("dot")
        self._last_nightly: datetime | None = None
        self._proactive_today: dict[str, int] = {}

    def register(self) -> None:
        self.ticker.every("send", TICK_SEND_MS, self._tick_send)
        self.ticker.every("commitment", TICK_COMMIT_MS, self._tick_commitment)
        self.ticker.every("nightly", TICK_NIGHTLY_MS, self._tick_nightly)

    async def _tick_send(self, now: datetime) -> None:
        await self.sender.tick(now)

    # ---- 约定到期（第一版唯一的主动消息来源，设计 3.5）----
    async def _tick_commitment(self, now: datetime) -> None:
        try:
            due = await self.d.commit.due(now)
        except Exception as exc:  # noqa: BLE001
            self.log.warning("承诺到期查询失败：%s", exc)
            return
        for c in due:
            if await self.d.commit.recent_unanswered(c.aud_id) is not None:
                # 上次没回，绝不追加（设计 3.5）
                await self.d.commit.mark(c.id, "dropped")
                continue
            day_key = now.date().isoformat()
            used = self._proactive_today.get(c.aud_id)
            if used == day_key:
                continue  # 单会话每日 ≤ 1 条
            ok = await self._send_proactive(c.aud_id, c.content)
            await self.d.commit.mark(c.id, "sent" if ok else "dropped")
            if ok:
                self._proactive_today[c.aud_id] = day_key

    async def _send_proactive(self, aud_id: str, content: str) -> bool:
        text = _proactive_text(content)
        out = await self.d.channel.push(aud_id, text)
        self.d.metrics.inc("proactive", result="ok" if out.ok else "fail")
        return out.ok

    # ---- 每日维护 ----
    async def _tick_nightly(self, now: datetime) -> None:
        if now.hour != NIGHTLY_HOUR:
            return
        if self._last_nightly is not None and \
                now - self._last_nightly < timedelta(hours=20):
            return
        self._last_nightly = now
        try:
            report = await self.recovery.nightly()
            self.log.info("每日维护：补跑 %d 轮，卡死 %d 条，漂移 %d 个会话",
                          report.backfilled_extractions, report.stale_plans,
                          len(report.drift))
        except Exception as exc:  # noqa: BLE001
            self.log.warning("每日维护失败：%s", exc)
        try:
            tomorrow = (now + timedelta(days=1)).date()
            await self.life.nightly(self.agent, tomorrow)
        except Exception as exc:  # noqa: BLE001
            self.log.warning("夜间内容生成失败：%s", exc)


def _proactive_text(content: str) -> str:
    """只发可以不理的陈述句，不发「在吗」（设计 3.5）。"""
    body = content.strip()
    if body.startswith("问"):
        body = body[1:]
    return f"对了，突然想起来{body}"
