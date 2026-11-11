"""真实时钟（架构 5.4）。

``now()`` 必须返回带 UTC 时区的 datetime（全局约定：禁止 naive 时间）。
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone


class SystemClock:
    """Clock 协议实现。"""

    def now(self) -> datetime:
        return datetime.now(timezone.utc)

    async def sleep_ms(self, ms: int) -> None:
        if ms > 0:
            await asyncio.sleep(ms / 1000.0)

    async def sleep_until(self, t: datetime) -> None:
        delta = (t - self.now()).total_seconds()
        if delta > 0:
            await asyncio.sleep(delta)
