"""500 毫秒统一唤醒（架构 5.6）。

单循环扫到期发送计划与定期任务。单个回调抛异常只记日志，不中断循环
——一个任务写坏不该让整个插件停摆。
"""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone

TICK_MS = 500


class Ticker:
    def __init__(self, interval_ms: int = TICK_MS,
                 logger: logging.Logger | None = None) -> None:
        self._interval = interval_ms / 1000.0
        self._jobs: list[tuple[str, int, Callable[[datetime], Awaitable[None]]]] = []
        self._next: dict[str, float] = {}
        self._task: asyncio.Task | None = None
        self._stop = asyncio.Event()
        self.log = logger or logging.getLogger("dot")
        self._loop_time = 0.0

    def every(self, name: str, interval_ms: int,
              fn: Callable[[datetime], Awaitable[None]]) -> None:
        self._jobs.append((name, interval_ms, fn))
        self._next[name] = 0.0

    async def run(self) -> None:
        """常驻循环。`stop()` 后退出。"""
        loop = asyncio.get_running_loop()
        while not self._stop.is_set():
            now_mono = loop.time()
            now = datetime.now(timezone.utc)
            for name, interval_ms, fn in self._jobs:
                if now_mono < self._next.get(name, 0.0):
                    continue
                self._next[name] = now_mono + interval_ms / 1000.0
                self._spawn(name, fn, now)
            try:
                await asyncio.wait_for(self._stop.wait(),
                                       timeout=self._interval)
            except asyncio.TimeoutError:
                continue

    def _spawn(self, name: str, fn: Callable[[datetime], Awaitable[None]],
               now: datetime) -> None:
        async def guarded() -> None:
            try:
                await fn(now)
            except Exception as exc:  # noqa: BLE001 - 单任务异常不中断循环
                self.log.warning("定期任务 %s 异常：%s", name, exc)
        asyncio.create_task(guarded())

    def start(self) -> asyncio.Task:
        self._task = asyncio.create_task(self.run())
        return self._task

    def stop(self) -> None:
        self._stop.set()

    async def drain(self, timeout: float = 5.0) -> None:
        """优雅退出：给在跑的任务一点时间收尾。"""
        self.stop()
        if self._task is not None:
            try:
                await asyncio.wait_for(self._task, timeout=timeout)
            except asyncio.TimeoutError:
                self._task.cancel()
            self._task = None
