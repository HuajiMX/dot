"""后台小任务队列（架构 7 章）。

两个 worker，队列上限来自配置，满则丢弃并计数（架构 8.4：丢弃的不是
「重要性」而是「记忆」，所以抽取失败靠每日补跑兜底）。
"""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable


class WorkerPool:
    """JobQueue 协议实现。"""

    def __init__(self, maxsize: int = 1000, workers: int = 2,
                 metrics=None, logger: logging.Logger | None = None) -> None:
        self._q: asyncio.Queue[tuple[str, Callable[[], Awaitable[None]]]] = \
            asyncio.Queue(maxsize=maxsize)
        self._n = workers
        self._metrics = metrics
        self._tasks: list[asyncio.Task] = []
        self.log = logger or logging.getLogger("dot")

    def submit(self, name: str,
               factory: Callable[[], Awaitable[None]]) -> bool:
        try:
            self._q.put_nowait((name, factory))
            return True
        except asyncio.QueueFull:
            self.log.warning("后台队列已满，丢弃任务：%s", name)
            if self._metrics is not None:
                self._metrics.inc("dropped_jobs", name=name)
            return False

    async def start(self) -> None:
        self._tasks = [asyncio.create_task(self._worker(i))
                       for i in range(self._n)]

    async def _worker(self, idx: int) -> None:
        while True:
            name, factory = await self._q.get()
            try:
                await factory()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - 后台任务失败只记日志
                self.log.warning("后台任务 %s 失败：%s", name, exc)
                if self._metrics is not None:
                    self._metrics.inc("job_failed", name=name)
            finally:
                self._q.task_done()

    def size(self) -> int:
        return self._q.qsize()

    async def drain(self, timeout: float = 5.0) -> None:
        """优雅退出：先等队列清空，再取消 worker。"""
        try:
            await asyncio.wait_for(self._q.join(), timeout=timeout)
        except asyncio.TimeoutError:
            self.log.warning("后台队列未排空，剩余 %d 条", self._q.qsize())
        for t in self._tasks:
            t.cancel()
        self._tasks = []
