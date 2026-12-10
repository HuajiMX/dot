"""AstrBot 插件入口：装饰器外壳 + 生命周期（架构 3 章）。

**handler 必须定义在这个文件里**。AstrBot 的 star_manager 只把插件主模块
（``data.plugins.<目录>.main``）中的 handler 绑定到插件实例上；写在
``dot/runtime/plugin.py`` 之类的子模块里，registry 里留下的永远是未绑定
函数，调用时 ``event`` 会被顶到 ``self`` 上，报
``missing 1 required positional argument: 'event'``——插件加载成功、日志
干净，但一条消息都不会被处理。

业务逻辑全在 ``dot/runtime/plugin.DotLogic``，这里只做注册与转发。

**sys.path 注入是必须的**：AstrBot 以 ``data.plugins.<目录名>.main`` 的形式
导入插件，插件目录本身不在 sys.path 里，``import dot`` 会直接
ModuleNotFoundError。
"""
from __future__ import annotations

import sys
from pathlib import Path

_PLUGIN_DIR = str(Path(__file__).resolve().parent)
if _PLUGIN_DIR not in sys.path:
    sys.path.insert(0, _PLUGIN_DIR)

from astrbot.api import logger as astrbot_logger  # noqa: E402 - 须在 sys.path 注入之后
from astrbot.api.event import AstrMessageEvent, filter  # noqa: E402
from astrbot.api.star import Context, Star  # noqa: E402

from dot.runtime import commands as cmd  # noqa: E402
from dot.runtime.plugin import DotLogic  # noqa: E402


class DotPlugin(DotLogic, Star):
    """注册外壳。逻辑在 DotLogic，装饰器在这里。"""

    def __init__(self, context: Context, config: dict | None = None) -> None:
        Star.__init__(self, context, config)
        DotLogic.__init__(self, context, config)
        # 用 AstrBot 的 logger，日志才会进同一条通道
        self.log = astrbot_logger

    async def initialize(self) -> None:  # AstrBot 生命周期钩子
        await self._ensure_ready()

    # ---- 私聊总入口 ----
    @filter.event_message_type(filter.EventMessageType.PRIVATE_MESSAGE)
    async def on_private(self, event: AstrMessageEvent) -> None:
        await self.handle_event(event)

    # ---- 群聊总入口（@ 必回 + 低频插嘴，门控在 dot.domain.gate） ----
    @filter.event_message_type(filter.EventMessageType.GROUP_MESSAGE)
    async def on_group(self, event: AstrMessageEvent) -> None:
        await self.handle_event(event)

    @filter.after_message_sent()
    async def after_sent(self, *args: object, **kwargs: object) -> None:
        """仅观测用（规格 6.1）：不依赖它做送达确认。

        签名收 ``*args``：这个 hook 只是旁路观测，不值得为了参数差异
        让整轮回复在日志里刷 traceback。
        """
        event = args[0] if args else None
        self.log.debug("已发送 aud=%s",
                       getattr(event, "unified_msg_origin", ""))

    # ---- 指令 ----
    @filter.command("dot_memory")
    async def cmd_memory(self, event: AstrMessageEvent) -> None:
        await self._ensure_ready()
        if self.c is not None:
            await cmd.memory(event, self.c)

    @filter.command("dot_forget")
    async def cmd_forget(self, event: AstrMessageEvent, arg: str = "") -> None:
        await self._ensure_ready()
        if self.c is not None:
            await cmd.forget(event, self.c, arg)

    @filter.command("dot_status")
    async def cmd_status(self, event: AstrMessageEvent) -> None:
        await self._ensure_ready()
        if self.c is not None:
            await cmd.status(event, self.c)

    # ---- 退出 ----
    async def terminate(self) -> None:
        await self.shutdown()


__all__ = ["DotPlugin"]
