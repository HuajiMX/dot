"""AstrBot 插件入口。只做注册与生命周期，约 30 行（架构 3 章）。

所有装配在 ``dot/runtime/bootstrap.py``；这里不写业务逻辑。
处理器方法（私聊入口、三个指令）在 ``dot/runtime/plugin.py`` 的 DotPlugin。
"""
from __future__ import annotations

from astrbot.api.star import register

from dot.runtime.plugin import DotPlugin


@register(
    "astrbot_plugin_dot",
    "HuajiMC",
    "拟人化 LLM 聊天机器人：用人的方式说话，用人的方式在场",
    "0.1.0",
)
class Dot(DotPlugin):
    """注册外壳。生命周期与消息处理继承自 DotPlugin。"""


__all__ = ["Dot"]
