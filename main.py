"""AstrBot 插件入口。只做注册与生命周期，约 30 行（架构 3 章）。

所有装配在 ``dot/runtime/bootstrap.py``；这里不写业务逻辑。
处理器方法（私聊入口、三个指令）在 ``dot/runtime/plugin.py`` 的 DotPlugin。

**sys.path 注入是必须的**：AstrBot 以 ``data.plugins.<目录名>.main`` 的形式
导入插件（star_manager.py），插件目录本身不在 sys.path 里，``import dot``
会直接 ModuleNotFoundError。
"""
from __future__ import annotations

import sys
from pathlib import Path

_PLUGIN_DIR = str(Path(__file__).resolve().parent)
if _PLUGIN_DIR not in sys.path:
    sys.path.insert(0, _PLUGIN_DIR)

from astrbot.api.star import register  # noqa: E402 - 须在 sys.path 注入之后

from dot.runtime.plugin import DotPlugin  # noqa: E402 - 同上


@register(
    "astrbot_plugin_dot",
    "HuajiMC",
    "拟人化 LLM 聊天机器人：用人的方式说话，用人的方式在场",
    "0.1.0",
)
class Dot(DotPlugin):
    """注册外壳。生命周期与消息处理继承自 DotPlugin。"""


__all__ = ["Dot"]
