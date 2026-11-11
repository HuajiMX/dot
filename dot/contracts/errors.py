"""异常体系（架构 9 章）。三类，处置方式不同。"""
from __future__ import annotations


class BotError(Exception):
    """全项目业务异常基类。"""


class Recoverable(BotError):
    """可恢复：Redis 超时、单条消息解析失败等。
    记日志、走降级，本轮继续。"""


class CacheUnavailable(Recoverable):
    """缓存层不可用，走 PG 回落。"""


class MessageUnparsable(Recoverable):
    """单条平台消息解析失败。"""


class Alert(BotError):
    """告警级：PG 写失败、provider 连续超时、跨对象泄露。
    记日志 + 计数 + 告警，本轮降级或放弃。"""


class DbWriteFailed(Alert):
    """事件写入失败。"""


class ProviderTimeout(Alert):
    """provider 降级后仍超时。"""


class LeakDetected(Alert):
    """跨对象泄露：出口校验发现 A 的记忆进了发给 B 的 prompt。
    捕获后整轮作废，不发送。"""


class Fatal(BotError):
    """致命级：启动即拒载，不进入运行态。"""


class ProviderMissing(Fatal):
    """provider ID 解析失败。"""


class SchemaMismatch(Fatal):
    """建表版本或 embedding 维度与配置不一致。"""


class ConfigInvalid(Fatal):
    """配置缺失或非法。"""
