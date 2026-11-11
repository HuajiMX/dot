"""contracts: 纯类型 + 接口定义，零外部依赖（D7）。

W0 冻结结构（字段与签名），W3 只校准数值，不改结构。
"""
from dot.contracts.enums import (
    Action,
    AffectLabel,
    EmpathyMode,
    EvtKind,
    PlanStatus,
    SessionStage,
    Tier,
    TurnKind,
)
from dot.contracts.errors import (
    Alert,
    BotError,
    CacheUnavailable,
    ConfigInvalid,
    DbWriteFailed,
    Fatal,
    LeakDetected,
    MessageUnparsable,
    ProviderMissing,
    ProviderTimeout,
    Recoverable,
)

__all__ = [
    "Action", "AffectLabel", "EmpathyMode", "EvtKind", "PlanStatus",
    "SessionStage", "Tier", "TurnKind",
    "Alert", "BotError", "CacheUnavailable", "ConfigInvalid", "DbWriteFailed",
    "Fatal", "LeakDetected", "MessageUnparsable", "ProviderMissing",
    "ProviderTimeout", "Recoverable",
]
