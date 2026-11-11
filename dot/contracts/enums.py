"""枚举定义（架构 4.1）。

用 ``str, Enum`` 而不是 ``StrEnum``：AstrBot 4.x 镜像仍有 Python 3.10。
"""
from enum import Enum, IntEnum


class TurnKind(str, Enum):
    """话轮类型，决定用哪个档位的模型与生成策略。"""

    CHITCHAT = "chitchat"    # 闲聊接梗，约 70%
    NORMAL = "normal"        # 正常对话，约 25%
    EMOTIONAL = "emotional"  # 情感冲突、关系节点，约 5%


class Action(str, Enum):
    """门控决策的动作。"""

    REPLY = "reply"    # 延迟后回
    SILENT = "silent"  # 不回，记 evt
    DEFER = "defer"    # 这轮不回，等对方再开口；记 evt，无后续动作


class Tier(IntEnum):
    """记忆确信度档位，越大越确定。"""

    SKIP = 0     # 不提
    VAGUE = 1    # 模糊：「好像听你提过」
    WEAK = 2     # 弱断言：「你不是说要……来着？」
    ASSERT = 3   # 断言：「你上次说……」


class EvtKind(IntEnum):
    """事件类型。3 = 配额、5 = 释放，群聊阶段预留，第一版不写。"""

    RECV = 1        # 收到消息（逐条落库，读取时聚合为话轮）
    STATE = 2       # 状态离散跳变（连续衰减不记）
    SENT = 4        # 首段发送成功
    DAILY = 6       # 每日摘要
    SEND_FAIL = 7   # 发送失败
    LIFE = 8        # 生活小事
    DECISION = 9    # 沉默/延后决策，payload: action + reason，只由 gate 写


class PlanStatus(str, Enum):
    """发送计划状态机：pending → sending → sent/failed/superseded。"""

    PENDING = "pending"
    SENDING = "sending"
    SENT = "sent"
    FAILED = "failed"
    SUPERSEDED = "superseded"


class SessionStage(str, Enum):
    """会话生命周期：安静 → 开场 → 热聊 → 变淡 → 结束。"""

    QUIET = "quiet"
    OPENING = "opening"
    HOT = "hot"
    COOLING = "cooling"
    ENDED = "ended"


class AffectLabel(str, Enum):
    """用户情绪标签（规则层输出）。"""

    NEUTRAL = "neutral"
    BORED = "bored"                    # 敷衍或想收
    HIGH = "high"                      # 情绪高涨
    LOW = "low"                        # 低落
    ASKING = "asking"                  # 求助
    ANGRY_AT_BOT = "angry_at_bot"      # 冲我来的
    ANGRY_AT_OTHER = "angry_at_other"  # 生别人的气


class EmpathyMode(str, Enum):
    """共情模式。"""

    NONE = "none"
    LISTEN = "listen"      # 倾听
    COMFORT = "comfort"    # 安慰
    ANSWER = "answer"      # 回答（可控且对方明确问了）
    BOUNDARY = "boundary"  # 边界（被冒犯/对质）
