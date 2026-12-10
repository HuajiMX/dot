"""核心数据结构（架构第 4 章，W0 冻结）。

全局约定：
- 所有 ``datetime`` 都是带时区的 UTC（``tzinfo=timezone.utc``），禁止 naive 时间；
  ``date`` 是按聊天对象所在时区的本地日期。
- ``aud_id`` 全局唯一（AstrBot 的 ``unified_msg_origin`` 天然带平台前缀）。
- payload 结构固定，不写自由格式。
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Protocol

from .enums import (
    Action,
    AffectLabel,
    EmpathyMode,
    EvtKind,
    PlanStatus,
    SessionStage,
    Tier,
    TurnKind,
)

# ---------------------------------------------------------------------------
# 4.2 消息与事件
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class InboundMsg:
    agent_id: str      # 平台 self_id
    aud_id: str        # 会话标识，AstrBot 用 unified_msg_origin 填充
    message_id: str
    sender_id: str     # 发送者 ID，私聊里等于对方 ID
    ts: datetime       # 平台时间，UTC
    text: str
    is_voice: bool = False
    # 消息里的图片（含表情包）URL，交给 provider 原生 image_urls 通道，
    # deepseek-flash 直接看图；历史轮只留占位文本，图不进历史
    images: tuple[str, ...] = ()
    # 群聊标记与触发：群消息 aud_id 是群会话；@机器人时 is_at=True
    is_group: bool = False
    is_at: bool = False
    # 发送者昵称（群聊用于区分谁在说话；私聊可空）
    sender_name: str = ""


@dataclass(frozen=True, slots=True)
class Turn:
    """连发合并后的话轮（读侧视图，不是一行存储）。

    每条消息各占一行 evt，5 秒窗口内连续多条在读取时聚成一个 Turn，
    ``anchor_msg_id`` 是首条。撤回按 message_id 精确剔除；剔除后为空
    则 ``load_turn`` 返回 None，按「对方已撤回」处理。
    """

    agent_id: str
    aud_id: str
    anchor_msg_id: str    # 首条 message_id，幂等与重查的锚
    msg_ids: tuple[str, ...]  # 已排除撤回的
    ts: datetime
    text: str
    is_voice: bool
    seq_from: int
    seq_to: int
    # 本话轮消息携带的图片 URL（连发聚合），只随本轮 user 消息发给模型
    images: tuple[str, ...] = ()
    # 群聊标记：任一条消息命中即为真；speakers 是话轮内说话人昵称（去重保序）
    is_group: bool = False
    is_at: bool = False
    speakers: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class EvtRow:
    agent_id: str
    aud_id: str
    seq_aud: int
    ts: datetime
    day_local: date
    kind: EvtKind
    payload: Mapping[str, Any]
    idem_key: str
    visibility: str
    immutable: bool
    retracted: bool


@dataclass(frozen=True, slots=True)
class NewEvent:
    """待写入事件的构造值。序列号与 day_local 由仓储在 append 内部补齐。"""

    agent_id: str
    aud_id: str
    ts: datetime
    kind: EvtKind
    payload: Mapping[str, Any]
    idem_key: str
    visibility: str = "private"
    immutable: bool = False

    @classmethod
    def recv(cls, m: InboundMsg) -> NewEvent:
        """RECV 逐条落库（14.2）：idem_key = message_id。"""
        return cls(
            agent_id=m.agent_id,
            aud_id=m.aud_id,
            ts=m.ts,
            kind=EvtKind.RECV,
            payload={
                "text": m.text,
                "is_voice": m.is_voice,
                "sender_id": m.sender_id,
                "msg_ids": [m.message_id],
                "images": list(m.images),
                "is_group": m.is_group,
                "is_at": m.is_at,
                "sender_name": m.sender_name,
            },
            idem_key=m.message_id,
        )

    @classmethod
    def silence(cls, t: Turn, reason: str,
                action: Action | None = None) -> NewEvent:
        """沉默/延后决策（14.4）：payload 为 {action, reason}。
        action 缺省按 SILENT；DEFER 必须显式传，否则 payload 丢信息。
        同一话轮在会话锁内只决策一次，幂等键按话轮锚。"""
        act = action if action is not None else Action.SILENT
        return cls(
            agent_id=t.agent_id,
            aud_id=t.aud_id,
            ts=t.ts,
            kind=EvtKind.DECISION,
            payload={"action": act.value, "reason": reason},
            idem_key=f"decide:{t.anchor_msg_id}",
            immutable=True,
        )

    @classmethod
    def sent(cls, p: StoredPlan, segs: Sequence[str],
             model_id: str = "") -> NewEvent:
        """首段成功即记账（8.2）：SENT 表示「已经开始对外说话」。"""
        return cls(
            agent_id=p.agent_id,
            aud_id=p.aud_id,
            ts=p.updated_at,
            kind=EvtKind.SENT,
            payload={
                "plan_id": p.id,
                "segments": list(segs),
                "first_len": len(segs[0]) if segs else 0,
                "model_id": model_id,
            },
            idem_key=f"sent:{p.id}",
            immutable=True,
        )

    @classmethod
    def send_fail(cls, p: StoredPlan, reason: str, idx: int) -> NewEvent:
        """idx = 失败段序号，首段为 0；崩溃残留回收传 -1（reason="stale"）。"""
        return cls(
            agent_id=p.agent_id,
            aud_id=p.aud_id,
            ts=p.updated_at,
            kind=EvtKind.SEND_FAIL,
            payload={"plan_id": p.id, "reason": reason, "seg_index": idx},
            idem_key=f"fail:{p.id}:{idx}",
            immutable=True,
        )


# ---------------------------------------------------------------------------
# 4.3 决策与延迟
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DelayPlan:
    base_ms: int    # 读对方消息 + 走神，排队时就能算
    fuse_ms: int    # 总耗时下限，默认 1500


@dataclass(frozen=True, slots=True)
class Decision:
    action: Action
    kind: TurnKind
    reason: str     # 一句话原因，进 trace 与 /dot_status
    delay: DelayPlan | None = None
    fire_at: datetime | None = None


# ---------------------------------------------------------------------------
# 4.4 状态、情绪、共情
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RelationshipView:
    intimacy: float      # 0~1
    trust: float         # 0~1
    initiative: float    # -1~1，谁更主动
    cold_rounds: int     # 剩余冷淡轮数，第一版只用当轮


@dataclass(frozen=True, slots=True)
class StateView:
    stage: SessionStage
    energy: float        # 社交电量 0~1
    mood: float          # -1~1；第一版恒为 0，字段先留着
    relationship: RelationshipView
    peer_msg_count: int      # 累计收到对方消息数，潜水期用
    silence_streak: int      # 连续短回且无提问的轮数
    last_bot_sent_at: datetime | None
    updated_at: datetime


@dataclass(frozen=True, slots=True)
class UserAffect:
    label: AffectLabel
    intensity: float         # 0~1
    confidence: float        # 规则命中程度；< 0.5 触发后台补判
    topic_controllable: bool | None  # None 按不可控处理


@dataclass(frozen=True, slots=True)
class Empathy:
    mode: EmpathyMode
    must_not: tuple[str, ...]  # advice / probe / defend / cheer_up / escalate
    max_words: int | None


# ---------------------------------------------------------------------------
# 4.5 记忆
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RawHit:
    """仓储出来的原始命中，还没打分。"""

    id: int
    content: str
    ts: datetime
    sim: float          # 向量相似度 0~1
    salience: float     # 0~1
    related: float      # 0~1，与当前对象/主题的关联
    source_aud: str
    immutable: bool
    visibility: str = "private"   # private / group / global，出口校验用


@dataclass(frozen=True, slots=True)
class MemoryHit:
    """打分分档后，进 prompt。"""

    id: int
    content: str
    ts: datetime
    score: float
    tier: Tier
    source_aud: str
    immutable: bool
    visibility: str = "private"


@dataclass(frozen=True, slots=True)
class MemoryQuery:
    agent_id: str
    aud_id: str
    text: str
    now: datetime
    limit: int = 50
    # 查询向量由 repo_memory 内部调 LlmPort.embed 换算，pipeline 不用管


@dataclass(frozen=True, slots=True)
class NewMemory:
    agent_id: str
    aud_id: str
    content: str
    ts: datetime
    salience: float
    immutable: bool
    visibility: str
    source_seq: int
    embedding: tuple[float, ...] | None


@dataclass(frozen=True, slots=True)
class PurgeReport:
    evt: int
    memory: int
    said_log: int
    plans: int
    summaries: int  # evt 里 kind=DAILY 的行，摘要不单独建表


# ---------------------------------------------------------------------------
# 4.6 prompt
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class BehaviorHints:
    """第 4 段，只写行为，不写情绪描述。"""

    max_words: int | None
    min_words: int | None
    emoji_allowed: bool
    pace_hint: str | None  # 「话短一点」这类，不写「你现在心情不好」


@dataclass(frozen=True, slots=True)
class Instruction:
    """第 7 段。"""

    goal: str
    must_not: tuple[str, ...]
    must_include: tuple[str, ...]
    examples: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class DialogueLine:
    """第 6 段的一行：谁说、说了什么。

    必须带角色。早期实现只渲染 ``对方：<text>``，模型看不到自己回过什么，
    于是每一轮都把历史里最近几条一起重答一遍（回一句「在干嘛」的答案，
    再回「豆豆是谁」的答案，串成一段胡话）。
    """

    role: str   # 对方 / 你
    text: str


@dataclass(frozen=True, slots=True)
class PromptInput:
    profile: PersonaProfile
    expression: Expression
    relationship: RelationshipView
    behavior: BehaviorHints
    hits: tuple[MemoryHit, ...]
    recent: tuple[DialogueLine, ...]   # 第 6 段：历史对话（不含本轮）
    instruction: Instruction
    packed_profile: str  # 身份核压缩版，放第 7 段末尾
    current: str = ""    # 本轮要回的那句，第 7 段首行单独点出来


@dataclass(frozen=True, slots=True)
class PromptPart:
    idx: int
    name: str
    text: str
    tokens: int


@dataclass(frozen=True, slots=True)
class PromptPack:
    parts: tuple[PromptPart, ...]
    total_tokens: int
    dropped: tuple[str, ...]     # 裁掉了什么，进 trace
    memory_ids: tuple[int, ...]  # 用了哪几条记忆，出口校验与 trace 都要
    memories: tuple[MemoryHit, ...] = ()  # 对应 hits，trace 记档位分布用
    # 本轮要回的那句。要拼在 user 消息的最后一行——语言模型天然对最后
    # 出现的指令反应最强，只写进 system 里它仍会去回答历史里最新的一句。
    current: str = ""
    # 结构化对话历史。发给模型必须展开成 user/assistant 交替的多轮
    # messages：把历史压成一条 user 文本，模型分不清「聊过的」和「待
    # 回答的」，会每轮把历史逐条重答再拼成一段（实测 deepseek 必现）。
    dialogue: tuple[DialogueLine, ...] = ()


class TokenCounter(Protocol):
    def count(self, text: str, model_id: str) -> int: ...


# ---------------------------------------------------------------------------
# 4.7 身份与表达
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class StyleProfile:
    formality: float
    humor: float
    verbosity: float
    fragment_ratio: float
    emoji_rate: float
    net_slang: float
    directness: float
    warmth: float
    verbal_tics: tuple[str, ...]
    omit_final_period: bool
    max_reply_chars: int


@dataclass(frozen=True, slots=True)
class PersonaProfile:
    version: int
    name: str
    background: tuple[str, ...]   # 底层自传 50 条
    hard_facts: tuple[str, ...]   # 不许撒谎的：职业、经历、家人
    unfamiliar: tuple[str, ...]   # 声明不熟的领域
    rules: tuple[str, ...]        # 说话规则
    style: StyleProfile
    packed: str                   # 身份核压缩版，预生成，放 prompt 第 7 段末尾


@dataclass(frozen=True, slots=True)
class Stance:
    topic: str
    position: str
    strength: float  # 0~1


@dataclass(frozen=True, slots=True)
class StanceView:
    stances: Mapping[str, Stance]


@dataclass(frozen=True, slots=True)
class AudienceFilter:
    aud_id: str
    closeness: float    # 0~1，越亲近越能直说
    face_saving: float  # 0~1，越需要留面子越软


@dataclass(frozen=True, slots=True)
class Expression:
    instruction: str  # 塞进第 7 段的一句话
    allow_deny: bool  # 允许否认吗；硬事实永远 False
    topics_withheld: tuple[str, ...]


# ---------------------------------------------------------------------------
# 4.8 生成与发送
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ChatMsg:
    role: str  # system / user / assistant
    content: str


@dataclass(frozen=True, slots=True)
class Completion:
    text: str
    model_id: str
    tokens_in: int
    tokens_out: int
    cost: float
    finish_reason: str


@dataclass(frozen=True, slots=True)
class Draft:
    text: str
    model_id: str
    cost: float
    finish_reason: str


@dataclass(frozen=True, slots=True)
class SendOutcome:
    ok: bool
    reason: str = ""
    platform_msg_id: str | None = None


@dataclass(frozen=True, slots=True)
class StoredPlan:
    id: int  # 0 表示尚未落库；put() 返回真实 id
    agent_id: str
    aud_id: str
    anchor_msg_id: str
    kind: TurnKind
    base_ms: int
    fire_at: datetime
    status: PlanStatus
    created_at: datetime
    updated_at: datetime


# ---------------------------------------------------------------------------
# 4.9 配置
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class GateConfig:
    dive_observe_msgs: int = 30
    dive_silent: bool = False  # 私聊恒为 False，见架构 14.1
    short_reply_len: int = 8
    cooling_after_rounds: int = 2
    # 群聊门控（v1：@ 必回 + 低频插嘴 + 自己刚发言过则频率升高）
    group_interject_rate: float = 0.06    # 无人触发时的插嘴概率
    group_followup_rate: float = 0.45     # 刚发言后窗口内的接话概率
    group_followup_window_s: int = 300    # 「刚发言」的判定窗口


@dataclass(frozen=True, slots=True)
class DelayConfig:
    read_ms_per_char: int = 80
    type_ms_per_char: int = 60
    wander_mean_ms: int = 5000
    wander_cap_ms: int = 180000
    fuse_ms: int = 1500
    ask_skip_wander: bool = True


@dataclass(frozen=True, slots=True)
class ScoreConfig:
    w_sim: float = 0.40
    w_recency: float = 0.30
    w_salience: float = 0.15
    w_related: float = 0.15
    recency_half_life_h: float = 168.0


@dataclass(frozen=True, slots=True)
class TierCut:
    assert_at: float
    weak_at: float
    vague_at: float
    calibrated: bool  # False = 用冷启动缺省值

    @classmethod
    def cold_start(cls) -> TierCut:
        """冷启动缺省 (0.70, 0.45, 0.25)（架构 14.3）。"""
        return cls(assert_at=0.70, weak_at=0.45, vague_at=0.25, calibrated=False)


@dataclass(frozen=True, slots=True)
class SplitConfig:
    """分条发送：按句切、短句并条，绝不把一个词从中间切开。

    ``first_max`` 是**单条消息**的软上限（再加一句超了就封口发下一条），
    不是硬切点；单句超长只在逗号处断。``first_min`` 在当前实现里不参与
    （并条自然避免碎条），字段保留以兼容旧配置。
    """

    first_min: int = 8
    first_max: int = 22
    max_segments: int = 3
    gap_min_ms: int = 1000
    gap_max_ms: int = 2000


@dataclass(frozen=True, slots=True)
class StateConfig:
    energy_decay_per_hour: float = 0.08
    silence_decay_per_hour: float = 0.05
    active_hours: tuple[int, int] = (8, 24)


@dataclass(frozen=True, slots=True)
class Settings:
    pg_dsn: str
    redis_url: str
    provider_small: str
    provider_mid: str
    provider_high: str
    embedding_provider: str
    embedding_dim: int
    persona_version: int
    prompt_budget_tokens: int
    gate: GateConfig
    delay: DelayConfig
    score: ScoreConfig
    split: SplitConfig
    state: StateConfig
    tier_cut_default: TierCut  # 冷启动 (0.70, 0.45, 0.25)
    rate_limit_per_min: int
    proactive_per_week: int
    crisis_fast_model: str
    daily_content_enabled: bool
    verify_delivery_by_reply: bool
    stale_sending_minutes: int = 5
    gen_concurrency: int = 8
    worker_queue_max: int = 1000
    trace_sample_rate: float = 0.1
    rng_seed: int | None = None  # 注入随机种子可复现；运行环境由 settings 解析器填充
    # 回复长度上限，覆盖人设卡片里的 style.max_reply_chars。
    # 放在 Settings 而不是只写在 persona 里：卡片落库后改代码不生效，
    # 而「一句话说完」是行为级开关，得能在配置面板直接调。
    reply_max_chars: int = 45
    # 预设关系：(QQ号, intimacy, trust)。aud_id 包含该 QQ 号时冷启动直接用
    # 预设关系（否则所有人从 0/0.3 起步，每轮亲密度只涨 0.01，聊几十轮才「熟」）。
    # 归属 Settings 而非 DB：预设是主人的一次性配置，不是演化状态。
    preset_relationships: tuple[tuple[str, float, float], ...] = ()


def default_settings() -> Settings:
    """W0/W1 开发与测试用的缺省 Settings（不含真实连接串与 provider）。"""
    return Settings(
        pg_dsn="postgresql://localhost/dot",
        redis_url="redis://localhost:6379/0",
        provider_small="dev-small",
        provider_mid="dev-mid",
        provider_high="dev-high",
        embedding_provider="dev-embed",
        embedding_dim=1024,
        persona_version=1,
        prompt_budget_tokens=8000,
        gate=GateConfig(),
        delay=DelayConfig(),
        score=ScoreConfig(),
        split=SplitConfig(),
        state=StateConfig(),
        tier_cut_default=TierCut.cold_start(),
        rate_limit_per_min=20,
        proactive_per_week=2,
        crisis_fast_model="dev-crisis",
        daily_content_enabled=True,
        verify_delivery_by_reply=False,
    )


# ---------------------------------------------------------------------------
# 4.10 其余小类型
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LifeItem:
    day: date
    content: str
    entities: tuple[str, ...]
    arc_id: int | None
    source: str  # template / model


@dataclass(frozen=True, slots=True)
class Fact:
    subject: str
    predicate: str
    obj: str


@dataclass(frozen=True, slots=True)
class Violation:
    code: str  # conflict / duplicate / entity_gap
    detail: str


@dataclass(frozen=True, slots=True)
class CrisisVerdict:
    is_crisis: bool
    score: float
    reason: str


@dataclass(frozen=True, slots=True)
class RecheckResult:
    proceed: bool
    reason: str  # ok / retracted / newer_msg / empty_turn
    turn: Turn | None  # proceed=True 时必须非 None；False 时可空


@dataclass(frozen=True, slots=True)
class RoundResult:
    status: str  # sent / cancelled / failed / skipped / leaked
    trace_id: str
    segments: int = 0
    waited_ms: int = 0


@dataclass(frozen=True, slots=True)
class ReconcileReport:
    agent_id: str
    aud_id: str
    drifted: tuple[str, ...]  # 哪些字段不一致，空表示干净
    max_delta: float
    repaired_plans: int


@dataclass(frozen=True, slots=True)
class RecoveryReport:
    rebuilt_indexes: int
    stale_plans: int
    backfilled_extractions: int
    drift: tuple[ReconcileReport, ...]


@dataclass(frozen=True, slots=True)
class NewCommitment:
    agent_id: str
    aud_id: str
    content: str  # 「问他面试结果」
    due_at: datetime
    source_seq: int  # 从哪个话轮抽出来的


@dataclass(frozen=True, slots=True)
class Commitment:
    id: int
    agent_id: str
    aud_id: str
    content: str
    due_at: datetime
    status: str  # pending / done / dropped


@dataclass(frozen=True, slots=True)
class NightlyReport:
    generated: int   # 候选条数
    accepted: int    # 过三道检查后入库
    rejected: tuple[Violation, ...]
    arcs_advanced: int
