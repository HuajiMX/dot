"""立场 × 对象滤镜（设计 8.2，架构 5.1）。

表达 = 立场 × 对象滤镜。对甲可以直说，对乙可以软化、保留、甚至反着说；
生成时底层始终挂着实值，被追问时有根，不会越聊越飘。

边界（设计 8.4）：观点、评价、口味可以变着说；自传硬事实不许撒谎。
"""
from __future__ import annotations

from dot.contracts.types import AudienceFilter, Expression, StanceView

# 立场强度高于此值视为「有明确态度」，会被写进指令
STRONG_STANCE = 0.5

# 留面子阈值：高于此值的话题不直说
FACE_SAVING_HIGH = 0.6

# 亲近阈值：低于此值允许圆滑否认
DENY_CLOSENESS = 0.5


def express(view: StanceView, f: AudienceFilter) -> Expression:
    """把立场与对象滤镜压成第 7 段的一句话。"""
    held = tuple(s for s in view.stances.values() if s.strength >= STRONG_STANCE)
    withheld = tuple(
        s.topic for s in held
        if f.face_saving >= FACE_SAVING_HIGH and s.strength >= 0.7)

    if not held:
        instruction = "没有特别强烈的看法，顺着对方说"
    elif f.closeness >= 0.7:
        instruction = ("看法直说，不用绕：" +
                       "；".join(f"{s.topic}={s.position}" for s in held[:3]))
    elif f.face_saving >= FACE_SAVING_HIGH:
        instruction = ("有看法但别硬顶，软着说：" +
                       "；".join(f"{s.topic}你其实觉得{s.position}" for s in held[:3]))
    else:
        instruction = "看法可以说，但留余地：" + "；".join(
            f"{s.topic}你偏向{s.position}" for s in held[:3])

    return Expression(
        instruction=instruction,
        # 硬事实不许撒谎：allow_deny 只放开「观点/说过的话」，由调用方保证
        allow_deny=f.closeness < DENY_CLOSENESS,
        topics_withheld=withheld,
    )
