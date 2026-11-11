"""生活内容三道检查的纯判定（设计 5.2，架构 5.1）。

进队前必须过三道：
1. 与已有事实不矛盾（查人物关系小图谱）；
2. 与说过的事不重复（语义相似度上限）；
3. 同一个人物 7 天内不重复出场（P-13）。
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date

from dot.contracts.types import Fact, LifeItem, Violation

# 同一个人物最短出场间隔（P-13）
ENTITY_GAP_DAYS = 7

# 30 天语义重复率上限的判据（P-14，上线前标定，先用保守值）
DUPLICATE_SIM_LIMIT = 0.92

# 直接改口硬事实的说法（变化必须先有铺垫，见设计 5.1）
_REVERSAL_WORDS = ("不再是", "不再当", "不再做", "不干了", "不做了",
                    "搬走了", "辞职了", "换人了")


def check_entity_gap(item: LifeItem, last_seen: Mapping[str, date],
                     min_days: int = ENTITY_GAP_DAYS) -> Violation | None:
    """同一个人物 min_days 内不重复出场。"""
    for ent in item.entities:
        seen = last_seen.get(ent)
        if seen is None:
            continue
        gap = (item.day - seen).days
        if gap < min_days:
            return Violation(
                code="entity_gap",
                detail=f"{ent} 距上次出场仅 {gap} 天（下限 {min_days}）")
    return None


def check_hard_conflict(item: LifeItem, facts: Sequence[Fact]) -> Violation | None:
    """与已有事实矛盾。两条判据，不做语义推理：

    1. 图谱自身矛盾：同一 (subject, predicate) 挂了两个不同的 obj；
    2. 事例直接改口：文本提到已知主体，并带否定改写词（不再是/不干了/搬走了），
       而设计 5.1 要求这类变化必须先有几周铺垫，不该由一条小事直接宣布。
    """
    seen: dict[tuple[str, str], str] = {}
    for f in facts:
        key = (f.subject, f.predicate)
        prev = seen.get(key)
        if prev is not None and prev != f.obj:
            return Violation(
                code="conflict",
                detail=f"图谱矛盾：{f.subject}.{f.predicate} 既是 {prev} 又是 {f.obj}")
        seen[key] = f.obj

    text = item.content
    for f in facts:
        if f.subject not in item.entities or f.subject not in text:
            continue
        if any(w in text for w in _REVERSAL_WORDS):
            return Violation(
                code="conflict",
                detail=f"事例改写硬事实：{text}（{f.subject}.{f.predicate}={f.obj}）")
    return None


def is_duplicate(sim: float, limit: float = DUPLICATE_SIM_LIMIT) -> bool:
    """与近 30 天内容语义相似度超限即重复。"""
    return sim >= limit


def accept(item: LifeItem, facts: Sequence[Fact],
           last_seen: Mapping[str, date], max_sim: float,
           min_days: int = ENTITY_GAP_DAYS,
           sim_limit: float = DUPLICATE_SIM_LIMIT) -> Violation | None:
    """三道检查合一：返回第一条违规，全过返回 None（按入库顺序判定）。"""
    v = check_hard_conflict(item, facts)
    if v:
        return v
    if is_duplicate(max_sim, sim_limit):
        return Violation("duplicate", f"与近期内容相似度 {max_sim:.2f}")
    return check_entity_gap(item, last_seen, min_days)
