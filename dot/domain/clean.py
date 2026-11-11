"""去 AI 味、多候选择优、分段（设计 9.2、3.3，规格 5 章 gen）。

优先级：真人示例 > 规则清洗 > 微调 > 采样参数。这里只做规则清洗与
采样侧的硬约束（长度上限），不做微调。
"""
from __future__ import annotations

import re
from collections.abc import Sequence

from dot.contracts.types import Draft, SplitConfig, StyleProfile

# 总结段开头（整句删除）
SUMMARY_STARTS = (
    "总之", "总而言之", "总的来说", "总结一下", "总结：", "希望对你有帮助",
    "希望这些建议", "以上", "先说这么多", "先说这些",
)

# 分点符号
_BULLET = re.compile(r"^\s*(?:[-*·•]|\d+[.、)])\s*")
_MD_BOLD = re.compile(r"\*\*(.+?)\*\*")
_MD_ITALIC = re.compile(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)")
_MD_HEAD = re.compile(r"^\s*#{1,6}\s*")
_CODE_FENCE = re.compile(r"```.*?```", re.S)
_EMOJI_SPACE = re.compile(r"[ \t]{2,}")


def clean(raw: str, style: StyleProfile) -> str:
    """规则清洗。返回清洗后的单条消息文本。"""
    text, _ = clean_report(raw, style)
    return text


def clean_report(raw: str, style: StyleProfile) -> tuple[str, tuple[str, ...]]:
    """同 clean，另返回命中的规则名（进 trace 的 clean_rules）。"""
    rules: list[str] = []
    text = raw.strip()

    if _CODE_FENCE.search(text):
        text = _CODE_FENCE.sub("", text)
        rules.append("code_fence")

    if _MD_BOLD.search(text):
        text = _MD_BOLD.sub(r"\1", text)
        rules.append("bold")
    if _MD_ITALIC.search(text):
        text = _MD_ITALIC.sub(r"\1", text)
        rules.append("italic")

    lines = text.splitlines()
    if any(_MD_HEAD.match(ln) for ln in lines):
        lines = [_MD_HEAD.sub("", ln) for ln in lines]
        rules.append("heading")

    if any(_BULLET.match(ln) for ln in lines):
        # 分点改散文：去掉符号，条目之间用逗号连
        items = [_BULLET.sub("", ln).strip() for ln in lines if ln.strip()]
        text = "，".join(x.rstrip("。；;，,") for x in items if x)
        lines = text.splitlines()
        rules.append("list")

    kept: list[str] = []
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        if any(s.startswith(w) for w in SUMMARY_STARTS):
            rules.append("summary")
            continue
        kept.append(s)
    text = "\n".join(kept)

    if style.omit_final_period and "。" in text:
        text = text.replace("。", "")
        rules.append("period")

    text = _EMOJI_SPACE.sub(" ", text).strip()

    if len(text) > style.max_reply_chars:
        cut = _cut_at_boundary(text, style.max_reply_chars)
        text = cut
        rules.append("truncate")

    return text, tuple(rules)


def _cut_at_boundary(text: str, limit: int) -> str:
    """按标点边界截断，避免切碎词。"""
    head = text[:limit]
    for i in range(len(head) - 1, max(len(head) - 12, 0), -1):
        if head[i] in "，,。！？!?、 ":
            return head[:i].rstrip("，,、 ")
    return head


def pick_best(drafts: Sequence[Draft], style: StyleProfile) -> Draft:
    """多候选择优：长度贴近人设、句子不碎、不含列表残留的优先。

    只在情感冲突、关系节点等高价值轮次启用（设计 9.2），全量会抬十倍成本。
    """
    if not drafts:
        raise ValueError("pick_best 收到空候选")
    if len(drafts) == 1:
        return drafts[0]

    def rank(d: Draft) -> float:
        t = d.text
        target = max(style.max_reply_chars * style.verbosity, 12)
        length_fit = 1.0 - min(abs(len(t) - target) / max(target, 1), 1.0)
        numbered = 0.5 if _BULLET.search(t) or _MD_BOLD.search(t) else 1.0
        # 碎句率接近人设最好，过高过低都扣分
        frag = t.count("\n") / max(len(t), 1)
        frag_fit = 1.0 - min(abs(frag - style.fragment_ratio), 1.0)
        return length_fit * 0.5 + numbered * 0.3 + frag_fit * 0.2

    return max(drafts, key=rank)


_SENT_END = "。！？!?～~…\n"
# 分句边界（长句再切用）。顿号也计入，真人打字本来就一段一顿。
_CLAUSE_END = "，,、；;"


def split(text: str, style: StyleProfile, cfg: SplitConfig) -> tuple[str, ...]:
    """分段（设计 3.3）：首句 8~15 字先出，剩余按标点切，最多 3 段。

    只有一段时返回单元素元组；空文本返回空元组（调用方按失败处理）。
    函数保证 ``"".join(split(...))`` 与入参只差首尾空白，不丢字。
    """
    text = text.strip()
    if not text:
        return ()

    sentences = _cut_keep(text, _SENT_END)
    if not sentences:
        return (text,)
    if cfg.max_segments <= 1:
        return (text,)

    first, used, leftover = _take_first(sentences, cfg)
    rest = ([leftover] if leftover.strip() else []) + list(sentences[used:])
    if not rest:
        return (first,)

    # 剩余部分：超长句先按逗号切，再均分到 max_segments - 1 段
    rest = _soft_split(rest, cfg.first_max)
    segments = [first]
    for c in _split_evenly(rest, cfg.max_segments - 1):
        c = c.strip()
        if c:
            segments.append(c)
    return tuple(segments)


def _cut_keep(text: str, seps: str) -> list[str]:
    """按给定标点切分，标点跟着前一段保留。"""
    out: list[str] = []
    buf = ""
    for ch in text:
        buf += ch
        if ch in seps:
            out.append(buf)
            buf = ""
    if buf.strip():
        out.append(buf)
    return [s for s in out if s.strip()]


def _break_long(s: str, limit: int, floor: int) -> tuple[str, str]:
    """把超长句切成 (头, 尾)。优先在 floor~limit 字之间的逗号处断，不断词。"""
    limit = max(limit, floor, 1)
    head = s[:limit]
    for i in range(len(head) - 1, floor - 2, -1):
        if i >= 0 and head[i] in _CLAUSE_END:
            cut = i + 1
            return head[:cut], s[cut:]
    return head, s[limit:]


def _take_first(
    sentences: Sequence[str], cfg: SplitConfig
) -> tuple[str, int, str]:
    """首段：凑到 first_min 字，不超过 first_max 字。

    返回 (首段, 消费句数, 被切开那段的剩余)。剩余要还给后续分段，
    否则长句会被截断丢字。
    """
    buf = ""
    for i, s in enumerate(sentences):
        if not buf:
            if len(s) >= cfg.first_max:
                head, tail = _break_long(s, cfg.first_max, cfg.first_min)
                return head, i + 1, tail
            buf = s
            if len(buf) >= cfg.first_min:
                return buf, i + 1, ""
            continue
        if len(buf) + len(s) <= cfg.first_max:
            buf += s
            if len(buf) >= cfg.first_min:
                return buf, i + 1, ""
            continue
        if len(buf) >= cfg.first_min:
            # 这句放不下，整句留给后面的段
            return buf, i, ""
        # 头段还不够短，但这句放不下：切一句补足
        head, tail = _break_long(s, cfg.first_max - len(buf), 1)
        return buf + head, i + 1, tail
    return buf or sentences[0], len(sentences), ""


def _soft_split(sentences: Sequence[str], threshold: int) -> list[str]:
    """超长句按逗号再切短，让后续段落更像人手打出来的。"""
    out: list[str] = []
    for s in sentences:
        if len(s) <= threshold:
            out.append(s)
            continue
        out.extend(_cut_keep(s, _CLAUSE_END))
    return out or list(sentences)


def _split_evenly(sentences: Sequence[str], slots: int) -> list[str]:
    """把剩余句子按字数尽量均分到 slots 段。"""
    if slots <= 1:
        return ["".join(sentences)]
    total = sum(len(s) for s in sentences)
    target = max(total / slots, 1)
    out: list[str] = []
    buf = ""
    for s in sentences:
        buf += s
        if len(buf) >= target and len(out) < slots - 1:
            out.append(buf)
            buf = ""
    if buf:
        out.append(buf)
    return out
