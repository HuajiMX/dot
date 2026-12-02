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

    # 按行截断：换行是模型自己分的消息边界，整段截会把后面几行
    # 整个截没；每行单独按上限截
    lines = text.split("\n")
    if any(len(ln) > style.max_reply_chars for ln in lines):
        lines = [ln if len(ln) <= style.max_reply_chars
                 else _cut_at_boundary(ln, style.max_reply_chars)
                 for ln in lines]
        rules.append("truncate")
    text = "\n".join(lines)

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


_SENT_END = "。！？!?～~…"
# 行尾顿逗：真人分条发时不会把「，」留在一句话末尾
_TRAILING = "，,、；;"


def split(text: str, style: StyleProfile, cfg: SplitConfig) -> tuple[str, ...]:
    """把回复拆成几条消息（设计 3.3）。

    分条的**第一决定权在模型**：prompt 教它「想分几条就每条一行
    （换行分隔）」，这里的换行就是消息边界。代码只做兜底：

    1. 模型没换行的单行 = 它想说一条，**不按字数剁**——逗号链
       「没干嘛，刚下班，加了会班」是一条消息，不是三条；
    2. 单行里多个完整句（！？～…收尾）可以按句切成几条，
       短句并条到 ``first_max``；这是语义边界，不是字数边界；
    3. 行尾顿逗（，、；）剥掉：真人不会把逗号留在句尾当一条发；
    4. 条数超过 ``max_segments`` 时并进最后一条，不丢字。

    回归案例（真机 11-30）：「…能不加的班还是加了，/烦肚子疼就喝点热水吧」
    ——旧版对 23~45 字的逗号链按逗号硬切还留尾逗号，正是要消灭的行为。

    空文本返回空元组（调用方按失败处理）。
    """
    text = text.strip()
    if not text:
        return ()
    if cfg.max_segments <= 1:
        # 单条模式：模型强行换行也压成一条
        return ("".join(text.split("\n")).strip(),)

    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    segs: list[str] = []
    for ln in lines:
        segs.extend(_merge_sentences(ln, cfg))

    while len(segs) > cfg.max_segments:
        segs[-2:] = [segs[-2] + segs[-1]]
    return tuple(s.rstrip(_TRAILING) for s in segs if s.strip())


def _merge_sentences(line: str, cfg: SplitConfig) -> list[str]:
    """一行内部按句末标点切条并并条。没句末标点就整行一条（不剁逗号）。"""
    pieces = _cut_keep(line, _SENT_END)
    segs: list[str] = []
    buf = ""
    for p in pieces:
        if not buf:
            buf = p
        elif len(buf) + len(p) <= cfg.first_max:
            buf += p
        else:
            segs.append(buf)
            buf = p
    if buf:
        segs.append(buf)
    return segs or [line]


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


