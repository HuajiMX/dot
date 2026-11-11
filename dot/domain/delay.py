"""回复延迟（架构 5.1、设计 3.1）。

纯函数：``rng`` 与 ``now`` 一律由调用方传入（D2）。

目标延迟三段：读对方消息的时间（按消息长度）+ 走神项（指数分布、长尾、
有上限；被直接提问时砍掉）+ 打字时间（按回复字数，生成后补）。
``post_gen_wait_ms`` 的语义是**总耗时下限**，不是剩余等待下限——写成
后者，管道耗时 1.4 秒时会再等 1.5 秒，总耗时 2.9 秒，保险丝就变成了
拖慢器。
"""
from __future__ import annotations

import random
from dataclasses import replace
from datetime import datetime, timedelta

from dot.contracts.enums import Action
from dot.contracts.types import Decision, DelayConfig, DelayPlan, StyleProfile, Turn

# 疑问判定的启发词与符号（纯文本启发，供砍走神项用）
_QUESTION_MARKS = ("?", "？", "吗", "呢", "么")
_QUESTION_WORDS = ("谁", "什么", "怎么", "为什么", "咋", "哪", "何时", "多少", "几")


def is_question(text: str) -> bool:
    """轻量问句判定：被直接提问时砍掉走神项（设计 3.1）。"""
    t = text.strip()
    if not t:
        return False
    if any(ch in t for ch in _QUESTION_MARKS):
        return True
    if any(w in t for w in _QUESTION_WORDS):
        return True
    return t.endswith(("吧", "呗"))


def read_ms(turn: Turn, cfg: DelayConfig) -> int:
    """读段：按对方消息长度。"""
    return len(turn.text) * cfg.read_ms_per_char


def wander_ms(rng: random.Random, cfg: DelayConfig, *, skip: bool) -> int:
    """走神段：指数分布长尾（均值 wander_mean_ms），截断到 cap。"""
    if skip:
        return 0
    lam = 1.0 / cfg.wander_mean_ms if cfg.wander_mean_ms > 0 else 1.0
    return min(int(rng.expovariate(lam)), cfg.wander_cap_ms)


def attach(d: Decision, turn: Turn, style: StyleProfile,
           cfg: DelayConfig, rng: random.Random,
           now: datetime) -> Decision:
    """给 REPLY 决策挂上延迟计划：base_ms = 读段 + 走神段。

    ``fire_at = now + base_ms``；打字段在生成后按实际字数补
    （post_gen_wait_ms）。``style`` 参数为签名兼容预留（阶段 3
    表达档位启用后按人设打字速度调整），当前不参与计算。
    """
    if d.action is not Action.REPLY:
        return d
    _ = style  # 预留参数，见 docstring
    skip_wander = cfg.ask_skip_wander and is_question(turn.text)
    base = read_ms(turn, cfg) + wander_ms(rng, cfg, skip=skip_wander)
    plan = DelayPlan(base_ms=base, fuse_ms=cfg.fuse_ms)
    return replace(d, delay=plan, fire_at=now + timedelta(milliseconds=base))


def post_gen_wait_ms(base_ms: int, reply_len: int, elapsed_ms: int,
                     cfg: DelayConfig) -> int:
    """生成完成后的补等毫秒数（保险丝）。

    = max(base_ms + reply_len * cfg.type_ms_per_char - elapsed_ms,
          cfg.fuse_ms - elapsed_ms,
          0)

    语义：保证**总耗时**（管道 + 等待）不低于「读段 + 打字段」与
    ``fuse_ms`` 的较大者。保险丝只负责管道异常快时也不秒回（默认
    1500ms）；秒回率判据是 2 秒（G7），两者不是同一个数，秒回率靠
    延迟分布的中位数压下来，不靠保险丝。
    """
    typing = reply_len * cfg.type_ms_per_char
    return max(base_ms + typing - elapsed_ms,
               cfg.fuse_ms - elapsed_ms,
               0)
