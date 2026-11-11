"""LifePort 实现（架构 5.3，设计第 5 章）。

三层结构：底层自传（身份核里）、中层剧情线（story_arc）、表层日常
（life_shortlist，每天一两条）。今天那条优先取队列，没有就模板现填。

内容从哪来（设计 5.2）：
- 主力是模板填充：模板 × 人物/地点/心情参数，零成本；
- 花样靠每晚离线跑一次模型（nightly），产物必须过三道检查才进队。
"""
from __future__ import annotations

import logging
import random
from datetime import date

from dot.contracts.types import LifeItem, NightlyReport, Violation
from dot.domain import life_rules

# 模板 × 参数。占位符用 {who} {what} {feel} {where}
TEMPLATES = (
    "今天{where}待了一下午，{feel}",
    "{who}又把活儿甩过来，{feel}",
    "早上出门忘了带伞，{feel}",
    "{who}发消息说周末聚，还没回",
    "中午在{where}随便吃了点，{feel}",
    "豆豆今天把{where}的杯子扒下去了，{feel}",
    "改了一天稿，{feel}",
    "下班路上在{where}站了会儿，{feel}",
    "晚上想早点睡，结果又刷手机到现在",
    "{who}问我要不要一起去爬山，我说再说",
    "今天{where}人特别多，{feel}",
    "试着自己做了顿饭，{feel}",
)

WHOS = ("组里的小周", "甲方", "我妈", "豆豆", "隔壁工位的老王", "大学室友")
WHERES = ("阳台", "楼下", "公司", "厨房", "小区门口", "便利店")
FEELS = ("有点累", "还行", "心情不错", "困得不行", "挺没劲的", "莫名有点烦")

# 模板生成时的默认人物实体：只有出现具体人物才进 entities
ENTITY_POOL = ("小周", "老王", "我妈", "豆豆", "甲方")

# 每日候选条数（模板侧）
TEMPLATE_CANDIDATES = 3


class LifeService:
    """LifePort 协议实现。"""

    def __init__(self, repo, evt_repo, llm, cfg, clock, rng: random.Random,
                 logger: logging.Logger | None = None) -> None:
        self._repo = repo
        self._evt = evt_repo
        self._llm = llm
        self._cfg = cfg
        self._clock = clock
        self._rng = rng
        self.log = logger or logging.getLogger(__name__)

    async def today(self, agent_id: str, day: date) -> LifeItem | None:
        item = await self._repo.today_item(day)
        if item is not None:
            return item
        if not self._cfg.daily_content_enabled:
            return None
        item = self._template_item(day)
        await self._repo.add_shortlist(item, {"generated": "inline"})
        return item

    async def support(self, agent_id: str, question: str) -> list[str]:
        """被追问生活细节时的兜底：查图谱与事实表，查不到返回空。"""
        facts = await self._repo.facts()
        hit = [f for f in facts if f.subject in question]
        if hit:
            return [f"{f.subject}{_say(f.predicate, f.obj)}" for f in hit[:5]]
        names = await self._repo.entity_names()
        return [n for n in names if n in question][:5]

    async def nightly(self, agent_id: str, tomorrow: date) -> NightlyReport:
        """每晚生成候选，过三道检查入队（设计 5.2）。"""
        candidates = [self._template_item(tomorrow)
                      for _ in range(TEMPLATE_CANDIDATES)]
        candidates += await self._model_candidates(tomorrow)

        facts = await self._repo.facts()
        recent = await self._repo.recent_used()
        accepted = 0
        rejected: list[Violation] = []
        for item in candidates:
            last_seen = {}
            for ent in item.entities:
                seen = await self._repo.last_seen(ent, item.day)
                if seen is not None:
                    last_seen[ent] = seen
            sim = _max_similar(item.content, recent)
            v = life_rules.accept(item, facts, last_seen, sim)
            if v is not None:
                rejected.append(v)
                continue
            await self._repo.add_shortlist(item, {"pass": True})
            recent.append(item.content)
            accepted += 1

        arcs = await self._repo.active_arcs()
        return NightlyReport(generated=len(candidates), accepted=accepted,
                             rejected=tuple(rejected),
                             arcs_advanced=len(arcs))

    async def _model_candidates(self, day: date) -> list[LifeItem]:
        """离线模型生成（占位：provider 不可用就返回空，不阻断模板路径）。"""
        if self._llm is None:
            return []
        try:
            facts = await self._repo.facts()
            arcs = await self._repo.active_arcs()
            prompt = _nightly_prompt(day, facts, arcs)
            from dot.contracts.types import ChatMsg
            got = await self._llm.complete(
                [ChatMsg(role="user", content=prompt)],
                model_id=self._cfg.provider_mid, max_tokens=200,
                temperature=0.9, no_think=True)
        except Exception as exc:  # noqa: BLE001 - 离线生成失败降级到模板
            self.log.warning("夜间内容生成失败，只用模板：%s", exc)
            return []
        out: list[LifeItem] = []
        for line in got.text.splitlines():
            line = line.strip(" -·\t")
            if len(line) < 4:
                continue
            out.append(LifeItem(day=day, content=line,
                                entities=tuple(e for e in ENTITY_POOL if e in line),
                                arc_id=None, source="model"))
        return out[:3]

    def _template_item(self, day: date) -> LifeItem:
        tpl = self._rng.choice(TEMPLATES)
        content = tpl.format(who=self._rng.choice(WHOS),
                             where=self._rng.choice(WHERES),
                             feel=self._rng.choice(FEELS))
        entities = tuple(e for e in ENTITY_POOL if e in content)
        return LifeItem(day=day, content=content, entities=entities,
                        arc_id=None, source="template")

    async def ensure_arcs(self, agent_id: str) -> int:
        """第一版并行 2 条剧情线（P-12），缺就建。"""
        arcs = await self._repo.active_arcs()
        if len(arcs) >= 2:
            return len(arcs)
        now = self._clock.now()
        seeds = (
            ("要不要换工作", ["投了一版简历", "被叫去聊了一次", "开始拖"]),
            ("阳台的薄荷", ["买了种子", "发芽了", "晒蔫了一次"]),
        )
        for title, beats in seeds[len(arcs):]:
            await self._repo.upsert_arc(title, beats, now)
        return len(await self._repo.active_arcs())


def _max_similar(content: str, recent: list[str]) -> float:
    """字符二元组 Jaccard 近似语义相似度（不额外调模型）。"""
    a = _bigrams(content)
    if not a:
        return 0.0
    best = 0.0
    for other in recent:
        b = _bigrams(other)
        if not b:
            continue
        union = len(a | b)
        if union:
            best = max(best, len(a & b) / union)
    return best


def _bigrams(text: str) -> set[str]:
    t = "".join(ch for ch in text if ch.strip())
    return {t[i:i + 2] for i in range(len(t) - 1)}


def _say(predicate: str, obj: str) -> str:
    if predicate in ("职业", "工作"):
        return f"是做{obj}的"
    if predicate == "年龄":
        return f"{obj}岁"
    return f"{predicate}是{obj}"


def _nightly_prompt(day: date, facts, arcs) -> str:  # type: ignore[no-untyped-def]
    fact_text = "；".join(f"{f.subject}{f.predicate}{f.obj}" for f in facts[:20])
    arc_text = "；".join(f"{a['title']}（{'、'.join(a['beats'])}）" for a in arcs)
    return (
        f"你在给一个角色写明天（{day.isoformat()}）的日常小事。\n"
        f"已知事实：{fact_text or '（无）'}\n"
        f"进行中的事：{arc_text or '（无）'}\n"
        "写 3 条候选，一条一行，每条 10~25 字，第一人称口吻，不要解释。"
        "不要与已有事实矛盾，不要重复常见桥段。")
