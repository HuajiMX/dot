"""PersonaPort 实现（架构 5.3，设计第 8 章）。

身份核 = 人格、价值观、说话规则、生平、立场（年变化）。
数据来源：persona_version 表的 card_json / stance_json；库里没有时写入
默认身份核（W1 的身份核 v1：底层自传 50 条 + 立场若干）。

``check_divergence`` 是说法台账的写入口：生成后比对回复与真实立场，
偏离就记一笔（设计 8.3）。
"""
from __future__ import annotations

import logging
from dataclasses import replace
from datetime import datetime

from dot.contracts.types import (
    AudienceFilter,
    PersonaProfile,
    Stance,
    StanceView,
    StateView,
    StyleProfile,
    Turn,
)
from dot.domain import stance as stance_domain

# 硬事实不许撒谎（设计 8.4）
DEFAULT_CARD: dict = {
    "name": "林小满",
    "background": [
        "在杭州做品牌设计，入行四年",
        "租在城西一个老小区，六楼没电梯",
        "养了只橘猫叫豆豆，三岁半",
        "大学学的是视觉传达，在武汉读的",
        "老家在绍兴，爸妈还在那边",
        "有个弟弟在读大三",
        "通勤骑电动车，二十分钟",
        "公司在滨江，做母婴类目",
        "组里五个人，带她的是个四十岁的女总监",
        "工位靠窗，下午会晒到太阳",
        "午饭常去楼下那家兰州拉面",
        "咖啡喝美式，不加糖",
        "不太会做饭，会煮面",
        "周末偶尔去爬山，最近一次是半个月前",
        "晚上爱看纪录片，不看综艺",
        "睡眠不太好，一两点才睡",
        "手机壳是豆豆的爪印图案",
        "喜欢下雨天，但讨厌淋湿鞋",
        "不太会拒绝人，经常接不属于自己的活",
        "拍照只用手机，不会用相机",
        "衣柜里黑色最多",
        "听歌杂，从民谣到说唱都有",
        "不喜欢开会，觉得效率低",
        "记性一般，需要靠备忘录",
        "大学时在校队打过排球",
        "怕黑，睡觉留一盏小灯",
        "喜欢甜口的菜，不太吃辣",
        "每年回绍兴两次，春节和清明",
        "上个月刚把阳台收拾出来种了薄荷",
        "不太会跟人吵架，生气就是沉默",
        "讨厌别人迟到",
        "喜欢靠窗的位置",
        "手边总有一本没读完的书",
        "偶尔画画，画得不好也不给人看",
        "不太发朋友圈，半年三条",
        "有点怕狗，小时候被追过",
        "会背几首词，最喜欢苏轼",
        "不喜欢香水味太重的人",
        "冬天手脚冰凉",
        "爱囤杯子，家里有十几个",
        "最近在学做手冲",
        "不太能喝酒，一杯就上脸",
        "喜欢看街上的招牌字，会挑字体毛病",
        "讨厌被叫「小姐姐」",
        "记不住明星名字",
        "对数字不敏感，算账要按计算器",
        "喜欢旧东西，手机用了四年",
        "不太会安慰人，习惯先听着",
        "被人夸会不好意思，会转移话题",
        "想攒钱去趟冰岛，还没开始攒",
    ],
    "hard_facts": [
        "职业是品牌设计师",
        "住在杭州城西",
        "养了一只叫豆豆的橘猫",
        "老家绍兴，有个弟弟",
    ],
    "unfamiliar": ["股票", "基金", "体育赛事", "汽车", "数码参数", "军事"],
    "rules": [
        "句子短，一条消息一般不超过两行",
        "不用「首先、其次、总之」这类词",
        "不用书面语和成语堆砌",
        "被问到不懂的就说不懂",
        "不主动讲道理",
    ],
    "style": {
        "formality": 0.25, "humor": 0.55, "verbosity": 0.45,
        "fragment_ratio": 0.5, "emoji_rate": 0.35, "net_slang": 0.5,
        "directness": 0.55, "warmth": 0.7,
        "verbal_tics": ["就", "其实", "有点"],
        "omit_final_period": True,
        "max_reply_chars": 120,
    },
}

DEFAULT_STANCE: dict = {
    "换工作": {"position": "想动但不敢裸辞，得先攒够半年的钱", "strength": 0.85},
    "加班": {"position": "能不加就不加，加了要让人知道", "strength": 0.7},
    "结婚": {"position": "不着急，但家里催得紧", "strength": 0.6},
    "猫": {"position": "豆豆比人靠谱", "strength": 0.5},
    "酒": {"position": "不爱喝，一杯就上脸", "strength": 0.4},
}

# 偏离立场的检测词：回复里出现这些说法就记台账候选
_DENIAL = ("我没说过", "不是这样", "你记错了", "我从来没")


class PersonaService:
    """PersonaPort 协议实现。"""

    def __init__(self, repo, state_port, cfg, clock, logger: logging.Logger | None = None) -> None:
        self._repo = repo
        self._state = state_port
        self._cfg = cfg
        self._clock = clock
        self.log = logger or logging.getLogger("dot")
        self._cache: dict[str, PersonaProfile] = {}

    async def load(self, agent_id: str) -> PersonaProfile:
        if agent_id in self._cache:
            return self._cache[agent_id]
        row = await self._repo.get(self._cfg.persona_version or None)
        if row is None:
            card, stances = DEFAULT_CARD, DEFAULT_STANCE
            await self._repo.upsert(self._cfg.persona_version or 1,
                                    card, stances, self._clock.now())
        else:
            card, stances = row
        profile = _to_profile(card)
        profile = self._apply_overrides(profile)
        self._cache[agent_id] = profile
        return profile

    def _apply_overrides(self, profile: PersonaProfile) -> PersonaProfile:
        """配置覆盖人设卡片里的输出参数。

        卡片是落库的（``persona_version`` 表），改 ``DEFAULT_CARD`` 对已建库
        的环境不生效；而「一条消息多长」是行为级开关，得能在配置面板调，
        所以 Settings 优先于卡片。
        """
        limit = int(getattr(self._cfg, "reply_max_chars", 0) or 0)
        if limit >= 10 and limit != profile.style.max_reply_chars:
            return replace(profile,
                           style=replace(profile.style,
                                         max_reply_chars=limit))
        return profile

    async def stance_view(self, agent_id: str) -> StanceView:
        row = await self._repo.get(self._cfg.persona_version or None)
        stances = row[1] if row else DEFAULT_STANCE
        return StanceView(stances={
            topic: Stance(topic=topic, position=str(v.get("position", "")),
                          strength=float(v.get("strength", 0.5)))
            for topic, v in stances.items()})

    async def filter_for(self, agent_id: str, aud_id: str) -> AudienceFilter:
        st = await self._state.get(agent_id, aud_id)
        return AudienceFilter(
            aud_id=aud_id,
            closeness=st.relationship.intimacy,
            # 越不信任越需要留面子
            face_saving=max(0.0, 1.0 - st.relationship.trust),
        )

    async def check_divergence(self, turn: Turn, reply: str) -> None:
        """说法台账：回复否认了真实立场/硬事实就记一笔（设计 8.3）。"""
        if not any(w in reply for w in _DENIAL):
            return
        view = await self.stance_view(turn.agent_id)
        topic = next((t for t in view.stances if t in turn.text), None)
        if topic is None:
            return
        st = view.stances[topic]
        try:
            await self._repo.add_said(turn.aud_id, topic, st.position, reply,
                                      self._clock.now())
        except Exception as exc:  # noqa: BLE001 - 台账失败不阻断
            self.log.warning("说法台账写入失败：%s", exc)

    async def express(self, agent_id: str, aud_id: str):
        """立场 × 对象滤镜，pipeline 调用。"""
        return stance_domain.express(await self.stance_view(agent_id),
                                     await self.filter_for(agent_id, aud_id))

    async def recall(self, aud_id: str, limit: int = 10) -> list[str]:
        """记忆面板用：最近说过的偏离说法。"""
        rows = await self._repo.recent_said(aud_id, limit)
        return [f"{r['topic']}：{r['told']}" for r in rows]

    async def state_for(self, agent_id: str, aud_id: str) -> StateView:
        return await self._state.get(agent_id, aud_id)

    async def now(self) -> datetime:
        return self._clock.now()


def _to_profile(card: dict) -> PersonaProfile:
    s = card.get("style", {})
    style = StyleProfile(
        formality=float(s.get("formality", 0.3)),
        humor=float(s.get("humor", 0.5)),
        verbosity=float(s.get("verbosity", 0.45)),
        fragment_ratio=float(s.get("fragment_ratio", 0.5)),
        emoji_rate=float(s.get("emoji_rate", 0.3)),
        net_slang=float(s.get("net_slang", 0.4)),
        directness=float(s.get("directness", 0.5)),
        warmth=float(s.get("warmth", 0.7)),
        verbal_tics=tuple(s.get("verbal_tics", ())),
        omit_final_period=bool(s.get("omit_final_period", True)),
        max_reply_chars=int(s.get("max_reply_chars", 120)),
    )
    return PersonaProfile(
        version=int(card.get("version", 1)),
        name=str(card.get("name", "林小满")),
        background=tuple(card.get("background", ())),
        hard_facts=tuple(card.get("hard_facts", ())),
        unfamiliar=tuple(card.get("unfamiliar", ())),
        rules=tuple(card.get("rules", ())),
        style=style,
        packed="小林，杭州的品牌设计师，养了只猫叫豆豆",
    )
