"""媒体消息（图片/表情包/内置表情）接入单测。

背景（2026-12-05 用户反馈）：旧版 ingest 只取 message_str 纯文本，
图片和表情包整轮凭空消失。新链路：
- 提取：runtime `_media_of` 从消息链拿图片 URL 与表情占位
- 落库：InboundMsg.images → RECV payload
- 聚合：Turn.images（连发多条合并）
- 生成：只随本轮 user 消息传给 provider 原生 image_urls 通道
"""
from __future__ import annotations

from dataclasses import dataclass, field

from dot.pipeline.ingest import Ingest
from dot.runtime.plugin import _media_of, to_inbound
from tests.fixtures import fakes


@dataclass
class Image:
    """假消息组件：类名即 AstrBot 组件类型名（提取按类名判断）。"""
    url: str = ""
    file: str = ""


@dataclass
class Mface:
    url: str = ""
    file: str = ""


@dataclass
class Face:
    id: int = 0
    name: str = ""


@dataclass
class _Chain:
    chain: list = field(default_factory=list)


@dataclass
class _MsgObj:
    message: object
    message_id: str = "m1"
    timestamp: float = 0
    sender: object = None


@dataclass
class _Event:
    message_str: str = ""
    message_obj: object = None
    unified_msg_origin: str = "default:FriendMessage:3542578110"

    def get_self_id(self) -> str:
        return "default"

    def get_sender_id(self) -> str:
        return "3542578110"


def _event(text: str, comps: list) -> _Event:
    return _Event(message_str=text, message_obj=_MsgObj(message=_Chain(comps)))


class TestMediaExtraction:
    def test_image_url_extracted(self):
        comps = [Image(url="https://gchat.qpic.cn/a.jpg")]
        imgs, notes, mface = _media_of(_Chain(comps))
        assert imgs == ["https://gchat.qpic.cn/a.jpg"]
        assert notes == [] and mface is False

    def test_mface_counts_as_sticker(self):
        comps = [Mface(url="https://gchat.qpic.cn/sticker.gif")]
        imgs, notes, mface = _media_of(_Chain(comps))
        assert imgs and mface is True

    def test_qq_face_becomes_text_placeholder(self):
        comps = [Face(id=182)]  # 182 = 笑哭，经 FACE_NAMES 反查还原名字
        imgs, notes, mface = _media_of(_Chain(comps))
        assert imgs == [] and notes == ["[笑哭]"]

    def test_unknown_face_id_gets_generic_placeholder(self):
        _, notes, _ = _media_of(_Chain([Face(id=999)]))
        assert notes == ["[表情]"]

    def test_named_face_still_works(self):
        _, notes, _ = _media_of(_Chain([Face(id=0, name="惊讶")]))
        assert notes == ["[惊讶]"]

    def test_non_iterable_chain_is_safe(self):
        assert _media_of(None) == ([], [], False)
        assert _media_of(42) == ([], [], False)


class TestToInbound:
    def test_pure_image_gets_placeholder_text(self):
        ev = _event("", [Image(url="u1")])
        msg = to_inbound(ev)
        assert msg.text == "[图片]"
        assert msg.images == ("u1",)

    def test_pure_sticker_placeholder(self):
        ev = _event("", [Mface(url="u1")])
        assert to_inbound(ev).text == "[表情包]"

    def test_text_plus_image_keeps_text(self):
        ev = _event("看这个", [Image(url="u1")])
        msg = to_inbound(ev)
        assert msg.text == "看这个"
        assert msg.images == ("u1",)

    def test_face_appended_to_text(self):
        ev = _event("哈哈哈", [Face(id=182)])
        msg = to_inbound(ev)
        assert msg.text == "哈哈哈[笑哭]"
        assert msg.images == ()


class TestTurnAggregation:
    async def test_burst_images_merged_into_turn(self):
        deps, _ = fakes.build_fake_deps()
        ingest = Ingest(deps.evt, deps.cfg, deps.clock)
        await ingest.accept(fakes.inbound("看这个", "m1",
                                          images=["u1", "u2"]))
        deps.clock.advance(seconds=1)
        await ingest.accept(fakes.inbound("还有这张", "m2",
                                          ts=deps.clock.now(),
                                          images=["u3"]))
        turn = await ingest.load_turn("wx:me", "wx:u1", "m1")
        assert turn is not None
        assert turn.images == ("u1", "u2", "u3")


class TestImagesReachProvider:
    async def test_llm_receives_image_urls_of_current_turn(self):
        deps, b = fakes.build_fake_deps(reply="哈哈哈哈笑死")
        c = fakes_assemble(deps)
        turn = await c.ingest.accept(fakes.inbound("看这个", "m1",
                                                   images=["u1"]))
        assert turn is not None
        from dot.contracts.enums import Action, PlanStatus
        from dot.domain import delay as delay_domain
        from dot.domain import gate
        now = deps.clock.now()
        profile = await deps.persona.load(turn.agent_id)
        state = await deps.state.get(turn.agent_id, turn.aud_id)
        decision = delay_domain.attach(
            gate.decide(turn, state, profile, deps.cfg.gate, now),
            turn, profile.style, deps.cfg.delay, deps.rng, now)
        pid = await c.sender.schedule(turn, decision)
        await deps.plan.transit(pid, PlanStatus.PENDING, PlanStatus.SENDING)
        plan = await deps.plan.get(pid)
        assert plan is not None
        assert decision.action is Action.REPLY
        res = await c.orchestrator.on_fire(plan)
        assert res.status == "sent"
        assert b.llm.image_urls and b.llm.image_urls[-1] == ["u1"]

    async def test_no_images_means_no_image_kwarg(self):
        deps, b = fakes.build_fake_deps()
        c = fakes_assemble(deps)
        turn = await c.ingest.accept(fakes.inbound("在干嘛", "m1"))
        assert turn is not None
        assert b.llm.image_urls == []


def fakes_assemble(deps):
    from dot.runtime.bootstrap import assemble
    return assemble(deps, "wx:me")
