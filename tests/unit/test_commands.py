"""指令层：记忆查询、两轮确认删除、状态查询、回复兜底。"""
from __future__ import annotations

from dot.runtime import commands as cmd
from dot.runtime.bootstrap import assemble
from tests.fixtures import fakes


class FakeEvent:
    """只实现指令层用到的那几个属性；send 可注失败以验证兜底。"""

    def __init__(self, aud: str = "wx:u1", *, send_ok: bool = True) -> None:
        self.unified_msg_origin = aud
        self.sent: list[str] = []
        self._send_ok = send_ok

    async def send(self, text: str) -> None:
        if not self._send_ok:
            raise RuntimeError("平台 send 不可用")
        self.sent.append(text)


def _components(*, seed: list[tuple[str, str]] | None = None):
    deps, b = fakes.build_fake_deps(seed_memory=seed or [])
    return assemble(deps, "wx:me"), b


async def test_memory_command_lists_recent():
    c, b = _components(seed=[("对方在准备换工作", "wx:u1")])
    ev = FakeEvent()
    await cmd.memory(ev, c)
    assert len(ev.sent) == 1
    assert "对方在准备换工作" in ev.sent[0]


async def test_memory_command_when_empty():
    c, b = _components()
    ev = FakeEvent()
    await cmd.memory(ev, c)
    assert ev.sent == ["这边还没记下什么。"]


async def test_memory_command_hides_other_conversation():
    c, b = _components(seed=[("A 的私事", "wx:u2")])
    ev = FakeEvent()
    await cmd.memory(ev, c)
    assert "A 的私事" not in ev.sent[0]


async def test_forget_needs_confirmation():
    c, b = _components(seed=[("对方在准备换工作", "wx:u1")])
    ev = FakeEvent()
    await cmd.forget(ev, c, "")
    assert ev.sent == [cmd.FORGET_CONFIRM]
    # 还没删
    assert b.mem.items


async def test_forget_confirm_deletes_cascade():
    c, b = _components(seed=[("对方在准备换工作", "wx:u1")])
    ev = FakeEvent()
    await cmd.forget(ev, c, "confirm")
    assert "删干净了" in ev.sent[0]
    assert b.mem.items == []


async def test_status_reports_agent_and_plans():
    c, b = _components()
    ev = FakeEvent()
    await cmd.status(ev, c)
    text = ev.sent[0]
    assert "agent=wx:me" in text
    assert "计划：" in text


async def test_reply_falls_back_to_channel():
    """平台 send 挂掉时走自己的通道，指令不能因此丢回复。"""
    c, b = _components(seed=[("对方在准备换工作", "wx:u1")])
    ev = FakeEvent(send_ok=False)
    await cmd.memory(ev, c)
    assert ev.sent == []
    assert "对方在准备换工作" in b.channel.text_of("wx:u1")
