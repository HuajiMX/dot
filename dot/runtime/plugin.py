"""DotPlugin（Star 子类）与消息规范化（架构 6.1）。

handler 只做三件事：入库（幂等）、危机分流、门控后落计划，然后
``event.stop_event()`` 阻断 AstrBot 默认流水线。生成与等待全在后台
协程里，不占事件总线（规格 2.2 原则）。
"""
from __future__ import annotations

from datetime import datetime, timezone

from astrbot.api import logger as astrbot_logger
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.star import Context, Star

from dot.contracts.enums import Action
from dot.contracts.errors import BotError, Fatal
from dot.contracts.types import InboundMsg, NewEvent, Turn
from dot.domain import affect as affect_domain
from dot.domain import delay as delay_domain
from dot.domain import gate
from dot.runtime import commands as cmd
from dot.runtime.bootstrap import Components, build


def to_inbound(event: AstrMessageEvent) -> InboundMsg:
    """AstrMessageEvent → InboundMsg。字段用 getattr 兜，适配不同版本。

    ``agent_id`` 取 ``get_self_id()``（AstrBot 4.x 由 ``message_obj.self_id``
    提供）；事件对象本身没有 ``self_id`` 属性，取错会静默退回 default。
    """
    getter = getattr(event, "get_self_id", None)
    agent_id = str((getter() if callable(getter) else "") or "")
    aud_id = str(getattr(event, "unified_msg_origin", "") or "")
    msg_obj = getattr(event, "message_obj", None)
    mid = str(getattr(msg_obj, "message_id", "") or
              getattr(event, "message_id", "") or "")
    sender = str(getattr(event, "get_sender_id", lambda: "")() or
                 getattr(getattr(msg_obj, "sender", None), "user_id", "") or "")
    ts = getattr(msg_obj, "timestamp", None)
    when = (datetime.fromtimestamp(float(ts), tz=timezone.utc)
            if ts else datetime.now(timezone.utc))
    text = str(getattr(event, "message_str", "") or "")
    is_voice = _has_voice(getattr(msg_obj, "message", None))
    # 幂等键就是 message_id：缺失时必须造一个，否则所有消息共用一个空键，
    # 第二条起会被判成重复投递永久丢掉
    idem = mid or f"{aud_id}:{int(when.timestamp() * 1000)}"
    return InboundMsg(agent_id=agent_id, aud_id=aud_id, message_id=idem,
                      sender_id=sender, ts=when, text=text, is_voice=is_voice)


def _has_voice(chain: object) -> bool:
    """语音消息判定：兼容 MessageChain 与裸 list 两种形态。"""
    items = getattr(chain, "chain", chain)
    try:
        return any(type(comp).__name__.lower() in ("record", "voice")
                   for comp in (items or []))
    except TypeError:  # 不可迭代就按「不是语音」处理
        return False


class DotPlugin(Star):
    def __init__(self, context: Context, config: dict | None = None) -> None:
        # AstrBot 4.x 的加载器按 ``Star(context, config=plugin_config)`` 实例化，
        # 但基类 __init__ 收到 config 后并不保存，这里自己留一份
        super().__init__(context, config)
        self.config: dict = dict(config or {})
        self.log = astrbot_logger
        self.c: Components | None = None
        self._starting: bool = False

    async def initialize(self) -> None:  # AstrBot 生命周期钩子
        await self._ensure_ready()

    async def _ensure_ready(self) -> bool:
        """惰性启动兜底：initialize 没被调用时，第一条消息前补一次装配。"""
        if self.c is not None:
            return True
        if self._starting:
            return False
        self._starting = True
        try:
            raw = self._plugin_config()
            self.c = await build(self.context, raw)
            await self.c.start()
            self.log.info("dot 插件已启动：agent=%s", self.c.agent_id)
            return True
        except Fatal as exc:
            # 拒载：宁可静默，不可裸回（规格 3.3）
            self.log.error("dot 拒绝启动：%s", exc)
            return False
        except Exception as exc:  # noqa: BLE001 - 启动失败也要静默
            self.log.error("dot 启动异常，插件保持静默：%s", exc)
            return False
        finally:
            self._starting = False

    def _plugin_config(self) -> dict:
        """插件配置来自 ``Star.__init__`` 的 config 参数（AstrBotConfig 是 dict 子类）。

        Star 基类没有 ``get_config`` 方法；早期实现按 ``self.get_config()``
        取，除了拿到空字典再抛 ConfigInvalid 之外什么都不会发生，插件永远起不来。
        """
        cfg = getattr(self, "config", None)
        if isinstance(cfg, dict):
            return dict(cfg)
        data = getattr(cfg, "data", None)
        return dict(data) if isinstance(data, dict) else {}

    # ---- 私聊总入口 ----
    @filter.event_message_type(filter.EventMessageType.PRIVATE_MESSAGE)
    async def on_private(self, event: AstrMessageEvent) -> None:
        try:
            if not await self._ensure_ready() or self.c is None:
                event.stop_event()
                return
            await self._handle(event)
        except BotError as exc:
            self.log.warning("处理消息失败（业务异常）：%s", exc)
        except Exception as exc:  # noqa: BLE001 - 兜底：吞消息，不裸回
            self.log.exception("处理消息失败：%s", exc)
        finally:
            # 双保险之一：无论如何阻断默认流水线（规格 3.3）
            event.stop_event()

    async def _handle(self, event: AstrMessageEvent) -> None:
        assert self.c is not None
        c = self.c
        msg = to_inbound(event)
        if not msg.text and not msg.is_voice:
            return
        c.adopt_agent_id(msg.agent_id)
        # provider 校验只跑一次：装配期 provider 还没加载，只能等到这里
        bad = c.verify_ready()
        if bad:
            self.log.error("dot 不可用，本条消息丢弃：%s", bad)
            return

        turn = await c.ingest.accept(msg)      # 幂等入库，锁外
        if turn is None:
            return

        verdict = await c.safety.classify(turn)   # 可能要调模型，锁外
        if verdict.is_crisis:
            await c.safety.respond(turn)          # 快通道跳过下面全部
            return

        async with c.deps.locks.lock(turn.aud_id):   # D5
            await self._decide_locked(turn)

        # 低置信情绪的后台补判，不影响本轮（设计 6.2）
        if c.last_affect_confidence < 0.5:
            c.deps.jobs.submit("affect_recheck",
                               lambda: c.orchestrator.recheck_affect(turn))

    async def _decide_locked(self, turn: Turn) -> None:
        """锁内：读状态 → 决策 → 落计划或写沉默事件。"""
        assert self.c is not None
        d = self.c.deps
        state = await d.state.get(turn.agent_id, turn.aud_id)
        recent = await self.c.orchestrator.recent_turns(
            turn.agent_id, turn.aud_id)
        now = d.clock.now()
        affect = affect_domain.read(turn, recent, now)
        self.c.last_affect_confidence = affect.confidence
        profile = await d.persona.load(turn.agent_id)

        decision = gate.decide(turn, state, profile, d.cfg.gate, now)
        if decision.action is Action.REPLY:
            decision = delay_domain.attach(decision, turn, profile.style,
                                           d.cfg.delay, d.rng, now)
            await self.c.sender.schedule(turn, decision)
        else:
            await d.evt.append(NewEvent.silence(turn, decision.reason,
                                                decision.action))

    @filter.after_message_sent()
    async def after_sent(self, event: AstrMessageEvent) -> None:
        """仅观测用（规格 6.1）：不依赖它做送达确认。"""
        self.log.debug("已发送 aud=%s", getattr(event, "unified_msg_origin", ""))

    # ---- 指令 ----
    @filter.command("dot_memory")
    async def cmd_memory(self, event: AstrMessageEvent) -> None:
        await self._ensure_ready()
        if self.c is not None:
            await cmd.memory(event, self.c)

    @filter.command("dot_forget")
    async def cmd_forget(self, event: AstrMessageEvent, arg: str = "") -> None:
        await self._ensure_ready()
        if self.c is not None:
            await cmd.forget(event, self.c, arg)

    @filter.command("dot_status")
    async def cmd_status(self, event: AstrMessageEvent) -> None:
        await self._ensure_ready()
        if self.c is not None:
            await cmd.status(event, self.c)

    # ---- 退出 ----
    async def terminate(self) -> None:
        if self.c is not None:
            await self.c.stop()
            self.c = None
            self.log.info("dot 插件已停止")


__all__ = ["DotPlugin", "to_inbound"]
