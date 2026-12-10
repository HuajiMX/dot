"""插件逻辑与消息规范化（架构 6.1）。

**为什么这里没有装饰器**：AstrBot 的 star_manager 只在插件**主模块**
（``data.plugins.<目录>.main``）范围内把 ``@filter.xxx`` 注册的 handler
绑定到插件实例上（见 star_manager 的 ``get_handlers_by_module_name`` +
``functools.partial(raw, star_cls)``）。定义在子模块里的 handler 永远
停留在「未绑定函数」，调用时 ``event`` 被顶进 ``self`` 的位置，于是报
``missing 1 required positional argument: 'event'``——插件看着加载成功，
实际一条消息都没处理过。

所以：装饰器与生命周期钩子全部留在 ``main.py`` 的 DotPlugin；
这里只放不依赖 AstrBot 注册机制的逻辑（DotLogic），handler 只做三件事：
入库（幂等）、危机分流、门控后落计划，然后 ``event.stop_event()`` 阻断
AstrBot 默认流水线。生成与等待全在后台协程里，不占事件总线（规格 2.2）。
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import TYPE_CHECKING

from dot.contracts.enums import Action
from dot.contracts.errors import BotError, Fatal
from dot.contracts.types import InboundMsg, NewEvent, Turn
from dot.domain import affect as affect_domain
from dot.domain import delay as delay_domain
from dot.domain import gate
from dot.runtime.bootstrap import Components, build

if TYPE_CHECKING:  # 只做类型用，运行时不一定装了 AstrBot（单测环境）
    from astrbot.api.event import AstrMessageEvent

log = logging.getLogger("dot")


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
    images, face_notes, has_mface = _media_of(getattr(msg_obj, "message", None))
    if face_notes:
        text = (text + "".join(face_notes)).strip()
    if not text.strip() and images:
        # 纯图消息给占位文本，否则门控按空消息静默，这轮凭空消失
        text = "[表情包]" if has_mface else "[图片]"
    is_voice = _has_voice(getattr(msg_obj, "message", None))
    # 群聊识别：get_group_id 非空即群消息（私聊各版本返回空串/None）
    gid = getattr(event, "get_group_id", lambda: "")()
    is_group = bool(str(gid or "").strip())
    is_at = is_group and _is_at(getattr(msg_obj, "message", None), agent_id,
                                text)
    name = str(getattr(event, "get_sender_name", lambda: "")() or "")
    # 幂等键就是 message_id：缺失时必须造一个，否则所有消息共用一个空键，
    # 第二条起会被判成重复投递永久丢掉
    idem = mid or f"{aud_id}:{int(when.timestamp() * 1000)}"
    return InboundMsg(agent_id=agent_id, aud_id=aud_id, message_id=idem,
                      sender_id=sender, ts=when, text=text, is_voice=is_voice,
                      images=tuple(images), is_group=is_group, is_at=is_at,
                      sender_name=name)


def _is_at(chain: object, self_id: str, text: str) -> bool:
    """@机器人判定：链里有 At 组件时以组件为准（指向自己才算）；
    没有组件信息才退回文本前缀猜测（部分适配器不拆 At 组件）。"""
    items = getattr(chain, "chain", chain)
    saw_at = False
    try:
        for comp in (items or []):
            if type(comp).__name__ == "At":
                saw_at = True
                target = str(getattr(comp, "qq", "") or "")
                if not self_id or target == str(self_id):
                    return True
    except TypeError:
        pass
    return not saw_at and text.lstrip().startswith("@")


def _media_of(chain: object) -> tuple[list[str], list[str], bool]:
    """从消息链提取图片 URL 与内置表情占位。

    图片/商城表情走 AstrBot provider 的原生 ``image_urls`` 通道（能看图）；
    QQ 内置小表情没有可传的内容，退化为 ``[表情]`` 文本占位——至少让
    话轮不丢、语气可判。组件字段用 getattr 兜，跨版本兼容。
    """
    items = getattr(chain, "chain", chain)
    images: list[str] = []
    notes: list[str] = []
    has_mface = False
    try:
        for comp in (items or []):
            t = type(comp).__name__
            if t in ("Image", "Mface"):
                if t == "Mface":
                    has_mface = True
                url = str(getattr(comp, "url", "") or getattr(comp, "file", "")
                          or "").strip()
                if url:
                    images.append(url)
            elif t == "Face":
                # Face 组件只有数字 id；先查表还原名字，查不到再兜底
                from dot.infra.qq_faces import FACE_NAMES
                fid = getattr(comp, "id", None)
                name = (FACE_NAMES.get(fid)
                        or str(getattr(comp, "name", "") or "").strip())
                notes.append(f"[{name}]" if name else "[表情]")
    except TypeError:  # 不可迭代就按「没有媒体」处理
        return [], [], False
    return images, notes, has_mface


def _has_voice(chain: object) -> bool:
    """语音消息判定：兼容 MessageChain 与裸 list 两种形态。"""
    items = getattr(chain, "chain", chain)
    try:
        return any(type(comp).__name__.lower() in ("record", "voice")
                   for comp in (items or []))
    except TypeError:  # 不可迭代就按「不是语音」处理
        return False


class DotLogic:
    """插件逻辑。不含任何 ``@filter`` 装饰器（原因见模块文档）。

    ``main.py`` 的 ``DotPlugin`` 同时继承本类与 ``Star``：Star 负责
    context/config 与生命周期，本类负责装配、决策与消息处理。
    """

    def __init__(self, context: object, config: dict | None = None) -> None:
        self.context = context
        # AstrBot 4.x 的加载器按 ``Star(context, config=plugin_config)`` 实例化，
        # 但基类 __init__ 收到 config 后并不保存，这里自己留一份
        self.config: dict = dict(config or {})
        self.log = log
        self.c: Components | None = None
        self._starting: bool = False

    async def _ensure_ready(self) -> bool:
        """惰性启动兜底：initialize 没被调用时，第一条消息前补一次装配。"""
        if self.c is not None:
            return True
        if self._starting:
            return False
        self._starting = True
        try:
            self.c = await build(self.context, self._plugin_config())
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

    async def handle_event(self, event: AstrMessageEvent) -> None:
        """所有入口的公共壳：装配兜底 + 异常吞掉 + 阻断默认流水线。"""
        try:
            if not await self._ensure_ready() or self.c is None:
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
        # 自消息回环防护（群聊必现）：自己发的消息已经以 SENT 落库，
        # 再当 RECV 处理就是自言自语循环
        if msg.sender_id and msg.sender_id == msg.agent_id:
            return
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

        decision = gate.decide(turn, state, profile, d.cfg.gate, now,
                               rng=d.rng)
        if decision.action is Action.REPLY:
            decision = delay_domain.attach(decision, turn, profile.style,
                                           d.cfg.delay, d.rng, now)
            await self.c.sender.schedule(turn, decision)
        else:
            await d.evt.append(NewEvent.silence(turn, decision.reason,
                                                decision.action))

    async def shutdown(self) -> None:
        if self.c is not None:
            await self.c.stop()
            self.c = None
            self.log.info("dot 插件已停止")


__all__ = ["DotLogic", "to_inbound"]
