"""ReplyChannel 的 AstrBot 实现（架构 5.4）。

只有这个文件和 llm.py 可以 import astrbot（D4）。``send_message`` 调用
成功只代表「调用成功」，拿不到平台送达回执（规格 6.1，已在附录 A 登记
偏离）。超时 10 秒；异常转 ``SendOutcome(ok=False)``，不向上抛——发送
失败在主链路里是正常分支，要写 SEND_FAIL 并继续。
"""
from __future__ import annotations

import asyncio
import logging

from dot.contracts.types import SendOutcome

SEND_TIMEOUT_S = 10.0


class AstrbotChannel:
    """实现 ReplyChannel。"""

    def __init__(self, context: object, logger: logging.Logger | None = None,
                 timeout_s: float = SEND_TIMEOUT_S) -> None:
        self._ctx = context
        self.log = logger or logging.getLogger("dot")
        self._timeout = timeout_s

    async def push(self, aud_id: str, text: str) -> SendOutcome:
        if not text.strip():
            return SendOutcome(ok=False, reason="empty_text")
        try:
            chain = _build_chain(text)
        except Exception as exc:  # noqa: BLE001 - 构造失败按发送失败处理
            self.log.warning("消息链构造失败：%s", exc)
            return SendOutcome(ok=False, reason="chain_build_failed")

        try:
            resp = await asyncio.wait_for(
                self._ctx.send_message(aud_id, chain), timeout=self._timeout)
        except asyncio.TimeoutError:
            self.log.warning("发送超时 aud=%s", aud_id)
            return SendOutcome(ok=False, reason="timeout")
        except Exception as exc:  # noqa: BLE001
            self.log.warning("发送失败 aud=%s：%s", aud_id, exc)
            return SendOutcome(ok=False, reason=f"error:{type(exc).__name__}")

        return SendOutcome(ok=True, reason="", platform_msg_id=_msg_id(resp))


def _build_chain(text: str):  # type: ignore[no-untyped-def]
    """构造 MessageChain：含小表情占位时拼 Face 组件，否则纯文本。

    AstrBot 各版本的导入路径都试一遍；组件构造失败一律退回纯文本
    （表情是锦上添花，不能让它挡住消息本身）。
    """
    from dot.infra.qq_faces import FACE_IDS, split_faces

    import_errors = []
    for mod, attr in (
        ("astrbot.api.message_components", "MessageChain"),
        ("astrbot.core.message.message_event_result", "MessageChain"),
        ("astrbot.api.event", "MessageChain"),
    ):
        try:
            module = __import__(mod, fromlist=[attr])
            cls = getattr(module, attr)
            segs = split_faces(text)
            if not any(k == "f" for k, _ in segs):
                return cls().message(text)
            # Plain/Face 优先取提供 MessageChain 的同一模块
            # （astrbot.api.message_components 会 re-export 全部组件），
            # 取不到再从组件源模块导入
            plain = getattr(module, "Plain", None)
            face = getattr(module, "Face", None)
            if plain is None or face is None:
                comps_mod = __import__("astrbot.core.message.components",
                                       fromlist=["Plain", "Face"])
                plain, face = comps_mod.Plain, comps_mod.Face
            comps = [face(id=FACE_IDS[v]) if k == "f" else plain(text=v)
                     for k, v in segs]
            try:
                return cls(chain=comps)
            except TypeError:
                return cls().message(text)  # 老版本不认 chain 参数，退纯文本
        except Exception as exc:  # noqa: BLE001
            import_errors.append(f"{mod}.{attr}: {exc}")
    raise ImportError("MessageChain 不可用：" + "; ".join(import_errors))


def _msg_id(resp: object) -> str | None:
    for attr in ("message_id", "msg_id", "id"):
        v = getattr(resp, attr, None)
        if isinstance(v, str) and v:
            return v
    return None
