"""LlmPort 的 AstrBot 实现（架构 5.4，规格 5 章 gen）。

走 ``context.get_provider_by_id()`` 直连，不走 AstrBot 的 conversation
（规格 6.4）。provider ID 解析失败抛 ProviderMissing（Fatal），启动阶段
由 bootstrap 预检，运行期再兜一次。

AstrBot 的 provider 签名跨版本有差异（``text_chat`` / ``text_chat_stream``），
这里按「能调通就调通」的顺序尝试，并把异常统一包成 Alert，不向上漏原始栈。
"""
from __future__ import annotations

import logging
from collections.abc import Sequence

from dot.contracts.errors import Alert, ProviderMissing, ProviderTimeout
from dot.contracts.types import ChatMsg, Completion

DEFAULT_MAX_TOKENS = 512
DEFAULT_TEMPERATURE = 0.8
# 闲聊关思考模式（设计 9.2）：Qwen 系的软开关
NO_THINK_SUFFIX = " /no_think"


class AstrbotLlmPort:
    """实现 LlmPort。"""

    def __init__(self, context: object, embedding_provider: str,
                 logger: logging.Logger | None = None,
                 cost_per_1k_in: float = 0.001,
                 cost_per_1k_out: float = 0.002) -> None:
        self._ctx = context
        self._embed_id = embedding_provider
        self.log = logger or logging.getLogger("dot")
        self._cost_in = cost_per_1k_in
        self._cost_out = cost_per_1k_out

    def provider(self, model_id: str):  # type: ignore[no-untyped-def]
        getter = getattr(self._ctx, "get_provider_by_id", None)
        if getter is None:
            raise ProviderMissing("AstrBot context 缺少 get_provider_by_id")
        prov = getter(model_id)
        if prov is None:
            raise ProviderMissing(f"provider 无法解析：{model_id}")
        return prov

    def can_resolve(self, model_id: str) -> bool:
        try:
            self.provider(model_id)
            return True
        except ProviderMissing:
            return False

    async def complete(self, messages: Sequence[ChatMsg], *, model_id: str,
                       max_tokens: int = DEFAULT_MAX_TOKENS,
                       temperature: float = DEFAULT_TEMPERATURE,
                       no_think: bool = True,
                       image_urls: Sequence[str] = ()) -> Completion:
        prov = self.provider(model_id)
        system, history, prompt = _split_messages(messages, no_think)
        try:
            resp = await self._call(prov, prompt, history, system,
                                    max_tokens, temperature, image_urls)
        except ProviderMissing:
            raise
        except TimeoutError as exc:
            raise ProviderTimeout(f"{model_id} 超时") from exc
        except Exception as exc:  # noqa: BLE001 - 统一包成 Alert
            raise Alert(f"{model_id} 调用失败：{exc}") from exc

        text = _text_of(resp)
        if not text.strip():
            raise Alert(f"{model_id} 返回空文本")
        tin, tout = _usage_of(resp, system + prompt, text)
        return Completion(
            text=text, model_id=model_id, tokens_in=tin, tokens_out=tout,
            cost=(tin / 1000.0) * self._cost_in + (tout / 1000.0) * self._cost_out,
            finish_reason=str(getattr(resp, "finish_reason", "") or "stop"),
        )

    async def _call(self, prov, prompt: str, history: list[dict],
                    system: str, max_tokens: int, temperature: float,
                    image_urls: Sequence[str] = ()):  # type: ignore[no-untyped-def]
        """按 AstrBot 各版本的签名逐个尝试。

        有图时第一个尝试带 ``image_urls``（AstrBot 4.29+ 原生支持：自动
        转 data URL、拼进最后一条 user 消息，deepseek-flash 直接看图）；
        老版本签名不认这个参数会 TypeError，落回纯文本并告警。
        """
        base = dict(prompt=prompt, contexts=history, system_prompt=system,
                    temperature=temperature)
        attempts: list[dict] = [base,
                                dict(prompt=prompt, contexts=history,
                                     system_prompt=system),
                                dict(prompt=prompt, contexts=history)]
        if image_urls:
            attempts.insert(0, dict(base, image_urls=list(image_urls)))
        last: Exception | None = None
        for kwargs in attempts:
            try:
                return await prov.text_chat(**kwargs)
            except TypeError as exc:
                last = exc
                if "image_urls" in kwargs:
                    self.log.warning("provider 不支持 image_urls，图片降级为纯文本")
                continue
        if last is not None:
            raise last
        raise Alert("provider 无可用调用签名")

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """取向量。未配置 embedding provider 时按不可用处理，由调用方降级。"""
        if not self._embed_id:
            raise Alert("未配置 embedding provider，检索按两因子降级")
        prov = self.provider(self._embed_id)
        out: list[list[float]] = []
        for t in texts:
            try:
                vec = await prov.get_embedding(t)
            except Exception as exc:  # noqa: BLE001 - 由调用方降级
                raise Alert(f"embedding 失败：{exc}") from exc
            out.append([float(x) for x in vec])
        return out


def _split_messages(messages: Sequence[ChatMsg], no_think: bool
                    ) -> tuple[str, list[dict], str]:
    """拆 system / 历史 / 最后一条 user。"""
    system = ""
    history: list[dict] = []
    prompt = ""
    for m in messages:
        if m.role == "system":
            system = (system + "\n" + m.content).strip()
        elif m.role == "user":
            prompt = m.content
            history.append({"role": "user", "content": m.content})
        else:
            history.append({"role": "assistant", "content": m.content})
    if no_think:
        system = (system + NO_THINK_SUFFIX).strip()
    # 最后一条 user 交给 prompt，历史里去掉它（AstrBot 会自己拼）
    if history and history[-1]["role"] == "user":
        history = history[:-1]
    return system, history, prompt


def _text_of(resp: object) -> str:
    for attr in ("completion_text", "text", "content"):
        v = getattr(resp, attr, None)
        if isinstance(v, str) and v.strip():
            return v
    return str(resp)


def _usage_of(resp: object, prompt: str, text: str) -> tuple[int, int]:
    usage = getattr(resp, "usage", None)
    if usage is not None:
        tin = getattr(usage, "input", None) or getattr(usage, "prompt_tokens", None)
        tout = getattr(usage, "output", None) or getattr(usage, "completion_tokens", None)
        if isinstance(tin, int) and isinstance(tout, int):
            return tin, tout
    return _estimate(prompt), _estimate(text)


def _estimate(text: str) -> int:
    """粗估：中文约 1 字 1 token，英文按 4 字符。够算成本量级。"""
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    other = len(text) - cjk
    return cjk + max(other // 4, 1)
