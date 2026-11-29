"""persona 输出参数的配置覆盖。

卡片是落库的（``persona_version`` 表），只改代码里的 ``DEFAULT_CARD`` 对已
建库的环境不生效——用户改「回复多长」时会以为配置没用。所以 Settings 里的
``reply_max_chars`` 必须压过卡片。
"""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone

from dot.contracts.types import default_settings
from dot.infra.service_persona import DEFAULT_CARD, PersonaService


class _Repo:
    def __init__(self, card: dict | None) -> None:
        self.card = card
        self.written: dict | None = None

    async def get(self, version: int | None):  # type: ignore[no-untyped-def]
        if self.card is None:
            return None
        return self.card, {}

    async def upsert(self, version, card, stances, now):  # type: ignore[no-untyped-def]
        self.written = card
        self.card = card


class _Clock:
    def now(self) -> datetime:
        return datetime(2026, 11, 30, tzinfo=timezone.utc)


def _service(card: dict | None, **over: object) -> PersonaService:
    cfg = replace(default_settings(), **over)
    return PersonaService(_Repo(card), None, cfg, _Clock())


async def test_override_beats_stored_card():
    card = {**DEFAULT_CARD, "style": {**DEFAULT_CARD["style"],
                                      "max_reply_chars": 120}}
    svc = _service(card, reply_max_chars=30)
    profile = await svc.load("a")
    assert profile.style.max_reply_chars == 30


async def test_override_applies_to_default_card_too():
    svc = _service(None, reply_max_chars=50)
    profile = await svc.load("a")
    assert profile.style.max_reply_chars == 50


async def test_zero_disables_override():
    """0 表示不覆盖（留给「想完全按卡片走」的场景）。"""
    card = {**DEFAULT_CARD, "style": {**DEFAULT_CARD["style"],
                                      "max_reply_chars": 88}}
    svc = _service(card, reply_max_chars=0)
    profile = await svc.load("a")
    assert profile.style.max_reply_chars == 88
