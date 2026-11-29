"""settings.check_providers 的校验语义。

这里守的是一个曾经静默失效的守卫：``can_resolve`` 返回 bool，早期实现用
``resolver(pid) is None`` 判断缺失，而 ``False is None`` 恒为假，于是配错
provider 也能启动成功，直到发消息才在生成阶段炸。
"""
from __future__ import annotations

from dataclasses import replace

import pytest

from dot.contracts.errors import ProviderMissing
from dot.contracts.types import default_settings
from dot.infra.settings import check_providers, parse

ALL_IDS = ("provider_small", "provider_mid", "provider_high",
           "crisis_fast_model")


def _settings(**over: object):
    base = {"provider_small": "p/small", "provider_mid": "p/mid",
            "provider_high": "p/high", "crisis_fast_model": "p/crisis",
            "embedding_provider": ""}
    return replace(default_settings(), **{**base, **over})


def test_all_resolvable_passes():
    check_providers(_settings(), lambda _pid: object())


def test_bool_false_is_treated_as_missing():
    """回归：can_resolve 返回 False 必须算缺失（False is None 为假会漏掉）。"""
    with pytest.raises(ProviderMissing):
        check_providers(_settings(), lambda _pid: False)


def test_none_is_treated_as_missing():
    with pytest.raises(ProviderMissing):
        check_providers(_settings(), lambda _pid: None)


def test_message_lists_every_missing_id():
    seen: list[str] = []

    def resolver(pid: str) -> bool:
        seen.append(pid)
        return pid != "p/high"

    with pytest.raises(ProviderMissing) as ei:
        check_providers(_settings(), resolver)
    assert "p/high" in str(ei.value)
    assert "p/small" not in str(ei.value)
    assert seen == [getattr(_settings(), k) for k in ALL_IDS]


def test_blank_embedding_provider_is_skipped():
    """embedding 留空表示走两因子降级，不该拖累启动。"""
    check_providers(_settings(embedding_provider=""), lambda _pid: object())


def test_configured_embedding_provider_is_checked():
    with pytest.raises(ProviderMissing) as ei:
        check_providers(
            _settings(embedding_provider="p/embed"),
            lambda pid: pid != "p/embed",
        )
    assert "p/embed" in str(ei.value)


def test_blank_model_id_itself_is_skipped():
    """空 ID 不参与解析：AstrBot 对空串不报 warn，也不该被当成"能解析"。"""
    check_providers(_settings(provider_mid=""), lambda _pid: object())


# ---------------------------------------------------------------------------
# 输出形态：默认一条发完、长度上限配置优先
# ---------------------------------------------------------------------------


def _raw(**over: object) -> dict:
    base = {"pg_dsn": "postgresql://localhost/dot_test",
            "provider_small": "p/small", "provider_mid": "p/mid",
            "provider_high": "p/high", "crisis_fast_model": "p/crisis"}
    return {**base, **over}


def test_split_defaults_to_one_message():
    """默认不分条：真人闲聊不按字数把一句话拆成几条发。"""
    s = parse(_raw())
    assert s.split.max_segments == 1
    assert s.split.first_max == 40


def test_split_can_be_turned_back_on():
    s = parse(_raw(split={"max_segments": 3, "first_max": 15}))
    assert s.split.max_segments == 3
    assert s.split.first_max == 15


def test_reply_max_chars_default_and_floor():
    assert parse(_raw()).reply_max_chars == 45
    assert parse(_raw(reply_max_chars=1)).reply_max_chars == 10
