"""contracts 契约层单测：构造规则与幂等键（W0 冻结的语义）。"""
from dataclasses import FrozenInstanceError
from datetime import datetime, timezone

import pytest

from dot.contracts.enums import Action, EvtKind, PlanStatus, Tier, TurnKind
from dot.contracts.types import (
    InboundMsg,
    NewEvent,
    StoredPlan,
    Turn,
    default_settings,
)

UTC = timezone.utc
NOW = datetime(2026, 11, 11, 12, 0, tzinfo=UTC)


def _msg(mid: str = "m1", text: str = "在吗") -> InboundMsg:
    return InboundMsg(
        agent_id="wx:me", aud_id="wx:u1", message_id=mid,
        sender_id="u1", ts=NOW, text=text,
    )


def _turn(text: str = "在吗") -> Turn:
    return Turn(
        agent_id="wx:me", aud_id="wx:u1", anchor_msg_id="m1",
        msg_ids=("m1",), ts=NOW, text=text, is_voice=False,
        seq_from=1, seq_to=1,
    )


def _plan(plan_id: int = 7) -> StoredPlan:
    return StoredPlan(
        id=plan_id, agent_id="wx:me", aud_id="wx:u1",
        anchor_msg_id="m1", kind=TurnKind.NORMAL, base_ms=8000,
        fire_at=NOW, status=PlanStatus.PENDING,
        created_at=NOW, updated_at=NOW,
    )


class TestNewEventRecv:
    def test_idem_key_is_message_id(self):
        e = NewEvent.recv(_msg())
        assert e.idem_key == "m1"
        assert e.kind == EvtKind.RECV

    def test_payload_fields_fixed(self):
        e = NewEvent.recv(_msg(text="干嘛呢"))
        assert e.payload["text"] == "干嘛呢"
        assert e.payload["sender_id"] == "u1"
        assert e.payload["msg_ids"] == ["m1"]
        assert e.payload["is_voice"] is False


class TestNewEventSilence:
    def test_default_action_is_silent(self):
        e = NewEvent.silence(_turn(), "boring")
        assert e.kind == EvtKind.DECISION
        assert e.payload == {"action": "silent", "reason": "boring"}

    def test_defer_must_be_explicit(self):
        e = NewEvent.silence(_turn(), "session_ended", action=Action.DEFER)
        assert e.payload["action"] == "defer"

    def test_idem_key_anchors_to_turn(self):
        e = NewEvent.silence(_turn(), "boring")
        assert e.idem_key == "decide:m1"

    def test_immutable_audit(self):
        # 决策事件是审计记录，不可被覆盖
        e = NewEvent.silence(_turn(), "boring")
        assert e.immutable is True


class TestNewEventSent:
    def test_first_len(self):
        e = NewEvent.sent(_plan(), ("嗯嗯", "在听"))
        assert e.kind == EvtKind.SENT
        assert e.payload["first_len"] == 2
        assert e.payload["segments"] == ["嗯嗯", "在听"]
        assert e.payload["plan_id"] == 7

    def test_idem_key_by_plan(self):
        e = NewEvent.sent(_plan(), ("嗯",))
        assert e.idem_key == "sent:7"


class TestNewEventSendFail:
    def test_payload(self):
        e = NewEvent.send_fail(_plan(), "timeout", 0)
        assert e.kind == EvtKind.SEND_FAIL
        assert e.payload == {"plan_id": 7, "reason": "timeout", "seg_index": 0}

    def test_stale_recovery_index(self):
        # 崩溃残留回收：idx = -1
        e = NewEvent.send_fail(_plan(), "stale", -1)
        assert e.payload["seg_index"] == -1
        assert e.idem_key == "fail:7:-1"


class TestDefaults:
    def test_cold_start_tier_cut(self):
        s = default_settings()
        cut = s.tier_cut_default
        assert (cut.assert_at, cut.weak_at, cut.vague_at) == (0.70, 0.45, 0.25)
        assert cut.calibrated is False

    def test_fuse_and_delay_defaults(self):
        s = default_settings()
        assert s.delay.fuse_ms == 1500
        assert s.delay.read_ms_per_char == 80
        assert s.delay.type_ms_per_char == 60
        assert s.prompt_budget_tokens == 8000

    def test_dive_silent_off_in_private(self):
        # 架构 14.1：私聊潜水期只收紧风格，不静默
        assert default_settings().gate.dive_silent is False

    def test_evt_kinds_reserved(self):
        # 3 = 配额、5 = 释放，群聊阶段预留
        assert 3 not in [k.value for k in EvtKind]
        assert 5 not in [k.value for k in EvtKind]


class TestFrozenContracts:
    def test_frozen(self):
        e = NewEvent.recv(_msg())
        with pytest.raises(FrozenInstanceError):
            e.kind = EvtKind.SENT  # type: ignore[misc]

    def test_tier_ordering(self):
        assert Tier.SKIP < Tier.VAGUE < Tier.WEAK < Tier.ASSERT
