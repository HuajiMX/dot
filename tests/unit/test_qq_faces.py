"""QQ 小表情：映射表、占位解析、prompt 清单一致性、消息链拼装单测。

背景（2026-12-05）：机器人只会发 Unicode emoji，不会发 QQ 内置小表情。
新链路：prompt 教模型输出 ``[名字]`` 占位 → 发送时 split_faces 切段 →
Face 组件拼进 MessageChain；不认识的占位保持纯文本。
"""
from __future__ import annotations

import re
import sys
import types

from dot.infra.qq_faces import FACE_IDS, FACE_NAMES, has_face, split_faces


class TestMapping:
    def test_known_ids(self):
        """抽查关键 ID（协议侧固定值，错一个就发成别的表情）。"""
        assert FACE_IDS["笑哭"] == 182
        assert FACE_IDS["呲牙"] == 13
        assert FACE_IDS["白眼"] == 22
        assert FACE_IDS["惊讶"] == 0
        assert FACE_IDS["doge"] == 179
        assert FACE_IDS["无奈"] == 174

    def test_reverse_map_covers_all_ids(self):
        for fid in FACE_IDS.values():
            assert fid in FACE_NAMES

    def test_full_map_scale_and_spots(self):
        """收信侧全量表：QQ 客户端 2026-11 资源 0~387 号段。"""
        from dot.infra.qq_faces import FULL_FACE_NAMES
        assert len(FULL_FACE_NAMES) >= 240
        assert FULL_FACE_NAMES[271] == "吃瓜"
        assert FULL_FACE_NAMES[357] == "裂开"
        assert FULL_FACE_NAMES[350] == "贴贴"
        assert FULL_FACE_NAMES[182] == "笑哭"

    def test_ids_in_plausible_range(self):
        assert all(isinstance(v, int) and 0 <= v < 600
                   for v in FACE_IDS.values())


class TestSplitFaces:
    def test_mixed_text_and_face(self):
        segs = split_faces("笑死[笑哭]真的假的")
        assert segs == [("t", "笑死"), ("f", "笑哭"), ("t", "真的假的")]

    def test_face_only(self):
        assert split_faces("[doge]") == [("f", "doge")]

    def test_unknown_bracket_stays_text(self):
        segs = split_faces("看[链接]这里")
        assert segs == [("t", "看[链接]这里")]

    def test_plain_text_untouched(self):
        assert split_faces("没有表情") == [("t", "没有表情")]

    def test_no_text_left_behind(self):
        assert split_faces("") == []
        assert split_faces("[呲牙][呲牙]") == [("f", "呲牙"), ("f", "呲牙")]

    def test_has_face(self):
        assert has_face("行[OK]" if "OK" in FACE_IDS else "行[笑哭]")
        assert not has_face("普通一句话")


class TestPromptHintConsistency:
    def test_every_hinted_face_exists(self):
        """prompt 里教给模型的名字必须都在映射表里，否则发不出去。"""
        from dot.domain.prompt import FACE_HINT_TEXT
        hinted = re.findall(r"\[([^\[\]]+)\]", FACE_HINT_TEXT)
        assert hinted, "清单不能为空"
        missing = [n for n in hinted if n not in FACE_IDS]
        assert not missing, f"prompt 清单里有映射表没有的：{missing}"

    def test_hint_list_not_too_long(self):
        from dot.domain.prompt import FACE_HINT_TEXT
        hinted = re.findall(r"\[([^\[\]]+)\]", FACE_HINT_TEXT)
        assert len(hinted) <= 50, "清单过长会稀释 prompt"


def _install_fake_astrbot() -> list:
    """装假的 astrbot 模块，记录 MessageChain 收到的组件。"""
    built: list = []

    class Plain:
        def __init__(self, text: str, **_) -> None:
            self.text = text

    class Face:
        def __init__(self, id: int = 0, **_) -> None:  # noqa: A002
            self.id = id

    class MessageChain:
        def __init__(self, chain: list | None = None, **_) -> None:
            self.chain = chain if chain is not None else []
            if chain is not None:
                built.append(self)

        def message(self, text: str):
            self.chain.append(Plain(text))
            built.append(self)
            return self

    api = types.ModuleType("astrbot.api.message_components")
    api.MessageChain = MessageChain  # type: ignore[attr-defined]
    api.Plain, api.Face = Plain, Face  # type: ignore[attr-defined]
    fake_modules = {
        "astrbot": types.ModuleType("astrbot"),
        "astrbot.api": types.ModuleType("astrbot.api"),
        "astrbot.api.message_components": api,
        "astrbot.core": types.ModuleType("astrbot.core"),
        "astrbot.core.message": types.ModuleType("astrbot.core.message"),
    }
    for name, mod in fake_modules.items():
        mod.__path__ = []  # type: ignore[attr-defined]
        sys.modules[name] = mod
    sys.modules["astrbot.api.message_components"] = api
    return built


class TestBuildChain:
    def test_face_placeholder_becomes_face_component(self):
        from dot.infra.astrbot_channel import _build_chain
        built = _install_fake_astrbot()
        chain = _build_chain("笑死[笑哭]真行[doge]")
        assert built and chain is built[-1]
        kinds = [type(c).__name__ for c in chain.chain]
        assert kinds == ["Plain", "Face", "Plain", "Face"]
        assert chain.chain[1].id == 182
        assert chain.chain[3].id == 179
        assert chain.chain[0].text == "笑死"
        assert chain.chain[2].text == "真行"

    def test_plain_text_uses_message_path(self):
        from dot.infra.astrbot_channel import _build_chain
        built = _install_fake_astrbot()
        chain = _build_chain("纯文本没有表情")
        assert built and chain.chain and chain.chain[0].text == "纯文本没有表情"
