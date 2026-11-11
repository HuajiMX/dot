"""D1~D7 分层规则检查（架构 2 章）。命中即退出码 1，进 CI。

用法：
    python tools/check_layers.py

规则实现说明：
- D1/D2（domain 纯函数、时间与随机由调用方传入）→ import 白名单 + 禁用调用扫描；
- D3（pipeline 不 import infra）→ import 方向检查；
- D4（astrbot 只许四个文件）→ import 来源检查；
- D5（会话锁内完成读态-决策-落计划）→ 运行时结构约束，无法静态检查，
  由集成测试覆盖（tests/integration），此处不做 import 级检查；
- D6（仓储不 import domain/pipeline）→ 文件级禁令；
- D7（contracts 零 dot 依赖，包内除外）→ import 白名单。
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "dot"

# ---------------------------------------------------------------------------
# 规则表
# ---------------------------------------------------------------------------

DOMAIN_FORBIDDEN_MODULES = ("astrbot", "asyncpg", "redis", "httpx", "pgvector")

# domain 禁用的模块级调用：(模块名, 函数名)；("random", "*") 表示 random 全部调用
DOMAIN_BANNED_CALLS: set[tuple[str, str]] = {
    ("time", "time"), ("time", "sleep"),
    ("datetime", "now"), ("datetime", "today"), ("datetime", "utcnow"),
    ("random", "*"),
    ("os", "getenv"), ("os", "environ"), ("os", "putenv"),
}

# D4：import astrbot 只允许出现在这四个文件
ASTRBOT_ALLOWED = {
    PKG / "runtime" / "plugin.py",
    PKG / "runtime" / "commands.py",
    PKG / "infra" / "astrbot_channel.py",
    PKG / "infra" / "llm.py",
}

# D6：这些 infra 文件禁 import dot.domain / dot.pipeline
INFRA_REPO_FILES = {
    PKG / "infra" / "db.py",
    PKG / "infra" / "repo_evt.py",
    PKG / "infra" / "repo_plan.py",
    PKG / "infra" / "repo_memory.py",
    PKG / "infra" / "repo_persona.py",
    PKG / "infra" / "repo_life.py",
    PKG / "infra" / "repo_commitment.py",
    PKG / "infra" / "cache.py",
    PKG / "infra" / "llm.py",
    PKG / "infra" / "astrbot_channel.py",
}

# ---------------------------------------------------------------------------
# import 解析
# ---------------------------------------------------------------------------


def resolve_imports(tree: ast.Module, cur_pkg: list[str]) -> set[str]:
    """把 Import/ImportFrom 解析成绝对模块名集合（只取顶层来源模块）。

    相对 import（level>=1）基于当前文件所在包换算；只关心来源方向，
    不关心 import 了哪个具体名字。
    """
    mods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                if node.module:
                    mods.add(node.module)
            else:
                # 相对 import：level=1 → 当前包，level=2 → 父包
                base = cur_pkg[: len(cur_pkg) - (node.level - 1)]
                target = ".".join(base + ([node.module] if node.module else []))
                if target:
                    mods.add(target)
    return mods


def resolved_top_level(mods: set[str]) -> set[str]:
    """把解析后的模块名压成顶层来源（dot.xxx 或标准库名）。"""
    out: set[str] = set()
    for m in mods:
        parts = m.split(".")
        out.add(parts[0] if parts[0] != "dot" else ".".join(parts[:2]))
    return out


def dotted_imports(tree: ast.Module, cur_pkg: list[str]) -> set[str]:
    """解析后的完整模块名（含 dot.contracts.enums 这种），用于精确禁令。"""
    mods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                if node.module:
                    mods.add(node.module)
            else:
                base = cur_pkg[: len(cur_pkg) - (node.level - 1)]
                target = ".".join(base + ([node.module] if node.module else []))
                if target:
                    mods.add(target)
    return mods


def banned_calls(tree: ast.Module) -> list[str]:
    """扫描 domain 禁用的模块级调用。"""
    hits: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            pair = (func.value.id, func.attr)
            if pair in DOMAIN_BANNED_CALLS or (pair[0], "*") in DOMAIN_BANNED_CALLS:
                hits.append(f"{pair[0]}.{pair[1]}()")
    return hits


# ---------------------------------------------------------------------------
# 主检查流程
# ---------------------------------------------------------------------------


def layer_of(path: Path) -> str | None:
    rel = path.relative_to(PKG)
    parts = rel.parts
    if parts and parts[0] in ("contracts", "domain", "infra", "pipeline", "runtime"):
        return parts[0]
    return None


def check() -> list[str]:
    errors: list[str] = []
    py_files = sorted(PKG.rglob("*.py"))
    if not py_files:
        return ["dot/ 下没有任何 .py 文件"]

    for path in py_files:
        rel = path.relative_to(ROOT).as_posix()
        layer = layer_of(path)
        if layer is None:
            continue  # dot/__init__.py 等包根

        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path))
        cur_pkg = ["dot"] + list(path.relative_to(PKG).parts[:-1])
        tops = resolved_top_level(resolve_imports(tree, cur_pkg))
        fulls = dotted_imports(tree, cur_pkg)

        # D7：contracts 只 import 标准库 + 包内
        if layer == "contracts":
            for t in tops:
                if t.startswith("dot.") and t != "dot.contracts":
                    errors.append(f"[D7] {rel}: import {t}（contracts 只许标准库与包内）")

        # D1：domain 不 import astrbot/asyncpg/... 与 infra/pipeline/runtime
        if layer == "domain":
            for t in tops:
                if t in DOMAIN_FORBIDDEN_MODULES:
                    errors.append(f"[D1] {rel}: import {t}")
                if t.startswith("dot.") and t not in ("dot.contracts", "dot.domain"):
                    errors.append(f"[D1] {rel}: import {t}（domain 只依赖 contracts）")
            # D2：禁用调用
            for call in banned_calls(tree):
                errors.append(f"[D2] {rel}: 调用 {call}（时间/随机/环境由调用方传入）")

        # D3：pipeline 只 import contracts + domain（含包内自身模块）
        if layer == "pipeline":
            for t in tops:
                if t.startswith("dot.") and t not in (
                        "dot.contracts", "dot.domain", "dot.pipeline"):
                    errors.append(f"[D3] {rel}: import {t}（pipeline 只依赖 contracts/domain）")

        # D4：astrbot 只许四个文件
        for t in fulls:
            if t == "astrbot" or t.startswith("astrbot."):
                if path not in ASTRBOT_ALLOWED:
                    errors.append(f"[D4] {rel}: import astrbot（只许四个适配/入口文件）")

        # D6：仓储类文件不 import domain/pipeline
        if path in INFRA_REPO_FILES:
            for t in tops:
                if t in ("dot.domain", "dot.pipeline"):
                    errors.append(f"[D6] {rel}: import {t}（仓储只搬运不做判断）")

        # infra 整体不依赖 pipeline / runtime
        if layer == "infra":
            for t in tops:
                if t in ("dot.pipeline", "dot.runtime"):
                    errors.append(f"[D6] {rel}: import {t}（infra 不依赖 pipeline/runtime）")

    return errors


def main() -> int:
    errors = check()
    if errors:
        print(f"check_layers: {len(errors)} 处违规", file=sys.stderr)
        for e in errors:
            print(f"  {e}", file=sys.stderr)
        return 1
    print("check_layers: OK（D1~D4、D6、D7 无违规；D5 为运行时约束，由集成测试覆盖）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
