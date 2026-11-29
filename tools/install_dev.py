"""把插件同步到本地 AstrBot 的插件目录（开发用）。

    python tools/install_dev.py            # 同步到默认位置
    python tools/install_dev.py --dest D:/astrbot/data/plugins

只同步运行需要的文件：``main.py``、``dot/``、``metadata.yaml``、
``_conf_schema.json``、``requirements.txt``。``tests/``、``tools/``、``docs/``
不进插件目录——AstrBot 会把插件目录整体当模块扫描。

同步后需要重启 AstrBot（或在 WebUI 里重载插件）才生效。
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLUGIN_NAME = "astrbot_plugin_dot"

FILES = ("main.py", "metadata.yaml", "_conf_schema.json", "requirements.txt")
DIRS = ("dot",)
IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo")

_CANDIDATES = (
    Path("D:/astrbot/data/plugins"),
    Path("C:/astrbot/data/plugins"),
    Path.home() / "astrbot/data/plugins",
)


def find_dest() -> Path:
    env = os.getenv("DOT_ASTRBOT_PLUGINS")
    if env:
        return Path(env)
    for cand in _CANDIDATES:
        if cand.is_dir():
            return cand
    raise SystemExit(
        "找不到 AstrBot 插件目录，用 --dest 或 DOT_ASTRBOT_PLUGINS 指定，"
        "例如 --dest D:/astrbot/data/plugins"
    )


def install(dest_root: Path) -> Path:
    target = dest_root / PLUGIN_NAME
    target.mkdir(parents=True, exist_ok=True)

    for name in FILES:
        src = ROOT / name
        if not src.exists():
            print(f"[install] 跳过缺失文件 {name}")
            continue
        shutil.copy2(src, target / name)

    for name in DIRS:
        src = ROOT / name
        dst = target / name
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst, ignore=IGNORE)

    # 清掉上一次加载留下的字节码，避免 AstrBot 读旧 .pyc
    for pyc in target.rglob("__pycache__"):
        shutil.rmtree(pyc, ignore_errors=True)

    return target


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="同步插件到本地 AstrBot")
    ap.add_argument("--dest", help="AstrBot 的 data/plugins 目录")
    args = ap.parse_args(argv)

    dest_root = Path(args.dest) if args.dest else find_dest()
    if not dest_root.is_dir():
        print(f"[install] 目录不存在：{dest_root}", file=sys.stderr)
        return 2

    target = install(dest_root)
    n = sum(1 for _ in target.rglob("*.py"))
    print(f"[install] 已同步到 {target}（{n} 个 .py）")
    print("[install] 重启 AstrBot 或重载插件后生效")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
