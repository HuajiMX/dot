"""本地开发用 PostgreSQL 管理（把 PG 当临时进程起停，不注册系统服务）。

用途就一个：让契约测试在没有 Docker 的机器上也能跑真库。

    python tools/dev_db.py start          # 前台起库并阻塞（Ctrl+C 停）
    python tools/dev_db.py status
    python tools/dev_db.py stop
    python tools/dev_db.py exec -- python -m pytest tests/contract

``exec`` 是给 CI 与一次性验证用的：起库 → 跑命令 → 收工停库，全程一个进程，
命令结束不留残留。

二进制位置按以下顺序找：``DOT_PG_BIN`` → conda 环境 ``dot-pg`` → ``PATH``。
数据目录：``DOT_PGDATA``，默认仓库同级 ``../dot-pgdata``。
"""
from __future__ import annotations

import argparse
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

HOST = "127.0.0.1"
PORT = int(os.getenv("DOT_PGPORT", "5432"))
# 与插件生产库分开：契约测试会按 DIM=8 建表，混用会把生产库的
# memory.embedding 变成 vector(8)，插件启动时维度校验直接拒载
DB = os.getenv("DOT_PGDB", "dot_test")
USER = os.getenv("DOT_PGUSER", "dot")
DATADIR = Path(os.getenv("DOT_PGDATA", "D:/dot-pgdata"))
READY_TIMEOUT_S = 40.0


def _conda_bins() -> list[Path]:
    """conda 可能装在任意盘（本机就在 D:），别只盯着 Path.home()。"""
    out: list[Path] = []
    prefix = os.getenv("CONDA_PREFIX")
    if prefix:
        out.append(Path(prefix) / "Library" / "bin")
    # 从 conda 可执行文件反推 envs 根目录
    conda = shutil.which("conda")
    if conda:
        root = Path(conda).resolve().parents[1]
        out.append(root / "envs" / "dot-pg" / "Library" / "bin")
    for base in (Path.home(), Path("D:/Users") / Path.home().name):
        out.append(base / "AppData/Local/Programs/anaconda/envs/dot-pg/Library/bin")
        out.append(base / "miniconda3/envs/dot-pg/Library/bin")
    out.append(Path("C:/Program Files/PostgreSQL/16/bin"))
    out.append(Path("C:/Program Files/PostgreSQL/17/bin"))
    return out


_CANDIDATES = tuple(_conda_bins())


class PgError(RuntimeError):
    pass


def find_bin(name: str) -> Path:
    """定位 PG 可执行文件。Windows 上要补 .exe（Path.exists 不做后缀补全）。"""
    names = (name, f"{name}.exe") if os.name == "nt" else (name,)
    env = os.getenv("DOT_PG_BIN")
    if env:
        for n in names:
            cand = Path(env) / n
            if cand.exists():
                return cand
    found = shutil.which(name)
    if found:
        return Path(found)
    for root in _CANDIDATES:
        for n in names:
            cand = root / n
            if cand.exists():
                return cand
    raise PgError(
        f"找不到 {name}。装一个带 pgvector 的 PostgreSQL，或用 DOT_PG_BIN 指定 bin 目录。\n"
        "conda: conda create -n dot-pg -c conda-forge postgresql=16 pgvector"
    )


def port_open(host: str = HOST, port: int = PORT) -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


def sql_ready(dbname: str = "postgres") -> bool:
    """能执行 SQL 才算真就绪。

    端口监听在崩溃恢复期间就已经打开，只看端口会撞上
    "the database system is starting up"。
    """
    if not port_open():
        return False
    proc = subprocess.run(
        [str(find_bin("psql")), "-h", HOST, "-p", str(PORT), "-U", USER,
         "-d", dbname, "-tAc", "SELECT 1"],
        capture_output=True, text=True, timeout=10,
        env={**os.environ, "PGPASSWORD": ""},
    )
    return proc.returncode == 0 and proc.stdout.strip() == "1"


def initdb_if_needed() -> bool:
    """首次运行建数据目录。返回是否新建。"""
    if (DATADIR / "PG_VERSION").exists():
        return False
    DATADIR.mkdir(parents=True, exist_ok=True)
    print(f"[dev_db] initdb → {DATADIR}")
    proc = subprocess.run(
        [str(find_bin("initdb")), "-D", str(DATADIR), "-U", USER,
         "-A", "trust", "-E", "UTF8", "--locale=C"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if proc.returncode != 0:
        raise PgError(f"initdb 失败：\n{proc.stdout}\n{proc.stderr}")
    return True


def start(wait: bool = True) -> subprocess.Popen[bytes] | None:
    """起库。已有实例在跑就直接返回 None。"""
    initdb_if_needed()
    if port_open():
        # 复用已有实例时也要建库：dot_test 与生产库分开后，
        # 用户自己起的实例里通常还没有这个库
        if sql_ready():
            ensure_database()
        print(f"[dev_db] 端口 {PORT} 已有实例在跑，直接复用")
        return None
    # 上次异常退出会留下 pid 文件，pg 自己会拒绝启动
    stale = DATADIR / "postmaster.pid"
    if stale.exists():
        stale.unlink(missing_ok=True)
    log = open(DATADIR / "server.log", "ab")  # noqa: SIM115 - 由子进程持有
    proc = subprocess.Popen(
        [str(find_bin("postgres")), "-D", str(DATADIR), "-p", str(PORT),
         "-h", HOST],
        stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
    )
    if not wait:
        return proc
    deadline = time.time() + READY_TIMEOUT_S
    while time.time() < deadline:
        if sql_ready():
            ensure_database()
            return proc
        if proc.poll() is not None:
            tail = (DATADIR / "server.log").read_text(
                encoding="utf-8", errors="replace")[-1500:]
            raise PgError(f"postgres 退出（code={proc.returncode}）：\n{tail}")
        time.sleep(0.3)
    raise PgError(f"{READY_TIMEOUT_S}s 内没起来，看 {DATADIR / 'server.log'}")


def _psql(sql: str, dbname: str = "postgres") -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(find_bin("psql")), "-h", HOST, "-p", str(PORT), "-U", USER,
         "-d", dbname, "-tAc", sql],
        capture_output=True, text=True, timeout=30,
        env={**os.environ, "PGPASSWORD": ""},
    )


def ensure_database() -> None:
    """建库 + 装向量扩展，幂等。"""
    if _psql(f"SELECT 1 FROM pg_database WHERE datname='{DB}'").stdout.strip() != "1":
        _psql(f'CREATE DATABASE "{DB}" OWNER "{USER}"')
        print(f"[dev_db] 建库 {DB}")
    ext = _psql("CREATE EXTENSION IF NOT EXISTS vector", dbname=DB)
    if ext.returncode != 0:
        raise PgError(
            "CREATE EXTENSION vector 失败——这个 PostgreSQL 没装 pgvector。\n"
            f"{ext.stderr.strip()}")


def stop() -> None:
    if not port_open():
        print("[dev_db] 没有在跑的实例")
        return
    subprocess.run([str(find_bin("pg_ctl")), "-D", str(DATADIR), "-m", "fast",
                    "-w", "-t", "20", "stop"], capture_output=True, text=True)
    print("[dev_db] 已停止")


def dsn() -> str:
    return f"postgresql://{USER}@{HOST}:{PORT}/{DB}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="本地 PostgreSQL 起停（开发用）")
    ap.add_argument("action", choices=("start", "stop", "status", "exec", "dsn"))
    ap.add_argument("rest", nargs=argparse.REMAINDER)
    args = ap.parse_args(argv)

    try:
        if args.action == "status":
            print("运行中" if port_open() else "未运行", f"({dsn()})")
            return 0
        if args.action == "dsn":
            print(dsn())
            return 0
        if args.action == "stop":
            stop()
            return 0
        if args.action == "start":
            start()
            print(f"[dev_db] 就绪 {dsn()}\n[dev_db] Ctrl+C 结束")
            try:
                while port_open():
                    time.sleep(1)
            except KeyboardInterrupt:
                pass
            stop()
            return 0
        if args.action == "exec":
            cmd = args.rest[1:] if args.rest[:1] == ["--"] else args.rest
            if not cmd:
                ap.error("exec 后面要跟命令，例如：exec -- python -m pytest tests/contract")
            proc = start()
            env = {**os.environ, "DOT_TEST_PG_DSN": dsn()}
            try:
                return subprocess.run(cmd, env=env).returncode
            finally:
                if proc is not None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        proc.kill()
    except PgError as exc:
        print(f"[dev_db] {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
