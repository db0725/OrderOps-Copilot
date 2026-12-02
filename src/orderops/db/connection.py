"""SQLite 连接、显式写锁事务以及 LangGraph 异步 Checkpointer 初始化工具。"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver


def get_connection(db_path: Path | str) -> sqlite3.Connection:
    """打开配置好 WAL、外键约束与忙等待超时的 SQLite 连接。"""
    resolved = Path(db_path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(resolved), timeout=15.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA busy_timeout = 5000;")
    return conn


@contextmanager
def transaction(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """显式管理 SQLite 写事务；若已在事务内则自动使用 SAVEPOINT。"""
    if conn.in_transaction:
        savepoint = "orderops_sp"
        conn.execute(f"SAVEPOINT {savepoint};")
        try:
            yield conn
        except Exception:
            conn.execute(f"ROLLBACK TO SAVEPOINT {savepoint};")
            conn.execute(f"RELEASE SAVEPOINT {savepoint};")
            raise
        else:
            conn.execute(f"RELEASE SAVEPOINT {savepoint};")
        return

    conn.execute("BEGIN IMMEDIATE;")
    try:
        yield conn
    except Exception:
        conn.rollback()
        raise
    else:
        conn.commit()


async def init_checkpoint_db(checkpoint_db_path: Path | str) -> Path:
    """使用 AsyncSqliteSaver (aiosqlite) 异步初始化 LangGraph 状态断点库。"""
    resolved = Path(checkpoint_db_path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    async with AsyncSqliteSaver.from_conn_string(str(resolved)) as saver:
        await saver.setup()
    return resolved
