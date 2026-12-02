"""初始化/重置 OrderOps Copilot 三座 SQLite 数据库（业务库、运行态库、Checkpointer 库）。"""

from __future__ import annotations

import argparse
import sys

from orderops.config import get_settings
from orderops.db import (
    BusinessRepository,
    init_all_dbs,
    reset_and_seed_business_db,
)
from orderops.db.connection import get_connection
from orderops.db.schema import RUNTIME_TABLE_NAMES


def main() -> int:
    parser = argparse.ArgumentParser(description="初始化并校验 OrderOps Copilot 数据库")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="清空并重新写入确定性业务种子数据",
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="打印三座数据库各表记录数汇总",
    )
    args = parser.parse_args()

    settings = get_settings()
    paths = init_all_dbs(settings)

    if args.reset:
        reset_and_seed_business_db(paths["business"])
        print("已完成业务中台数据库重置与种子数据灌入。")
    else:
        repo = BusinessRepository(paths["business"])
        if repo.get_table_counts().get("users", 0) == 0:
            reset_and_seed_business_db(paths["business"])
            print("检测到业务库为空，已自动灌入初始种子数据。")

    if args.summary or args.reset:
        repo = BusinessRepository(paths["business"])
        biz_counts = repo.get_table_counts()

        rt_conn = get_connection(paths["runtime"])
        try:
            rt_counts: dict[str, int] = {}
            for table in RUNTIME_TABLE_NAMES:
                row = rt_conn.execute(f"SELECT COUNT(*) AS cnt FROM {table};").fetchone()
                rt_counts[table] = int(row["cnt"])
        finally:
            rt_conn.close()

        cp_conn = get_connection(paths["checkpoint"])
        try:
            cp_tables = [
                row["name"]
                for row in cp_conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name;"
                ).fetchall()
            ]
        finally:
            cp_conn.close()

        print("\n=== 数据库初始化汇总 ===")
        print(f"业务中台库: {paths['business']}")
        for table, cnt in biz_counts.items():
            print(f"  - {table}: {cnt} 行")
        print(f"运行态库:   {paths['runtime']}")
        for table, cnt in rt_counts.items():
            print(f"  - {table}: {cnt} 行")
        print(f"断点库:     {paths['checkpoint']}")
        print(f"  - AsyncSqliteSaver 表: {', '.join(cp_tables)}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
