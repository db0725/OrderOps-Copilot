"""环境自检脚本：校验 Python 版本、.pth 纯 ASCII 路径、依赖导入、配置脱敏与三库初始化。"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import sys
from pathlib import Path

from orderops.config import get_settings, normalize_proxy_url
from orderops.db.schema import init_all_dbs_async


def check_pth_files(fix: bool = False) -> tuple[bool, list[str]]:
    """检查 site-packages 下指向本项目的 .pth 文件是否包含非 ASCII 字符。"""
    messages: list[str] = []
    all_ok = True
    site_packages_dirs = [Path(p) for p in sys.path if p.endswith("site-packages")]

    for sp_dir in site_packages_dirs:
        if not sp_dir.exists():
            continue
        for pth_file in sp_dir.glob("*.pth"):
            raw_bytes = pth_file.read_bytes()
            text = raw_bytes.decode("utf-8", errors="replace")
            if "orderops" not in pth_file.name.lower() and "OrderOps" not in text:
                continue
            is_ascii = all(ord(ch) < 128 for ch in text)
            if not is_ascii:
                if fix:
                    pth_file.write_text("..\\..\\..\\src\n", encoding="ascii")
                    messages.append(
                        f"已修复非 ASCII .pth 路径: {pth_file.name} -> ..\\..\\..\\src"
                    )
                else:
                    all_ok = False
                    messages.append(
                        f"警告: {pth_file} 包含非 ASCII 字符，Windows GBK 下可能导入失败"
                    )
            else:
                messages.append(f".pth 编码校验通过: {pth_file.name} ({text.strip()})")
    return all_ok, messages


def main() -> int:
    parser = argparse.ArgumentParser(description="OrderOps Copilot 环境自检")
    parser.add_argument(
        "--fix-pth",
        action="store_true",
        help="自动将含中文路径的可编辑 .pth 重写为纯 ASCII 相对路径",
    )
    args = parser.parse_args()

    print(f"Python 版本: {sys.version.split()[0]} ({sys.executable})", flush=True)

    pth_ok, pth_msgs = check_pth_files(fix=args.fix_pth)
    for msg in pth_msgs:
        print(msg, flush=True)
    if not pth_ok:
        return 1

    required_modules = [
        "orderops",
        "langgraph",
        "langgraph.checkpoint.sqlite.aio",
        "aiosqlite",
        "langchain_core",
        "langchain_openai",
        "mcp",
        "fastapi",
        "pydantic_settings",
        "rank_bm25",
    ]
    for mod in required_modules:
        importlib.import_module(mod)
    print(f"核心依赖导入成功: {', '.join(required_modules)}", flush=True)

    settings = get_settings()
    dumped = settings.safe_dump()
    assert "..." in dumped["openai_api_key"] or dumped["openai_api_key"] == "***"
    assert normalize_proxy_url("https://127.0.0.1:7890") == "http://127.0.0.1:7890"
    print(f"配置脱敏与代理规范化通过: openai_api_key={dumped['openai_api_key']}", flush=True)

    paths = asyncio.run(init_all_dbs_async(settings))
    for name, db_path in paths.items():
        print(f"数据库就绪 [{name}]: {db_path}", flush=True)

    print("环境自检全部通过！", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
