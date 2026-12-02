"""启动 OrderOps Copilot FastAPI + 双语 Web 工作台本地服务。"""

from __future__ import annotations

import uvicorn

from orderops.config import get_settings


def main() -> None:
    settings = get_settings()
    uvicorn.run(
        "orderops.api.app:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=False,
    )


if __name__ == "__main__":
    main()
