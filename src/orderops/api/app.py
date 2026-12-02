"""OrderOps Copilot FastAPI 应用入口与静态双语工作台托管。"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from langchain_core.language_models.chat_models import BaseChatModel

from orderops.agent import GraphRuntimeConfig
from orderops.api.routes_admin import router as admin_router
from orderops.api.routes_chat import router as chat_router
from orderops.api.runtime import AppRuntime
from orderops.config import Settings, get_settings

WEB_DIR = Path(__file__).resolve().parents[3] / "web"

_CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
}


def create_app(
    *,
    settings: Settings | None = None,
    fast_llm: BaseChatModel | None = None,
    planner_llm: BaseChatModel | None = None,
    graph_config: GraphRuntimeConfig | None = None,
) -> FastAPI:
    """构建 OrderOps Copilot FastAPI 服务实例（支持测试依赖注入）。"""
    cfg = settings or get_settings()
    runtime = AppRuntime(
        settings=cfg,
        fast_llm=fast_llm,
        planner_llm=planner_llm,
        graph_config=graph_config,
    )

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        fastapi_app.state.runtime = runtime
        await runtime.startup()
        try:
            yield
        finally:
            await runtime.shutdown()

    fastapi_app = FastAPI(
        title="OrderOps Copilot API",
        version="0.3.0",
        lifespan=lifespan,
    )
    fastapi_app.state.runtime = runtime

    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    fastapi_app.include_router(chat_router)
    fastapi_app.include_router(admin_router)

    @fastapi_app.get("/", include_in_schema=False)
    async def serve_index() -> Response:
        index_path = WEB_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="Web 工作台页面未找到")
        html = index_path.read_text(encoding="utf-8")
        return Response(
            content=html,
            media_type="text/html; charset=utf-8",
            headers={
                "Cache-Control": "no-cache, no-store, must-revalidate",
                "Pragma": "no-cache",
                "Expires": "0",
            },
        )

    @fastapi_app.get("/static/{filename}", include_in_schema=False)
    async def serve_static(filename: str) -> Response:
        safe_name = Path(filename).name
        target = (WEB_DIR / safe_name).resolve()
        if target.parent != WEB_DIR.resolve() or not target.exists():
            raise HTTPException(status_code=404, detail=f"静态资源不存在: {safe_name}")
        media_type = _CONTENT_TYPES.get(target.suffix.lower(), "application/octet-stream")
        return FileResponse(
            target,
            media_type=media_type,
            headers={"Cache-Control": "no-cache"},
        )

    return fastapi_app


app = create_app()
