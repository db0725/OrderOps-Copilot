"""FastAPI 应用共享运行时：托管 MCP stdio 客户端、AsyncSqliteSaver 与核心仓储。"""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph.state import CompiledStateGraph

from orderops.agent import GraphRuntimeConfig, build_orderops_graph
from orderops.clock import clock
from orderops.config import Settings, get_settings
from orderops.db import BusinessRepository, init_business_db, init_runtime_db
from orderops.db.seed import reset_and_seed_business_db
from orderops.llm import build_chat_model
from orderops.mcp_server import MCPBusinessClient
from orderops.memory import MemoryEvolutionEngine
from orderops.observability import TraceRepository
from orderops.policy import PolicyHybridRAG


class AppRuntime:
    """集中管理长生命周期连接（MCP 子进程、Checkpointer、RAG、记忆与 Trace 仓储）。"""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        fast_llm: BaseChatModel | None = None,
        planner_llm: BaseChatModel | None = None,
        graph_config: GraphRuntimeConfig | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.injected_fast_llm = fast_llm
        self.injected_planner_llm = planner_llm
        self.graph_config = graph_config or GraphRuntimeConfig()

        self.biz_db: Path = self.settings.resolved_business_db_path
        self.rt_db: Path = self.settings.resolved_runtime_db_path
        self.cp_db: Path = self.settings.resolved_checkpoint_db_path

        self.biz_repo = BusinessRepository(self.biz_db)
        self.trace_repo = TraceRepository(self.rt_db)
        self.rag = PolicyHybridRAG(self.settings.resolved_sop_dir, settings=self.settings)

        self._exit_stack: AsyncExitStack | None = None
        self.mcp_client: MCPBusinessClient | None = None
        self.checkpointer: AsyncSqliteSaver | None = None
        self.memory_engine: MemoryEvolutionEngine | None = None
        self._graph_cache: dict[tuple[str, str], CompiledStateGraph] = {}
        self._bg_tasks: set[asyncio.Task[Any]] = set()

    async def startup(self) -> None:
        """初始化三库、种子数据（空库时）、MCP stdio 客户端与 AsyncSqliteSaver。"""
        init_business_db(self.biz_db)
        if self.biz_repo.get_table_counts().get("users", 0) == 0:
            reset_and_seed_business_db(self.biz_db)
        init_runtime_db(self.rt_db)
        self.cp_db.parent.mkdir(parents=True, exist_ok=True)

        self.memory_engine = MemoryEvolutionEngine(
            self.rt_db,
            fast_llm=self.injected_fast_llm,
        )

        stack = AsyncExitStack()
        clock_override = clock.now_iso() if clock._override is not None else None  # noqa: SLF001
        mcp_client = MCPBusinessClient(
            business_db_path=self.biz_db,
            runtime_db_path=self.rt_db,
            clock_override_iso=clock_override,
        )
        self.mcp_client = await stack.enter_async_context(mcp_client)
        self.checkpointer = await stack.enter_async_context(
            AsyncSqliteSaver.from_conn_string(str(self.cp_db))
        )
        await self.checkpointer.setup()
        self._exit_stack = stack

    async def shutdown(self) -> None:
        """等待后台记忆任务并优雅关闭 MCP 子进程与 Checkpointer 连接。"""
        await self.drain_background_tasks()
        self._graph_cache.clear()
        if self._exit_stack is not None:
            await self._exit_stack.aclose()
            self._exit_stack = None
        self.mcp_client = None
        self.checkpointer = None

    def schedule_background_task(self, coro: Any) -> asyncio.Task[Any]:
        """登记后台异步任务以便统一清理与测试同步等待。"""
        task = asyncio.create_task(coro)
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)
        return task

    async def drain_background_tasks(self) -> None:
        """等待所有在途后台任务完成（如记忆抽取）。"""
        if not self._bg_tasks:
            return
        pending = list(self._bg_tasks)
        await asyncio.gather(*pending, return_exceptions=True)

    async def get_graph(self, actor_user_id: str, session_id: str) -> CompiledStateGraph:
        """按 (actor_user_id, session_id) 获取或构建共享 MCP 与 Checkpointer 的编译图。"""
        if self.mcp_client is None or self.checkpointer is None:
            raise RuntimeError("AppRuntime 尚未完成 startup() 初始化。")

        key = (actor_user_id, session_id)
        if key not in self._graph_cache:
            fast_llm = self.injected_fast_llm or build_chat_model(
                self.settings, fast=True, streaming=False
            )
            planner_llm = self.injected_planner_llm or build_chat_model(
                self.settings, fast=False, streaming=True
            )
            self._graph_cache[key] = await build_orderops_graph(
                mcp_client=self.mcp_client,
                actor_user_id=actor_user_id,
                session_id=session_id,
                checkpointer=self.checkpointer,
                business_db_path=self.biz_db,
                runtime_db_path=self.rt_db,
                settings=self.settings,
                fast_llm=fast_llm,
                planner_llm=planner_llm,
                rag=self.rag,
                config=self.graph_config,
            )
        return self._graph_cache[key]
