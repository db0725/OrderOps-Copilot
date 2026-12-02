"""MCP Client 动态发现与 LangChain StructuredTool 桥接器。"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

from langchain_core.tools import StructuredTool
from mcp import Client, StdioServerParameters
from mcp.types import CallToolResult, TextContent, Tool
from pydantic import BaseModel, Field, create_model

from orderops.clock import clock
from orderops.config import get_settings


def _json_schema_to_python_type(prop_schema: dict[str, Any]) -> Any:
    """将 JSON Schema 属性定义映射为 Pydantic 字段类型。"""
    if "anyOf" in prop_schema:
        non_null = [s for s in prop_schema["anyOf"] if s.get("type") != "null"]
        if len(non_null) == 1:
            return _json_schema_to_python_type(non_null[0])
        return Any

    json_type = prop_schema.get("type")
    if isinstance(json_type, list):
        non_null_types = [t for t in json_type if t != "null"]
        json_type = non_null_types[0] if len(non_null_types) == 1 else None

    mapping: dict[str, Any] = {
        "string": str,
        "integer": int,
        "number": float,
        "boolean": bool,
        "object": dict[str, Any],
    }
    if json_type in mapping:
        return mapping[json_type]
    if json_type == "array":
        items = prop_schema.get("items") or {}
        inner = _json_schema_to_python_type(items) if items else Any
        return list[inner]  # type: ignore[valid-type]
    return Any


def _build_args_schema(
    tool_name: str,
    input_schema: dict[str, Any],
    *,
    excluded_fields: set[str],
) -> type[BaseModel]:
    """根据 MCP inputSchema 动态构造 Pydantic v2 参数校验模型（支持屏蔽宿主绑定字段）。"""
    properties: dict[str, Any] = input_schema.get("properties", {})
    required_set: set[str] = set(input_schema.get("required", []))
    fields: dict[str, tuple[Any, Any]] = {}

    for field_name, prop_schema in properties.items():
        if field_name in excluded_fields:
            continue
        py_type = _json_schema_to_python_type(prop_schema)
        description = prop_schema.get("description") or ""
        if field_name in required_set and "default" not in prop_schema:
            fields[field_name] = (py_type, Field(..., description=description))
        else:
            default_val = prop_schema.get("default", None)
            fields[field_name] = (
                py_type | None,
                Field(default=default_val, description=description),
            )

    model_name = f"MCPArgs_{tool_name}"
    return create_model(model_name, **fields)  # type: ignore[call-overload]


def _extract_result_payload(result: CallToolResult) -> dict[str, Any]:
    """从 MCP CallToolResult 解析结构化 JSON 字典。"""
    if isinstance(result.structured_content, dict):
        if "result" in result.structured_content and len(result.structured_content) == 1:
            inner = result.structured_content["result"]
            if isinstance(inner, dict):
                return inner
        return dict(result.structured_content)

    for block in result.content:
        if isinstance(block, TextContent):
            text = block.text.strip()
            if not text:
                continue
            try:
                parsed = json.loads(text)
                if isinstance(parsed, dict):
                    return parsed
                return {"ok": not result.is_error, "data": parsed}
            except json.JSONDecodeError:
                return {"ok": not result.is_error, "text": text}

    return {"ok": not result.is_error, "is_error": result.is_error}


class MCPBusinessClient:
    """通过官方 MCP stdio 协议连接 OrderOps MCP Business Server 的异步客户端。"""

    def __init__(
        self,
        business_db_path: Path | str | None = None,
        runtime_db_path: Path | str | None = None,
        *,
        clock_override_iso: str | None = None,
        enforce_policy: bool = True,
        python_executable: str | None = None,
    ) -> None:
        settings = get_settings()
        self.business_db_path = (
            Path(business_db_path) if business_db_path else settings.resolved_business_db_path
        )
        self.runtime_db_path = (
            Path(runtime_db_path) if runtime_db_path else settings.resolved_runtime_db_path
        )
        self.clock_override_iso = clock_override_iso
        self.enforce_policy = enforce_policy
        self.python_executable = python_executable or sys.executable
        self._client: Client | None = None

    def _build_server_params(self) -> StdioServerParameters:
        env = dict(os.environ)
        env["PYTHONUTF8"] = "1"
        env["ORDEROPS_BUSINESS_DB_PATH"] = str(self.business_db_path)
        env["ORDEROPS_RUNTIME_DB_PATH"] = str(self.runtime_db_path)
        env["ORDEROPS_ENFORCE_POLICY"] = "true" if self.enforce_policy else "false"
        effective_clock = self.clock_override_iso or clock.now_iso()
        if self.clock_override_iso is not None:
            env["ORDEROPS_CLOCK_OVERRIDE_ISO"] = effective_clock
        elif clock._override is not None:  # noqa: SLF001 - 将当前冻结时钟透传给子进程
            env["ORDEROPS_CLOCK_OVERRIDE_ISO"] = clock.now_iso()

        return StdioServerParameters(
            command=self.python_executable,
            args=["-m", "orderops.mcp_server.server"],
            env=env,
        )

    async def __aenter__(self) -> MCPBusinessClient:
        server_params = self._build_server_params()
        self._client = Client(server_params)
        await self._client.__aenter__()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._client is not None:
            await self._client.__aexit__(exc_type, exc_val, exc_tb)
            self._client = None

    def _require_client(self) -> Client:
        if self._client is None:
            raise RuntimeError("MCPBusinessClient 必须在 async with 上下文中使用。")
        return self._client

    async def list_tools(self) -> list[Tool]:
        """动态发现 MCP Server 暴露的全部业务工具及 ToolAnnotations。"""
        res = await self._require_client().list_tools()
        return list(res.tools)

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """通过 MCP 协议调用远端业务工具并返回解析后的 JSON 字典。"""
        result = await self._require_client().call_tool(name, arguments or {})
        return _extract_result_payload(result)

    async def load_langchain_tools(
        self,
        *,
        bound_actor_user_id: str | None = None,
        bound_session_id: str | None = None,
        include_rollback: bool = False,
    ) -> list[StructuredTool]:
        """动态将 MCP 工具桥接为 LangChain StructuredTool，支持服务端强制注入身份与会话 ID。"""
        mcp_tools = await self.list_tools()
        excluded: set[str] = set()
        if bound_actor_user_id is not None:
            excluded.add("actor_user_id")
        if bound_session_id is not None:
            excluded.add("session_id")
        excluded.add("hitl_decision")

        lc_tools: list[StructuredTool] = []
        for tool in mcp_tools:
            if not include_rollback and tool.name == "rollback_transaction":
                continue

            args_schema = _build_args_schema(
                tool.name,
                tool.input_schema,
                excluded_fields=excluded,
            )

            def _make_coroutine(target_name: str, input_props: dict[str, Any]):
                async def _invoke(**kwargs: Any) -> str:
                    payload = {k: v for k, v in kwargs.items() if v is not None}
                    if bound_actor_user_id is not None and "actor_user_id" in input_props:
                        payload["actor_user_id"] = bound_actor_user_id
                    if bound_session_id is not None and "session_id" in input_props:
                        payload["session_id"] = bound_session_id
                    res = await self.call_tool(target_name, payload)
                    return json.dumps(res, ensure_ascii=False)

                return _invoke

            def _sync_not_supported(*_args: Any, **_kwargs: Any) -> str:
                raise NotImplementedError("MCP 桥接工具请使用异步 ainvoke() 调用。")

            annotations = tool.annotations
            tool_meta = {
                "read_only": bool(annotations.read_only_hint) if annotations else False,
                "destructive": bool(annotations.destructive_hint) if annotations else False,
                "idempotent": bool(annotations.idempotent_hint) if annotations else False,
            }

            lc_tools.append(
                StructuredTool(
                    name=tool.name,
                    description=tool.description or tool.name,
                    args_schema=args_schema,
                    func=_sync_not_supported,
                    coroutine=_make_coroutine(
                        tool.name,
                        tool.input_schema.get("properties", {}),
                    ),
                    metadata=tool_meta,
                )
            )

        return lc_tools
