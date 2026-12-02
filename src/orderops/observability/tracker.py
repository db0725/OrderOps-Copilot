"""全链路性能埋点（TTFT、逐节点耗时、Token/KV 缓存、费用）与 SQLite 统计仓储。"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from orderops.clock import clock
from orderops.db.connection import get_connection, transaction
from orderops.db.schema import init_runtime_db
from orderops.observability.pricing import compute_kv_cache_hit_rate, estimate_cost_usd


def extract_token_usage(output_obj: Any) -> tuple[int, int, int]:
    """从 LangChain AIMessage 或 ChatResult 提取 (prompt, completion, cached) Token 数。"""
    if output_obj is None:
        return 0, 0, 0

    usage_meta = getattr(output_obj, "usage_metadata", None)
    if isinstance(usage_meta, dict):
        prompt = int(usage_meta.get("input_tokens") or 0)
        completion = int(usage_meta.get("output_tokens") or 0)
        details = usage_meta.get("input_token_details") or {}
        cached = int(details.get("cache_read") or 0) if isinstance(details, dict) else 0
        if prompt or completion:
            return prompt, completion, cached

    resp_meta = getattr(output_obj, "response_metadata", None)
    if isinstance(resp_meta, dict):
        token_usage = resp_meta.get("token_usage") or resp_meta.get("usage") or {}
        if isinstance(token_usage, dict):
            prompt = int(token_usage.get("prompt_tokens") or 0)
            completion = int(token_usage.get("completion_tokens") or 0)
            prompt_details = token_usage.get("prompt_tokens_details") or {}
            cached = int(
                token_usage.get("prompt_cache_hit_tokens")
                or (prompt_details.get("cached_tokens") if isinstance(prompt_details, dict) else 0)
                or 0
            )
            return prompt, completion, cached

    return 0, 0, 0


class TurnTraceAccumulator:
    """单轮流式请求的性能、Token 与状态指标采集器。"""

    def __init__(
        self,
        *,
        session_id: str,
        thread_id: str,
        user_id: str,
        turn_index: int = 0,
        model_name: str = "deepseek-chat",
    ) -> None:
        self.trace_id = f"TRC_{uuid.uuid4().hex[:12].upper()}"
        self.session_id = session_id
        self.thread_id = thread_id
        self.user_id = user_id
        self.turn_index = turn_index
        self.model_name = model_name

        self._start_perf = time.perf_counter()
        self._first_token_perf: float | None = None
        self._node_starts: dict[str, float] = {}
        self.node_timings: dict[str, float] = {}

        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.cached_tokens = 0
        self.intent = ""
        self.route_target = ""
        self.guardrail_triggered = False
        self.hitl_triggered = False
        self.error_message: str | None = None

    def mark_first_token(self) -> None:
        """记录首字返回时刻以计算 TTFT。"""
        if self._first_token_perf is None:
            self._first_token_perf = time.perf_counter()

    def start_node(self, node_name: str) -> None:
        self._node_starts[node_name] = time.perf_counter()

    def end_node(self, node_name: str) -> float | None:
        started = self._node_starts.pop(node_name, None)
        if started is None:
            return None
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        self.node_timings[node_name] = round(
            self.node_timings.get(node_name, 0.0) + elapsed_ms,
            2,
        )
        return elapsed_ms

    def add_usage(self, prompt: int, completion: int, cached: int = 0) -> None:
        self.prompt_tokens += max(0, int(prompt))
        self.completion_tokens += max(0, int(completion))
        self.cached_tokens += max(0, int(cached))

    def to_record(self) -> dict[str, Any]:
        now_perf = time.perf_counter()
        total_ms = round((now_perf - self._start_perf) * 1000.0, 2)
        if self._first_token_perf is not None:
            ttft_ms = round((self._first_token_perf - self._start_perf) * 1000.0, 2)
        else:
            ttft_ms = total_ms

        kv_rate = compute_kv_cache_hit_rate(self.prompt_tokens, self.cached_tokens)
        cost_usd = estimate_cost_usd(
            self.model_name,
            self.prompt_tokens,
            self.completion_tokens,
            self.cached_tokens,
        )
        return {
            "trace_id": self.trace_id,
            "session_id": self.session_id,
            "thread_id": self.thread_id,
            "user_id": self.user_id,
            "turn_index": self.turn_index,
            "ttft_ms": ttft_ms,
            "total_latency_ms": total_ms,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cached_tokens": self.cached_tokens,
            "kv_cache_hit_rate": kv_rate,
            "estimated_cost_usd": cost_usd,
            "intent": self.intent,
            "route_target": self.route_target,
            "guardrail_triggered": 1 if self.guardrail_triggered else 0,
            "hitl_triggered": 1 if self.hitl_triggered else 0,
            "node_timings": self.node_timings,
            "error_message": self.error_message,
            "created_at": clock.now_iso(),
        }


class TraceRepository:
    """turn_traces 与 policy_audit_events 持久化及分位数聚合仓储。"""

    def __init__(self, runtime_db_path: Path | str) -> None:
        self.runtime_db_path = Path(runtime_db_path)
        init_runtime_db(self.runtime_db_path)

    def save_trace(self, trace_dict: dict[str, Any]) -> str:
        """持久化单轮 Trace 记录并返回 trace_id。"""
        conn = get_connection(self.runtime_db_path)
        try:
            with transaction(conn):
                conn.execute(
                    """
                    INSERT INTO turn_traces (
                        trace_id, session_id, thread_id, user_id, turn_index,
                        ttft_ms, total_latency_ms, prompt_tokens, completion_tokens,
                        cached_tokens, kv_cache_hit_rate, estimated_cost_usd,
                        intent, route_target, guardrail_triggered, hitl_triggered,
                        node_timings_json, error_message, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        trace_dict["trace_id"],
                        trace_dict["session_id"],
                        trace_dict["thread_id"],
                        trace_dict["user_id"],
                        int(trace_dict.get("turn_index", 0)),
                        float(trace_dict.get("ttft_ms", 0.0)),
                        float(trace_dict.get("total_latency_ms", 0.0)),
                        int(trace_dict.get("prompt_tokens", 0)),
                        int(trace_dict.get("completion_tokens", 0)),
                        int(trace_dict.get("cached_tokens", 0)),
                        float(trace_dict.get("kv_cache_hit_rate", 0.0)),
                        float(trace_dict.get("estimated_cost_usd", 0.0)),
                        str(trace_dict.get("intent") or ""),
                        str(trace_dict.get("route_target") or ""),
                        int(trace_dict.get("guardrail_triggered", 0)),
                        int(trace_dict.get("hitl_triggered", 0)),
                        json.dumps(trace_dict.get("node_timings") or {}, ensure_ascii=False),
                        trace_dict.get("error_message"),
                        trace_dict.get("created_at") or clock.now_iso(),
                    ),
                )
            return str(trace_dict["trace_id"])
        finally:
            conn.close()

    def count_turns(self, session_id: str) -> int:
        """统计指定会话已落盘轮数（用于自动计算 turn_index）。"""
        conn = get_connection(self.runtime_db_path)
        try:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM turn_traces WHERE session_id = ?;",
                (session_id,),
            ).fetchone()
            return int(row["cnt"]) if row else 0
        finally:
            conn.close()

    def list_traces(
        self,
        session_id: str | None = None,
        *,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """列出近期单轮性能与成本追踪日志。"""
        safe_limit = max(1, min(int(limit), 200))
        conn = get_connection(self.runtime_db_path)
        try:
            if session_id:
                rows = conn.execute(
                    """
                    SELECT * FROM turn_traces
                    WHERE session_id = ?
                    ORDER BY created_at DESC, rowid DESC
                    LIMIT ?;
                    """,
                    (session_id, safe_limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM turn_traces
                    ORDER BY created_at DESC, rowid DESC
                    LIMIT ?;
                    """,
                    (safe_limit,),
                ).fetchall()

            items: list[dict[str, Any]] = []
            for row in rows:
                d = dict(row)
                d["node_timings"] = json.loads(d.pop("node_timings_json", "{}") or "{}")
                items.append(d)
            return items
        finally:
            conn.close()

    def list_policy_audit_events(
        self,
        session_id: str | None = None,
        *,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """列出近期 PolicyGuardrail 审计事件。"""
        safe_limit = max(1, min(int(limit), 200))
        conn = get_connection(self.runtime_db_path)
        try:
            if session_id:
                rows = conn.execute(
                    """
                    SELECT * FROM policy_audit_events
                    WHERE session_id = ?
                    ORDER BY created_at DESC, rowid DESC
                    LIMIT ?;
                    """,
                    (session_id, safe_limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM policy_audit_events
                    ORDER BY created_at DESC, rowid DESC
                    LIMIT ?;
                    """,
                    (safe_limit,),
                ).fetchall()

            result: list[dict[str, Any]] = []
            for row in rows:
                d = dict(row)
                d["sanitized_args"] = json.loads(d.pop("sanitized_args_json", "{}") or "{}")
                d["matched_rule_ids"] = json.loads(d.pop("matched_rule_ids_json", "[]") or "[]")
                result.append(d)
            return result
        finally:
            conn.close()

    def get_metrics_summary(self, session_id: str | None = None) -> dict[str, Any]:
        """计算 TTFT P50/P95、单轮耗时、总费用、KV 缓存命中率等核心可观测指标。"""
        traces = self.list_traces(session_id=session_id, limit=200)
        if not traces:
            return {
                "total_turns": 0,
                "ttft_p50_ms": 0.0,
                "ttft_p95_ms": 0.0,
                "latency_p50_ms": 0.0,
                "latency_p95_ms": 0.0,
                "total_prompt_tokens": 0,
                "total_completion_tokens": 0,
                "total_cached_tokens": 0,
                "avg_kv_cache_hit_rate": 0.0,
                "total_cost_usd": 0.0,
                "guardrail_triggers": 0,
                "hitl_triggers": 0,
            }

        ttfts = [float(t["ttft_ms"]) for t in traces]
        latencies = [float(t["total_latency_ms"]) for t in traces]
        total_prompt = sum(int(t["prompt_tokens"]) for t in traces)
        total_completion = sum(int(t["completion_tokens"]) for t in traces)
        total_cached = sum(int(t["cached_tokens"]) for t in traces)

        return {
            "total_turns": len(traces),
            "ttft_p50_ms": round(float(np.percentile(ttfts, 50)), 2),
            "ttft_p95_ms": round(float(np.percentile(ttfts, 95)), 2),
            "latency_p50_ms": round(float(np.percentile(latencies, 50)), 2),
            "latency_p95_ms": round(float(np.percentile(latencies, 95)), 2),
            "total_prompt_tokens": total_prompt,
            "total_completion_tokens": total_completion,
            "total_cached_tokens": total_cached,
            "avg_kv_cache_hit_rate": compute_kv_cache_hit_rate(total_prompt, total_cached),
            "total_cost_usd": round(sum(float(t["estimated_cost_usd"]) for t in traces), 6),
            "guardrail_triggers": sum(int(t["guardrail_triggered"]) for t in traces),
            "hitl_triggers": sum(int(t["hitl_triggered"]) for t in traces),
        }
