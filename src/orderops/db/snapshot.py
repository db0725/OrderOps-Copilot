"""幂等性保护、多表前后置快照捕获与单步原子回滚引擎。"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from pathlib import Path
from typing import Any

from orderops.clock import clock
from orderops.db.connection import get_connection, transaction

TABLE_PK_MAP: dict[str, str] = {
    "users": "user_id",
    "user_addresses": "address_id",
    "products": "product_id",
    "skus": "sku_id",
    "orders": "order_id",
    "order_items": "order_item_id",
    "after_sales_tickets": "ticket_id",
    "payment_refund_ledger": "tx_id",
    "idempotency_records": "idempotency_key",
    "audit_logs": "audit_id",
}

RESTORE_FORWARD_ORDER: tuple[str, ...] = (
    "users",
    "user_addresses",
    "products",
    "skus",
    "orders",
    "order_items",
    "after_sales_tickets",
    "payment_refund_ledger",
)

DELETE_REVERSE_ORDER: tuple[str, ...] = tuple(reversed(RESTORE_FORWARD_ORDER))

_IGNORED_HASH_KEYS = {"idempotency_key", "session_id", "hitl_decision"}


class IdempotencyConflictError(ValueError):
    """同 idempotency_key 携带了不一致参数，或该键已被回滚不可重放。"""


class RollbackError(ValueError):
    """回滚目标审计记录不存在或已被回滚。"""


class RollbackConflictError(ValueError):
    """目标实体后续已发生更新（违背 LIFO 或版本号冲突），拒绝脏回滚。"""


def compute_request_hash(
    tool_name: str,
    actor_user_id: str,
    params: dict[str, Any],
) -> str:
    """计算规范化写请求的 SHA-256 摘要，用于校验同键异参冲突。"""
    filtered = {k: v for k, v in params.items() if k not in _IGNORED_HASH_KEYS}
    payload = {
        "tool_name": tool_name,
        "actor_user_id": actor_user_id,
        "params": filtered,
    }
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def capture_rows(
    conn: sqlite3.Connection,
    table_ids: dict[str, list[str]],
) -> dict[str, list[dict[str, Any]]]:
    """按表名和主键列表精确抓取行快照（按主键排序确保确定性）。"""
    snapshot: dict[str, list[dict[str, Any]]] = {}
    for table, raw_ids in table_ids.items():
        if table not in TABLE_PK_MAP:
            raise ValueError(f"不支持快照的数据表: {table}")
        pk_col = TABLE_PK_MAP[table]
        unique_ids = sorted({str(pk) for pk in raw_ids if pk})
        if not unique_ids:
            snapshot[table] = []
            continue
        placeholders = ", ".join("?" for _ in unique_ids)
        rows = conn.execute(
            f"SELECT * FROM {table} WHERE {pk_col} IN ({placeholders}) ORDER BY {pk_col} ASC;",
            unique_ids,
        ).fetchall()
        snapshot[table] = [dict(r) for r in rows]
    return snapshot


def lookup_idempotency(
    conn: sqlite3.Connection,
    idempotency_key: str,
    request_hash: str,
) -> dict[str, Any] | None:
    """检查幂等键：未命中返回 None，同键同参返回历史响应，同键异参或已回滚抛异常。"""
    row = conn.execute(
        "SELECT * FROM idempotency_records WHERE idempotency_key = ?;",
        (idempotency_key,),
    ).fetchone()
    if row is None:
        return None
    if row["request_hash"] != request_hash:
        raise IdempotencyConflictError(
            f"幂等键冲突: idempotency_key={idempotency_key} 已绑定不同请求参数，拒绝重复执行。"
        )
    if row["status"] == "rolled_back":
        raise IdempotencyConflictError(
            f"幂等键 {idempotency_key} 对应的操作已被回滚，请使用新的 idempotency_key 重新发起。"
        )
    if row["status"] == "in_progress":
        raise IdempotencyConflictError(
            f"幂等键 {idempotency_key} 对应的请求正在处理中，请勿并发重入。"
        )
    if row["status"] == "failed":
        return None
    if row["status"] == "completed" and row["response_json"]:
        cached = json.loads(row["response_json"])
        cached["idempotent_replay"] = True
        return cached
    return None


def record_idempotency_and_audit(
    conn: sqlite3.Connection,
    *,
    idempotency_key: str,
    tool_name: str,
    actor_user_id: str,
    session_id: str,
    request_hash: str,
    primary_entity_type: str,
    primary_entity_id: str,
    before_snapshot: dict[str, list[dict[str, Any]]],
    after_snapshot: dict[str, list[dict[str, Any]]],
    policy_rule_ids: list[str],
    hitl_decision: str,
    response_payload: dict[str, Any],
) -> str:
    """在同一写事务内持久化审计前后快照与幂等记录，返回生成的 audit_id。"""
    now_iso = clock.now_iso()
    audit_id = f"AUD_{uuid.uuid4().hex[:12]}"
    final_response = dict(response_payload)
    final_response["audit_id"] = audit_id
    final_response["idempotent_replay"] = False

    affected_tables = sorted(set(before_snapshot.keys()) | set(after_snapshot.keys()))
    conn.execute(
        """
        INSERT INTO audit_logs (
            audit_id, idempotency_key, session_id, actor_user_id, action_type,
            primary_entity_type, primary_entity_id, affected_tables_json,
            before_snapshot_json, after_snapshot_json, policy_rule_ids_json,
            hitl_decision, rolled_back, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?);
        """,
        (
            audit_id,
            idempotency_key,
            session_id,
            actor_user_id,
            tool_name,
            primary_entity_type,
            primary_entity_id,
            json.dumps(affected_tables, ensure_ascii=False),
            json.dumps(before_snapshot, ensure_ascii=False),
            json.dumps(after_snapshot, ensure_ascii=False),
            json.dumps(policy_rule_ids, ensure_ascii=False),
            hitl_decision,
            now_iso,
        ),
    )

    conn.execute(
        """
        INSERT INTO idempotency_records (
            idempotency_key, tool_name, actor_user_id, request_hash,
            status, response_json, audit_id, created_at, updated_at
        ) VALUES (?, ?, ?, ?, 'completed', ?, ?, ?, ?)
        ON CONFLICT(idempotency_key) DO UPDATE SET
            status = 'completed',
            response_json = excluded.response_json,
            audit_id = excluded.audit_id,
            updated_at = excluded.updated_at;
        """,
        (
            idempotency_key,
            tool_name,
            actor_user_id,
            request_hash,
            json.dumps(final_response, ensure_ascii=False),
            audit_id,
            now_iso,
            now_iso,
        ),
    )
    return audit_id


def rollback_audit_action(
    db_path: Path | str,
    audit_id: str,
    *,
    reason: str,
    actor_user_id: str = "system",
) -> dict[str, Any]:
    """按审计日志前置快照执行 LIFO 单步原子回滚，并做版本号与后继变更冲突校验。"""
    conn = get_connection(db_path)
    try:
        with transaction(conn):
            audit_row = conn.execute(
                "SELECT rowid, * FROM audit_logs WHERE audit_id = ?;",
                (audit_id,),
            ).fetchone()
            if audit_row is None:
                raise RollbackError(f"未找到审计记录: {audit_id}")
            if int(audit_row["rolled_back"]) == 1:
                raise RollbackError(f"审计记录 {audit_id} 已被回滚，禁止重复回滚。")

            # 1. LIFO 冲突校验：同一主实体若存在更新的未回滚变更，拒绝越级脏回滚
            newer = conn.execute(
                """
                SELECT audit_id FROM audit_logs
                WHERE primary_entity_id = ?
                  AND rolled_back = 0
                  AND audit_id != ?
                  AND (
                      created_at > ?
                      OR (created_at = ? AND rowid > ?)
                  )
                LIMIT 1;
                """,
                (
                    audit_row["primary_entity_id"],
                    audit_id,
                    audit_row["created_at"],
                    audit_row["created_at"],
                    audit_row["rowid"],
                ),
            ).fetchone()
            if newer is not None:
                raise RollbackConflictError(
                    f"存在更新的未回滚操作 {newer['audit_id']}，"
                    "请先回滚最新变更（LIFO 顺序约束）。"
                )

            before_snap: dict[str, list[dict[str, Any]]] = json.loads(
                audit_row["before_snapshot_json"]
            )
            after_snap: dict[str, list[dict[str, Any]]] = json.loads(
                audit_row["after_snapshot_json"]
            )

            # 2. 乐观锁版本号校验：防止绕过审计表直接改库导致的并发脏覆盖
            for order_after in after_snap.get("orders", []):
                curr_order = conn.execute(
                    "SELECT version FROM orders WHERE order_id = ?;",
                    (order_after["order_id"],),
                ).fetchone()
                if curr_order is None or int(curr_order["version"]) != int(order_after["version"]):
                    raise RollbackConflictError(
                        f"订单 {order_after['order_id']} 版本号发生外部变化，"
                        "拒绝执行不安全回滚。"
                    )

            deleted_counts: dict[str, int] = {}
            restored_counts: dict[str, int] = {}

            # 3. 逆外键顺序删除由该操作新插入的行
            for table in DELETE_REVERSE_ORDER:
                pk_col = TABLE_PK_MAP[table]
                before_pks = {row[pk_col] for row in before_snap.get(table, [])}
                to_delete = [
                    row[pk_col]
                    for row in after_snap.get(table, [])
                    if row[pk_col] not in before_pks
                ]
                if to_delete:
                    placeholders = ", ".join("?" for _ in to_delete)
                    conn.execute(
                        f"DELETE FROM {table} WHERE {pk_col} IN ({placeholders});",
                        to_delete,
                    )
                    deleted_counts[table] = len(to_delete)

            # 4. 正外键顺序恢复变更前存在的行快照
            for table in RESTORE_FORWARD_ORDER:
                pk_col = TABLE_PK_MAP[table]
                rows_to_restore = before_snap.get(table, [])
                if not rows_to_restore:
                    continue
                for row_data in rows_to_restore:
                    cols = list(row_data.keys())
                    col_sql = ", ".join(cols)
                    placeholders = ", ".join("?" for _ in cols)
                    update_sql = ", ".join(
                        f"{c} = excluded.{c}" for c in cols if c != pk_col
                    )
                    sql = (
                        f"INSERT INTO {table} ({col_sql}) VALUES ({placeholders}) "
                        f"ON CONFLICT({pk_col}) DO UPDATE SET {update_sql};"
                    )
                    conn.execute(sql, [row_data[c] for c in cols])
                restored_counts[table] = len(rows_to_restore)

            now_iso = clock.now_iso()
            conn.execute(
                """
                UPDATE audit_logs
                SET rolled_back = 1, rolled_back_at = ?, rollback_reason = ?
                WHERE audit_id = ?;
                """,
                (now_iso, f"[{actor_user_id}] {reason}", audit_id),
            )
            if audit_row["idempotency_key"]:
                conn.execute(
                    """
                    UPDATE idempotency_records
                    SET status = 'rolled_back', updated_at = ?
                    WHERE idempotency_key = ?;
                    """,
                    (now_iso, audit_row["idempotency_key"]),
                )

            return {
                "ok": True,
                "audit_id": audit_id,
                "action_type": audit_row["action_type"],
                "primary_entity_id": audit_row["primary_entity_id"],
                "rolled_back_at": now_iso,
                "deleted_rows": deleted_counts,
                "restored_rows": restored_counts,
            }
    finally:
        conn.close()
