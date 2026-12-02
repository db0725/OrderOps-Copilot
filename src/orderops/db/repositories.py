"""业务中台只读查询与快照导出仓储（供 MCP 只读工具、API 与评测复用）。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from orderops.db.connection import get_connection
from orderops.db.schema import BUSINESS_TABLE_NAMES


class BusinessRepository:
    """面向业务中台 SQLite 库的结构化查询仓储。"""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)

    def _connect(self):
        return get_connection(self.db_path)

    @staticmethod
    def _row_to_dict(row) -> dict[str, Any] | None:
        return dict(row) if row is not None else None

    def get_user(self, user_id: str) -> dict[str, Any] | None:
        """按 user_id 查询用户基本档案。"""
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT * FROM users WHERE user_id = ?;",
                (user_id,),
            ).fetchone()
            return self._row_to_dict(row)
        finally:
            conn.close()

    def list_user_addresses(self, user_id: str) -> list[dict[str, Any]]:
        """列出用户常用地址簿（默认地址优先）。"""
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT * FROM user_addresses
                WHERE user_id = ?
                ORDER BY is_default DESC, created_at ASC;
                """,
                (user_id,),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def list_orders_by_user(
        self,
        user_id: str,
        status: str | None = None,
    ) -> list[dict[str, Any]]:
        """按用户（及可选状态）列出订单，并附带子单摘要。"""
        conn = self._connect()
        try:
            if status:
                orders = conn.execute(
                    """
                    SELECT * FROM orders
                    WHERE user_id = ? AND status = ?
                    ORDER BY created_at DESC;
                    """,
                    (user_id, status),
                ).fetchall()
            else:
                orders = conn.execute(
                    """
                    SELECT * FROM orders
                    WHERE user_id = ?
                    ORDER BY created_at DESC;
                    """,
                    (user_id,),
                ).fetchall()

            result: list[dict[str, Any]] = []
            for order in orders:
                item_rows = conn.execute(
                    """
                    SELECT oi.*, s.product_id, s.color, s.size, p.supports_7day_no_reason
                    FROM order_items oi
                    JOIN skus s ON oi.sku_id = s.sku_id
                    JOIN products p ON s.product_id = p.product_id
                    WHERE oi.order_id = ?
                    ORDER BY oi.order_item_id ASC;
                    """,
                    (order["order_id"],),
                ).fetchall()
                order_dict = dict(order)
                order_dict["items"] = [dict(i) for i in item_rows]
                result.append(order_dict)
            return result
        finally:
            conn.close()

    def get_order_detail(self, order_id: str) -> dict[str, Any] | None:
        """查询订单全量详情：主单、子单+商品政策属性、流水与关联售后工单。"""
        conn = self._connect()
        try:
            order = conn.execute(
                "SELECT * FROM orders WHERE order_id = ?;",
                (order_id,),
            ).fetchone()
            if order is None:
                return None

            items = conn.execute(
                """
                SELECT oi.*, s.product_id, s.sku_code, s.color, s.size,
                       p.name AS product_name, p.category,
                       p.supports_7day_no_reason, p.warranty_days
                FROM order_items oi
                JOIN skus s ON oi.sku_id = s.sku_id
                JOIN products p ON s.product_id = p.product_id
                WHERE oi.order_id = ?
                ORDER BY oi.order_item_id ASC;
                """,
                (order_id,),
            ).fetchall()

            ledger = conn.execute(
                """
                SELECT * FROM payment_refund_ledger
                WHERE order_id = ?
                ORDER BY created_at ASC;
                """,
                (order_id,),
            ).fetchall()

            tickets = conn.execute(
                """
                SELECT * FROM after_sales_tickets
                WHERE order_id = ?
                ORDER BY created_at DESC;
                """,
                (order_id,),
            ).fetchall()

            detail = dict(order)
            detail["items"] = [dict(r) for r in items]
            detail["ledger"] = [dict(r) for r in ledger]
            detail["tickets"] = [dict(r) for r in tickets]
            return detail
        finally:
            conn.close()

    def list_skus_by_product(self, product_id: str) -> list[dict[str, Any]]:
        """查询指定商品下的所有 SKU 及可用库存。"""
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT s.*, p.name AS product_name, p.supports_7day_no_reason
                FROM skus s
                JOIN products p ON s.product_id = p.product_id
                WHERE s.product_id = ?
                ORDER BY s.sku_id ASC;
                """,
                (product_id,),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def get_sku(self, sku_id: str) -> dict[str, Any] | None:
        """按 sku_id 查询 SKU 详情。"""
        conn = self._connect()
        try:
            row = conn.execute(
                """
                SELECT s.*, p.name AS product_name, p.supports_7day_no_reason
                FROM skus s
                JOIN products p ON s.product_id = p.product_id
                WHERE s.sku_id = ?;
                """,
                (sku_id,),
            ).fetchone()
            return self._row_to_dict(row)
        finally:
            conn.close()

    def list_tickets_by_order(self, order_id: str) -> list[dict[str, Any]]:
        """查询指定订单关联的所有售后工单。"""
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT * FROM after_sales_tickets
                WHERE order_id = ?
                ORDER BY created_at DESC;
                """,
                (order_id,),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def get_table_counts(self) -> dict[str, int]:
        """统计业务中台库全部 10 张表的当前行数。"""
        conn = self._connect()
        try:
            counts: dict[str, int] = {}
            for table in BUSINESS_TABLE_NAMES:
                row = conn.execute(f"SELECT COUNT(*) AS cnt FROM {table};").fetchone()
                counts[table] = int(row["cnt"])
            return counts
        finally:
            conn.close()

    def export_business_snapshot(self) -> dict[str, list[dict[str, Any]]]:
        """导出业务核心表的确定性快照（用于状态检查与 τ-bench 终态断言）。"""
        conn = self._connect()
        try:
            snapshot: dict[str, list[dict[str, Any]]] = {}
            for table in BUSINESS_TABLE_NAMES:
                pk_col = {
                    "users": "user_id",
                    "user_addresses": "address_id",
                    "products": "product_id",
                    "skus": "sku_id",
                    "orders": "order_id",
                    "order_items": "order_item_id",
                    "payment_refund_ledger": "tx_id",
                    "after_sales_tickets": "ticket_id",
                    "idempotency_records": "idempotency_key",
                    "audit_logs": "audit_id",
                }[table]
                rows = conn.execute(f"SELECT * FROM {table} ORDER BY {pk_col} ASC;").fetchall()
                snapshot[table] = [dict(r) for r in rows]
            return snapshot
        finally:
            conn.close()
