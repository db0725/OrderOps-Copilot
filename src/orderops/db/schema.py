"""业务中台库（10 张表）与 Agent 运行态库（4 张表）DDL Schema 与初始化入口。"""

from __future__ import annotations

import asyncio
from pathlib import Path

from orderops.config import Settings, get_settings
from orderops.db.connection import get_connection, init_checkpoint_db, transaction

BUSINESS_TABLE_NAMES: tuple[str, ...] = (
    "users",
    "user_addresses",
    "products",
    "skus",
    "orders",
    "order_items",
    "payment_refund_ledger",
    "after_sales_tickets",
    "idempotency_records",
    "audit_logs",
)

RUNTIME_TABLE_NAMES: tuple[str, ...] = (
    "user_memories",
    "memory_events",
    "policy_audit_events",
    "turn_traces",
)

BUSINESS_DDL_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS users (
        user_id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        phone TEXT NOT NULL,
        phone_last4 TEXT NOT NULL CHECK (length(phone_last4) = 4),
        email TEXT NOT NULL,
        vip_level TEXT NOT NULL CHECK (vip_level IN ('normal', 'gold', 'black_diamond')),
        account_status TEXT NOT NULL DEFAULT 'active'
            CHECK (account_status IN ('active', 'frozen')),
        created_at TEXT NOT NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS user_addresses (
        address_id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
        recipient_name TEXT NOT NULL,
        recipient_phone TEXT NOT NULL,
        province TEXT NOT NULL,
        city TEXT NOT NULL,
        district TEXT NOT NULL,
        detail_address TEXT NOT NULL,
        is_default INTEGER NOT NULL DEFAULT 0 CHECK (is_default IN (0, 1)),
        created_at TEXT NOT NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS products (
        product_id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        category TEXT NOT NULL,
        brand TEXT NOT NULL,
        supports_7day_no_reason INTEGER NOT NULL DEFAULT 1
            CHECK (supports_7day_no_reason IN (0, 1)),
        warranty_days INTEGER NOT NULL DEFAULT 365 CHECK (warranty_days >= 0),
        created_at TEXT NOT NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS skus (
        sku_id TEXT PRIMARY KEY,
        product_id TEXT NOT NULL REFERENCES products(product_id) ON DELETE CASCADE,
        sku_code TEXT NOT NULL UNIQUE,
        color TEXT NOT NULL,
        size TEXT NOT NULL,
        spec_json TEXT NOT NULL DEFAULT '{}',
        price_cents INTEGER NOT NULL CHECK (price_cents >= 0),
        stock_qty INTEGER NOT NULL CHECK (stock_qty >= 0),
        reserved_qty INTEGER NOT NULL DEFAULT 0 CHECK (reserved_qty >= 0),
        is_active INTEGER NOT NULL DEFAULT 1 CHECK (is_active IN (0, 1))
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS orders (
        order_id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL REFERENCES users(user_id),
        status TEXT NOT NULL CHECK (
            status IN (
                'pending_payment',
                'paid_unshipped',
                'shipped',
                'delivered',
                'completed',
                'cancelled',
                'after_sales_processing'
            )
        ),
        total_amount_cents INTEGER NOT NULL CHECK (total_amount_cents >= 0),
        shipping_fee_cents INTEGER NOT NULL DEFAULT 0 CHECK (shipping_fee_cents >= 0),
        refunded_amount_cents INTEGER NOT NULL DEFAULT 0 CHECK (refunded_amount_cents >= 0),
        shipping_recipient TEXT NOT NULL,
        shipping_phone TEXT NOT NULL,
        shipping_province TEXT NOT NULL,
        shipping_city TEXT NOT NULL,
        shipping_district TEXT NOT NULL,
        shipping_detail TEXT NOT NULL,
        carrier TEXT,
        tracking_no TEXT,
        created_at TEXT NOT NULL,
        paid_at TEXT,
        shipped_at TEXT,
        delivered_at TEXT,
        completed_at TEXT,
        cancelled_at TEXT,
        version INTEGER NOT NULL DEFAULT 1 CHECK (version >= 1)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS order_items (
        order_item_id TEXT PRIMARY KEY,
        order_id TEXT NOT NULL REFERENCES orders(order_id) ON DELETE CASCADE,
        sku_id TEXT NOT NULL REFERENCES skus(sku_id),
        product_name_snapshot TEXT NOT NULL,
        spec_snapshot TEXT NOT NULL,
        quantity INTEGER NOT NULL CHECK (quantity > 0),
        unit_price_cents INTEGER NOT NULL CHECK (unit_price_cents >= 0),
        paid_amount_cents INTEGER NOT NULL CHECK (paid_amount_cents >= 0),
        refunded_qty INTEGER NOT NULL DEFAULT 0 CHECK (refunded_qty >= 0),
        refunded_amount_cents INTEGER NOT NULL DEFAULT 0 CHECK (refunded_amount_cents >= 0),
        item_status TEXT NOT NULL DEFAULT 'normal' CHECK (
            item_status IN (
                'normal',
                'return_requested',
                'returned',
                'exchange_requested',
                'exchanged',
                'refunded'
            )
        )
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS after_sales_tickets (
        ticket_id TEXT PRIMARY KEY,
        order_id TEXT NOT NULL REFERENCES orders(order_id) ON DELETE CASCADE,
        order_item_id TEXT REFERENCES order_items(order_item_id),
        user_id TEXT NOT NULL REFERENCES users(user_id),
        ticket_type TEXT NOT NULL CHECK (
            ticket_type IN (
                'return_refund',
                'refund_only',
                'exchange',
                'cancel_request',
                'address_exception',
                'human_escalation'
            )
        ),
        reason_code TEXT NOT NULL,
        reason_detail TEXT NOT NULL,
        target_sku_id TEXT REFERENCES skus(sku_id),
        refund_amount_cents INTEGER NOT NULL DEFAULT 0 CHECK (refund_amount_cents >= 0),
        return_method TEXT NOT NULL DEFAULT 'none'
            CHECK (return_method IN ('doorstep_pickup', 'self_ship', 'none')),
        policy_clause_ids_json TEXT NOT NULL DEFAULT '[]',
        status TEXT NOT NULL DEFAULT 'open'
            CHECK (status IN ('open', 'approved', 'completed', 'rejected', 'cancelled')),
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS payment_refund_ledger (
        tx_id TEXT PRIMARY KEY,
        order_id TEXT NOT NULL REFERENCES orders(order_id) ON DELETE CASCADE,
        order_item_id TEXT REFERENCES order_items(order_item_id),
        ticket_id TEXT REFERENCES after_sales_tickets(ticket_id),
        tx_type TEXT NOT NULL CHECK (tx_type IN ('payment', 'refund', 'exchange_diff')),
        amount_cents INTEGER NOT NULL CHECK (amount_cents > 0),
        channel TEXT NOT NULL CHECK (channel IN ('alipay', 'wechat', 'card', 'original_route')),
        status TEXT NOT NULL CHECK (status IN ('succeeded', 'pending', 'reversed')),
        idempotency_key TEXT UNIQUE,
        note TEXT NOT NULL DEFAULT '',
        created_at TEXT NOT NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS idempotency_records (
        idempotency_key TEXT PRIMARY KEY,
        tool_name TEXT NOT NULL,
        actor_user_id TEXT NOT NULL,
        request_hash TEXT NOT NULL,
        status TEXT NOT NULL CHECK (
            status IN ('in_progress', 'completed', 'failed', 'rolled_back')
        ),
        response_json TEXT,
        audit_id TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS audit_logs (
        audit_id TEXT PRIMARY KEY,
        idempotency_key TEXT,
        session_id TEXT NOT NULL,
        actor_user_id TEXT NOT NULL,
        action_type TEXT NOT NULL,
        primary_entity_type TEXT NOT NULL,
        primary_entity_id TEXT NOT NULL,
        affected_tables_json TEXT NOT NULL,
        before_snapshot_json TEXT NOT NULL,
        after_snapshot_json TEXT NOT NULL,
        policy_rule_ids_json TEXT NOT NULL DEFAULT '[]',
        hitl_decision TEXT NOT NULL CHECK (
            hitl_decision IN ('auto_approved', 'approved', 'rejected', 'blocked_by_policy')
        ),
        rolled_back INTEGER NOT NULL DEFAULT 0 CHECK (rolled_back IN (0, 1)),
        rolled_back_at TEXT,
        rollback_reason TEXT,
        created_at TEXT NOT NULL
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_user_addresses_user ON user_addresses(user_id, is_default);",
    "CREATE INDEX IF NOT EXISTS idx_orders_user_status ON orders(user_id, status);",
    "CREATE INDEX IF NOT EXISTS idx_order_items_order ON order_items(order_id);",
    "CREATE INDEX IF NOT EXISTS idx_skus_product_size_color ON skus(product_id, size, color);",
    "CREATE INDEX IF NOT EXISTS idx_ledger_order_type ON payment_refund_ledger(order_id, tx_type);",
    "CREATE INDEX IF NOT EXISTS idx_tickets_order_status ON after_sales_tickets(order_id, status);",
    (
        "CREATE INDEX IF NOT EXISTS idx_audit_entity_created "
        "ON audit_logs(primary_entity_id, created_at DESC);"
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_audit_session_created "
        "ON audit_logs(session_id, created_at DESC);"
    ),
)

RUNTIME_DDL_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS user_memories (
        memory_id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL,
        category TEXT NOT NULL CHECK (
            category IN ('preference', 'profile_fact', 'logistics', 'constraint')
        ),
        slot_key TEXT NOT NULL,
        content TEXT NOT NULL,
        structured_value_json TEXT NOT NULL DEFAULT '{}',
        confidence REAL NOT NULL DEFAULT 1.0 CHECK (confidence >= 0.0 AND confidence <= 1.0),
        status TEXT NOT NULL DEFAULT 'active'
            CHECK (status IN ('active', 'superseded', 'invalidated')),
        superseded_by TEXT,
        source_session_id TEXT NOT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS memory_events (
        event_id TEXT PRIMARY KEY,
        memory_id TEXT NOT NULL,
        user_id TEXT NOT NULL,
        operation TEXT NOT NULL CHECK (operation IN ('ADD', 'UPDATE', 'INVALIDATE', 'NOOP')),
        previous_content TEXT,
        new_content TEXT,
        reason TEXT NOT NULL,
        similarity_score REAL NOT NULL DEFAULT 0.0,
        source_session_id TEXT NOT NULL,
        created_at TEXT NOT NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS policy_audit_events (
        event_id TEXT PRIMARY KEY,
        session_id TEXT NOT NULL,
        thread_id TEXT NOT NULL,
        actor_user_id TEXT NOT NULL,
        tool_name TEXT NOT NULL,
        sanitized_args_json TEXT NOT NULL,
        decision TEXT NOT NULL CHECK (
            decision IN ('allow', 'block', 'require_hitl', 'escalate_required')
        ),
        matched_rule_ids_json TEXT NOT NULL DEFAULT '[]',
        reason TEXT NOT NULL,
        created_at TEXT NOT NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS turn_traces (
        trace_id TEXT PRIMARY KEY,
        session_id TEXT NOT NULL,
        thread_id TEXT NOT NULL,
        user_id TEXT NOT NULL,
        turn_index INTEGER NOT NULL CHECK (turn_index >= 0),
        ttft_ms REAL NOT NULL DEFAULT 0.0,
        total_latency_ms REAL NOT NULL DEFAULT 0.0,
        prompt_tokens INTEGER NOT NULL DEFAULT 0,
        completion_tokens INTEGER NOT NULL DEFAULT 0,
        cached_tokens INTEGER NOT NULL DEFAULT 0,
        kv_cache_hit_rate REAL NOT NULL DEFAULT 0.0,
        estimated_cost_usd REAL NOT NULL DEFAULT 0.0,
        intent TEXT NOT NULL DEFAULT '',
        route_target TEXT NOT NULL DEFAULT '',
        guardrail_triggered INTEGER NOT NULL DEFAULT 0 CHECK (guardrail_triggered IN (0, 1)),
        hitl_triggered INTEGER NOT NULL DEFAULT 0 CHECK (hitl_triggered IN (0, 1)),
        node_timings_json TEXT NOT NULL DEFAULT '{}',
        error_message TEXT,
        created_at TEXT NOT NULL
    );
    """,
    (
        "CREATE INDEX IF NOT EXISTS idx_memories_user_slot "
        "ON user_memories(user_id, slot_key, status);"
    ),
    "CREATE INDEX IF NOT EXISTS idx_memory_events_user ON memory_events(user_id, created_at DESC);",
    (
        "CREATE INDEX IF NOT EXISTS idx_policy_audit_session "
        "ON policy_audit_events(session_id, created_at DESC);"
    ),
    "CREATE INDEX IF NOT EXISTS idx_turn_traces_session ON turn_traces(session_id, turn_index);",
)


def init_business_db(db_path: Path | str) -> Path:
    """初始化业务中台 SQLite 库（10 张表及索引）。"""
    resolved = Path(db_path)
    conn = get_connection(resolved)
    try:
        with transaction(conn):
            for ddl in BUSINESS_DDL_STATEMENTS:
                conn.execute(ddl)
    finally:
        conn.close()
    return resolved


def init_runtime_db(db_path: Path | str) -> Path:
    """初始化 Agent 运行态 SQLite 库（长期记忆、策略审计、性能 Trace）。"""
    resolved = Path(db_path)
    conn = get_connection(resolved)
    try:
        with transaction(conn):
            for ddl in RUNTIME_DDL_STATEMENTS:
                conn.execute(ddl)
    finally:
        conn.close()
    return resolved


async def init_all_dbs_async(settings: Settings | None = None) -> dict[str, Path]:
    """异步初始化全部三座 SQLite 数据库（含 AsyncSqliteSaver 状态断点库）。"""
    cfg = settings or get_settings()
    business_path = init_business_db(cfg.resolved_business_db_path)
    runtime_path = init_runtime_db(cfg.resolved_runtime_db_path)
    checkpoint_path = await init_checkpoint_db(cfg.resolved_checkpoint_db_path)
    return {
        "business": business_path,
        "runtime": runtime_path,
        "checkpoint": checkpoint_path,
    }


def init_all_dbs(settings: Settings | None = None) -> dict[str, Path]:
    """同步包装入口：初始化全部三座 SQLite 数据库。"""
    return asyncio.run(init_all_dbs_async(settings))
