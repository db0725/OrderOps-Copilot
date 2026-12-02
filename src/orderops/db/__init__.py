"""SQLite 三库持久化模块：连接管理、DDL Schema、确定性种子数据、仓储与快照回滚。"""

from orderops.db.connection import get_connection, init_checkpoint_db, transaction
from orderops.db.repositories import BusinessRepository
from orderops.db.schema import (
    BUSINESS_TABLE_NAMES,
    RUNTIME_TABLE_NAMES,
    init_all_dbs,
    init_business_db,
    init_runtime_db,
)
from orderops.db.seed import reset_and_seed_business_db
from orderops.db.snapshot import (
    IdempotencyConflictError,
    RollbackConflictError,
    RollbackError,
    capture_rows,
    compute_request_hash,
    lookup_idempotency,
    record_idempotency_and_audit,
    rollback_audit_action,
)

__all__ = [
    "BUSINESS_TABLE_NAMES",
    "RUNTIME_TABLE_NAMES",
    "BusinessRepository",
    "IdempotencyConflictError",
    "RollbackConflictError",
    "RollbackError",
    "capture_rows",
    "compute_request_hash",
    "get_connection",
    "init_all_dbs",
    "init_business_db",
    "init_checkpoint_db",
    "init_runtime_db",
    "lookup_idempotency",
    "record_idempotency_and_audit",
    "reset_and_seed_business_db",
    "rollback_audit_action",
    "transaction",
]
