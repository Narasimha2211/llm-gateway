"""Alembic environment (async, asyncpg). URL from ``GW_DATABASE_URL``."""

from __future__ import annotations

import asyncio
import os
import re
from logging.config import fileConfig
from typing import Any

from alembic import context
from sqlalchemy import pool
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import create_async_engine

from gateway.db.models import Base

config = context.config
if config.config_file_name is not None:
    # Keep loggers that already exist (e.g. gateway.* when migrations run in-process).
    fileConfig(config.config_file_name, disable_existing_loggers=False)

target_metadata = Base.metadata

DEFAULT_URL = "postgresql+asyncpg://gateway:gateway@localhost:5432/gateway"
# Monthly partitions are created at runtime by ensure_request_log_partitions(); hide them from autogenerate.
_PARTITION_RE = re.compile(r"^request_logs_(\d{6}|default)$")


def _database_url() -> str:
    return os.environ.get("GW_DATABASE_URL", DEFAULT_URL)


def _include_object(obj: Any, name: str | None, type_: str, reflected: bool, compare_to: Any) -> bool:
    return not (type_ == "table" and name is not None and _PARTITION_RE.match(name))


def run_migrations_offline() -> None:
    context.configure(
        url=_database_url(),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        include_object=_include_object,
    )
    with context.begin_transaction():
        context.run_migrations()


def _do_run_migrations(connection: Connection) -> None:
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        include_object=_include_object,
        compare_type=True,
    )
    with context.begin_transaction():
        context.run_migrations()


async def run_migrations_online() -> None:
    engine = create_async_engine(_database_url(), poolclass=pool.NullPool)
    async with engine.connect() as connection:
        await connection.run_sync(_do_run_migrations)
    await engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    asyncio.run(run_migrations_online())
