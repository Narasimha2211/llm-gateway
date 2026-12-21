from __future__ import annotations

from decimal import Decimal

import pytest
from pydantic import ValidationError
from sqlalchemy import Numeric
from sqlalchemy.dialects import postgresql
from sqlalchemy.schema import CreateTable

from gateway.db.models import Base, RequestLog
from gateway.settings import Settings


def test_defaults_are_valid_and_money_is_decimal() -> None:
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert isinstance(s.estimate_safety_factor, Decimal)


def test_admin_token_required_outside_dev() -> None:
    with pytest.raises(ValidationError, match="GW_ADMIN_TOKEN"):
        Settings(_env_file=None, env="prod")  # type: ignore[call-arg]


def test_inconsistent_retry_bounds_rejected() -> None:
    with pytest.raises(ValidationError, match="retry_max_delay_ms"):
        Settings(_env_file=None, retry_base_delay_ms=500, retry_max_delay_ms=100)  # type: ignore[call-arg]


def test_request_logs_ddl_is_partitioned() -> None:
    ddl = str(CreateTable(RequestLog.__table__).compile(dialect=postgresql.dialect()))  # type: ignore[arg-type]
    assert "PARTITION BY RANGE (created_at)" in ddl
    assert "PRIMARY KEY (id, created_at)" in ddl


def test_no_float_money_columns() -> None:
    for table in Base.metadata.tables.values():
        for col in table.columns:
            if col.name.endswith("_usd"):
                assert isinstance(col.type, Numeric) and col.type.asdecimal, f"{table.name}.{col.name}"
