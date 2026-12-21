from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def database_url() -> Iterator[str]:
    """A throwaway Postgres (TEST_DATABASE_URL), migrated to head for the module and back to base after."""
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        pytest.skip("TEST_DATABASE_URL not set")
    cfg = Config(str(ROOT / "alembic.ini"))
    os.environ["GW_DATABASE_URL"] = url
    command.upgrade(cfg, "head")
    try:
        yield url
    finally:
        command.downgrade(cfg, "base")
        os.environ.pop("GW_DATABASE_URL", None)
