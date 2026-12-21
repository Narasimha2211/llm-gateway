from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta, timezone

import pytest
from redis.crc import key_slot

from gateway.redis_keys import breaker_key, team_keys


def test_all_team_keys_share_one_cluster_slot() -> None:
    k = team_keys(uuid.uuid4())
    keys = [k.rpm, k.tpm, k.budget_day, k.budget_month, k.reservation("req-1")]
    assert len({key_slot(key.encode()) for key in keys}) == 1


def test_different_teams_are_isolated() -> None:
    a, b = team_keys(uuid.uuid4()), team_keys(uuid.uuid4())
    assert a.rpm != b.rpm and a.budget_day != b.budget_day


def test_budget_keys_are_bucketed_by_utc_day_and_month() -> None:
    ist = timezone(timedelta(hours=5, minutes=30))
    # 2027-01-01 03:00 IST is still 2026-12-31 in UTC.
    k = team_keys("t1", datetime(2027, 1, 1, 3, 0, tzinfo=ist))
    assert k.budget_day == "gw:bud:{t1}:d:20261231"
    assert k.budget_month == "gw:bud:{t1}:m:202612"


def test_naive_datetime_rejected() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        team_keys("t1", datetime(2026, 12, 21))


@pytest.mark.parametrize("bad", ["", "a{b", "a}b"])
def test_invalid_hash_tag_values_rejected(bad: str) -> None:
    with pytest.raises(ValueError):
        team_keys(bad, datetime.now(UTC))


def test_empty_request_id_rejected() -> None:
    with pytest.raises(ValueError):
        team_keys("t1").reservation("")


def test_breaker_key() -> None:
    assert breaker_key("openai") == "gw:cb:{openai}"
