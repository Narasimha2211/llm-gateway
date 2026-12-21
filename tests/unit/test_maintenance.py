from __future__ import annotations

import asyncio
from decimal import Decimal

from sqlalchemy.exc import OperationalError

from gateway.accounting.pricing import ModelPrice, PricingTable
from gateway.maintenance import Maintenance, refresh_pricing
from gateway.routing.config import RoutingConfig
from gateway.schemas.internal import Target

A, B = Target("openai", "a"), Target("anthropic", "b")
ROUTING = RoutingConfig({"x": (A, B)})


def table(price: str, *targets: Target) -> PricingTable:
    return PricingTable({t: ModelPrice(Decimal(price), Decimal(price), 1000) for t in targets})


async def test_refresh_swaps_in_place_so_holders_see_new_prices() -> None:
    live = table("1", A, B)
    holder = live  # e.g. the estimator's reference

    async def load() -> PricingTable:
        return table("2", A, B)

    assert await refresh_pricing(live, load, ROUTING) is True
    assert holder.get(A).input_per_mtok == Decimal("2")
    assert await refresh_pricing(live, load, ROUTING) is False  # unchanged


async def test_refresh_keeps_current_on_error_empty_or_missing_target() -> None:
    live = table("1", A, B)

    async def boom() -> PricingTable:
        raise OperationalError("select", {}, Exception("down"))

    async def empty() -> PricingTable:
        return PricingTable({})

    async def partial() -> PricingTable:
        return table("9", A)  # B would become unbillable

    for load in (boom, empty, partial):
        assert await refresh_pricing(live, load, ROUTING) is False
    assert live.get(A).input_per_mtok == Decimal("1") and B in live


async def test_maintenance_loop_survives_failures_and_stops() -> None:
    calls: list[str] = []

    async def flaky() -> None:
        calls.append("x")
        if len(calls) == 1:
            raise OSError("transient")
        if len(calls) == 2:
            raise ValueError("bug")

    m = Maintenance({"flaky": (0.001, flaky)})
    m.start()
    async with asyncio.timeout(2):
        while len(calls) < 4:  # noqa: ASYNC110 (polling a test condition)
            await asyncio.sleep(0.005)
    await m.stop()
    n = len(calls)
    await asyncio.sleep(0.02)
    assert len(calls) == n  # really stopped
