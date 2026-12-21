"""Model pricing and the Decimal ↔ micro-USD boundary.

Money is ``Decimal`` in Python, integer micro-USD in Redis and ``NUMERIC`` in Postgres. Conversions to
micro-USD round **up** (``ROUND_CEILING``): the gateway may over-reserve a fraction of a micro-dollar but
never under-bills. Cached prompt tokens are billed at the full input price, which is also conservative.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from decimal import ROUND_CEILING, Decimal
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import distinct_on
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.db.models import ModelPricing
from gateway.schemas.internal import Target

MICRO_PER_USD = Decimal(1_000_000)
TOKENS_PER_MTOK = Decimal(1_000_000)


def usd_to_micro(usd: Decimal) -> int:
    return int((usd * MICRO_PER_USD).to_integral_value(rounding=ROUND_CEILING))


def micro_to_usd(micro: int) -> Decimal:
    return Decimal(micro) / MICRO_PER_USD


class PricingNotFoundError(KeyError):
    pass


@dataclass(frozen=True, slots=True)
class ModelPrice:
    input_per_mtok: Decimal
    output_per_mtok: Decimal
    context_window: int

    def cost(self, prompt_tokens: int, completion_tokens: int) -> Decimal:
        return (
            Decimal(prompt_tokens) * self.input_per_mtok + Decimal(completion_tokens) * self.output_per_mtok
        ) / TOKENS_PER_MTOK


class _PriceIn(BaseModel):
    provider: str
    model: str
    input_per_mtok_usd: Decimal = Field(ge=0)
    output_per_mtok_usd: Decimal = Field(ge=0)
    context_window: int = Field(gt=0)

    @field_validator("input_per_mtok_usd", "output_per_mtok_usd", mode="before")
    @classmethod
    def _no_binary_floats(cls, v: Any) -> Any:
        # YAML parses 2.50 as a float; go through its shortest repr so 0.1 stays exactly Decimal("0.1").
        return repr(v) if isinstance(v, float) else v


class PricingTable:
    def __init__(self, prices: dict[Target, ModelPrice]) -> None:
        self._prices = prices

    def __len__(self) -> int:
        return len(self._prices)

    def items(self) -> list[tuple[Target, ModelPrice]]:
        return list(self._prices.items())

    def replace_with(self, other: PricingTable) -> bool:
        """Adopt ``other``'s prices in place (one reference swap, so readers see old or new, never a
        mix). Everything holding this table (estimator, routes) sees the change. Returns whether it
        changed."""
        changed = other._prices != self._prices
        self._prices = dict(other._prices)
        return changed

    def __contains__(self, target: object) -> bool:
        return target in self._prices

    def get(self, target: Target) -> ModelPrice:
        try:
            return self._prices[target]
        except KeyError:
            raise PricingNotFoundError(f"no pricing for {target.provider}/{target.model}") from None

    def cost(self, target: Target, prompt_tokens: int, completion_tokens: int) -> Decimal:
        return self.get(target).cost(prompt_tokens, completion_tokens)

    def missing(self, targets: Iterable[Target]) -> list[Target]:
        return [t for t in targets if t not in self._prices]

    @classmethod
    def from_rows(cls, rows: Iterable[dict[str, Any]]) -> PricingTable:
        prices: dict[Target, ModelPrice] = {}
        for raw in rows:
            p = _PriceIn.model_validate(raw)
            prices[Target(p.provider, p.model)] = ModelPrice(
                p.input_per_mtok_usd, p.output_per_mtok_usd, p.context_window
            )
        return cls(prices)

    @classmethod
    def from_yaml(cls, path: Path) -> PricingTable:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return cls.from_rows(data.get("models", []))

    @classmethod
    async def from_db(cls, session: AsyncSession) -> PricingTable:
        """Latest price per (provider, model) whose ``effective_from`` has passed."""
        stmt = (
            select(ModelPricing)
            .where(ModelPricing.effective_from <= func.now())
            .order_by(ModelPricing.provider, ModelPricing.model, ModelPricing.effective_from.desc())
            .ext(distinct_on(ModelPricing.provider, ModelPricing.model))
        )
        rows = (await session.execute(stmt)).scalars().all()
        return cls(
            {
                Target(r.provider, r.model): ModelPrice(
                    r.input_per_mtok_usd, r.output_per_mtok_usd, r.context_window
                )
                for r in rows
            }
        )
