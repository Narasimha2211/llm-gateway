"""Seed pricing and create a team + API key for local use.

    python scripts/seed.py                              # team "demo" (created if missing) + a new key
    python scripts/seed.py --team acme --rpm 120 --daily-budget 5

Idempotent apart from the key: pricing rows are only added when a price differs from the current one
(``model_pricing`` keeps history, latest ``effective_from`` wins), and an existing team is reused.
Each run issues a NEW key; the raw key is printed once and only its SHA-256 hash is stored.
Reads GW_DATABASE_URL (and .env) like the gateway.
"""

from __future__ import annotations

import argparse
import asyncio
from decimal import Decimal

from sqlalchemy import select

from gateway.accounting.pricing import PricingTable
from gateway.api.auth import generate_key, hash_key
from gateway.db import repositories as repo
from gateway.db.models import ModelPricing, Team
from gateway.db.session import create_engine, create_session_factory
from gateway.settings import get_settings


async def seed(args: argparse.Namespace) -> None:
    settings = get_settings()
    engine = create_engine(settings)
    sessions = create_session_factory(engine)
    try:
        async with sessions() as s, s.begin():
            current = await PricingTable.from_db(s)
            wanted = PricingTable.from_yaml(settings.pricing_config_path)
            added = 0
            for target, price in wanted.items():
                if target in current and current.get(target) == price:
                    continue
                s.add(
                    ModelPricing(
                        provider=target.provider,
                        model=target.model,
                        input_per_mtok_usd=price.input_per_mtok,
                        output_per_mtok_usd=price.output_per_mtok,
                        context_window=price.context_window,
                    )
                )
                added += 1
            print(f"pricing: {added} row(s) added, {len(wanted) - added} unchanged")

            team = await s.scalar(select(Team).where(Team.name == args.team))
            if team is None:
                team = await repo.create_team(
                    s,
                    name=args.team,
                    rpm_limit=args.rpm,
                    tpm_limit=args.tpm,
                    daily_budget_usd=args.daily_budget,
                    monthly_budget_usd=args.monthly_budget,
                )
                print(f"team:    created {team.name} ({team.id})")
            else:
                print(f"team:    using existing {team.name} ({team.id})")

            raw = generate_key()
            await repo.create_key(
                s, team.id, key_hash=hash_key(raw), key_prefix=raw[:10], name="seed", expires_at=None
            )
        print(f"api key: {raw}   (shown once; store it now)")
    finally:
        await engine.dispose()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--team", default="demo")
    p.add_argument("--rpm", type=int, default=60)
    p.add_argument("--tpm", type=int, default=200_000)
    p.add_argument("--daily-budget", type=Decimal, default=Decimal("5"))
    p.add_argument("--monthly-budget", type=Decimal, default=Decimal("50"))
    asyncio.run(seed(p.parse_args()))


if __name__ == "__main__":
    main()
