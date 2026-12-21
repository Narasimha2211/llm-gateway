"""Database access for auth and admin. Every function takes an ``AsyncSession``; callers own commit."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from gateway.db.models import AdminAuditLog, ApiKey, Team
from gateway.schemas.internal import TeamContext


def team_context(team: Team, key: ApiKey) -> TeamContext:
    return TeamContext(
        team_id=team.id,
        team_name=team.name,
        api_key_id=key.id,
        rpm_limit=team.rpm_limit,
        tpm_limit=team.tpm_limit,
        daily_budget_usd=team.daily_budget_usd,
        monthly_budget_usd=team.monthly_budget_usd,
        allowed_models=None if team.allowed_models is None else tuple(team.allowed_models),
    )


def key_is_usable(team: Team, key: ApiKey, now: datetime) -> bool:
    return team.is_active and key.revoked_at is None and (key.expires_at is None or key.expires_at > now)


class DbKeyStore:
    """Resolves an API key hash to its team, or None if unknown / revoked / expired / team disabled."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._sessions = session_factory

    async def lookup(self, key_hash: bytes) -> tuple[TeamContext, datetime | None] | None:
        async with self._sessions() as session:
            row = (
                await session.execute(
                    select(ApiKey, Team)
                    .join(Team, ApiKey.team_id == Team.id)
                    .where(ApiKey.key_hash == key_hash)
                )
            ).first()
        if row is None:
            return None
        key, team = row
        if not key_is_usable(team, key, datetime.now(UTC)):
            return None
        return team_context(team, key), key.expires_at


# ------------------------------------------------------------------------------------------- admin


async def create_team(session: AsyncSession, **fields: Any) -> Team:
    team = Team(**fields)
    session.add(team)
    await session.flush()
    await session.refresh(team)
    return team


async def get_team(session: AsyncSession, team_id: uuid.UUID) -> Team | None:
    return await session.get(Team, team_id)


async def list_teams(session: AsyncSession) -> list[Team]:
    return list((await session.execute(select(Team).order_by(Team.created_at))).scalars())


async def update_team(session: AsyncSession, team: Team, **fields: Any) -> dict[str, Any]:
    """Apply ``fields`` and return the diff (old → new) for the admin audit log."""
    diff: dict[str, Any] = {}
    for name, value in fields.items():
        old = getattr(team, name)
        if old != value:
            diff[name] = {"old": _jsonable(old), "new": _jsonable(value)}
            setattr(team, name, value)
    await session.flush()
    await session.refresh(team)
    return diff


async def create_key(
    session: AsyncSession,
    team_id: uuid.UUID,
    *,
    key_hash: bytes,
    key_prefix: str,
    name: str | None,
    expires_at: datetime | None,
) -> ApiKey:
    key = ApiKey(team_id=team_id, key_hash=key_hash, key_prefix=key_prefix, name=name, expires_at=expires_at)
    session.add(key)
    await session.flush()
    await session.refresh(key)
    return key


async def get_key(session: AsyncSession, key_id: uuid.UUID) -> ApiKey | None:
    return await session.get(ApiKey, key_id)


async def key_hashes_for_team(session: AsyncSession, team_id: uuid.UUID) -> list[bytes]:
    return list((await session.execute(select(ApiKey.key_hash).where(ApiKey.team_id == team_id))).scalars())


def audit(
    session: AsyncSession,
    actor: str,
    action: str,
    entity: str,
    entity_id: object,
    diff: dict[str, Any] | None,
) -> None:
    session.add(AdminAuditLog(actor=actor, action=action, entity=entity, entity_id=str(entity_id), diff=diff))


def _jsonable(v: Any) -> Any:
    if isinstance(v, Decimal | uuid.UUID | datetime):
        return str(v)
    return v
