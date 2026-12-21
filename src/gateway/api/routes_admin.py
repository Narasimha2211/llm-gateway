"""Admin API: teams, keys, spend. Guarded by ``GW_ADMIN_TOKEN``, compared in constant time.

When the token is unset, the admin API is disabled (403) rather than open.
"""

from __future__ import annotations

import hmac
import uuid
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from fastapi import APIRouter, Depends, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.accounting.pricing import micro_to_usd
from gateway.api.auth import DISPLAY_PREFIX_LEN, generate_key, hash_key
from gateway.api.deps import AppState, bearer_token, db_session, get_state
from gateway.api.errors import GatewayError
from gateway.db import repositories as repo
from gateway.db.models import Team

ACTOR = "admin-token"


async def require_admin(request: Request, state: AppState = Depends(get_state)) -> str:
    configured = state.settings.admin_token.get_secret_value()
    if not configured:
        raise GatewayError(403, "Admin API is disabled (GW_ADMIN_TOKEN is not set).", code="admin_disabled")
    token = bearer_token(request) or ""
    if not hmac.compare_digest(token.encode(), configured.encode()):
        raise GatewayError(401, "Invalid admin token.", code="invalid_admin_token")
    return ACTOR


router = APIRouter(prefix="/admin", dependencies=[Depends(require_admin)])


# ------------------------------------------------------------------------------------------ schemas
class TeamIn(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    rpm_limit: int = Field(default=60, ge=0)
    tpm_limit: int = Field(default=100_000, ge=0)
    daily_budget_usd: Decimal | None = Field(default=None, ge=0, max_digits=12, decimal_places=4)
    monthly_budget_usd: Decimal | None = Field(default=None, ge=0, max_digits=12, decimal_places=4)
    allowed_models: list[str] | None = None


class TeamPatch(BaseModel):
    """Only fields present in the body change; explicit ``null`` clears a budget or allow-list."""

    name: str | None = Field(default=None, min_length=1, max_length=200)
    rpm_limit: int | None = Field(default=None, ge=0)
    tpm_limit: int | None = Field(default=None, ge=0)
    daily_budget_usd: Decimal | None = Field(default=None, ge=0, max_digits=12, decimal_places=4)
    monthly_budget_usd: Decimal | None = Field(default=None, ge=0, max_digits=12, decimal_places=4)
    allowed_models: list[str] | None = None
    is_active: bool | None = None


class KeyIn(BaseModel):
    name: str | None = Field(default=None, max_length=200)
    expires_at: datetime | None = None


def team_out(t: Team) -> dict[str, Any]:
    return {
        "id": str(t.id),
        "name": t.name,
        "rpm_limit": t.rpm_limit,
        "tpm_limit": t.tpm_limit,
        "daily_budget_usd": None if t.daily_budget_usd is None else str(t.daily_budget_usd),
        "monthly_budget_usd": None if t.monthly_budget_usd is None else str(t.monthly_budget_usd),
        "allowed_models": t.allowed_models,
        "is_active": t.is_active,
        "created_at": t.created_at.isoformat(),
    }


def _check_aliases(state: AppState, aliases: list[str] | None) -> None:
    unknown = sorted(set(aliases or []) - set(state.routing.aliases))
    if unknown:
        raise GatewayError(400, f"Unknown model aliases: {unknown}", code="unknown_model_alias")


async def _team_or_404(session: AsyncSession, team_id: uuid.UUID) -> Team:
    team = await repo.get_team(session, team_id)
    if team is None:
        raise GatewayError(404, "team not found", code="not_found")
    return team


# ------------------------------------------------------------------------------------------- routes
@router.post("/teams", status_code=201)
async def create_team(
    body: TeamIn, state: AppState = Depends(get_state), session: AsyncSession = Depends(db_session)
) -> dict[str, Any]:
    _check_aliases(state, body.allowed_models)
    try:
        team = await repo.create_team(session, **body.model_dump())
    except IntegrityError:
        raise GatewayError(409, f"team '{body.name}' already exists", code="conflict") from None
    repo.audit(session, ACTOR, "create", "team", team.id, body.model_dump(mode="json"))
    await session.commit()
    return team_out(team)


@router.get("/teams")
async def list_teams(session: AsyncSession = Depends(db_session)) -> dict[str, Any]:
    return {"data": [team_out(t) for t in await repo.list_teams(session)]}


@router.get("/teams/{team_id}")
async def get_team(team_id: uuid.UUID, session: AsyncSession = Depends(db_session)) -> dict[str, Any]:
    return team_out(await _team_or_404(session, team_id))


@router.patch("/teams/{team_id}")
async def update_team(
    team_id: uuid.UUID,
    body: TeamPatch,
    state: AppState = Depends(get_state),
    session: AsyncSession = Depends(db_session),
) -> dict[str, Any]:
    team = await _team_or_404(session, team_id)
    fields = body.model_dump(exclude_unset=True)
    for required in ("name", "rpm_limit", "tpm_limit", "is_active"):
        if required in fields and fields[required] is None:
            raise GatewayError(400, f"{required} cannot be null", param=required)
    _check_aliases(state, fields.get("allowed_models"))
    try:
        diff = await repo.update_team(session, team, **fields)
    except IntegrityError:
        raise GatewayError(409, "team name already exists", code="conflict") from None
    if diff:
        repo.audit(session, ACTOR, "update", "team", team.id, diff)
    hashes = await repo.key_hashes_for_team(session, team.id)
    await session.commit()
    await state.keys.invalidate(hashes)  # new limits apply on the next request, not after cache TTL
    return team_out(team)


@router.post("/teams/{team_id}/keys", status_code=201)
async def create_key(
    team_id: uuid.UUID, body: KeyIn, session: AsyncSession = Depends(db_session)
) -> dict[str, Any]:
    await _team_or_404(session, team_id)
    if body.expires_at is not None and body.expires_at.tzinfo is None:
        raise GatewayError(400, "expires_at must include a timezone", param="expires_at")
    raw = generate_key()
    key = await repo.create_key(
        session,
        team_id,
        key_hash=hash_key(raw),
        key_prefix=raw[:DISPLAY_PREFIX_LEN],
        name=body.name,
        expires_at=body.expires_at,
    )
    repo.audit(session, ACTOR, "create", "api_key", key.id, {"team_id": str(team_id), "name": body.name})
    await session.commit()
    return {
        "id": str(key.id),
        "team_id": str(team_id),
        "key": raw,  # shown exactly once
        "key_prefix": key.key_prefix,
        "name": key.name,
        "expires_at": None if key.expires_at is None else key.expires_at.isoformat(),
    }


@router.delete("/keys/{key_id}", status_code=204)
async def revoke_key(
    key_id: uuid.UUID, state: AppState = Depends(get_state), session: AsyncSession = Depends(db_session)
) -> Response:
    key = await repo.get_key(session, key_id)
    if key is None:
        raise GatewayError(404, "key not found", code="not_found")
    if key.revoked_at is None:
        key.revoked_at = datetime.now(UTC)
        repo.audit(session, ACTOR, "revoke", "api_key", key.id, None)
        await session.commit()
    await state.keys.invalidate([key.key_hash])
    return Response(status_code=204)


@router.get("/teams/{team_id}/spend")
async def team_spend(
    team_id: uuid.UUID, state: AppState = Depends(get_state), session: AsyncSession = Depends(db_session)
) -> dict[str, Any]:
    team = await _team_or_404(session, team_id)
    day, month = await state.admission.spend_micro(team.id)
    return {
        "team_id": str(team.id),
        "day_usd": str(micro_to_usd(day)),
        "month_usd": str(micro_to_usd(month)),
        "daily_budget_usd": None if team.daily_budget_usd is None else str(team.daily_budget_usd),
        "monthly_budget_usd": None if team.monthly_budget_usd is None else str(team.monthly_budget_usd),
    }
