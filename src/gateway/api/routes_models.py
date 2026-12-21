"""``GET /v1/models``: the aliases this key may use, in OpenAI's list format."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends

from gateway.api.deps import AppState, authenticate, get_state
from gateway.schemas.internal import TeamContext

router = APIRouter()


@router.get("/v1/models")
async def list_models(
    team: TeamContext = Depends(authenticate), state: AppState = Depends(get_state)
) -> dict[str, Any]:
    return {
        "object": "list",
        "data": [
            {"id": alias, "object": "model", "created": 0, "owned_by": "llm-gateway"}
            for alias in sorted(state.routing.aliases)
            if team.allows(alias)
        ],
    }
