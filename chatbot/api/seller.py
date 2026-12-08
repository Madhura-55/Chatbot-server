"""POST /v1/seller/assistant: the seller dashboard's listing helper."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import ValidationError

from ..auth import UserContext, require_seller
from ..ratelimit import limiter
from ..seller_assistant import (ListingPayload, QueryPayload, SellerAssistantRequest, answer_query,
                                generate_listing)

router = APIRouter(prefix="/v1/seller", tags=["seller"])


@router.post("/assistant")
async def seller_assistant(body: SellerAssistantRequest, request: Request,
                           user: UserContext = Depends(require_seller)):
    state = request.app.state
    if not state.settings.anthropic_api_key and not state.anthropic_configured:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "AI features are not configured")
    limiter.check(f"seller:{user.sub}", state.settings.seller_assistant_rate_limit_per_minute)
    try:
        if body.task == "generate-listing":
            data = await generate_listing(state.anthropic, state.settings,
                                          ListingPayload.model_validate(body.payload))
        elif body.task == "general-query":
            data = await answer_query(state.anthropic, state.settings,
                                      QueryPayload.model_validate(body.payload))
        else:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, "Unknown task")
    except ValidationError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, exc.errors(include_url=False)[0]["msg"])
    return {"success": True, "data": data}
