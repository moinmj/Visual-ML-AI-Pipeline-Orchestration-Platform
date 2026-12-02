"""
Voice AI call records.

  POST /api/v1/voice/callback/{token}   Bland / Vapi call this when a call ends (no login; the
                                         signed token says which tenant, workflow and run placed it)
  GET  /api/v1/voice/calls               stored calls of your tenant (filter by workflow / run)
  GET  /api/v1/voice/calls/{call_id}     one call with its full transcript
"""
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from sqlalchemy import select

from backend.app.core.logging import logger
from backend.app.core.security import require_role
from backend.app.core.tenant_context import set_current_tenant_id, set_current_user_id
from backend.app.infrastructure.database.session import AsyncSessionLocal
from backend.app.voice.callbacks import read_callback_token
from backend.app.voice.models import CallTranscript
from backend.app.voice.service import save_call_report, to_dict

voice_router = APIRouter(prefix="/voice", tags=["Voice AI Calls"])

_VIEWERS = Depends(require_role("Tenant Admin", "Data Scientist", "ML Engineer"))


@voice_router.post("/callback/{token}")
async def voice_call_callback(token: str, request: Request):
    """End-of-call report from the provider. Answers 200 for messages it does not store (Vapi sends
    several kinds), 401 for a forged or expired token."""
    claims = read_callback_token(token)
    if claims is None:
        raise HTTPException(status_code=401, detail="Invalid or expired callback token.")
    try:
        payload = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Body must be JSON.")
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Body must be a JSON object.")

    provider = str(claims.get("p") or "")
    set_current_tenant_id(claims.get("t"))
    set_current_user_id(f"{provider}-webhook")
    async with AsyncSessionLocal() as db:
        row = await save_call_report(db, claims, provider, payload)
    if row is None:
        return {"ok": True, "stored": False}
    logger.info(f"Voice AI: stored {provider} call {row.call_id} ({row.status}, answered={row.answered}).")
    return {"ok": True, "stored": True, "call_id": row.call_id}


@voice_router.get("/calls", dependencies=[_VIEWERS])
async def list_calls(
    workflow_id: Optional[str] = Query(default=None),
    execution_id: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=500),
):
    stmt = select(CallTranscript).order_by(CallTranscript.created_at.desc()).limit(limit)
    if workflow_id:
        stmt = stmt.where(CallTranscript.workflow_id == workflow_id)
    if execution_id:
        stmt = stmt.where(CallTranscript.execution_id == execution_id)
    async with AsyncSessionLocal() as db:
        rows = (await db.execute(stmt)).scalars().all()
    return {"data": [to_dict(r, with_transcript=False) for r in rows], "count": len(rows)}


@voice_router.get("/calls/{call_id}", dependencies=[_VIEWERS])
async def get_call(call_id: str):
    async with AsyncSessionLocal() as db:
        row = (await db.execute(select(CallTranscript).where(CallTranscript.call_id == call_id))).scalar_one_or_none()
    if row is None:
        raise HTTPException(status_code=404, detail="Call not found (or its transcript has not arrived yet).")
    return to_dict(row)