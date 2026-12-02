"""Turns a provider's end-of-call webhook into a CallTranscript row (insert, or update on retries)."""
from datetime import datetime
from typing import Any, Dict, Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.voice.models import CallTranscript

MAX_TRANSCRIPT_CHARS = 200_000

_NOT_ANSWERED_VAPI = {
    "customer-did-not-answer", "customer-busy", "voicemail", "twilio-failed-to-connect-call",
    "customer-did-not-give-microphone-permission", "vonage-failed-to-connect-call",
}
_NOT_ANSWERED_BLAND = {"no-answer", "busy", "failed", "canceled", "voicemail", "unreachable"}


def _dt(value: Any) -> Optional[datetime]:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except Exception:
        return None


def _float(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def parse_bland(payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Bland's post-call webhook body. None for anything that is not a finished call."""
    call_id = payload.get("call_id") or payload.get("c_id")
    finished = "concatenated_transcript" in payload or payload.get("completed") is not None \
        or str(payload.get("status", "")).lower() in ("completed", "ended", "failed", "no-answer", "busy")
    if not call_id or not finished:
        return None
    status = str(payload.get("status") or ("completed" if payload.get("completed") else "")).lower()
    transcript = payload.get("concatenated_transcript") or ""
    answered_by = str(payload.get("answered_by") or "").lower()
    if answered_by == "human":
        answered = "yes"
    elif answered_by in ("voicemail", "no-answer", "unknown_machine") or status in _NOT_ANSWERED_BLAND:
        answered = "no"
    else:
        answered = "yes" if "user:" in transcript.lower() else "unknown"
    seconds = _float(payload.get("corrected_duration"))
    if seconds is None and _float(payload.get("call_length")) is not None:
        seconds = round(_float(payload.get("call_length")) * 60, 1)   # Bland reports call_length in minutes
    return {
        "call_id": str(call_id), "to_number": payload.get("to"), "from_number": payload.get("from"),
        "status": status or None, "answered": answered, "duration_seconds": seconds,
        "transcript": transcript, "summary": payload.get("summary"),
        "recording_url": payload.get("recording_url"), "ended_at": _dt(payload.get("end_at")),
    }


def parse_vapi(payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Vapi's server message. Only the end-of-call report is stored; other messages return None."""
    msg = payload.get("message") if isinstance(payload.get("message"), dict) else payload
    if msg.get("type") != "end-of-call-report":
        return None
    call = msg.get("call") or {}
    call_id = call.get("id")
    if not call_id:
        return None
    artifact = msg.get("artifact") or {}
    recording = artifact.get("recording") or {}
    transcript = artifact.get("transcript") or msg.get("transcript") or ""
    recording_url = artifact.get("recordingUrl") or msg.get("recordingUrl")
    if not recording_url and isinstance(recording.get("mono"), dict):
        recording_url = recording["mono"].get("combinedUrl")
    ended = str(msg.get("endedReason") or call.get("endedReason") or "")
    if ended in _NOT_ANSWERED_VAPI:
        answered = "no"
    else:
        answered = "yes" if transcript.strip() and "user:" in transcript.lower() else "unknown"
    seconds = _float(msg.get("durationSeconds"))
    if seconds is None:
        start, end = _dt(msg.get("startedAt") or call.get("startedAt")), _dt(msg.get("endedAt") or call.get("endedAt"))
        if start and end:
            seconds = round((end - start).total_seconds(), 1)
    return {
        "call_id": str(call_id),
        "to_number": (call.get("customer") or {}).get("number"),
        "from_number": (call.get("phoneNumber") or {}).get("number"),
        "status": ended or None, "answered": answered, "duration_seconds": seconds,
        "transcript": transcript,
        "summary": msg.get("summary") or (msg.get("analysis") or {}).get("summary"),
        "recording_url": recording_url,
        "ended_at": _dt(msg.get("endedAt") or call.get("endedAt")),
    }


PARSERS = {"bland": parse_bland, "vapi": parse_vapi}


async def save_call_report(db: AsyncSession, claims: Dict[str, Any], provider: str, payload: Dict[str, Any]) -> Optional[CallTranscript]:
    """Stores one finished call. Returns the row, or None when the payload is not an end-of-call report."""
    parser = PARSERS.get(provider)
    data = parser(payload) if parser else None
    if data is None:
        return None
    if data.get("transcript"):
        data["transcript"] = str(data["transcript"])[:MAX_TRANSCRIPT_CHARS]
    row = (await db.execute(
        select(CallTranscript).where(CallTranscript.provider == provider, CallTranscript.call_id == data["call_id"])
    )).scalar_one_or_none()
    if row is None:
        row = CallTranscript(
            provider=provider, call_id=data["call_id"], tenant_id=claims.get("t"),
            workflow_id=claims.get("w"), execution_id=claims.get("e"), node_id=claims.get("n"),
        )
        db.add(row)
    for key, value in data.items():
        if value not in (None, "") or getattr(row, key, None) is None:
            setattr(row, key, value)
    row.raw_payload = payload
    await db.commit()
    await db.refresh(row)
    return row


def to_dict(row: CallTranscript, with_transcript: bool = True) -> Dict[str, Any]:
    out = {
        "id": row.id, "provider": row.provider, "call_id": row.call_id,
        "workflow_id": row.workflow_id, "execution_id": row.execution_id, "node_id": row.node_id,
        "to_number": row.to_number, "from_number": row.from_number, "status": row.status,
        "answered": row.answered, "duration_seconds": row.duration_seconds, "summary": row.summary,
        "recording_url": row.recording_url,
        "ended_at": row.ended_at.isoformat() if row.ended_at else None,
        "created_at": row.created_at.isoformat() if row.created_at else None,
    }
    if with_transcript:
        out["transcript"] = row.transcript
    return out