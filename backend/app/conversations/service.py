"""Load and save chatbot conversation history (see models.ChatMessage)."""
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.conversations.models import ChatMessage

MAX_TURN_CHARS = 4000  # one stored turn; longer text is cut


async def load_history(db: AsyncSession, tenant_id: Optional[int], session_id: str, limit: int = 10) -> List[Dict[str, Any]]:
    """The last `limit` turns of this conversation, oldest first: [{"role", "content", "created_at"}]."""
    if not session_id or limit <= 0:
        return []
    rows = (
        await db.execute(
            select(ChatMessage)
            .where(ChatMessage.tenant_id == tenant_id, ChatMessage.session_id == session_id)
            .order_by(ChatMessage.created_at.desc())
            .limit(limit)
        )
    ).scalars().all()
    return [
        {"role": r.role, "content": r.content, "created_at": r.created_at.isoformat() if r.created_at else None}
        for r in reversed(rows)
    ]


async def append_turns(
    db: AsyncSession,
    tenant_id: Optional[int],
    session_id: str,
    turns: List[Dict[str, str]],
    workflow_id: Optional[str] = None,
    channel: str = "api",
    execution_id: Optional[str] = None,
) -> int:
    """Saves turns [{"role": "user"|"assistant", "content": ...}] in order. Empty turns are skipped."""
    saved = 0
    base = datetime.now(timezone.utc)
    for t in turns:
        content = str(t.get("content") or "").strip()
        role = str(t.get("role") or "").strip().lower()
        if not content or role not in ("user", "assistant"):
            continue
        db.add(ChatMessage(
            tenant_id=tenant_id, session_id=session_id, workflow_id=workflow_id, channel=channel,
            role=role, content=content[:MAX_TURN_CHARS], execution_id=execution_id,
            created_at=base + timedelta(microseconds=saved),  # keeps the order of turns saved together
        ))
        saved += 1
    if saved:
        await db.commit()
    return saved