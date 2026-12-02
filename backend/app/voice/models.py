import uuid
from datetime import datetime, timezone

from sqlalchemy import Column, String, DateTime, Text, Integer, Float, JSON, Index, UniqueConstraint

from backend.app.infrastructure.database.session import Base


class CallTranscript(Base):
    """One Voice AI phone call: who placed it (workflow / run / node), who was called, and - once the
    provider reports the end of the call - its transcript, summary, recording and duration.
    Tenant-scoped like workflows and datasets."""

    __tablename__ = "call_transcripts"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    tenant_id = Column(Integer, nullable=True, index=True)
    workflow_id = Column(String(36), nullable=True, index=True)
    execution_id = Column(String(64), nullable=True)
    node_id = Column(String(255), nullable=True)
    provider = Column(String(32), nullable=False)          # bland | vapi
    call_id = Column(String(128), nullable=False)
    to_number = Column(String(32), nullable=True)
    from_number = Column(String(32), nullable=True)
    status = Column(String(64), nullable=True)             # provider's final status / ended reason
    answered = Column(String(16), nullable=True)           # yes | no | unknown (voicemail etc.)
    duration_seconds = Column(Float, nullable=True)
    transcript = Column(Text, nullable=True)
    summary = Column(Text, nullable=True)
    recording_url = Column(Text, nullable=True)
    raw_payload = Column(JSON, nullable=True)
    ended_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)
    updated_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc),
                        onupdate=lambda: datetime.now(timezone.utc), nullable=False)

    __table_args__ = (
        UniqueConstraint("provider", "call_id", name="uq_call_transcripts_provider_call"),
        Index("ix_call_transcripts_tenant_created", "tenant_id", "created_at"),
    )