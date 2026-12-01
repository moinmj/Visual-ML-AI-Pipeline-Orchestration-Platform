import uuid
from datetime import datetime, timezone

from sqlalchemy import Column, String, DateTime, Text, Integer, Index

from backend.app.infrastructure.database.session import Base


class ChatMessage(Base):
    """One turn of a conversation (customer or assistant), kept between workflow runs so a chatbot
    remembers earlier messages. Tenant-scoped: rows are only visible to their own tenant."""

    __tablename__ = "chat_messages"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    tenant_id = Column(Integer, nullable=True, index=True)
    session_id = Column(String(255), nullable=False)       # e.g. "tg_1188747203" for a Telegram chat
    workflow_id = Column(String(36), nullable=True)
    channel = Column(String(32), nullable=False, default="api")   # telegram | api | canvas
    role = Column(String(16), nullable=False)             # user | assistant
    content = Column(Text, nullable=False)
    execution_id = Column(String(64), nullable=True)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)

    __table_args__ = (Index("ix_chat_messages_session", "tenant_id", "session_id", "created_at"),)