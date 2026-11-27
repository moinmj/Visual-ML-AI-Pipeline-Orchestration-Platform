"""Storage for agent plan summaries: one row per saved plan or run.

Table ``agent_plan_summaries`` (create it once with ``agent_plan_summaries.sql`` in pgAdmin).
Every read and write is scoped by BOTH ``tenant_id`` and ``user_id``, so a caller can only
ever see their own rows.

Which database: ``AGENT_SUMMARY_DATABASE_URL`` if set, otherwise ``UM_DATABASE_URL`` (the
user-management database), otherwise the platform ``DATABASE_URL``.

Each call opens a short-lived connection (no pool). That is deliberate: agent runs execute in
worker threads, each with its own event loop, and pooled async connections cannot be shared
across event loops. Saving a summary must never break the agent, so ``save_agent_summary``
returns ``None`` on any failure instead of raising.
"""

import os
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

from sqlalchemy import BigInteger, Column, DateTime, Index, Integer, String, Text, func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase
from sqlalchemy.pool import NullPool

from backend.app.core.config import settings
from backend.app.core.logging import logger
from backend.app.recommendation.agent_audit_log import audit

TABLE_HINT = "If the table does not exist yet, run agent_plan_summaries.sql in pgAdmin."


class AgentSummaryStoreError(Exception):
    """The summary store could not be reached or queried."""


class AgentSummaryBase(DeclarativeBase):
    """Own base class, so the platform's create_all never touches this table."""


class AgentPlanSummary(AgentSummaryBase):
    __tablename__ = "agent_plan_summaries"

    id = Column(BigInteger().with_variant(Integer, "sqlite"), primary_key=True, autoincrement=True)
    tenant_id = Column(Integer, nullable=False)
    user_id = Column(String(255), nullable=False)  # the session's user id ("sub"), as text
    query = Column(Text, nullable=False)
    summary = Column(Text, nullable=False)
    dataset_id = Column(String(64), nullable=True)
    source = Column(String(16), nullable=False)  # "plan" (POST /plan) or "run" (POST /run)
    fingerprint = Column(String(32), nullable=True)
    job_id = Column(String(64), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())

    __table_args__ = (
        Index("ix_agent_plan_summaries_tenant_user_created", "tenant_id", "user_id", "created_at"),
    )


def _to_async_url(url: str) -> str:
    if url.startswith("postgresql+psycopg2://"):
        return url.replace("postgresql+psycopg2://", "postgresql+asyncpg://", 1)
    if url.startswith("postgresql://"):
        return url.replace("postgresql://", "postgresql+asyncpg://", 1)
    if url.startswith("postgres://"):
        return url.replace("postgres://", "postgresql+asyncpg://", 1)
    return url


def _store_url() -> str:
    url = (
        os.getenv("AGENT_SUMMARY_DATABASE_URL")
        or getattr(settings, "AGENT_SUMMARY_DATABASE_URL", None)
        or getattr(settings, "UM_DATABASE_URL", None)
        or settings.DATABASE_URL
    )
    return _to_async_url(url)


@asynccontextmanager
async def _session() -> AsyncIterator[AsyncSession]:
    engine = create_async_engine(_store_url(), poolclass=NullPool, future=True)
    try:
        async with async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)() as session:
            yield session
    finally:
        await engine.dispose()


def _store_error(action: str, exc: Exception) -> AgentSummaryStoreError:
    detail = " ".join(str(exc).split())[:200]
    return AgentSummaryStoreError(f"Could not {action}: {type(exc).__name__}: {detail}. {TABLE_HINT}")


def _row_to_dict(row: AgentPlanSummary) -> Dict[str, Any]:
    return {
        "id": row.id,
        "query": row.query,
        "summary": row.summary,
        "dataset_id": row.dataset_id,
        "source": row.source,
        "fingerprint": row.fingerprint,
        "job_id": row.job_id,
        "created_at": row.created_at,
    }


async def save_agent_summary(
    *,
    tenant_id: int,
    user_id: str,
    query: str,
    result: Dict[str, Any],
    dataset_id: Optional[str],
    source: str,
    job_id: Optional[str] = None,
) -> Optional[int]:
    """Save the plan summary found in ``result``. Returns the new row id, or None if skipped/failed."""
    plan_summary = result.get("plan_summary") or {}
    summary = plan_summary.get("llm_summary") or result.get("summary")
    if not summary:
        audit(
            "summary_skipped",
            reason="result has no plan summary",
            source=source,
            result_status=result.get("status"),
        )
        return None

    try:
        async with _session() as session:
            row = AgentPlanSummary(
                tenant_id=int(tenant_id),
                user_id=str(user_id),
                query=query,
                summary=summary,
                dataset_id=dataset_id,
                source=source,
                fingerprint=plan_summary.get("fingerprint"),
                job_id=job_id,
            )
            session.add(row)
            await session.flush()
            row_id = row.id
            await session.commit()
    except Exception as exc:  # never break the agent because the save failed
        message = " ".join(str(exc).split())[:300]
        logger.error(f"Could not save agent summary ({source}): {type(exc).__name__}: {message}. {TABLE_HINT}")
        audit("summary_save_failed", source=source, error_type=type(exc).__name__, error=message)
        return None

    audit(
        "summary_saved",
        summary_id=row_id,
        source=source,
        dataset_id=dataset_id,
        fingerprint=plan_summary.get("fingerprint"),
        query=query,
        summary=summary,
    )
    return row_id


async def list_agent_summaries(
    *,
    tenant_id: int,
    user_id: str,
    limit: int = 20,
    offset: int = 0,
    source: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], int]:
    """The caller's own summaries, newest first, plus the total count."""
    conditions = [
        AgentPlanSummary.tenant_id == int(tenant_id),
        AgentPlanSummary.user_id == str(user_id),
    ]
    if source:
        conditions.append(AgentPlanSummary.source == source)
    try:
        async with _session() as session:
            total = (
                await session.execute(
                    select(func.count()).select_from(AgentPlanSummary).where(*conditions)
                )
            ).scalar_one()
            rows = (
                await session.execute(
                    select(AgentPlanSummary)
                    .where(*conditions)
                    .order_by(AgentPlanSummary.created_at.desc(), AgentPlanSummary.id.desc())
                    .limit(limit)
                    .offset(offset)
                )
            ).scalars().all()
    except (SQLAlchemyError, OSError) as exc:
        raise _store_error("read agent summaries", exc) from exc
    return [_row_to_dict(row) for row in rows], int(total)


async def get_agent_summary(
    *, tenant_id: int, user_id: str, summary_id: int
) -> Optional[Dict[str, Any]]:
    """One summary, only if it belongs to this tenant and user."""
    try:
        async with _session() as session:
            row = (
                await session.execute(
                    select(AgentPlanSummary).where(
                        AgentPlanSummary.id == int(summary_id),
                        AgentPlanSummary.tenant_id == int(tenant_id),
                        AgentPlanSummary.user_id == str(user_id),
                    )
                )
            ).scalar_one_or_none()
    except (SQLAlchemyError, OSError) as exc:
        raise _store_error("read the agent summary", exc) from exc
    return _row_to_dict(row) if row else None