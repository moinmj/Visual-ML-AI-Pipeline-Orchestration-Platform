from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession
from sqlalchemy.orm import DeclarativeBase
from backend.app.core.config import settings
from typing import AsyncGenerator


class Base(DeclarativeBase):
    pass


def _to_async_url(url: str) -> str:
    """Accept a plain postgresql:// URL and switch it to the asyncpg driver."""
    if url.startswith("postgresql://"):
        return url.replace("postgresql://", "postgresql+asyncpg://", 1)
    if url.startswith("postgres://"):
        return url.replace("postgres://", "postgresql+asyncpg://", 1)
    return url


_DB_URL = _to_async_url(settings.DATABASE_URL)
_IS_SQLITE = "sqlite" in _DB_URL

# Create async engine
if _IS_SQLITE:
    engine = create_async_engine(
        _DB_URL,
        echo=False,
        future=True,
        connect_args={"check_same_thread": False},
    )
else:
    # pool_pre_ping: transparently replaces connections dropped by an SSH tunnel / idle timeout.
    engine = create_async_engine(
        _DB_URL,
        echo=False,
        future=True,
        pool_pre_ping=True,
        pool_recycle=getattr(settings, "DB_POOL_RECYCLE", 1800),
        pool_size=getattr(settings, "DB_POOL_SIZE", 20),
        max_overflow=getattr(settings, "DB_MAX_OVERFLOW", 30),
        pool_timeout=getattr(settings, "DB_POOL_TIMEOUT", 60),
    )

# Async session factory
AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autocommit=False,
    autoflush=False
)


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    async with AsyncSessionLocal() as session:
        try:
            yield session
        finally:
            await session.close()


from sqlalchemy import text


async def init_db():
    import backend.app.workflows.models  # also registers workflow_versions
    import backend.app.datasets.models
    import backend.app.recipes.models    # recipes catalog (show / hide recipes)
    import backend.app.conversations.models  # chatbot conversation history (chat_messages)
    import backend.app.voice.models          # Voice AI call transcripts (call_transcripts)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    # workflow_recipes.connector_id -> connector_types.id, when connector_types exists in this database (PostgreSQL).
    # Idempotent: skipped when the constraint is already there.
    if not _IS_SQLITE:
        try:
            async with engine.begin() as conn:
                has_ct = (await conn.execute(text("SELECT to_regclass('public.connector_types') IS NOT NULL"))).scalar()
                has_fk = (await conn.execute(text(
                    "SELECT 1 FROM pg_constraint WHERE conname = 'fk_recipes_connector_id'"))).scalar()
                if has_ct and not has_fk:
                    await conn.execute(text(
                        "ALTER TABLE workflow_recipes ADD CONSTRAINT fk_recipes_connector_id FOREIGN KEY (connector_id) "
                        "REFERENCES connector_types (id) ON DELETE SET NULL"))
        except Exception:
            pass

    # Fill the workflow_recipes table from the code (never changes is_active) and load which recipes are hidden
    try:
        import backend.app.recipes  # noqa: F401  registers every recipe
        from backend.app.recipes.catalog import refresh_inactive, sync_recipe_catalog
        async with AsyncSessionLocal() as session:
            await sync_recipe_catalog(session)
            await refresh_inactive(session)
    except Exception as e:
        import logging
        logging.getLogger(__name__).warning(f"Recipe catalog sync skipped: {e}")

    # create_all never alters an existing table, so add datasets.tenant_id to databases
    # created before tenant scoping. Idempotent; existing rows keep NULL (visible to no tenant).
    try:
        async with engine.begin() as conn:
            if _IS_SQLITE:
                await conn.execute(text("ALTER TABLE datasets ADD COLUMN tenant_id INTEGER"))
            else:
                await conn.execute(text("ALTER TABLE datasets ADD COLUMN IF NOT EXISTS tenant_id INTEGER"))
    except Exception:
        pass  # column already exists (SQLite has no IF NOT EXISTS)
    try:
        async with engine.begin() as conn:
            await conn.execute(text("CREATE INDEX IF NOT EXISTS ix_datasets_tenant_id ON datasets (tenant_id)"))
    except Exception:
        pass

    # Same for workflows / workflow_executions (tenant-scoped workbooks). Existing rows
    # keep NULL and are visible to no tenant until assigned, e.g.:
    #   UPDATE workflows SET tenant_id = 1 WHERE tenant_id IS NULL;
    #   UPDATE workflow_executions SET tenant_id = 1 WHERE tenant_id IS NULL;
    for table in ("workflows", "workflow_executions"):
        try:
            async with engine.begin() as conn:
                if _IS_SQLITE:
                    await conn.execute(text(f"ALTER TABLE {table} ADD COLUMN tenant_id INTEGER"))
                else:
                    await conn.execute(text(f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS tenant_id INTEGER"))
        except Exception:
            pass  # column already exists
        try:
            async with engine.begin() as conn:
                await conn.execute(text(f"CREATE INDEX IF NOT EXISTS ix_{table}_tenant_id ON {table} (tenant_id)"))
        except Exception:
            pass

    # user_id (creator, from the token's "sub") on existing tables. Idempotent;
    # rows created before this keep NULL, e.g. back-fill with:
    #   UPDATE workflows SET user_id = '2' WHERE user_id IS NULL;
    for table in ("datasets", "workflows", "workflow_executions"):
        try:
            async with engine.begin() as conn:
                if _IS_SQLITE:
                    await conn.execute(text(f"ALTER TABLE {table} ADD COLUMN user_id VARCHAR(255)"))
                else:
                    await conn.execute(text(f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS user_id VARCHAR(255)"))
        except Exception:
            pass  # column already exists
        try:
            async with engine.begin() as conn:
                await conn.execute(text(f"CREATE INDEX IF NOT EXISTS ix_{table}_user_id ON {table} (user_id)"))
        except Exception:
            pass

    # workflows.is_sub_workflow (has Workflow Inputs + Workflow Output steps), used by the "Add Workflow" dropdown.
    try:
        async with engine.begin() as conn:
            if _IS_SQLITE:
                await conn.execute(text("ALTER TABLE workflows ADD COLUMN is_sub_workflow BOOLEAN"))
            else:
                await conn.execute(text("ALTER TABLE workflows ADD COLUMN IF NOT EXISTS is_sub_workflow BOOLEAN"))
    except Exception:
        pass  # column already exists
    try:
        async with engine.begin() as conn:
            await conn.execute(text("CREATE INDEX IF NOT EXISTS ix_workflows_is_sub_workflow ON workflows (is_sub_workflow)"))
    except Exception:
        pass
    # One-time back-fill for rows saved before the column existed (NULL). Idempotent.
    try:
        import json as _json
        from backend.app.workflows.sub_workflows import has_both_anchors
        async with engine.begin() as conn:
            rows = (await conn.execute(text("SELECT id, nodes FROM workflows WHERE is_sub_workflow IS NULL"))).fetchall()
            for wf_id, nodes in rows:
                if isinstance(nodes, str):
                    try:
                        nodes = _json.loads(nodes)
                    except Exception:
                        nodes = []
                await conn.execute(
                    text("UPDATE workflows SET is_sub_workflow = :flag WHERE id = :id"),
                    {"flag": has_both_anchors(nodes), "id": wf_id},
                )
    except Exception:
        pass

    # Legacy SQLite-only column back-fill (databases created before soft-delete support).
    # Not needed on PostgreSQL: create_all builds the full schema on a fresh database.
    if _IS_SQLITE:
        for ddl in (
            "ALTER TABLE workflows ADD COLUMN is_active BOOLEAN DEFAULT 1",
            "ALTER TABLE workflows ADD COLUMN deleted_at DATETIME",
            "ALTER TABLE workflows ADD COLUMN last_execution JSON",
            "ALTER TABLE workflows ADD COLUMN dataset_id VARCHAR(36)",
            "ALTER TABLE workflows ADD COLUMN dataset_name VARCHAR(255)",
        ):
            try:
                async with engine.begin() as conn:
                    await conn.execute(text(ddl))
            except Exception:
                pass

