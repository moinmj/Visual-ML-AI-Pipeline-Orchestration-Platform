import os
import sys

# Ensure repository root is on sys.path for PM2, Docker, and systemd process managers
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from contextlib import asynccontextmanager

from backend.app.core.config import settings
from backend.app.core.logging import setup_logging, logger
from backend.app.core.exceptions import PlatformException
from backend.app.infrastructure.database.session import init_db
from backend.app.infrastructure.database.tenant_session import init_tenant_db

# Import models to register tables with SQLAlchemy Base
import backend.app.datasets.models
import backend.app.workflows.models
import backend.app.tenant_data.models
import backend.app.credentials.models
# Tenant isolation for workflows / executions / datasets (registers SQLAlchemy hooks).
import backend.app.infrastructure.database.tenant_guard  # noqa: F401

# Import routers
from backend.app.datasets.router import router as datasets_router
from backend.app.recipes.router import router as recipes_router
from backend.app.workflows.router import router as workflows_router, ws_router as workflows_ws_router
from backend.app.workflows.endpoint_router import endpoint_router
from backend.app.recommendation.router import router as recommendation_router
from backend.app.recommendation.agent_router import router as agent_recommendation_router
from backend.app.templates.router import router as templates_router
from backend.app.auth.router import router as auth_router
from backend.app.tenant_data.router import router as tenant_data_router
from backend.app.credentials.router import router as credentials_router
from backend.app.workflows.telegram_router import telegram_router
from backend.app.workflows.teams_router import teams_router
from backend.app.voice.router import voice_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    setup_logging()
    try:
        logger.info("Initializing platform database...")
        await init_db()
        logger.info("Platform database initialized successfully.")
        if settings.TENANT_DB_AUTO_CREATE:
            logger.info("Initializing tenant metadata database...")
            await init_tenant_db()
            logger.info("Tenant metadata database initialized successfully.")
    except Exception as e:
        logger.warning(f"ML_Pipeline database initialization warning (DB may not be ready yet): {e}")

    # Start automated background Cron Scheduler daemon
    import asyncio
    from backend.app.workflows.scheduler import workflow_scheduler
    scheduler_task = asyncio.create_task(workflow_scheduler.start())
    logger.info("Workflow Cron Scheduler background daemon started.")

    yield
    # Shutdown
    try:
        workflow_scheduler.stop()
        scheduler_task.cancel()
    except Exception:
        pass
    logger.info("Platform shutting down.")


app = FastAPI(
    title=settings.PROJECT_NAME,
    description="Enterprise Visual AI/ML Pipeline Orchestration Engine (Dataiku / n8n / Boomi inspired)",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url=f"{settings.API_V1_STR}/openapi.json",
    lifespan=lifespan,
    swagger_ui_parameters={"persistAuthorization": True, "withCredentials": True},
)

# CORS configuration for future frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    # Lets the browser read paging totals (e.g. GET /datasets/?search=...&limit=20).
    expose_headers=["X-Total-Count", "X-Truncated"],
)


def _custom_openapi():
    """Injects the global SessionAuth security scheme so Swagger's Authorize button
    auto-sends 'X-Session-Id: <sid>' on every protected endpoint."""
    if app.openapi_schema:
        return app.openapi_schema
    from fastapi.openapi.utils import get_openapi
    schema = get_openapi(
        title=app.title,
        version=app.version,
        description=app.description,
        routes=app.routes,
    )
    schema.setdefault("components", {})["securitySchemes"] = {
        "SessionAuth": {
            "type": "apiKey",
            "in": "header",
            "name": "X-Session-Id",
            "description": "Session ID (sid cookie value). Automatically sent with requests.",
        }
    }
    schema["security"] = [{"SessionAuth": []}]

    # Ensure all endpoints in Swagger UI bind to SessionAuth so the header is always sent
    for path_item in schema.get("paths", {}).values():
        for op in path_item.values():
            if isinstance(op, dict):
                op["security"] = [{"SessionAuth": []}]

    app.openapi_schema = schema
    return schema


app.openapi = _custom_openapi  # type: ignore[method-assign]

# Global Exception Handler
@app.exception_handler(PlatformException)
async def platform_exception_handler(request: Request, exc: PlatformException):
    status_code = status.HTTP_400_BAD_REQUEST
    if exc.code == "NOT_FOUND":
        status_code = status.HTTP_404_NOT_FOUND
    elif exc.code == "VALIDATION_ERROR":
        status_code = status.HTTP_422_UNPROCESSABLE_ENTITY
    elif exc.code == "STORAGE_ERROR":
        status_code = status.HTTP_502_BAD_GATEWAY

    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "code": exc.code,
                "message": exc.message,
                "details": exc.details
            }
        }
    )


# Health check endpoint
@app.get("/health", tags=["System"])
async def health_check():
    return {
        "status": "healthy",
        "environment": settings.ENVIRONMENT,
        "version": "1.0.0"
    }


# Include sub-routers
app.include_router(datasets_router, prefix=settings.API_V1_STR)
app.include_router(recipes_router, prefix=settings.API_V1_STR)
app.include_router(workflows_router, prefix=settings.API_V1_STR)
app.include_router(workflows_ws_router, prefix=settings.API_V1_STR)
app.include_router(recommendation_router, prefix=settings.API_V1_STR)
app.include_router(agent_recommendation_router, prefix=settings.API_V1_STR)
app.include_router(templates_router, prefix=settings.API_V1_STR)
app.include_router(auth_router, prefix=settings.API_V1_STR)
app.include_router(tenant_data_router, prefix=settings.API_V1_STR)
app.include_router(credentials_router, prefix=settings.API_V1_STR)
app.include_router(telegram_router, prefix=settings.API_V1_STR)
app.include_router(teams_router, prefix=settings.API_V1_STR)
app.include_router(voice_router, prefix=settings.API_V1_STR)
app.include_router(endpoint_router)
app.include_router(endpoint_router, prefix=settings.API_V1_STR)

# Mount static files directory for official recipe icons & UI assets
static_dir = os.path.join(ROOT_DIR, "backend", "app", "static")
if os.path.exists(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")
