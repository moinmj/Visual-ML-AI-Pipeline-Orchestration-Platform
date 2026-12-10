import time
from datetime import datetime
from typing import Annotated, Any, Dict, List, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.core.security import TokenData, get_current_user
from backend.app.infrastructure.database.session import get_db
from backend.app.datasets.service import dataset_service
from backend.app.recommendation import agent_summary_store as summary_store
from backend.app.recommendation.agent_audit_log import audit
from backend.app.recommendation.agent_jobs import (
    AgentQueueFullError,
    agent_job_manager,
)
from backend.app.recommendation.agent_replay import (
    AgentReplayError,
    ReplayMode,
    replay_agent_plan,
)
from backend.app.recommendation.agent_workflow_format import with_frontend_workflow
from backend.app.recommendation.agent_service import (
    AgentCapacityError,
    AgentConfigurationError,
    AgentPlanningError,
    agent_provider_available,
    build_dataset_context,
    build_dataset_context_from_profile,
    create_agent_plan,
    public_detection,
)
from backend.app.recommendation.pipeline_families import (
    AUTO_DETECT,
    describe_families,
    known_target_metrics,
    normalize_target_score,
)
from backend.app.recommendation.problem_detector import detect_problem


router = APIRouter(
    prefix="/agent/pipelines",
    tags=["Recommendation Agent"],
    dependencies=[Depends(get_current_user)],
)
CurrentUser = Annotated[TokenData, Depends(get_current_user)]


ProblemType = Literal[
    "auto_detect",
    "classification",
    "regression",
    "time_series_forecasting",
    "clustering",
    "anomaly_detection",
    "survival_analysis",
    "recommendation",
    "market_basket",
    "graph_analysis",
    "dimensionality_reduction",
]

_COLUMN_ROLES_DESCRIPTION = (
    "Optional overrides for detected column roles, e.g. {\"date\": \"order_date\", "
    "\"user\": \"customer_id\", \"item\": \"sku\", \"duration\": \"tenure\", \"event\": \"churned\"}. "
    "Roles: date, group, duration, event, strata, user, item, rating, transaction, item_list, "
    "source_node, target_node, weight."
)


class AgentPlanRequest(BaseModel):
    dataset_id: str = Field(..., min_length=1)
    request: str = Field(..., min_length=3, max_length=4000)
    target_column: Optional[str] = None
    task_type: Optional[ProblemType] = Field(
        None,
        description="Problem type. Leave empty to let the agent detect it from the dataset.",
    )
    problem_type: Optional[ProblemType] = Field(None, description="Alias of task_type.")
    column_roles: Optional[Dict[str, Any]] = Field(None, description=_COLUMN_ROLES_DESCRIPTION)

    def resolved_problem_type(self) -> Optional[str]:
        """The chosen problem type, or None for "auto_detect" (the agent detects it)."""
        for value in (self.task_type, self.problem_type):
            if value and value != AUTO_DETECT:
                return value
        return None


class AgentRunRequest(AgentPlanRequest):
    max_attempts: int = Field(5, ge=1, le=5)
    explore_all_attempts: bool = Field(
        False,
        description="Run every attempt (no early stop) so all iterations can be compared.",
    )
    target_score: Optional[float] = Field(
        None,
        gt=0,
        description=(
            "Score the user wants, e.g. 0.80 (or 80 for a percentage). The run stops at the first "
            "attempt that reaches it. If max_attempts is used up without reaching it, the search "
            "continues up to the server's hard cap (default 5) and returns the closest attempt."
        ),
    )
    target_metric: Optional[str] = Field(
        None,
        description=(
            "Metric target_score applies to, e.g. accuracy, balanced_accuracy, f1_score, r2_score, "
            "rmse. Empty: accuracy for classification, the main metric of the problem type otherwise."
        ),
    )

    @model_validator(mode="after")
    def _check_target(self):
        if self.target_metric is not None:
            self.target_metric = self.target_metric.strip().lower() or None
        if self.target_metric and self.target_score is None:
            raise ValueError("target_metric needs target_score.")
        if self.target_metric and self.target_metric not in known_target_metrics():
            raise ValueError(
                f"Unknown target_metric '{self.target_metric}'. Use one of: "
                + ", ".join(known_target_metrics())
            )
        if self.target_metric and self.target_score is not None:
            normalize_target_score(self.target_metric, self.target_score)  # raises if out of range
        return self


class AgentDetectRequest(BaseModel):
    dataset_id: str = Field(..., min_length=1)
    request: str = Field("", max_length=4000)
    target_column: Optional[str] = None
    task_type: Optional[ProblemType] = None
    column_roles: Optional[Dict[str, Any]] = Field(None, description=_COLUMN_ROLES_DESCRIPTION)

    def resolved_problem_type(self) -> Optional[str]:
        return None if self.task_type == AUTO_DETECT else self.task_type


class AgentReplayRequest(BaseModel):
    # Swagger's "Try it out" fills optional strings with the text "string"; this example
    # keeps dataset_id out of the sample body so the saved dataset is used.
    model_config = ConfigDict(json_schema_extra={"examples": [{"mode": "auto"}]})

    dataset_id: Optional[str] = Field(
        None,
        min_length=1,
        description="Dataset to apply the saved pipeline to. Defaults to the dataset it was saved for.",
    )
    mode: ReplayMode = Field(
        "auto",
        description="auto: ask the LLM, verify, fall back to an exact rebuild; "
        "llm: LLM only (error if not exact); direct: rebuild without the LLM.",
    )


class AgentSummaryOut(BaseModel):
    id: int
    query: str
    summary: str
    dataset_id: Optional[str] = None
    source: Literal["plan", "run"]
    fingerprint: Optional[str] = None
    job_id: Optional[str] = None
    created_at: datetime


class AgentSummaryList(BaseModel):
    items: List[AgentSummaryOut]
    total: int
    limit: int
    offset: int


def _elapsed_ms(started: float) -> float:
    return round((time.monotonic() - started) * 1000, 2)


def _http_code_for(exc: AgentPlanningError) -> int:
    if isinstance(exc, AgentCapacityError):
        return status.HTTP_429_TOO_MANY_REQUESTS
    if isinstance(exc, AgentConfigurationError):
        return status.HTTP_503_SERVICE_UNAVAILABLE
    return status.HTTP_502_BAD_GATEWAY


async def _load_agent_dataset(dataset_id: str, db: AsyncSession, tenant_id: int):
    dataset = await dataset_service.get_dataset(db, dataset_id, tenant_id)
    try:
        from backend.app.infrastructure.storage.storage_manager import storage_manager

        dataframe = await run_in_threadpool(
            storage_manager.read_dataframe,
            dataset.storage_path,
            tenant_id,
        )
    except (OSError, ValueError, ImportError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Could not read the uploaded dataset: {exc}",
        ) from exc

    if not all(isinstance(column, str) for column in dataframe.columns):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="The agent planner requires dataset column names to be strings.",
        )
    if dataframe.empty or len(dataframe.columns) < 2:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Supervised planning requires a non-empty dataset with a target and at least one feature column.",
        )
    return dataframe


async def _load_dataset_context(dataset_id: str, db: AsyncSession, tenant_id: int) -> Dict[str, Any]:
    """Dataset profile for the planner: from the stored profile, else from the data itself."""
    dataset = await dataset_service.get_dataset(db, dataset_id, tenant_id)
    dataset_context = await run_in_threadpool(
        build_dataset_context_from_profile,
        dataset.profile or {},
    )
    if not dataset_context["columns"]:
        dataframe = await _load_agent_dataset(dataset_id, db, tenant_id)
        dataset_context = await run_in_threadpool(build_dataset_context, dataframe)
    if not all(isinstance(column, str) for column in dataset_context["columns"]):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="The agent planner requires dataset column names to be strings.",
        )
    return dataset_context


@router.get("/problem-types", response_model=List[Dict[str, Any]])
async def list_problem_types():
    """Every problem family the agent can plan for, with the recipes it may use for each."""
    return await run_in_threadpool(describe_families)


@router.post("/detect", response_model=Dict[str, Any])
async def detect_problem_type(
    payload: AgentDetectRequest,
    user: CurrentUser,
    db: AsyncSession = Depends(get_db),
):
    """Detect the problem type, target, column roles and dataset traits. No LLM call."""
    dataframe = await _load_agent_dataset(payload.dataset_id, db, user.tenant_id)
    try:
        detection = await run_in_threadpool(
            lambda: detect_problem(
                dataframe=dataframe,
                user_request=payload.request,
                requested_target=payload.target_column,
                requested_problem_type=payload.resolved_problem_type(),
                column_role_overrides=payload.column_roles,
            )
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    return detection


@router.post("/plan", response_model=Dict[str, Any])
async def plan_pipeline_with_agent(
    payload: AgentPlanRequest,
    user: CurrentUser,
    db: AsyncSession = Depends(get_db),
):
    """Create a reviewable supervised workflow using registered recipes."""
    started = time.monotonic()
    audit(
        "plan_requested",
        query=payload.request,
        dataset_id=payload.dataset_id,
        target_column=payload.target_column,
        task_type=payload.resolved_problem_type(),
    )
    dataset_context = await _load_dataset_context(payload.dataset_id, db, user.tenant_id)
    # The problem detector reads the data itself (aggregates only leave the server).
    dataframe = await _load_agent_dataset(payload.dataset_id, db, user.tenant_id)
    if payload.target_column and payload.target_column not in dataset_context["columns"]:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Target column '{payload.target_column}' is not present in the dataset profile.",
        )

    try:
        plan = await create_agent_plan(
            dataset_id=payload.dataset_id,
            dataset_context=dataset_context,
            user_request=payload.request,
            requested_target=payload.target_column,
            requested_task_type=payload.resolved_problem_type(),
            dataframe=dataframe,
            column_roles=payload.column_roles,
        )
    except AgentPlanningError as exc:
        code = _http_code_for(exc)
        audit("plan_failed", error=str(exc), http_status=code, duration_ms=_elapsed_ms(started))
        raise HTTPException(status_code=code, detail=str(exc)) from exc
    except Exception as exc:
        audit(
            "plan_failed",
            error=str(exc),
            error_type=type(exc).__name__,
            http_status=500,
            duration_ms=_elapsed_ms(started),
        )
        raise

    plan = with_frontend_workflow(plan)  # nodes / edges / node_configs like the frontend's workbooks
    plan["summary_id"] = await summary_store.save_agent_summary(
        tenant_id=user.tenant_id,
        user_id=str(user.sub),
        query=payload.request,
        result=plan,
        dataset_id=payload.dataset_id,
        source="plan",
    )
    audit(
        "plan_completed",
        status=plan.get("status"),
        summary_id=plan["summary_id"],
        duration_ms=_elapsed_ms(started),
        result=plan,
    )
    return plan


@router.post("/run", response_model=Dict[str, Any], status_code=status.HTTP_202_ACCEPTED)
async def run_pipeline_with_agent(
    payload: AgentRunRequest,
    user: CurrentUser,
    db: AsyncSession = Depends(get_db),
):
    """Queue an autonomous supervised-model search and return without waiting for training."""
    if not agent_provider_available():
        audit("run_rejected", reason="no_provider", query=payload.request, dataset_id=payload.dataset_id)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="No recommendation-agent provider is configured. Set OPENAI_API_KEY or GROQ_API_KEY.",
        )
    dataset = await dataset_service.get_dataset(db, payload.dataset_id, user.tenant_id)
    try:
        job_id = agent_job_manager.submit(
            dataset_id=payload.dataset_id,
            dataset_path=dataset.storage_path,
            user_request=payload.request,
            max_attempts=payload.max_attempts,
            requested_target=payload.target_column,
            requested_task_type=payload.resolved_problem_type(),
            tenant_id=user.tenant_id,
            user_id=user.sub,
            column_roles=payload.column_roles,
            explore_all_attempts=payload.explore_all_attempts,
            target_score=payload.target_score,
            target_metric=payload.target_metric,
        )
    except AgentQueueFullError as exc:
        audit("run_rejected", reason="queue_full", query=payload.request, dataset_id=payload.dataset_id)
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
            headers={"Retry-After": "5"},
        ) from exc

    audit(
        "run_queued",
        job_id=job_id,
        query=payload.request,
        dataset_id=payload.dataset_id,
        max_attempts=payload.max_attempts,
        target_column=payload.target_column,
        task_type=payload.resolved_problem_type(),
        explore_all_attempts=payload.explore_all_attempts,
        target_score=payload.target_score,
        target_metric=payload.target_metric,
    )
    return {
        "job_id": job_id,
        "status": "PENDING",
        "status_endpoint": f"/api/v1/agent/pipelines/jobs/{job_id}",
    }


@router.get("/jobs/{job_id}", response_model=Dict[str, Any])
async def get_agent_job(job_id: str, user: CurrentUser):
    """Get status and the result of an asynchronously running agent job."""
    job = agent_job_manager.get_job(job_id, tenant_id=user.tenant_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Agent job '{job_id}' was not found or has expired.",
        )
    return job


@router.get("/summaries", response_model=AgentSummaryList)
async def list_agent_summaries(
    user: CurrentUser,
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    source: Optional[Literal["plan", "run"]] = Query(None, description="Only plans or only runs"),
):
    """The signed-in user's saved queries and plan summaries, newest first."""
    try:
        items, total = await summary_store.list_agent_summaries(
            tenant_id=user.tenant_id,
            user_id=str(user.sub),
            limit=limit,
            offset=offset,
            source=source,
        )
    except summary_store.AgentSummaryStoreError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    return {"items": items, "total": total, "limit": limit, "offset": offset}


@router.get("/summaries/{summary_id}", response_model=AgentSummaryOut)
async def get_agent_summary(summary_id: int, user: CurrentUser):
    """One saved summary. Returns 404 for anything that is not the caller's own."""
    try:
        item = await summary_store.get_agent_summary(
            tenant_id=user.tenant_id,
            user_id=str(user.sub),
            summary_id=summary_id,
        )
    except summary_store.AgentSummaryStoreError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    if item is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Agent summary '{summary_id}' was not found.",
        )
    return item


@router.post("/summaries/{summary_id}/replay", response_model=Dict[str, Any])
async def replay_agent_summary(
    summary_id: int,
    payload: AgentReplayRequest,
    user: CurrentUser,
    db: AsyncSession = Depends(get_db),
):
    """Recreate the workflow from one of the caller's saved summaries (reviewable, not executed)."""
    started = time.monotonic()
    audit("replay_requested", summary_id=summary_id, mode=payload.mode, dataset_id=payload.dataset_id)
    try:
        item = await summary_store.get_agent_summary(
            tenant_id=user.tenant_id,
            user_id=str(user.sub),
            summary_id=summary_id,
        )
    except summary_store.AgentSummaryStoreError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    if item is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Agent summary '{summary_id}' was not found.",
        )

    dataset_id = payload.dataset_id or item["dataset_id"]
    if not dataset_id:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="This summary has no saved dataset; send dataset_id in the request body.",
        )
    dataset_context = await _load_dataset_context(dataset_id, db, user.tenant_id)

    try:
        result = await replay_agent_plan(
            summary_id=summary_id,
            summary_text=item["summary"],
            expected_fingerprint=item["fingerprint"],
            dataset_id=dataset_id,
            dataset_context=dataset_context,
            user_request=item["query"],
            mode=payload.mode,
        )
    except AgentReplayError as exc:
        code = status.HTTP_422_UNPROCESSABLE_ENTITY
        audit("replay_failed", summary_id=summary_id, error=str(exc), http_status=code, duration_ms=_elapsed_ms(started))
        raise HTTPException(status_code=code, detail=str(exc)) from exc
    except AgentPlanningError as exc:
        code = _http_code_for(exc)
        audit("replay_failed", summary_id=summary_id, error=str(exc), http_status=code, duration_ms=_elapsed_ms(started))
        raise HTTPException(status_code=code, detail=str(exc)) from exc

    result = with_frontend_workflow(result)
    audit(
        "replay_completed",
        summary_id=summary_id,
        mode_used=result["replay"]["mode_used"],
        verified=result["replay"]["verified"],
        fallback_reason=result["replay"]["fallback_reason"],
        duration_ms=_elapsed_ms(started),
        result=result,
    )
    return result