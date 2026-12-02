"""
Run is not Save: clicking Run (/execute, /async-execute, /{id}/execute with the canvas) shows the
result but stores nothing; the next Save stores the canvas and that run as the next "Run #N".
auto_save=true, a run of the saved workflow without a canvas, and scheduled / Telegram runs are stored.
"""
import uuid

import pytest
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker

import backend.app.infrastructure.database.tenant_guard  # noqa: F401  (registers the tenant filter)
import backend.app.recipes  # noqa: F401  registers every recipe
from backend.app.core.security import TokenData, get_current_user
from backend.app.core.tenant_context import set_current_tenant_id
from backend.app.infrastructure.database.session import Base, get_db
from backend.app.workflows import router as wf_router
from backend.app.workflows.models import Workflow, WorkflowExecution
from backend.app.workflows.sub_workflows import RAN_SAVED_KEY, RUN_FINGERPRINT_KEY

NODES = [{"id": "in", "recipe_id": "workflow_start", "label": "Workflow Inputs", "position": {"x": 1, "y": 1}},
         {"id": "out", "recipe_id": "workflow_end", "label": "Workflow Output", "position": {"x": 2, "y": 1}}]
EDGES = [{"source": "in", "target": "out"}]
CONFIGS = {"in": {"input_name": "orders", "mock_record_count": 3}, "out": {}}


@pytest_asyncio.fixture
async def env():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    Session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async def _db():
        async with Session() as s:
            yield s

    async def _user():
        set_current_tenant_id(1)
        return TokenData("u1", 1, ["Tenant Admin"], ["*"])

    app = FastAPI()
    app.include_router(wf_router.router, prefix="/api/v1")
    app.dependency_overrides[get_db] = _db
    app.dependency_overrides[get_current_user] = _user
    set_current_tenant_id(1)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        wf_id = str(uuid.uuid4())
        resp = await client.post("/api/v1/workflows/", json={
            "id": wf_id, "name": f"Run vs save {wf_id[:6]}", "nodes": NODES, "edges": EDGES, "node_configs": CONFIGS})
        assert resp.status_code in (200, 201), resp.text
        yield client, Session, wf_id
    await engine.dispose()
    set_current_tenant_id(None)


async def _state(Session, wf_id):
    async with Session() as s:
        wf = (await s.execute(select(Workflow).where(Workflow.id == wf_id))).scalar_one()
        runs = (await s.execute(select(WorkflowExecution).where(WorkflowExecution.workflow_id == wf_id)
                                .order_by(WorkflowExecution.version_number))).scalars().all()
        return wf, [r.id for r in runs]


def _graph(**extra):
    return {"nodes": NODES, "edges": EDGES, "node_configs": CONFIGS, **extra}


@pytest.mark.asyncio
async def test_run_stores_nothing_and_save_stores_the_run(env):
    client, Session, wf_id = env

    run = await client.post(f"/api/v1/workflows/execute?workflow_id={wf_id}", json=_graph())
    assert run.status_code == 200, run.text
    assert run.json()["status"] == "SUCCESS"
    assert wf_router.NOT_STORED_RUN_NOTE in run.json()["logs"]
    wf, runs = await _state(Session, wf_id)
    assert runs == [] and not (wf.last_execution or {}).get("execution_id")

    run2 = await client.post(f"/api/v1/workflows/async-execute?workflow_id={wf_id}", json=_graph())
    assert run2.status_code == 200, run2.text
    run2_id = run2.json()["execution_id"]
    assert wf_router.NOT_STORED_RUN_NOTE in run2.json()["logs"]
    progress = (await client.get(f"/api/v1/workflows/jobs/{run2_id}/logs")).json()
    assert progress["done"] is True and progress["saved_to_history"] is False
    assert (await _state(Session, wf_id))[1] == []

    # Save: the canvas and its latest run are stored as Run #1
    saved = await client.put(f"/api/v1/workflows/{wf_id}", json=_graph(name="Run vs save"))
    assert saved.status_code == 200, saved.text
    wf, runs = await _state(Session, wf_id)
    assert runs == [run2_id]
    assert wf.last_execution["execution_id"] == run2_id
    assert wf.last_execution[RUN_FINGERPRINT_KEY] and wf.last_execution[RAN_SAVED_KEY] is True
    assert wf_router.NOT_STORED_RUN_NOTE not in (wf.last_execution.get("execution_logs") or [])
    listed = await client.get("/api/v1/workflows/", params={"sub_workflow_eligible": "true"})
    assert wf_id in [w["id"] for w in listed.json()["data"]]

    # Saving again without a new run adds nothing
    await client.put(f"/api/v1/workflows/{wf_id}", json=_graph(name="Run vs save"))
    assert (await _state(Session, wf_id))[1] == [run2_id]


@pytest.mark.asyncio
async def test_run_then_change_then_save_is_stored_but_not_offered_as_sub_workflow(env):
    client, Session, wf_id = env
    await client.post(f"/api/v1/workflows/execute?workflow_id={wf_id}", json=_graph())
    changed = {"in": {"input_name": "customers", "mock_record_count": 3}, "out": {}}
    await client.put(f"/api/v1/workflows/{wf_id}", json=_graph(node_configs=changed))
    wf, runs = await _state(Session, wf_id)
    assert len(runs) == 1 and wf.last_execution[RAN_SAVED_KEY] is False
    listed = await client.get("/api/v1/workflows/", params={"sub_workflow_eligible": "true"})
    assert wf_id not in [w["id"] for w in listed.json()["data"]]


@pytest.mark.asyncio
async def test_auto_save_and_saved_workflow_runs_are_stored(env):
    client, Session, wf_id = env
    r = await client.post(f"/api/v1/workflows/execute?workflow_id={wf_id}&auto_save=true", json=_graph())
    assert wf_router.NOT_STORED_RUN_NOTE not in r.json()["logs"]
    assert (await _state(Session, wf_id))[1] == [r.json()["execution_id"]]

    by_id = await client.post(f"/api/v1/workflows/{wf_id}/execute")           # no canvas: the saved workflow
    assert by_id.status_code == 200, by_id.text
    assert len((await _state(Session, wf_id))[1]) == 2

    canvas = await client.post(f"/api/v1/workflows/{wf_id}/execute", json=_graph())
    assert wf_router.NOT_STORED_RUN_NOTE in canvas.json()["logs"]
    assert len((await _state(Session, wf_id))[1]) == 2
