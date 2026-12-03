"""
Running a workflow is not saving it:
  A. storing a run result does not change the workflow's updated_at;
  B. a run of a canvas with unsaved changes is shown but not stored (no history, last execution kept);
  C. every sub-process is offered in Add Workflow, also one changed and saved after its last run.
"""
import uuid
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
import pytest_asyncio
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker

import backend.app.infrastructure.database.tenant_guard  # noqa: F401  (registers the tenant filter)
import backend.app.recipes  # noqa: F401  registers every recipe
from backend.app.core.tenant_context import set_current_tenant_id
from backend.app.engine.dag.graph import WorkflowGraph
from backend.app.infrastructure.database.session import Base
from backend.app.workflows import router as wf_router
from backend.app.workflows.models import Workflow, WorkflowExecution
from backend.app.workflows.sub_workflows import RAN_SAVED_KEY, logic_fingerprint

OLD = datetime(2026, 1, 1, tzinfo=timezone.utc)
SORT_CFG = {"columns": ["amount"], "ascending": True}

SAVED_NODES = [
    {"id": "in", "recipe_id": "workflow_start", "label": "Workflow Inputs", "position": {"x": 1, "y": 1},
     "config": {"input_name": "orders", "description": "orders table"}},
    {"id": "sort", "recipe_id": "sort", "label": "Sort", "position": {"x": 2, "y": 2}, "config": dict(SORT_CFG)},
    {"id": "out", "recipe_id": "workflow_end", "label": "Workflow Output", "position": {"x": 3, "y": 3}, "config": {}},
]
EDGES = [{"source": "in", "target": "sort"}, {"source": "sort", "target": "out"}]


def _canvas(sort_cfg=None, description="orders table"):
    """What the browser sends on Run: other positions, flat node_configs, settings in node_configs."""
    return WorkflowGraph(
        nodes=[{"id": n["id"], "data": {"recipe_id": n["recipe_id"], "label": n["label"]},
                "position": {"x": 99, "y": 99}} for n in SAVED_NODES],
        edges=[{"source": e["source"], "target": e["target"]} for e in EDGES],
        node_configs={"in": {"input_name": "orders", "description": description},
                      "sort": dict(sort_cfg or SORT_CFG), "out": {}},
    )


def _result():
    return SimpleNamespace(execution_id=str(uuid.uuid4()), status="SUCCESS", total_duration_ms=5.0,
                           final_metrics={}, anomaly_summary=None, forecasting_summary=None,
                           governance_summary=None, node_results=[], logs=[], step_snapshots={})


@pytest_asyncio.fixture
async def db():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)()
    set_current_tenant_id(1)
    yield session
    await session.close()
    await engine.dispose()
    set_current_tenant_id(None)


async def _add(db, **extra):
    wf = Workflow(id=str(uuid.uuid4()), name="Orders sub-process", is_active=True, is_sub_workflow=True,
                  nodes=SAVED_NODES, edges=EDGES, node_configs={}, updated_at=OLD, **extra)
    db.add(wf)
    await db.commit()
    return wf.id


async def _wf(db, wf_id):
    db.expire_all()
    return (await db.execute(select(Workflow).where(Workflow.id == wf_id))).scalar_one()


async def _eligible(db):
    page = await wf_router.list_workflows(
        include_deleted=False, sub_workflow_eligible=True, limit=50, skip=0, offset=None, page=None,
        filters=None, search=None, status=None, filter=None, db=db)
    return [w.id for w in page.data]


async def _run(db, wf_id, graph, stored=True):
    fp = wf_router._run_fingerprint(graph)          # taken before preloading, like the endpoints
    result = _result()
    assert await wf_router._persist_execution(db, graph, result, wf_id, fp) is stored
    return result


async def _history(db, wf_id):
    return (await db.execute(select(WorkflowExecution).where(WorkflowExecution.workflow_id == wf_id))).scalars().all()


def _same_time(a, b):
    return a.replace(tzinfo=None) == b.replace(tzinfo=None)


@pytest.mark.asyncio
async def test_a_run_keeps_updated_at_and_is_still_recorded(db):
    wf_id = await _add(db)
    await _run(db, wf_id, _canvas())
    wf = await _wf(db, wf_id)
    assert _same_time(wf.updated_at, OLD)                              # A: not shown as edited
    assert wf.last_execution["status"] == "SUCCESS" and wf.last_execution[RAN_SAVED_KEY] is True
    assert len(await _history(db, wf_id)) == 1


@pytest.mark.asyncio
async def test_run_with_unsaved_changes_is_shown_but_not_stored(db):
    wf_id = await _add(db)
    saved_run = await _run(db, wf_id, _canvas())
    unsaved = await _run(db, wf_id, _canvas(sort_cfg={"columns": ["amount"], "ascending": False}), stored=False)
    assert wf_router.UNSAVED_RUN_NOTE in unsaved.logs                 # the canvas is told why
    wf = await _wf(db, wf_id)
    assert wf.nodes == SAVED_NODES and _same_time(wf.updated_at, OLD)
    assert wf.last_execution["execution_id"] == saved_run.execution_id  # still the saved workflow's run
    assert [r.id for r in await _history(db, wf_id)] == [saved_run.execution_id]
    assert wf_id in await _eligible(db)


@pytest.mark.asyncio
async def test_run_of_the_saved_steps_is_stored_even_with_moved_nodes_and_other_notes(db):
    wf_id = await _add(db)
    await _run(db, wf_id, _canvas(description="new note, not saved"))
    assert (await _wf(db, wf_id)).last_execution[RAN_SAVED_KEY] is True
    assert wf_id in await _eligible(db)


@pytest.mark.asyncio
async def test_saving_a_change_after_the_run_keeps_it_offered(db):
    wf_id = await _add(db)
    await _run(db, wf_id, _canvas())
    wf = await _wf(db, wf_id)
    wf.edges = EDGES + [{"source": "in", "target": "out"}]
    await db.commit()
    await wf_router._after_workflow_saved(db, wf)
    assert (await _wf(db, wf_id)).last_execution[RAN_SAVED_KEY] is False
    assert wf_id in await _eligible(db)


@pytest.mark.asyncio
async def test_runs_from_before_the_check_stay_eligible(db):
    wf_id = await _add(db, last_execution={"execution_id": "old", "status": "SUCCESS"})
    assert wf_id in await _eligible(db)


@pytest.mark.asyncio
async def test_a_save_that_sends_back_the_last_run_keeps_the_check(db):
    wf_id = await _add(db)
    await _run(db, wf_id, _canvas())
    wf = await _wf(db, wf_id)
    wf.edges = EDGES + [{"source": "in", "target": "out"}]           # changed and saved after the run
    await db.commit()
    await wf_router._after_workflow_saved(db, wf)
    current = (await _wf(db, wf_id)).last_execution
    sent_back = {k: v for k, v in current.items() if k not in ("definition_fingerprint", RAN_SAVED_KEY)}
    kept = wf_router._keep_run_fingerprint(sent_back, current)
    assert kept[RAN_SAVED_KEY] is False and kept["definition_fingerprint"] == current["definition_fingerprint"]
    other_run = dict(sent_back, execution_id="another")
    assert wf_router._keep_run_fingerprint(other_run, current) == other_run


def test_fingerprint_ignores_secrets_runtime_keys_and_nested_or_flat_settings():
    nested = {"sort": {"recipe_id": "sort", "label": "Sort", "config": dict(SORT_CFG, password="enc:abc")}}
    flat = {"sort": dict(SORT_CFG, password="••••••••", __sub_workflow_definition="x")}
    nodes = [{"id": "sort", "recipe_id": "sort"}]
    assert logic_fingerprint(nodes, [], nested) == logic_fingerprint(nodes, [], flat)
    assert logic_fingerprint(nodes, [], flat) != logic_fingerprint(nodes, [], {"sort": {"columns": ["id"]}})
