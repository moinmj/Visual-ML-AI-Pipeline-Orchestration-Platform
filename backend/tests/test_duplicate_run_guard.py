"""One run per saved workflow: a second start while a run is in progress gets 409 with the running
job (to follow instead), for canvas runs (/execute, /async-execute, WebSocket) and cron ticks;
chat triggers (Telegram, Teams) and allow_parallel=true still run in parallel."""
import asyncio
import threading
import uuid
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pytest
from httpx import ASGITransport, AsyncClient

from backend.app.core.security import TokenData, get_current_user
from backend.app.core.tenant_context import get_current_tenant_id, set_current_tenant_id
from backend.app.engine.dag.graph import WorkflowGraph, WorkflowNode
from backend.app.engine.execution.executor import DAGExecutor
from backend.app.engine.execution.job_manager import DuplicateRunError, job_manager
from backend.app.main import app

ROLES = ["Tenant Admin", "Data Scientist", "ML Engineer"]
REAL_EXECUTE = DAGExecutor.execute_workflow


def _graph():
    return WorkflowGraph(nodes=[WorkflowNode(id="n1", recipe_id="manual_data_entry", config={"data": [{"a": 1}, {"a": 2}]})], edges=[])


class Gate:
    """Holds runs inside DAGExecutor until released, so 'still running' is deterministic."""

    def __init__(self):
        self.go = threading.Event()
        self.started = threading.Event()

    def __call__(self, *a, **kw):
        self.started.set()
        assert self.go.wait(10), "gate never opened"
        return REAL_EXECUTE(*a, **kw)


@pytest.fixture
def gate():
    g = Gate()
    with patch.object(DAGExecutor, "execute_workflow", side_effect=g):
        yield g
        g.go.set()


@pytest.fixture(autouse=True)
def _tenant():
    saved = get_current_tenant_id()
    set_current_tenant_id(7)
    yield
    set_current_tenant_id(saved)


def _wait(job_id):
    f = job_manager.job_futures.get(job_id)
    if f is not None:
        f.result(timeout=20)


# ── job manager ─────────────────────────────────────────────────────────────────────────
def test_second_run_of_the_same_workflow_is_refused_with_the_running_job(gate):
    wf = f"wf_{uuid.uuid4().hex[:8]}"
    first = job_manager.submit_job(workflow=_graph(), workflow_id=wf, trigger_type="api_async")
    assert gate.started.wait(5)
    with pytest.raises(DuplicateRunError) as e:
        job_manager.submit_job(workflow=_graph(), workflow_id=wf, job_id="second_try_123")
    d = e.value.detail()
    assert d["code"] == "already_running" and d["active_job_id"] == first and d["workflow_id"] == wf
    assert d["status"] == "RUNNING" and d["trigger_type"] == "api_async" and d["started_at"]
    assert d["logs_url"] == f"/api/v1/workflows/jobs/{first}/logs" and d["stream_url"].endswith("/stream")
    assert isinstance(e.value, ValueError)                       # old callers' except ValueError still apply
    assert job_manager.get_job("second_try_123") is None         # nothing was registered for the refused run
    assert job_manager.active_run(wf)["run_id"] == first
    gate.go.set()
    _wait(first)
    assert job_manager.active_run(wf) is None                    # released when the run ended
    assert (7, wf) not in job_manager.active_runs                # and removed, not just stale
    again = job_manager.submit_job(workflow=_graph(), workflow_id=wf)
    _wait(again)
    assert job_manager.get_job(again)["status"] == "SUCCESS"


def test_parallel_runs_that_are_allowed(gate):
    wf = f"wf_{uuid.uuid4().hex[:8]}"
    first = job_manager.submit_job(workflow=_graph(), workflow_id=wf)
    chat = job_manager.submit_job(workflow=_graph(), workflow_id=wf, allow_parallel=True, trigger_type="telegram")
    other_wf = job_manager.submit_job(workflow=_graph(), workflow_id=wf + "_other")
    unsaved = [job_manager.submit_job(workflow=_graph()) for _ in range(2)]       # no workflow id: never guarded
    set_current_tenant_id(8)
    other_tenant = job_manager.submit_job(workflow=_graph(), workflow_id=wf)
    assert job_manager.active_run(wf)["run_id"] == other_tenant
    set_current_tenant_id(7)
    assert job_manager.active_run(wf)["run_id"] == first           # a parallel run never takes the claim
    gate.go.set()
    for j in [first, chat, other_wf, *unsaved]:
        _wait(j)
    set_current_tenant_id(8)
    _wait(other_tenant)
    assert job_manager.active_run(wf) is None
    set_current_tenant_id(7)
    assert job_manager.active_run(wf) is None


def test_a_crashed_run_releases_the_workflow():
    wf = f"wf_{uuid.uuid4().hex[:8]}"
    with patch.object(DAGExecutor, "execute_workflow", side_effect=RuntimeError("boom")):
        j = job_manager.submit_job(workflow=_graph(), workflow_id=wf)
        _wait(j)
    assert job_manager.get_job(j)["status"] == "FAILED" and job_manager.active_run(wf) is None
    assert (7, wf) not in job_manager.active_runs
    _wait(job_manager.submit_job(workflow=_graph(), workflow_id=wf))


def test_a_finished_run_that_still_holds_the_claim_does_not_block():
    wf = f"wf_{uuid.uuid4().hex[:8]}"
    j = job_manager.submit_job(workflow=_graph(), workflow_id=wf)
    _wait(j)
    job_manager.active_runs[(7, wf)] = {"run_id": j, "trigger_type": "x", "sync": False,
                                        "started_at": datetime.now(timezone.utc).isoformat()}   # left behind
    _wait(job_manager.submit_job(workflow=_graph(), workflow_id=wf))


def test_a_refused_dispatch_frees_the_claim():
    wf = f"wf_{uuid.uuid4().hex[:8]}"
    with patch.object(job_manager.executor_pool, "submit", side_effect=RuntimeError("pool closed")):
        with pytest.raises(RuntimeError):
            job_manager.submit_job(workflow=_graph(), workflow_id=wf, job_id="dispatch_fail_1")
    assert job_manager.active_run(wf) is None and job_manager.get_job("dispatch_fail_1") is None
    assert (7, wf) not in job_manager.active_runs


def test_sync_claims_conflict_expire_and_release_only_by_holder(monkeypatch):
    wf = f"wf_{uuid.uuid4().hex[:8]}"
    job_manager.claim_run(wf, "sync_1", trigger_type="sync_execute", sync=True)
    with pytest.raises(DuplicateRunError) as e:
        job_manager.claim_run(wf, "sync_2", sync=True)
    assert e.value.detail()["active_job_id"] == "sync_1" and e.value.detail()["logs_url"] is None   # sync: nothing to poll
    job_manager.claim_run(wf, "sync_1", sync=True)                 # the holder may claim again
    job_manager.release_run(wf, "sync_2")                          # not the holder: no effect
    assert job_manager.active_run(wf)["run_id"] == "sync_1"
    monkeypatch.setattr(job_manager, "SYNC_CLAIM_TTL_SECONDS", 0)   # a claim never released goes stale
    assert job_manager.active_run(wf) is None
    job_manager.claim_run(wf, "sync_3", sync=True)
    monkeypatch.undo()
    job_manager.release_run(wf, "sync_3")
    assert job_manager.active_run(wf) is None
    job_manager.claim_run(None, "x")                                # no workflow: nothing to guard
    assert job_manager.active_run(None) is None
    old = (datetime.now(timezone.utc) - timedelta(hours=7)).isoformat()
    job_manager.active_runs[(7, wf)] = {"run_id": "old", "trigger_type": "x", "sync": True, "started_at": old}
    job_manager.claim_run(wf, "fresh", sync=True)                  # default TTL (6h) passed
    job_manager.release_run(wf, "fresh")


# ── API ─────────────────────────────────────────────────────────────────────────────────
@pytest.fixture
def as_tenant_7():
    saved = app.dependency_overrides.get(get_current_user)
    app.dependency_overrides[get_current_user] = lambda: TokenData("user-t7", 7, ROLES, ["*"])
    yield
    if saved is not None:
        app.dependency_overrides[get_current_user] = saved
    else:
        app.dependency_overrides.pop(get_current_user, None)


BODY = {"name": "Dup guard", "nodes": [{"id": "n1", "recipe_id": "manual_data_entry", "config": {"data": [{"a": 1}]}}], "edges": []}


@pytest.mark.asyncio
async def test_api_second_start_gets_409_with_the_job_to_follow(gate, as_tenant_7):
    from backend.app.infrastructure.database.session import init_db
    await init_db()
    wf = f"wf_api_{uuid.uuid4().hex[:8]}"
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        r1 = await c.post(f"/api/v1/workflows/async-execute?wait=false&workflow_id={wf}", json=BODY)
        assert r1.status_code == 200, r1.text
        job = r1.json()["job_id"]
        assert await asyncio.to_thread(gate.started.wait, 5)

        r2 = await c.post(f"/api/v1/workflows/async-execute?wait=false&workflow_id={wf}&execution_id=dup_exec_0001", json=BODY)
        assert r2.status_code == 409
        d = r2.json()["detail"]
        assert d["code"] == "already_running" and d["active_job_id"] == job and d["logs_url"].endswith(f"{job}/logs")
        assert job_manager.get_job("dup_exec_0001") is None          # the frontend's reserved id was released

        r3 = await c.post(f"/api/v1/workflows/execute?workflow_id={wf}", json=BODY)
        assert r3.status_code == 409 and r3.json()["detail"]["active_job_id"] == job

        r4 = await c.post(f"/api/v1/workflows/async-execute?wait=false&workflow_id={wf}&allow_parallel=true", json=BODY)
        assert r4.status_code == 200 and r4.json()["job_id"] != job
        assert (await c.get(f"/api/v1/workflows/jobs/{job}/logs")).json()["done"] is False

        gate.go.set()
        for j in (job, r4.json()["job_id"]):
            await asyncio.to_thread(_wait, j)
        r5 = await c.post(f"/api/v1/workflows/async-execute?wait=false&workflow_id={wf}", json=BODY)
        assert r5.status_code == 200
        await asyncio.to_thread(_wait, r5.json()["job_id"])


@pytest.mark.asyncio
async def test_api_sync_execute_holds_the_workflow_while_it_runs(as_tenant_7):
    """/execute runs inside the request: the claim is held during the run and freed after,
    also when the run raises."""
    from backend.app.infrastructure.database.session import init_db
    await init_db()
    wf = f"wf_sync_{uuid.uuid4().hex[:8]}"
    seen = {}

    def spy(*a, **kw):
        seen["active"] = job_manager.active_run(wf)
        return REAL_EXECUTE(*a, **kw)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        with patch.object(DAGExecutor, "execute_workflow", side_effect=spy):
            r = await c.post(f"/api/v1/workflows/execute?workflow_id={wf}", json=BODY)
        assert r.status_code == 200, r.text
        assert seen["active"]["trigger_type"] == "sync_execute" and seen["active"]["sync"] is True
        assert job_manager.active_run(wf) is None
        with patch.object(DAGExecutor, "execute_workflow", side_effect=RuntimeError("engine down")):
            with pytest.raises(RuntimeError):
                await c.post(f"/api/v1/workflows/execute?workflow_id={wf}", json=BODY)
        assert job_manager.active_run(wf) is None
        with patch.object(DAGExecutor, "execute_workflow", side_effect=spy):
            r = await c.post(f"/api/v1/workflows/execute?workflow_id={wf}&allow_parallel=true", json=BODY)
        assert r.status_code == 200 and seen["active"] is None      # allow_parallel: no claim taken


@pytest.mark.asyncio
async def test_websocket_path_passes_allow_parallel_explicitly():
    """The WebSocket handler calls submit_async_workflow directly: a missing argument would be the
    Query() default object (truthy), silently allowing parallel runs."""
    import inspect
    from backend.app.workflows import router as r
    src = inspect.getsource(r.execute_workflow_ws)
    assert 'allow_parallel=bool(opts.get("allow_parallel", False))' in src
    seen = {}

    def fake_submit(**kw):
        seen.update(kw)
        raise DuplicateRunError("wf_x", {"run_id": "j1", "trigger_type": "api_async", "started_at": "t"})

    with patch.object(job_manager, "submit_job", side_effect=fake_submit):
        from fastapi import HTTPException
        from backend.app.infrastructure.database.session import AsyncSessionLocal, init_db
        await init_db()
        async with AsyncSessionLocal() as db:
            with pytest.raises(HTTPException) as e:
                await r.submit_async_workflow(workflow=_graph(), workflow_id="wf_x", wait=False, request=None, db=db,
                                              include_node_outputs=False, auto_save=False, workflow_name=None,
                                              resume_from=None, execution_id=None, allow_parallel=r.Query(False))
    assert seen["allow_parallel"] is False and e.value.status_code == 409 and e.value.detail["active_job_id"] == "j1"


# ── cron and chat triggers ──────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_cron_tick_is_skipped_while_the_workflow_runs(as_tenant_7):
    from backend.app.infrastructure.database.session import init_db
    from backend.app.workflows import scheduler
    await init_db()
    wf = f"wf_cron_{uuid.uuid4().hex[:8]}"
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        r = await c.post("/api/v1/workflows/", json={"id": wf, "node_configs": {}, **BODY})
        assert r.status_code == 201, r.text
    sched = scheduler.WorkflowCronScheduler(check_interval_seconds=30)
    job_manager.claim_run(wf, "manual_run_1", trigger_type="api_async", sync=True)      # a run in progress
    logs = []
    with patch.object(scheduler.logger, "info", side_effect=lambda m, *a, **k: logs.append(m)), \
            patch.object(scheduler.logger, "error") as err, \
            patch.object(job_manager, "submit_job", wraps=job_manager.submit_job) as submit:
        await sched._execute_scheduled_workflow(wf, 7, "*/5 * * * *")
    assert not err.called                                                               # a skip, not a failure
    assert submit.call_count == 1 and any("Skipped" in m and "manual_run_1" in m for m in logs), logs
    assert job_manager.active_run(wf)["run_id"] == "manual_run_1"                          # untouched
    job_manager.release_run(wf, "manual_run_1")
    with patch.object(scheduler.logger, "info", side_effect=lambda m, *a, **k: logs.append(m)):
        await sched._execute_scheduled_workflow(wf, 7, "*/5 * * * *")                      # free: runs
    assert any("Completed scheduled execution" in m for m in logs), logs
    assert job_manager.active_run(wf) is None


def test_chat_triggers_run_in_parallel():
    import inspect
    from backend.app.workflows import teams_router, telegram_router
    for mod in (telegram_router, teams_router):
        src = inspect.getsource(mod)
        call = src[src.index("job_manager.submit_job("):]
        assert "allow_parallel=True" in call[:600], mod.__name__
