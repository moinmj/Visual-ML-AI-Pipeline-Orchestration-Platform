"""
Tenant isolation tests for in-memory recent execution cache, parquet disk fallbacks,
and NodeStepExecutor test session directories.
"""
import shutil
import uuid
from types import SimpleNamespace

import pandas as pd
import pytest
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker

import backend.app.infrastructure.database.tenant_guard  # noqa: F401
import backend.app.recipes  # noqa: F401
from backend.app.core.security import TokenData, get_current_user
from backend.app.core.tenant_context import get_current_tenant_id, set_current_tenant_id
from backend.app.engine.execution.step_executor import NodeStepExecutor
from backend.app.infrastructure.database.session import Base, get_db
from backend.app.infrastructure.storage.storage_manager import storage_manager
from backend.app.workflows import router as wf_router


@pytest_asyncio.fixture
async def isolated_app():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    Session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async def _db():
        async with Session() as s:
            yield s

    active_tenant = {"id": 1}

    async def _user():
        return TokenData(f"u-t{active_tenant['id']}", active_tenant["id"], ["Tenant Admin"], ["*"])

    app = FastAPI()
    app.include_router(wf_router.router, prefix="/api/v1")
    app.dependency_overrides[get_db] = _db
    app.dependency_overrides[get_current_user] = _user
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            yield client, active_tenant
    finally:
        set_current_tenant_id(None)
        await engine.dispose()


@pytest.mark.asyncio
async def test_recent_execution_cache_isolated_across_tenants(isolated_app):
    client, active_tenant = isolated_app
    exec_id = f"iso-recent-{uuid.uuid4().hex[:8]}"
    secret_df = pd.DataFrame([{"secret_col": "t1_only", "val": 100}])
    res_t1 = SimpleNamespace(
        execution_id=exec_id,
        node_results=[SimpleNamespace(node_id="src_1", status="SUCCESS")],
        node_outputs={"src_1": {"dataframe": secret_df, "right_port": secret_df}},
        step_snapshots={},
    )

    set_current_tenant_id(1)
    wf_router._cache_recent_execution_result(exec_id, res_t1)

    # Same tenant can read node data and session preview
    active_tenant["id"] = 1
    ok_data = await client.get(f"/api/v1/workflows/{exec_id}/nodes/src_1/data")
    assert ok_data.status_code == 200
    assert ok_data.json()["data"][0]["secret_col"] == "t1_only"

    # Different tenant cannot read cached data or preview, and cannot overwrite the cache slot
    active_tenant["id"] = 2
    bad_data = await client.get(f"/api/v1/workflows/{exec_id}/nodes/src_1/data")
    assert bad_data.status_code == 404

    set_current_tenant_id(2)
    poison = SimpleNamespace(
        execution_id=exec_id,
        node_results=[SimpleNamespace(node_id="src_1", status="SUCCESS")],
        node_outputs={"src_1": {"dataframe": pd.DataFrame([{"secret_col": "poison"}])}},
        step_snapshots={},
    )
    wf_router._cache_recent_execution_result(exec_id, poison)
    assert await wf_router._resolve_parent_execution_node_df(None, exec_id, "src_1", "right_port") is None

    # Tenant 1's entry remains intact
    set_current_tenant_id(1)
    intact = await wf_router._resolve_parent_execution_node_df(None, exec_id, "src_1", "right_port")
    assert intact is not None and intact["secret_col"].iloc[0] == "t1_only"


@pytest.mark.asyncio
async def test_sub_workflow_schema_cannot_read_other_tenants_execution(isolated_app):
    client, active_tenant = isolated_app
    sub_id = str(uuid.uuid4())
    exec_t1 = f"iso-sub-parent-{uuid.uuid4().hex[:8]}"

    # Tenant 1 caches parent execution
    set_current_tenant_id(1)
    wf_router._cache_recent_execution_result(
        exec_t1,
        SimpleNamespace(
            execution_id=exec_t1,
            node_results=[SimpleNamespace(node_id="src_orders", status="SUCCESS")],
            node_outputs={"src_orders": {"dataframe": pd.DataFrame([{"order_id": 1}])}},
            step_snapshots={},
        ),
    )

    # Tenant 2 creates its own sub-workflow and tries to reference Tenant 1's execution_id
    active_tenant["id"] = 2
    create_resp = await client.post("/api/v1/workflows/", json={
        "id": sub_id,
        "name": f"T2 Sub {sub_id[:6]}",
        "nodes": [
            {"id": "start_anchor_1", "recipe_id": "workflow_start", "label": "In", "position": {"x": 0, "y": 0}},
            {"id": "end_anchor_1", "recipe_id": "workflow_end", "label": "Out", "position": {"x": 200, "y": 0}},
        ],
        "edges": [{"source": "start_anchor_1", "target": "end_anchor_1"}],
        "node_configs": {"start_anchor_1": {"input_name": "orders"}},
    })
    assert create_resp.status_code in (200, 201), create_resp.text

    schema_resp = await client.post("/api/v1/workflows/sub-workflow-schema", json={
        "workflow_id": sub_id,
        "execution_id": exec_t1,
        "connections": [{"source_node_id": "src_orders", "target_handle": "start_anchor_1"}],
    })
    assert schema_resp.status_code == 200
    body = schema_resp.json()
    assert any("has not been executed yet" in err for err in body["errors"])
    assert body["node_schemas"]["start_anchor_1"]["columns"] == []
    assert body["node_schemas"]["end_anchor_1"]["columns"] == []


@pytest.mark.asyncio
async def test_disk_execution_fallbacks_do_not_leak_to_authenticated_tenants(isolated_app):
    client, active_tenant = isolated_app
    exec_id = f"iso-disk-{uuid.uuid4().hex[:8]}"
    created_dirs = []
    try:
        # Write parquet files under t1, t_none, and root un-prefixed folders
        for prefix, marker in [
            (f"t1/executions/{exec_id}", "from_t1"),
            (f"t_none/executions/{exec_id}", "from_t_none"),
            (f"executions/{exec_id}", "from_root"),
        ]:
            p = storage_manager.get_absolute_path(f"{prefix}/n1.parquet")
            p.parent.mkdir(parents=True, exist_ok=True)
            created_dirs.append(p.parent)
            pd.DataFrame([{"marker": marker}]).to_parquet(p, index=False)

        # Authenticated Tenant 2 must NOT read t1, t_none, or root
        active_tenant["id"] = 2
        resp_t2 = await client.get(f"/api/v1/workflows/{exec_id}/nodes/n1/data")
        assert resp_t2.status_code == 404
        resp_prev_t2 = await client.get(f"/api/v1/workflows/sessions/{exec_id}/nodes/n1/preview")
        assert resp_prev_t2.status_code == 404

        # Authenticated Tenant 1 reads its own t1 parquet
        active_tenant["id"] = 1
        resp_t1 = await client.get(f"/api/v1/workflows/{exec_id}/nodes/n1/data")
        assert resp_t1.status_code == 200
        assert resp_t1.json()["data"][0]["marker"] == "from_t1"

        # Un-tenanted in-process lookup (tid is None) still sees t_none
        set_current_tenant_id(None)
        df_none = await wf_router._get_execution_node_dataframe(db=None, execution_id=exec_id, node_id="n1")
        assert df_none is not None and df_none["marker"].iloc[0] == "from_t_none"
    finally:
        set_current_tenant_id(None)
        for d in created_dirs:
            shutil.rmtree(d, ignore_errors=True)


def test_step_executor_session_dir_isolated_from_untenanted_fallbacks():
    sid = f"iso_sess_{uuid.uuid4().hex[:8]}"
    created = []
    try:
        # Create legacy/un-tenanted test_sessions and t_none/test_sessions entries
        for prefix in [f"t_none/test_sessions/{sid}", f"test_sessions/{sid}"]:
            d = storage_manager.get_absolute_path(prefix)
            d.mkdir(parents=True, exist_ok=True)
            created.append(d)
            pd.DataFrame([{"x": 1}]).to_parquet(d / "node_loader_api_df.parquet", index=False)

        # Authenticated tenant MUST stay under t<tenant_id>/test_sessions/{sid}
        set_current_tenant_id(2)
        sdir_t2 = NodeStepExecutor.get_session_dir(sid)
        created.append(sdir_t2)
        assert "t2" in sdir_t2.parts
        assert "t_none" not in sdir_t2.parts
        assert NodeStepExecutor.load_node_output(sid, "loader_api") == {}

        # Un-tenanted caller still resolves under t_none/test_sessions/{sid} (and if missing, falls back to root test_sessions)
        set_current_tenant_id(None)
        assert "t_none" in NodeStepExecutor.get_session_dir(sid).parts
        shutil.rmtree(storage_manager.get_absolute_path(f"t_none/test_sessions/{sid}"), ignore_errors=True)
        # Re-read root fallback when t_none doesn't exist
        sdir_root = NodeStepExecutor.get_session_dir(sid)
        assert "t_none" not in sdir_root.parts
        assert "test_sessions" in sdir_root.parts
        # Clean up extra empty t_none dir created before fallback check if any
        assert (sdir_root / "node_loader_api_df.parquet").exists()
        assert get_current_tenant_id() is None
    finally:
        set_current_tenant_id(None)
        for d in created:
            shutil.rmtree(d, ignore_errors=True)
