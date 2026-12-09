"""
Tests for the Sub-Workflow Schema & Inner Execution Backend Contract:
  1. POST /api/v1/workflows/sub-workflow-schema (lightweight parent connections + execution_id lookup,
     optional per-connection execution_id, optional unsaved sub_workflow_graph override).
  2. POST /api/v1/workflows/async-execute (parent_execution_id + parent_connections hydration,
     persisted inner node outputs readable via GET /{execution_id}/nodes/{node_id}/data).
  3. Clear error responses for unexecuted source_node_id and invalid target_handle.
"""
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
from backend.app.core.tenant_context import set_current_tenant_id
from backend.app.engine.execution.executor import DAGExecutor
from backend.app.infrastructure.database.session import Base, get_db
from backend.app.workflows import router as wf_router


def _two_input_sub_workflow_graph():
    return {
        "nodes": [
            {"id": "start_anchor_1", "recipe_id": "workflow_start", "label": "Input 1", "position": {"x": 0, "y": 0}},
            {"id": "processor_workflow_start_8", "recipe_id": "workflow_start", "label": "Input 2", "position": {"x": 0, "y": 200}},
            {"id": "filter_1", "recipe_id": "row_filter", "label": "Filter Rows", "position": {"x": 200, "y": 0}},
            {"id": "col_2", "recipe_id": "column_selector", "label": "Select Cols", "position": {"x": 200, "y": 200}},
            {"id": "join_1", "recipe_id": "dataset_join", "label": "Join", "position": {"x": 400, "y": 100}},
            {"id": "end_anchor_1", "recipe_id": "workflow_end", "label": "Workflow Output", "position": {"x": 600, "y": 100}},
        ],
        "edges": [
            {"source": "start_anchor_1", "target": "filter_1", "source_handle": "output", "target_handle": "input"},
            {"source": "processor_workflow_start_8", "target": "col_2", "source_handle": "output", "target_handle": "input"},
            {"source": "filter_1", "target": "join_1", "source_handle": "output", "target_handle": "left"},
            {"source": "col_2", "target": "join_1", "source_handle": "output", "target_handle": "right"},
            {"source": "join_1", "target": "end_anchor_1", "source_handle": "joined", "target_handle": "input"},
        ],
        "node_configs": {
            "start_anchor_1": {"input_name": "orders"},
            "processor_workflow_start_8": {"input_name": "customers"},
            "filter_1": {"conditions": [{"column": "amount", "operator": ">", "value": "50"}]},
            "col_2": {"mode": "keep", "columns": ["customer_id", "city"]},
            "join_1": {"join_type": "inner", "conditions": [{"left": "customer_id", "right": "customer_id", "operator": "="}]},
            "end_anchor_1": {},
        },
    }


@pytest_asyncio.fixture
async def api_and_child():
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

    child_id = str(uuid.uuid4())
    graph = _two_input_sub_workflow_graph()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post("/api/v1/workflows/", json={
            "id": child_id,
            "name": f"SubWF {child_id[:6]}",
            "nodes": graph["nodes"],
            "edges": graph["edges"],
            "node_configs": graph["node_configs"],
        })
        assert resp.status_code in (200, 201), resp.text
        yield client, child_id, graph


def _cache_parent_exec(exec_id: str, tables_by_node: dict):
    node_results = [SimpleNamespace(node_id=nid, status="SUCCESS") for nid in tables_by_node]
    node_outputs = {nid: {"dataframe": df} for nid, df in tables_by_node.items()}
    res = SimpleNamespace(
        execution_id=exec_id,
        node_results=node_results,
        node_outputs=node_outputs,
        step_snapshots={},
    )
    wf_router._cache_recent_execution_result(exec_id, res)


@pytest.mark.asyncio
async def test_sub_workflow_schema_from_parent_execution_and_per_connection_override(api_and_child):
    client, child_id, _ = api_and_child
    exec_main = f"parent-exec-{uuid.uuid4().hex[:8]}"
    exec_branch_b = f"branch-exec-{uuid.uuid4().hex[:8]}"

    orders_df = pd.DataFrame([
        {"customer_id": 1, "amount": 120.0, "active": True},
        {"customer_id": 2, "amount": 30.0, "active": False},
    ])
    customers_df = pd.DataFrame([
        {"customer_id": 1, "city": "Boston", "unused_col": "x"},
        {"customer_id": 2, "city": "Austin", "unused_col": "y"},
    ])
    _cache_parent_exec(exec_main, {"src_orders": orders_df})
    _cache_parent_exec(exec_branch_b, {"src_customers": customers_df})

    resp = await client.post("/api/v1/workflows/sub-workflow-schema", json={
        "workflow_id": child_id,
        "add_workflow_node_id": "processor_add_workflow_5",
        "execution_id": exec_main,
        "connections": [
            {"source_node_id": "src_orders", "target_handle": "start_anchor_1"},
            {"source_node_id": "src_customers", "target_handle": "processor_workflow_start_8", "execution_id": exec_branch_b},
        ],
    })
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["success"] is True, body["errors"]
    assert body["errors"] == []

    schemas = body["node_schemas"]
    assert schemas["start_anchor_1"]["columns"] == ["customer_id", "amount", "active"]
    assert schemas["processor_workflow_start_8"]["columns"] == ["customer_id", "city", "unused_col"]
    assert schemas["filter_1"]["columns"] == ["customer_id", "amount", "active"]
    assert schemas["col_2"]["columns"] == ["customer_id", "city"]
    assert set(schemas["join_1"]["columns"]) >= {"customer_id", "amount", "active", "city"}
    assert set(schemas["end_anchor_1"]["columns"]) >= {"customer_id", "amount", "active", "city"}


@pytest.mark.asyncio
async def test_sub_workflow_schema_uses_unsaved_sub_workflow_graph_override(api_and_child):
    client, child_id, graph = api_and_child
    exec_id = f"parent-exec-{uuid.uuid4().hex[:8]}"
    df1 = pd.DataFrame([{"id": 1, "price": 10.0}])
    df2 = pd.DataFrame([{"id": 1, "country": "US", "secret_col": "abc"}])
    _cache_parent_exec(exec_id, {"n1": df1, "n2": df2})

    # Unsaved edit inside the sub-workflow: rename start node handle and drop secret_col in col_2
    edited = {
        "nodes": [dict(n, id="unsaved_start_2" if n["id"] == "processor_workflow_start_8" else n["id"]) for n in graph["nodes"]],
        "edges": [
            {**e, "source": "unsaved_start_2" if e["source"] == "processor_workflow_start_8" else e["source"]}
            for e in graph["edges"]
        ],
        "node_configs": {
            **graph["node_configs"],
            "unsaved_start_2": {"input_name": "customers"},
            "col_2": {"mode": "keep", "columns": ["id", "country"]},
            "join_1": {"join_type": "inner", "conditions": [{"left": "id", "right": "id", "operator": "="}]},
        },
    }

    resp = await client.post("/api/v1/workflows/sub-workflow-schema", json={
        "workflow_id": child_id,
        "execution_id": exec_id,
        "connections": [
            {"source_node_id": "n1", "target_handle": "start_anchor_1"},
            {"source_node_id": "n2", "target_handle": "unsaved_start_2"},
        ],
        "sub_workflow_graph": edited,
    })
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["success"] is True, body["errors"]
    assert body["node_schemas"]["unsaved_start_2"]["columns"] == ["id", "country", "secret_col"]
    assert body["node_schemas"]["col_2"]["columns"] == ["id", "country"]
    assert "secret_col" not in body["node_schemas"]["end_anchor_1"]["columns"]


@pytest.mark.asyncio
async def test_sub_workflow_schema_reports_unexecuted_source_and_bad_target_handle(api_and_child):
    client, child_id, _ = api_and_child
    exec_id = f"parent-exec-{uuid.uuid4().hex[:8]}"
    _cache_parent_exec(exec_id, {"ran_node": pd.DataFrame([{"a": 1}])})

    resp = await client.post("/api/v1/workflows/sub-workflow-schema", json={
        "workflow_id": child_id,
        "execution_id": exec_id,
        "connections": [
            {"source_node_id": "missing_node", "target_handle": "start_anchor_1"},
            {"source_node_id": "ran_node", "target_handle": "bad_target_handle"},
        ],
    })
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["success"] is False
    assert "Source node 'missing_node' has not been executed yet." in body["errors"]
    assert any("bad_target_handle" in err for err in body["errors"])


@pytest.mark.asyncio
async def test_async_execute_hydrates_sub_workflow_from_parent_and_persists_inner_data(api_and_child):
    client, child_id, graph = api_and_child
    parent_exec_id = f"parent-exec-{uuid.uuid4().hex[:8]}"
    branch_exec_id = f"branch-exec-{uuid.uuid4().hex[:8]}"

    orders_df = pd.DataFrame([
        {"customer_id": 1, "amount": 120.0},
        {"customer_id": 2, "amount": 25.0},
        {"customer_id": 3, "amount": 200.0},
    ])
    customers_df = pd.DataFrame([
        {"customer_id": 1, "city": "Boston", "tier": "Gold"},
        {"customer_id": 2, "city": "Austin", "tier": "Silver"},
        {"customer_id": 3, "city": "Seattle", "tier": "Platinum"},
    ])
    _cache_parent_exec(parent_exec_id, {"parent_orders": orders_df})
    _cache_parent_exec(branch_exec_id, {"parent_customers": customers_df})

    sub_exec_id = f"sub_run_{uuid.uuid4().hex[:10]}"
    resp = await client.post(
        f"/api/v1/workflows/async-execute?execution_id={sub_exec_id}&workflow_id={child_id}&wait=true",
        json={
            "nodes": graph["nodes"],
            "edges": graph["edges"],
            "node_configs": graph["node_configs"],
            "parent_execution_id": parent_exec_id,
            "parent_connections": [
                {"source_node_id": "parent_orders", "target_handle": "start_anchor_1"},
                {"source_node_id": "parent_customers", "target_handle": "processor_workflow_start_8", "execution_id": branch_exec_id},
            ],
        },
    )
    assert resp.status_code == 200, resp.text
    run_body = resp.json()
    assert run_body["status"] == "SUCCESS", run_body

    # Verify both Workflow Inputs nodes AND inner/output nodes serve real data via GET /{execution_id}/nodes/{id}/data
    s1 = (await client.get(f"/api/v1/workflows/{sub_exec_id}/nodes/start_anchor_1/data")).json()
    assert s1["total_rows"] == 3
    assert s1["columns"] == ["customer_id", "amount"]

    s2 = (await client.get(f"/api/v1/workflows/{sub_exec_id}/nodes/processor_workflow_start_8/data")).json()
    assert s2["total_rows"] == 3
    assert set(s2["columns"]) == {"customer_id", "city", "tier"}

    end_data = (await client.get(f"/api/v1/workflows/{sub_exec_id}/nodes/end_anchor_1/data")).json()
    assert end_data["total_rows"] == 2  # customer 2 filtered out because amount=25 <= 50
    cities = {r["city"] for r in end_data["data"]}
    assert cities == {"Boston", "Seattle"}


@pytest.mark.asyncio
async def test_async_execute_rejects_unexecuted_source_and_bad_target_handle(api_and_child):
    client, child_id, graph = api_and_child
    parent_exec_id = f"parent-exec-{uuid.uuid4().hex[:8]}"

    resp_missing = await client.post(
        "/api/v1/workflows/async-execute?wait=true",
        json={
            "nodes": graph["nodes"],
            "edges": graph["edges"],
            "node_configs": graph["node_configs"],
            "parent_execution_id": parent_exec_id,
            "parent_connections": [
                {"source_node_id": "never_ran_node", "target_handle": "start_anchor_1"},
            ],
        },
    )
    assert resp_missing.status_code == 400
    assert "Source node 'never_ran_node' has not been executed yet." in resp_missing.json()["errors"]

    _cache_parent_exec(parent_exec_id, {"ok_node": pd.DataFrame([{"x": 1}])})
    resp_bad_handle = await client.post(
        "/api/v1/workflows/async-execute?wait=true",
        json={
            "nodes": graph["nodes"],
            "edges": graph["edges"],
            "node_configs": graph["node_configs"],
            "parent_execution_id": parent_exec_id,
            "parent_connections": [
                {"source_node_id": "ok_node", "target_handle": "no_such_start_anchor"},
            ],
        },
    )
    assert resp_bad_handle.status_code == 400
    assert any("no_such_start_anchor" in e for e in resp_bad_handle.json()["errors"])


def test_sub_workflow_recipes_have_dedicated_category():
    from backend.app.recipes.base.registry import recipe_registry

    categories = recipe_registry.get_categories()
    assert "sub_workflow" in categories
    sub_ids = {m.recipe_id for m in recipe_registry.list_all(category="sub_workflow", enabled=True)}
    assert sub_ids == {"workflow_start", "workflow_end", "add_workflow"}
    for rid in sub_ids:
        meta = recipe_registry.get_metadata(rid)
        assert meta.category == "sub_workflow"
        assert meta.group == "Sub-Workflows"
        assert meta.subgroup == "Sub-Workflows"


@pytest.mark.asyncio
async def test_list_workflows_category_and_filter_param(api_and_child):
    client, child_id, _ = api_and_child

    # Create a normal (non-sub-workflow) pipeline alongside the sub-workflow fixture
    normal_id = str(uuid.uuid4())
    create_normal = await client.post("/api/v1/workflows/", json={
        "id": normal_id,
        "name": f"Normal WF {normal_id[:6]}",
        "nodes": [{"id": "n1", "recipe_id": "csv_loader", "label": "Load", "position": {"x": 0, "y": 0}}],
        "edges": [],
        "node_configs": {"n1": {}},
    })
    assert create_normal.status_code in (200, 201), create_normal.text
    assert create_normal.json()["is_sub_workflow"] is False
    assert create_normal.json()["category"] == "Workflows"

    # GET /{id} includes category and is_sub_workflow for both types
    get_sub = await client.get(f"/api/v1/workflows/{child_id}")
    assert get_sub.status_code == 200
    assert get_sub.json()["is_sub_workflow"] is True
    assert get_sub.json()["category"] == "Subworkflows"

    get_norm = await client.get(f"/api/v1/workflows/{normal_id}")
    assert get_norm.status_code == 200
    assert get_norm.json()["is_sub_workflow"] is False
    assert get_norm.json()["category"] == "Workflows"

    # Unfiltered GET /api/v1/workflows/ returns both categories and category_counts
    all_resp = await client.get("/api/v1/workflows/")
    assert all_resp.status_code == 200, all_resp.text
    all_body = all_resp.json()
    assert all_body["total_records"] == 2
    assert all_body["category_counts"] == {"Workflows": 1, "Subworkflows": 1}
    by_id = {w["id"]: w for w in all_body["data"]}
    assert by_id[child_id]["category"] == "Subworkflows"
    assert by_id[child_id]["is_sub_workflow"] is True
    assert by_id[normal_id]["category"] == "Workflows"
    assert by_id[normal_id]["is_sub_workflow"] is False

    # Filter by Subworkflows (and aliases)
    for param in ("Subworkflows", "sub_workflow", "subworkflows"):
        sub_only = (await client.get("/api/v1/workflows/", params={"category": param})).json()
        assert sub_only["total_records"] == 1
        assert [w["id"] for w in sub_only["data"]] == [child_id]
        assert sub_only["category_counts"] == {"Workflows": 1, "Subworkflows": 1}

    # Filter by Workflows / normal workflows (and aliases)
    for param in ("Workflows", "workflow", "normal"):
        norm_only = (await client.get("/api/v1/workflows/", params={"category": param})).json()
        assert norm_only["total_records"] == 1
        assert [w["id"] for w in norm_only["data"]] == [normal_id]

    # Boolean is_sub_workflow filter
    flag_false = (await client.get("/api/v1/workflows/", params={"is_sub_workflow": "false"})).json()
    assert [w["id"] for w in flag_false["data"]] == [normal_id]
    flag_true = (await client.get("/api/v1/workflows/", params={"is_sub_workflow": "true"})).json()
    assert [w["id"] for w in flag_true["data"]] == [child_id]

    # Invalid category returns 400
    bad = await client.get("/api/v1/workflows/", params={"category": "invalid_cat"})
    assert bad.status_code == 400


@pytest.mark.asyncio
async def test_list_workflows_filtered_by_sub_workflow_id(api_and_child):
    client, child_id, _ = api_and_child

    # Parent A uses child_id via node.config
    parent_a_id = str(uuid.uuid4())
    r_a = await client.post("/api/v1/workflows/", json={
        "id": parent_a_id,
        "name": "Parent Alpha",
        "nodes": [
            {"id": "src_1", "recipe_id": "csv_loader", "position": {"x": 0, "y": 0}},
            {"id": "aw_1", "recipe_id": "add_workflow", "config": {"workflow_id": child_id}, "position": {"x": 200, "y": 0}},
        ],
        "edges": [{"source": "src_1", "target": "aw_1"}],
        "node_configs": {"src_1": {}, "aw_1": {"workflow_id": child_id}},
    })
    assert r_a.status_code in (200, 201), r_a.text

    # Parent B uses child_id via nested node_configs[id].config (node itself has empty config)
    parent_b_id = str(uuid.uuid4())
    r_b = await client.post("/api/v1/workflows/", json={
        "id": parent_b_id,
        "name": "Parent Beta",
        "nodes": [
            {"id": "src_2", "recipe_id": "csv_loader", "position": {"x": 0, "y": 0}},
            {"id": "aw_2", "recipe_id": "sub_workflow", "position": {"x": 200, "y": 0}},
        ],
        "edges": [{"source": "src_2", "target": "aw_2"}],
        "node_configs": {"src_2": {}, "aw_2": {"recipe_id": "add_workflow", "config": {"workflow_id": child_id}}},
    })
    assert r_b.status_code in (200, 201), r_b.text

    # Unrelated workflow pointing to a different sub-workflow ID
    other_id = str(uuid.uuid4())
    r_other = await client.post("/api/v1/workflows/", json={
        "id": other_id,
        "name": "Unrelated Parent",
        "nodes": [{"id": "aw_x", "recipe_id": "add_workflow", "config": {"workflow_id": "other-sub-wf"}, "position": {"x": 0, "y": 0}}],
        "edges": [],
        "node_configs": {},
    })
    assert r_other.status_code in (200, 201), r_other.text

    # Filter by sub_workflow_id returns only Parent Alpha and Parent Beta
    res = await client.get("/api/v1/workflows/", params={"sub_workflow_id": child_id})
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["total_records"] == 2
    assert {w["id"] for w in body["data"]} == {parent_a_id, parent_b_id}
    assert body["category_counts"] == {"Workflows": 2, "Subworkflows": 0}
    assert all(w["category"] == "Workflows" and w["is_sub_workflow"] is False for w in body["data"])

    # Combines cleanly with search and pagination
    paged = (await client.get("/api/v1/workflows/", params={"sub_workflow_id": child_id, "limit": 1, "page": 2})).json()
    assert paged["total_records"] == 2
    assert paged["total_pages"] == 2
    assert len(paged["data"]) == 1

    searched = (await client.get("/api/v1/workflows/", params={"sub_workflow_id": child_id, "search": "Alpha"})).json()
    assert [w["id"] for w in searched["data"]] == [parent_a_id]

    # Unknown sub_workflow_id returns empty list
    none_res = (await client.get("/api/v1/workflows/", params={"sub_workflow_id": "does-not-exist"})).json()
    assert none_res["total_records"] == 0
    assert none_res["data"] == []
