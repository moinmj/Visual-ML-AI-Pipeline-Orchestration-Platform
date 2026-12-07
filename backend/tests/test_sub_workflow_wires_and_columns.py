"""
Add Workflow with several Workflow Inputs, as the frontend builds it:
  - each wire into Add Workflow has target_handle = the Workflow Inputs step id inside the sub-workflow;
  - opening the sub-workflow from the parent shows the parent's columns in its steps (POST /sub-workflow-schema);
  - any sub-workflow can be picked in Add Workflow, in any number of parents.
"""
import uuid

import pytest
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker

import backend.app.infrastructure.database.tenant_guard  # noqa: F401  (registers the tenant filter)
import backend.app.recipes  # noqa: F401  registers every recipe
from backend.app.core.security import TokenData, get_current_user
from backend.app.core.tenant_context import set_current_tenant_id
from backend.app.engine.dag.graph import WorkflowEdge, WorkflowGraph, WorkflowNode
from backend.app.engine.execution.executor import DAGExecutor
from backend.app.infrastructure.database.session import Base, get_db
from backend.app.recipes.flow_control.add_workflow import AddWorkflowRecipe
from backend.app.workflows import router as wf_router
from backend.app.workflows.schema_inference import WorkflowSchemaInferencer
from backend.app.workflows.schemas import NodeColumnInfo, NodeInferredSchema, NodePortSchema
from backend.app.workflows.sub_workflows import SUB_WORKFLOW_DEFINITION_KEY, mapping_from_wires

from backend.tests.test_sub_workflow_multi_inputs import _enrich_sales_child, _test_recipes  # noqa: F401

SPECS = [{"node_id": "in_sales", "name": "sales", "y": 100}, {"node_id": "in_customers", "name": "customers", "y": 300}]


# ── Which wire feeds which input ───────────────────────────────────────────

def test_wire_target_handle_names_the_input():
    wires = [{"source": "ing_c", "target_handle": "in_customers"}, {"source": "ing_s", "target_handle": "in_sales"}]
    assert mapping_from_wires(SPECS, wires) == ({"sales": "ing_s", "customers": "ing_c"}, [])


def test_wire_wins_over_an_old_input_mapping_and_mapping_fills_the_rest():
    wires = [{"source": "ing_s", "target_handle": "in_sales"}]
    mapping, problems = mapping_from_wires(SPECS, wires, {"sales": "old", "customers": "ing_c"})
    assert mapping == {"sales": "ing_s", "customers": "ing_c"} and problems == []


def test_old_single_handle_goes_to_the_top_input_still_empty():
    wires = [{"source": "ing_c", "target_handle": "in_customers"}, {"source": "ing_s", "target_handle": "input"}]
    assert mapping_from_wires(SPECS, wires)[0] == {"customers": "ing_c", "sales": "ing_s"}


def test_two_wires_into_one_input_is_reported():
    wires = [{"source": "a", "target_handle": "in_sales"}, {"source": "b", "target_handle": "in_sales"}]
    _, problems = mapping_from_wires(SPECS, wires)
    assert problems and "two steps" in problems[0]


def test_parent_run_routes_tables_by_target_handle_without_input_mapping():
    """Wires in the 'wrong' order, no input_mapping: the target_handle alone decides."""
    child_graph = AddWorkflowRecipe._graph_from_dict(_enrich_sales_child())
    parent = WorkflowGraph(
        nodes=[
            WorkflowNode(id="ing_sales", recipe_id="test_table_source", config={"table": "sales"}),
            WorkflowNode(id="ing_customers", recipe_id="test_table_source", config={"table": "customers"}),
            WorkflowNode(id="aw", recipe_id="add_workflow",
                         config={"workflow_id": "wf_enrich", SUB_WORKFLOW_DEFINITION_KEY: child_graph}),
        ],
        edges=[WorkflowEdge(source="ing_customers", target="aw", target_handle="in_customers"),
               WorkflowEdge(source="ing_sales", target="aw", target_handle="in_sales")],
    )
    result = DAGExecutor.execute_workflow(execution_id="parent-by-handle", workflow=parent, initial_df=None,
                                          context={}, include_node_outputs=False)
    assert result.status == "SUCCESS", [(r.node_id, r.error_message) for r in result.node_results]
    snap = result.step_snapshots["aw"]
    assert snap["row_count"] == 3 and "city" in snap["columns"]


# ── Columns inside the sub-workflow, and the picker (API) ──────────────────

DATASET_COLUMNS = {"ds_sales": ["customer_id", "product", "amount"],
                   "ds_customers": ["customer_id", "name", "city"],
                   "ds_test": ["test_only"]}


@pytest_asyncio.fixture
async def api(monkeypatch):
    async def fake_dataset_columns(cls, node_id, recipe_id, config, node, db):
        cols = DATASET_COLUMNS.get(str(config.get("dataset_id") or ""), [])
        details = [NodeColumnInfo(name=c) for c in cols]
        port = NodePortSchema(port_id="output", columns=cols, column_details=details)
        return NodeInferredSchema(node_id=node_id, recipe_id=recipe_id, columns=cols, column_details=details,
                                  ports={"output": port, "dataframe": port})
    monkeypatch.setattr(WorkflowSchemaInferencer, "_infer_dataset_loader", classmethod(fake_dataset_columns))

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
        child = _enrich_sales_child()
        child_id = str(uuid.uuid4())
        nodes = [dict(n, position={"x": 0, "y": 100 * i}) for i, n in enumerate(child["nodes"])]
        configs = dict(child["node_configs"], in_customers={"input_name": "customers", "dataset_id": "ds_test"})
        resp = await client.post("/api/v1/workflows/", json={
            "id": child_id, "name": f"Enrich {child_id[:6]}", "nodes": nodes, "edges": child["edges"],
            "node_configs": configs})
        assert resp.status_code in (200, 201), resp.text
        yield client, child_id
    await engine.dispose()
    set_current_tenant_id(None)


def _parent(child_id, wires):
    return {
        "nodes": [
            {"id": "ing_sales", "recipe_id": "dataset_loader", "config": {"dataset_id": "ds_sales"}},
            {"id": "ing_customers", "recipe_id": "dataset_loader", "config": {"dataset_id": "ds_customers"}},
            {"id": "aw", "recipe_id": "add_workflow", "config": {"workflow_id": child_id}},
        ],
        "edges": wires, "node_configs": {}, "add_workflow_node_id": "aw",
    }


@pytest.mark.asyncio
async def test_opening_the_sub_workflow_shows_the_parents_columns(api):
    client, child_id = api
    wires = [{"source": "ing_sales", "target": "aw", "target_handle": "in_sales"},
             {"source": "ing_customers", "target": "aw", "target_handle": "in_customers"}]
    resp = await client.post("/api/v1/workflows/sub-workflow-schema", json=_parent(child_id, wires))
    assert resp.status_code == 200, resp.text
    body = resp.json()
    by_input = {i["name"]: i for i in body["inputs"]}
    assert by_input["sales"]["from_step"] == "ing_sales"
    assert [c["name"] for c in by_input["customers"]["columns"]] == ["customer_id", "name", "city"]
    schemas = body["node_schemas"]
    assert schemas["in_sales"]["columns"] == ["customer_id", "product", "amount"]
    assert schemas["in_customers"]["columns"] == ["customer_id", "name", "city"]   # not its Test Dataset
    assert {"amount", "city"} <= set(schemas["join"]["columns"])                    # later steps follow

    # Nothing was saved into the sub-workflow
    saved = (await client.get(f"/api/v1/workflows/{child_id}")).json()
    assert "parent_columns" not in str(saved)


@pytest.mark.asyncio
async def test_input_with_nothing_connected_keeps_its_test_dataset(api):
    client, child_id = api
    wires = [{"source": "ing_sales", "target": "aw", "target_handle": "in_sales"}]
    body = (await client.post("/api/v1/workflows/sub-workflow-schema", json=_parent(child_id, wires))).json()
    customers = next(i for i in body["inputs"] if i["name"] == "customers")
    assert customers["from_step"] is None and customers["columns"] == []
    assert body["node_schemas"]["in_customers"]["columns"] == ["test_only"]


@pytest.mark.asyncio
async def test_any_sub_workflow_can_be_picked_even_if_never_run(api):
    client, child_id = api
    listed = (await client.get("/api/v1/workflows/", params={"sub_workflow_eligible": "true"})).json()["data"]
    item = next(w for w in listed if w["id"] == child_id)        # never ran, still offered
    assert item["last_execution_status"] is None
    assert {i["id"] for i in item["workflow_inputs"]} == {"in_sales", "in_customers"}
    by_id = {i["id"]: i for i in item["workflow_inputs"]}
    assert by_id["in_sales"]["name"] == "sales"
    assert by_id["in_customers"]["label"] == "customers"


@pytest.mark.asyncio
async def test_one_parent_step_with_two_ports_matches_each_target_handle(api, monkeypatch):
    client, child_id = api

    async def multi_port_infer(cls, nodes, edges, node_configs=None, session_id=None, db=None, workflow_dataset_id=None):
        if any(n.get("id") == "split" for n in nodes):
            p_left = NodePortSchema(port_id="left", columns=["a_col"], column_details=[NodeColumnInfo(name="a_col")])
            p_right = NodePortSchema(port_id="right", columns=["b_col"], column_details=[NodeColumnInfo(name="b_col")])
            return wf_router.WorkflowInferSchemaResponse(
                success=True,
                node_schemas={"split": NodeInferredSchema(
                    node_id="split", recipe_id="dataset_split",
                    columns=["a_col"], column_details=[NodeColumnInfo(name="a_col")],
                    ports={"left": p_left, "right": p_right},
                )},
                errors=[],
            )
        return await orig_infer(nodes=nodes, edges=edges, node_configs=node_configs,
                                session_id=session_id, db=db, workflow_dataset_id=workflow_dataset_id)

    orig_infer = WorkflowSchemaInferencer.infer_schema
    monkeypatch.setattr(WorkflowSchemaInferencer, "infer_schema", classmethod(multi_port_infer))

    payload = {
        "nodes": [
            {"id": "split", "recipe_id": "dataset_split", "config": {}},
            {"id": "aw", "recipe_id": "add_workflow", "config": {"workflow_id": child_id}},
        ],
        "edges": [
            {"source": "split", "source_handle": "left", "target": "aw", "target_handle": "in_sales"},
            {"source": "split", "source_handle": "right", "target": "aw", "target_handle": "in_customers"},
        ],
        "node_configs": {},
        "add_workflow_node_id": "aw",
    }
    resp = await client.post("/api/v1/workflows/sub-workflow-schema", json=payload)
    assert resp.status_code == 200, resp.text
    by_input = {i["name"]: i for i in resp.json()["inputs"]}
    assert [c["name"] for c in by_input["sales"]["columns"]] == ["a_col"]
    assert [c["name"] for c in by_input["customers"]["columns"]] == ["b_col"]


@pytest.mark.asyncio
async def test_soft_deleted_sub_workflow_returns_404_in_schema(api):
    client, child_id = api
    del_resp = await client.delete(f"/api/v1/workflows/{child_id}")
    assert del_resp.status_code in (200, 204), del_resp.text
    resp = await client.post("/api/v1/workflows/sub-workflow-schema", json=_parent(child_id, []))
    assert resp.status_code == 404


def test_sub_execution_preview_uses_recent_cache_and_handles_empty_table(monkeypatch):
    import asyncio
    import pandas as pd
    from types import SimpleNamespace

    # Ensure no disk parquet lookup is needed when _RECENT_EXECUTION_RESULTS caches sub_exec_id
    child_res = SimpleNamespace(
        node_results=[SimpleNamespace(node_id="s1", status="SUCCESS"),
                      SimpleNamespace(node_id="f_empty", status="SUCCESS")],
        node_outputs={},
        step_snapshots={
            "s1": {"columns": ["id", "val"], "row_count": 1, "preview_rows": [{"id": 1, "val": "ok"}]},
            "f_empty": {"columns": ["id", "val"], "row_count": 0, "preview_rows": []},
        },
    )
    wf_router._cache_recent_execution_result("p1_sub_abc123def456", child_res)
    df1 = asyncio.run(wf_router._get_execution_node_dataframe(db=None, execution_id="p1_sub_abc123def456", node_id="s1"))
    assert df1 is not None and list(df1.columns) == ["id", "val"] and len(df1) == 1

    df_empty = asyncio.run(wf_router._get_execution_node_dataframe(db=None, execution_id="p1_sub_abc123def456", node_id="f_empty"))
    assert df_empty is not None and list(df_empty.columns) == ["id", "val"] and len(df_empty) == 0
