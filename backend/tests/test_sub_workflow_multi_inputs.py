"""
Several Workflow Inputs in one sub-process. Each Workflow Inputs step has an Input Name (a label);
the parent's Add Workflow step decides which connected table goes into which input ('input_mapping').
"""
import asyncio
from types import SimpleNamespace
from typing import Any, Dict, Optional

import pandas as pd
import pytest

from backend.app.core.exceptions import ExecutionException
from backend.app.engine.dag.graph import WorkflowEdge, WorkflowGraph, WorkflowNode
from backend.app.engine.execution.executor import DAGExecutor
from backend.app.recipes.base.recipe import BaseRecipe
from backend.app.recipes.base.registry import recipe_registry
from backend.app.recipes.flow_control.add_workflow import AddWorkflowRecipe
from backend.app.recipes.flow_control.workflow_start import WorkflowStartRecipe
from backend.app.workflows.schema_inference import WorkflowSchemaInferencer
from backend.app.workflows.sub_workflows import (
    EXPECTED_COLUMNS_KEY, SUB_WORKFLOW_DEFINITION_KEY, match_inputs, workflow_inputs,
)

SALES = pd.DataFrame({"customer_id": [1, 2, 2, 3], "product": ["a", "b", "c", "d"], "amount": [10, 20, 30, 40]})
CUSTOMERS = pd.DataFrame({"customer_id": [1, 2], "name": ["Ann", "Bob"], "city": ["Riyadh", "Jeddah"]})


class _TableFromConfig(BaseRecipe):
    """Test-only source step: outputs the table named in its config (stands in for Data Ingestion)."""
    recipe_id = "test_table_source"
    name = "Test table source"
    description = "Test-only: outputs a fixed table"
    category = "test"
    input_types = []
    output_types = ["dataframe"]
    TABLES = {"sales": SALES, "customers": CUSTOMERS}

    def get_schema(self):
        return {"type": "object", "properties": {}}

    def execute(self, inputs: Dict[str, Any], config: Dict[str, Any], context: Optional[Any] = None):
        return {"dataframe": self.TABLES[config["table"]].copy()}

@pytest.fixture(autouse=True, scope="module")
def _test_recipes():
    """Test-only recipes exist only while this module runs, so recipe lists elsewhere stay clean."""
    recipes = [_TableFromConfig()]
    for r in recipes:
        recipe_registry.register(r)
    yield
    for r in recipes:
        recipe_registry._recipes.pop(r.recipe_id, None)


def _enrich_sales_child(names=("sales", "customers"), expected=None):
    """Sub-process: Workflow Inputs 'sales' + Workflow Inputs 'customers' -> Join -> Workflow Output."""
    configs = {
        "in_sales": {"input_name": names[0]},
        "in_customers": {"input_name": names[1]},
        "join": {"join_type": "inner", "on": ["customer_id"]},
    }
    for node_id, cols in (expected or {}).items():
        configs[node_id][EXPECTED_COLUMNS_KEY] = cols
    return {
        "id": "wf_enrich", "name": "Enrich Sales",
        "nodes": [
            {"id": "in_sales", "recipe_id": "workflow_start", "label": "Workflow Inputs"},
            {"id": "in_customers", "recipe_id": "workflow_start", "label": "Workflow Inputs"},
            {"id": "join", "recipe_id": "dataset_join", "label": "Join"},
            {"id": "out", "recipe_id": "workflow_end", "label": "Workflow Output"},
        ],
        "edges": [
            {"source": "in_sales", "target": "join", "target_handle": "left"},
            {"source": "in_customers", "target": "join", "target_handle": "right"},
            {"source": "join", "target": "out"},
        ],
        "node_configs": configs,
    }


def _run_add_workflow(child, connected, mapping=None, **cfg):
    """Runs Add Workflow directly, as the engine would with these steps connected into it."""
    parent_outputs = {src: {"dataframe": df} for src, df in connected.items()}
    single = next(iter(connected.values())) if len(connected) == 1 else None
    inputs = {"parent_outputs": parent_outputs, **({"dataframe": single} if single is not None else {})}
    ctx = {"_cached_sub_workflows": {child["id"]: child}, "execution_id": "parent-run"}
    return AddWorkflowRecipe().execute(
        inputs=inputs, config={"workflow_id": child["id"], "input_mapping": mapping or {}, **cfg}, context=ctx)


# ── Matching tables to inputs ──────────────────────────────────────────────

def test_one_input_one_table_needs_no_mapping():
    tables, used, problems = match_inputs(["input"], {"ingest": SALES}, {}, single_table=SALES)
    assert problems == [] and tables["input"] is SALES and used == {"input": "ingest"}


def test_mapping_decides_not_the_order():
    tables, used, problems = match_inputs(
        ["sales", "customers"], {"ing1": CUSTOMERS, "ing2": SALES}, {"sales": "ing2", "customers": "ing1"})
    assert problems == []
    assert tables["sales"] is SALES and tables["customers"] is CUSTOMERS
    assert used == {"sales": "ing2", "customers": "ing1"}


def test_unmapped_input_and_unconnected_step_are_reported():
    _, _, problems = match_inputs(["sales", "customers"], {"ing1": SALES, "ing2": CUSTOMERS}, {"sales": "ing1"})
    assert problems == ["input 'customers' has no table; choose one in 'Input Mapping'"]
    _, _, problems = match_inputs(["sales"], {"ing1": SALES}, {"sales": "gone"})
    assert "not connected" in problems[0]


def test_one_input_several_tables_must_be_chosen():
    _, _, problems = match_inputs(["input"], {"a": SALES, "b": CUSTOMERS}, {})
    assert "2 tables are connected" in problems[0]
    tables, _, problems = match_inputs(["input"], {"a": SALES, "b": CUSTOMERS}, {"input": "b"})
    assert problems == [] and tables["input"] is CUSTOMERS


# ── Workflow Inputs reads its own table ────────────────────────────────────

def test_workflow_inputs_takes_the_table_under_its_name():
    ctx = {"sub_workflow_inputs": {"sales": SALES, "customers": CUSTOMERS}}
    res = WorkflowStartRecipe().execute({}, {"input_name": "customers"}, context=ctx)
    assert list(res["dataframe"].columns) == list(CUSTOMERS.columns)
    assert res["output_summary"]["status"] == "FROM_PARENT"
    assert res["output_summary"]["title"] == "Workflow Inputs: customers"


def test_workflow_inputs_without_name_is_called_input():
    res = WorkflowStartRecipe().execute({}, {}, context={"sub_workflow_inputs": {"input": SALES}})
    assert len(res["dataframe"]) == 4 and res["output_summary"]["input_name"] == "input"


def test_schema_has_input_name_and_test_dataset():
    props = WorkflowStartRecipe().get_schema()["properties"]
    assert props["input_name"]["input_type"] == "text"
    assert props["dataset_id"]["input_type"] == "dataset_select"
    aw = AddWorkflowRecipe()
    assert aw.get_schema()["properties"]["input_mapping"]["depends_on"] == "workflow_id"
    assert aw.inputs[0].max_connections > 1


def test_workflow_inputs_lists_names_in_order():
    graph = AddWorkflowRecipe._graph_from_dict(_enrich_sales_child())
    assert [i["name"] for i in workflow_inputs(graph)] == ["sales", "customers"]
    assert [i["node_id"] for i in workflow_inputs(graph)] == ["in_sales", "in_customers"]


# ── Add Workflow end to end ────────────────────────────────────────────────

def test_two_tables_go_to_the_mapped_inputs_and_are_joined():
    res = _run_add_workflow(_enrich_sales_child(), {"ing1": SALES, "ing2": CUSTOMERS},
                            {"sales": "ing1", "customers": "ing2"})
    out = res["dataframe"]
    assert res["output_summary"]["status"] == "SUCCESS"
    assert len(out) == 3 and {"product", "amount", "name", "city"} <= set(out.columns)
    assert res["output_summary"]["inputs"] == [
        {"name": "sales", "from_step": "ing1", "rows": 4},
        {"name": "customers", "from_step": "ing2", "rows": 2},
    ]
    assert res["output_summary"]["input_records_received"] == 6
    assert res["metrics"]["inputs"][1]["from_step"] == "ing2"


def test_missing_mapping_stops_with_a_clear_message():
    child = _enrich_sales_child()
    with pytest.raises(ExecutionException, match="input 'customers' has no table"):
        _run_add_workflow(child, {"ing1": SALES, "ing2": CUSTOMERS}, {"sales": "ing1"})
    res = _run_add_workflow(child, {"ing1": SALES, "ing2": CUSTOMERS}, {"sales": "ing1"}, propagate_errors=False)
    assert res["output_summary"]["status"] == "INVALID_INPUT_MAPPING"
    assert res["output_summary"]["inputs"] == ["sales", "customers"]


def test_missing_columns_are_named():
    child = _enrich_sales_child(expected={"in_sales": ["customer_id", "product", "amount", "discount"]})
    res = _run_add_workflow(child, {"ing1": SALES, "ing2": CUSTOMERS}, {"sales": "ing1", "customers": "ing2"})
    assert res["output_summary"]["status"] == "SUCCESS"     # a hint only: the sub-process didn't need 'discount'
    assert res["output_summary"]["input_warnings"] == [
        "input 'sales' is missing columns its test dataset has: discount"]


def test_single_input_sub_process_still_works_without_mapping():
    child = {
        "id": "wf_one", "name": "One input",
        "nodes": [{"id": "s", "recipe_id": "workflow_start"}, {"id": "e", "recipe_id": "workflow_end"}],
        "edges": [{"source": "s", "target": "e"}],
    }
    res = _run_add_workflow(child, {"ingest": SALES})
    assert res["output_summary"]["status"] == "SUCCESS" and len(res["dataframe"]) == 4


def test_parent_run_through_the_engine():
    """Two source steps connected into Add Workflow in a real parent run."""
    child_graph = AddWorkflowRecipe._graph_from_dict(_enrich_sales_child())
    parent = WorkflowGraph(
        nodes=[
            WorkflowNode(id="ing_sales", recipe_id="test_table_source", config={"table": "sales"}),
            WorkflowNode(id="ing_customers", recipe_id="test_table_source", config={"table": "customers"}),
            WorkflowNode(id="aw", recipe_id="add_workflow", config={
                "workflow_id": "wf_enrich",
                "input_mapping": {"sales": "ing_sales", "customers": "ing_customers"},
                SUB_WORKFLOW_DEFINITION_KEY: child_graph,
            }),
        ],
        edges=[WorkflowEdge(source="ing_sales", target="aw"), WorkflowEdge(source="ing_customers", target="aw")],
    )
    result = DAGExecutor.execute_workflow(execution_id="parent-two-inputs", workflow=parent, initial_df=None,
                                          context={}, include_node_outputs=False)
    assert result.status == "SUCCESS", [(r.node_id, r.error_message) for r in result.node_results]
    snap = result.step_snapshots["aw"]
    assert snap["row_count"] == 3 and "city" in snap["columns"]


def test_steps_inside_the_sub_workflow_can_be_read_after_a_parent_run():
    """The Add Workflow result names the sub-workflow's own run, so the frontend can open the
    sub-workflow and read each of its steps with GET /workflows/{sub_execution_id}/nodes/{id}/data."""
    from backend.app.core.tenant_context import set_current_tenant_id
    from backend.app.workflows.router import _get_execution_node_dataframe

    set_current_tenant_id(1)
    try:
        child_graph = AddWorkflowRecipe._graph_from_dict(_enrich_sales_child())
        parent = WorkflowGraph(
            nodes=[
                WorkflowNode(id="ing_sales", recipe_id="test_table_source", config={"table": "sales"}),
                WorkflowNode(id="ing_customers", recipe_id="test_table_source", config={"table": "customers"}),
                WorkflowNode(id="aw", recipe_id="add_workflow", config={
                    "workflow_id": "wf_enrich",
                    "input_mapping": {"sales": "ing_sales", "customers": "ing_customers"},
                    SUB_WORKFLOW_DEFINITION_KEY: child_graph,
                }),
            ],
            edges=[WorkflowEdge(source="ing_sales", target="aw"), WorkflowEdge(source="ing_customers", target="aw")],
        )
        result = DAGExecutor.execute_workflow(execution_id="parent-read-child", workflow=parent, initial_df=None,
                                              context={}, include_node_outputs=False)
        assert result.status == "SUCCESS"
        aw = next(r for r in result.node_results if r.node_id == "aw")
        summary = aw.output_summary["output_summary"]
        sub_id = summary["sub_execution_id"]
        assert sub_id.startswith("parent-read-child_sub_")
        assert summary["sub_steps"] and aw.output_summary["metrics"]["sub_execution_id"] == sub_id

        def read(node_id):
            return asyncio.run(_get_execution_node_dataframe(db=None, execution_id=sub_id, node_id=node_id))

        # each Workflow Inputs step shows the parent's table it received, and later steps their results
        pd.testing.assert_frame_equal(read("in_sales"), SALES)
        pd.testing.assert_frame_equal(read("in_customers"), CUSTOMERS)
        assert "city" in read("join").columns and len(read("join")) == 3
    finally:
        set_current_tenant_id(None)


# ── Column lists while building (infer-schema) ─────────────────────────────

def _infer(child, node_configs=None, db=None, workflow_dataset_id=None):
    return asyncio.run(WorkflowSchemaInferencer.infer_schema(
        nodes=child["nodes"], edges=child["edges"], node_configs={**child["node_configs"], **(node_configs or {})},
        db=db, workflow_dataset_id=workflow_dataset_id))


def test_each_input_branch_gets_its_own_columns_from_the_parent():
    res = _infer(_enrich_sales_child(), {
        "in_sales": {"input_name": "sales", "parent_columns": ["customer_id", "product", "amount"]},
        "in_customers": {"input_name": "customers",
                         "parent_columns": [{"name": "customer_id", "type": "integer"}, "name", "city"]},
    })
    s = res.node_schemas
    assert s["in_sales"].columns == ["customer_id", "product", "amount"]
    assert s["in_customers"].columns == ["customer_id", "name", "city"]
    assert s["in_customers"].column_details[0].type == "integer"
    assert s["join"].available_left_columns == ["customer_id", "product", "amount"]
    assert s["join"].available_right_columns == ["customer_id", "name", "city"]


class _FakeDB:
    def __init__(self):
        self.asked = []

    async def execute(self, query):
        self.asked.append(str(query.compile(compile_kwargs={"literal_binds": True})))
        profile = {"columns": {"customer_id": {"inferred_type": "integer"}, "amount": {"inferred_type": "numeric"}}}
        return SimpleNamespace(scalar_one_or_none=lambda: SimpleNamespace(profile=profile, storage_path=None))


def test_input_without_parent_columns_uses_its_test_dataset_or_the_workflows():
    db = _FakeDB()
    child = _enrich_sales_child()
    res = _infer(child, {"in_sales": {"input_name": "sales", "dataset_id": "ds-sales"}}, db=db,
                 workflow_dataset_id="ds-workflow")
    assert res.node_schemas["in_sales"].columns == ["customer_id", "amount"]
    assert any("ds-sales" in q for q in db.asked) and any("ds-workflow" in q for q in db.asked)


# ── GET /workflows/{id} carries the inputs ─────────────────────────────────

def test_get_workflow_response_has_workflow_inputs():
    from backend.app.workflows import router as wf_router
    from backend.app.workflows.schemas import WorkflowResponse

    class _DB:
        async def execute(self, _q):
            profile = {"columns": {"customer_id": {}, "amount": {}}}
            return SimpleNamespace(scalar_one_or_none=lambda: SimpleNamespace(name="sales_2024", profile=profile))

    child = _enrich_sales_child()
    wf = SimpleNamespace(nodes=child["nodes"], edges=child["edges"], node_configs=child["node_configs"],
                         dataset_id="ds-workflow")
    inputs = asyncio.run(wf_router._sub_workflow_inputs_detail(_DB(), wf))
    assert [i["name"] for i in inputs] == ["sales", "customers"]
    assert inputs[0]["dataset_id"] == "ds-workflow" and inputs[0]["dataset_name"] == "sales_2024"
    assert inputs[0]["columns"] == ["customer_id", "amount"]
    assert "workflow_inputs" in WorkflowResponse.model_fields
