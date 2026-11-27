"""
Workflow Inputs (recipe_id 'workflow_start'): run on its own it uses the workflow's chosen dataset;
called from a parent it always uses the parent's table. 'Expected Input Columns' is gone.
"""
import asyncio
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from backend.app.engine.dag.graph import WorkflowGraph, WorkflowNode
from backend.app.recipes.flow_control.workflow_start import WorkflowStartRecipe
from backend.app.recipes.flow_control.workflow_end import WorkflowEndRecipe
from backend.app.workflows import router as wf_router

HOUSES = pd.DataFrame({"SalePrice": [208500, 181500], "GrLivArea": [1710, 1262], "Neighborhood": ["CollgCr", "Veenker"]})


def test_names_and_settings():
    start, end = WorkflowStartRecipe(), WorkflowEndRecipe()
    assert (start.name, end.name) == ("Workflow Inputs", "Workflow Output")
    assert (start.recipe_id, end.recipe_id) == ("workflow_start", "workflow_end")   # saved workflows keep working
    props = start.get_schema()["properties"]
    assert "input_columns" not in props and "parameters" not in props
    from backend.app.recipes.flow_control.add_workflow import AddWorkflowRecipe
    assert "parameters" not in AddWorkflowRecipe().get_schema()["properties"]


def test_run_on_its_own_uses_the_chosen_dataset():
    res = WorkflowStartRecipe().execute({}, {"dataframe": HOUSES}, context={})
    assert list(res["dataframe"].columns) == list(HOUSES.columns)
    assert len(res["dataframe"]) == 2
    assert res["output_summary"]["status"] == "CHOSEN_DATASET"


def test_parent_table_wins_over_the_chosen_dataset():
    parent = pd.DataFrame({"x": [1]})
    res = WorkflowStartRecipe().execute({}, {"dataframe": HOUSES}, context={"sub_workflow_input": parent})
    assert list(res["dataframe"].columns) == ["x"]
    assert res["output_summary"]["status"] == "FROM_PARENT"
    empty = WorkflowStartRecipe().execute({}, {"dataframe": HOUSES}, context={"sub_workflow_input": pd.DataFrame()})
    assert empty["dataframe"].empty                     # an empty parent table never becomes other data


def test_no_dataset_gives_demo_rows_and_old_input_columns_are_ignored():
    old = [{"name": "SalePrice", "type": "integer"}]
    res = WorkflowStartRecipe().execute({}, {"input_columns": old, "mock_record_count": 3}, context={})
    assert res["output_summary"]["status"] == "SAMPLE_DATA"
    assert "customer_id" in res["dataframe"].columns and len(res["dataframe"]) == 3


def _graph(dataset_id=None, start_cfg=None):
    return WorkflowGraph(
        nodes=[WorkflowNode(id="s", recipe_id="workflow_start", config=start_cfg or {}),
               WorkflowNode(id="e", recipe_id="workflow_end", config={})],
        edges=[], dataset_id=dataset_id,
    )


class _FakeDB:
    async def execute(self, _query):
        return SimpleNamespace(scalar_one_or_none=lambda: SimpleNamespace(storage_path="p", tenant_id=40))


def _preload(graph, **kw):
    with patch("backend.app.infrastructure.storage.storage_manager.storage_manager.read_dataframe",
               return_value=HOUSES) as read:
        asyncio.run(wf_router.preload_workflow_datasets(workflow=graph, db=_FakeDB(), tenant_id=40, **kw))
    return read


def test_preload_gives_workflow_inputs_the_workflows_dataset():
    g = _graph(dataset_id="d12e0a8c-7972-4b14-935b-99ced577200c")
    read = _preload(g)
    assert read.called
    assert g.nodes[0].config["dataframe"] is HOUSES
    assert "dataframe" not in g.nodes[1].config


def test_preload_prefers_the_steps_own_dataset_and_skips_when_none():
    g = _graph(dataset_id=None, start_cfg={"dataset_id": "own"})
    assert _preload(g).called
    g2 = _graph(dataset_id=None)
    assert not _preload(g2).called and "dataframe" not in g2.nodes[0].config


def test_sub_process_prepared_for_a_parent_does_not_load_its_dataset():
    g = _graph(dataset_id="d12e0a8c-7972-4b14-935b-99ced577200c")
    assert not _preload(g, load_workflow_inputs_data=False).called
    assert "dataframe" not in g.nodes[0].config


def test_run_by_id_graph_carries_the_dataset():
    wf = SimpleNamespace(nodes=[], edges=[], node_configs={}, dataset_id="abc")
    assert wf_router.db_workflow_to_graph(wf).dataset_id == "abc"


def _param_graph(default="1500"):
    return WorkflowGraph(nodes=[
        WorkflowNode(id="s", recipe_id="workflow_start", config={"parameters": [
            {"name": "min_living_area", "type": "integer", "default": default}]}),
        WorkflowNode(id="f", recipe_id="row_filter", config={"conditions": [
            {"column": "GrLivArea", "operator": ">=", "value": "{{params.min_living_area}}"}]}),
        WorkflowNode(id="e", recipe_id="workflow_end", config={}),
    ], edges=[])


def test_run_on_its_own_fills_parameter_defaults():
    g = _param_graph()
    _preload(g)
    assert g.nodes[1].config["conditions"][0]["value"] == 1500        # typed value, not the text '{{params...}}'
    assert g.nodes[0].config["parameters"][0]["default"] == "1500"   # the declaration itself is untouched


def test_sub_process_prepared_for_a_parent_keeps_references():
    g = _param_graph()
    _preload(g, load_workflow_inputs_data=False)                      # the parent's values are filled in later
    assert g.nodes[1].config["conditions"][0]["value"] == "{{params.min_living_area}}"


def test_parameter_without_default_is_left_as_written():
    g = _param_graph(default="")
    _preload(g)
    assert g.nodes[1].config["conditions"][0]["value"] == "{{params.min_living_area}}"
