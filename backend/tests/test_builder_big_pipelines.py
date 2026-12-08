"""
Big multi-source pipelines (the 10-table AdventureWorks request):
  - Custom SQL, Combine and Sort are always offered for transform requests
  - columns a SQL step creates (its AS names) are usable downstream: no false "unknown column"
  - many sources: lean prompts and a bigger reply budget
  - as_sub_workflow: the logic as a save-ready sub-workflow + a parent with one Add Workflow step,
    and the pair really runs
"""
import json
from unittest.mock import patch

import pandas as pd
import pytest

from backend.app.recommendation.workflow_builder import build_pipeline
from backend.app.recommendation.workflow_builder import catalog as cat
from backend.app.recommendation.workflow_builder import context as wctx
from backend.app.recommendation.workflow_builder import planner
from backend.app.recommendation.workflow_builder.checker import check_plan, sql_output_columns
from backend.tests.test_rollout_step2_workflow_builder import LLM, FakeLLM, _post

USER_PROMPT = ("Union sales_2020, sales_2021, and sales_2022, then remove duplicate rows on OrderNumber, OrderLineItem, "
               "and ProductKey. Drop ProductDescription from products, then inner-join products with subcategories on "
               "ProductSubcategoryKey. Group by OrderYear and ProductName to compute COUNT(DISTINCT OrderNumber) as "
               "total_orders and ROUND(SUM(OrderQuantity * ProductPrice), 2) as total_revenue, then sort descending "
               "by total_revenue.")


def _sales(year, n=12):
    return [{"OrderNumber": f"SO{year}{i:03d}", "OrderLineItem": 1, "ProductKey": i % 3 + 1, "OrderQuantity": i % 4 + 1,
             "OrderYear": year} for i in range(n)]


PRODUCTS = [{"ProductKey": k, "ProductName": f"Bike {k}", "ProductPrice": 100.0 * k, "ProductDescription": "Long text"}
            for k in (1, 2, 3)]
SOURCES = [
    {"node_id": "src_2020", "recipe_id": "manual_data_entry", "label": "sales_2020", "config": {"data": _sales(2020)}},
    {"node_id": "src_2021", "recipe_id": "manual_data_entry", "label": "sales_2021", "config": {"data": _sales(2021)}},
    {"node_id": "src_products", "recipe_id": "manual_data_entry", "label": "products", "config": {"data": PRODUCTS}},
]
SQL = ("SELECT s.OrderYear, p.ProductName, COUNT(DISTINCT s.OrderNumber) AS total_orders, "
       "ROUND(SUM(s.OrderQuantity * p.ProductPrice), 2) AS total_revenue FROM df GROUP BY 1, 2")
SQL_PLAIN = ("SELECT OrderYear, ProductName, COUNT(DISTINCT OrderNumber) AS total_orders, "
             "ROUND(SUM(OrderQuantity * ProductPrice), 2) AS total_revenue FROM df GROUP BY OrderYear, ProductName")
PLAN = {
    "explanation": "Unions the years, joins products, totals revenue per year and product.",
    "nodes": [
        {"id": "node_union", "recipe_id": "combine", "label": "Union years", "config": {"mode": "union"}},
        {"id": "node_join", "recipe_id": "dataset_join", "label": "Add products",
         "config": {"join_type": "left", "conditions": [{"left": "ProductKey", "right": "ProductKey", "operator": "="}]}},
        {"id": "node_sql", "recipe_id": "sql_step", "label": "Totals", "config": {"query": SQL_PLAIN}},
        {"id": "node_sort", "recipe_id": "sort", "label": "Top revenue", "config": {"columns": ["total_revenue"], "ascending": False}},
    ],
    "edges": [{"source": "src_2020", "target": "node_union", "target_handle": "left"},
              {"source": "src_2021", "target": "node_union", "target_handle": "right"},
              {"source": "node_union", "target": "node_join", "target_handle": "left"},
              {"source": "src_products", "target": "node_join", "target_handle": "right"},
              {"source": "node_join", "target": "node_sql"}, {"source": "node_sql", "target": "node_sort"}],
}


# ── Catalog and SQL columns ────────────────────────────────────────────────────────────
def test_sql_combine_and_sort_are_offered_even_when_the_request_never_says_sql():
    ids = [m.recipe_id for m in cat.select_recipes("transform", USER_PROMPT, [], 10)]
    assert {"sql_step", "combine", "sort", "dataset_join", "duplicate_remover"} <= set(ids)


def test_sql_output_columns():
    assert sql_output_columns(SQL) == {"OrderYear", "ProductName", "total_orders", "total_revenue"}
    assert sql_output_columns("select distinct a, b as \"Big B\", COALESCE(MAX(x), 0) AS m from df") == {"a", "Big B", "m"}
    assert sql_output_columns("SELECT * FROM df") == set() and sql_output_columns("not sql") == set()
    assert sql_output_columns("SELECT CAST(k AS INTEGER) AS k, f(a, b) FROM df") == {"k"}


def test_columns_made_by_sql_can_be_used_downstream():
    src = {"node_id": "s", "recipe_id": "manual_data_entry", "config": {}}
    info = [{"node_id": "s", **wctx.summarize_dataframe(pd.DataFrame(_sales(2020)))}]
    plan = {"nodes": [{"id": "q", "recipe_id": "sql_step", "config": {"query": "SELECT ProductKey, SUM(OrderQuantity) AS units FROM df GROUP BY 1"}},
                      {"id": "o", "recipe_id": "sort", "config": {"columns": ["units"], "ascending": False}}],
            "edges": [{"source": "s", "target": "q"}, {"source": "q", "target": "o"}]}
    assert check_plan(plan, [src], info, "x").ok
    plan["nodes"][1]["config"]["columns"] = ["revenue"]
    assert check_plan(plan, [src], info, "x").column_errors == [("o", "columns", "revenue")]


# ── Many sources ───────────────────────────────────────────────────────────────────────
def test_many_sources_get_lean_prompts_and_a_bigger_reply_budget():
    infos = [{"node_id": f"s{i}", **wctx.summarize_dataframe(pd.DataFrame(_sales(2000 + i)))} for i in range(10)]
    lean = planner.lean_sources(infos)
    assert all(set(c) <= set(planner.LEAN_KEYS) for s in lean for c in s["columns"])
    assert planner.lean_sources(infos[:5]) == infos[:5]
    full = len(json.dumps(infos, default=str))
    assert len(json.dumps(lean, default=str)) < full * 0.6
    assert planner.plan_tokens(1) == 2500 and planner.plan_tokens(10) == 4900 and planner.plan_tokens(30) == 6000
    fake = FakeLLM({"pattern": "transform"}, [PLAN])
    many = SOURCES + [{"node_id": f"x{i}", "recipe_id": "manual_data_entry", "label": f"t{i}",
                       "config": {"data": _sales(1990 + i)}} for i in range(4)]
    with patch(LLM, side_effect=fake):
        build_pipeline(USER_PROMPT, many)
    call = fake.plan_calls()[0]
    assert call["max_tokens"] == planner.plan_tokens(7) and "samples_masked" not in call["user"]


# ── Parent + sub-workflow ──────────────────────────────────────────────────────────────
def _build_sub(name=None, sources=SOURCES):
    fake = FakeLLM({"pattern": "transform"}, [PLAN])
    with patch(LLM, side_effect=fake):
        return build_pipeline(USER_PROMPT, sources, as_sub_workflow=True, sub_workflow_name=name)


def test_parent_runs_the_logic_through_one_add_workflow_step():
    out = _build_sub()
    assert out["status"] == "ok", out.get("warnings")
    parent = out["recommended_dag"]
    assert [n["id"] for n in parent["nodes"]] == ["src_2020", "src_2021", "src_products", "node_sub_workflow"]
    add = parent["node_configs"]["node_sub_workflow"]
    assert add["recipe_id"] == "add_workflow" and add["config"]["workflow_id"] == ""
    assert add["config"]["input_mapping"] == {"sales_2020": "src_2020", "sales_2021": "src_2021", "products": "src_products"}
    assert {(e["source"], e["target"]) for e in parent["edges"]} == {
        ("src_2020", "node_sub_workflow"), ("src_2021", "node_sub_workflow"), ("src_products", "node_sub_workflow")}
    assert out["save_order"] == ["sub_workflow", "recommended_dag"] and out["sub_workflow_node_id"] == "node_sub_workflow"
    assert "Save the sub-workflow first" in out["explanation"]


def test_sub_workflow_has_inputs_steps_and_one_output():
    sub = _build_sub(name="Moin 10-Input Analytics")["sub_workflow"]
    assert sub["name"] == "Moin 10-Input Analytics"
    ids = [n["id"] for n in sub["nodes"]]
    assert ids == ["in_sales_2020", "in_sales_2021", "in_products", "node_union", "node_join", "node_sql", "node_sort",
                   "sub_output"]
    assert sub["node_configs"]["in_products"] == {"input_name": "products"}
    edges = {(e["source"], e["target"], e.get("target_handle") or e.get("targetHandle")) for e in sub["edges"]}
    assert ("in_sales_2020", "node_union", "left") in edges and ("in_products", "node_join", "right") in edges
    assert ("node_sort", "sub_output", None) in edges or ("node_sort", "sub_output", "input") in edges
    assert not any(e["source"].startswith("src_") for e in sub["edges"])
    assert [i["input_name"] for i in sub["inputs"]] == ["sales_2020", "sales_2021", "products"]


def test_generated_sub_workflow_really_runs():
    """The generated sub-workflow, run by the engine with the tables the parent's mapping sends."""
    from backend.app.engine.dag.graph import WorkflowEdge, WorkflowGraph, WorkflowNode
    from backend.app.engine.execution.executor import DAGExecutor
    out = _build_sub()
    sub = out["sub_workflow"]
    mapping = out["recommended_dag"]["node_configs"]["node_sub_workflow"]["config"]["input_mapping"]
    tables = {"src_2020": pd.DataFrame(_sales(2020)), "src_2021": pd.DataFrame(_sales(2021)),
              "src_products": pd.DataFrame(PRODUCTS)}
    graph = WorkflowGraph(
        nodes=[WorkflowNode(id=n["id"], recipe_id=n["recipe_id"], config=sub["node_configs"][n["id"]]) for n in sub["nodes"]],
        edges=[WorkflowEdge(source=e["source"], target=e["target"],
                            target_handle=e.get("target_handle") or e.get("targetHandle")) for e in sub["edges"]])
    res = DAGExecutor.execute_workflow(execution_id="sub-test", workflow=graph, include_node_outputs=True,
                                       context={"sub_workflow_inputs": {name: tables[src] for name, src in mapping.items()}})
    assert res.status == "SUCCESS", res.logs[-5:]
    out_df = pd.DataFrame(res.node_outputs["sub_output"]["dataframe"]["records"])
    assert list(out_df.columns) == ["OrderYear", "ProductName", "total_orders", "total_revenue"]
    assert len(out_df) == 6 and list(out_df["total_revenue"]) == sorted(out_df["total_revenue"], reverse=True)


def test_unused_sources_stay_on_the_parent_and_dataset_inputs_keep_test_data():
    extra = SOURCES + [{"node_id": "src_ds", "recipe_id": "manual_data_entry", "label": "calendar",
                        "config": {"data": [{"Date": "2020-01-01"}]}}]
    out = _build_sub(sources=extra)
    assert "src_ds" in [n["id"] for n in out["recommended_dag"]["nodes"]]
    assert "calendar" not in out["recommended_dag"]["node_configs"]["node_sub_workflow"]["config"]["input_mapping"]
    from backend.app.recommendation.workflow_builder.subflow import split_into_sub_workflow
    built = {"recommended_dag": {"nodes": [{"id": "d", "recipe_id": "csv_loader", "config": {"dataset_id": "ds-9"}},
                                           {"id": "f", "recipe_id": "sort", "config": {"columns": ["a"]}}],
                                 "edges": [{"source": "d", "target": "f"}], "node_configs": {}}}
    res = split_into_sub_workflow(built, [{"node_id": "d", "recipe_id": "csv_loader", "label": "Sales",
                                           "config": {"dataset_id": "ds-9"}}], "Sort sales")
    assert res["sub_workflow"]["node_configs"]["in_sales"] == {"input_name": "sales", "dataset_id": "ds-9"}
    assert res["sub_workflow"]["name"] == "Sort sales (sub-workflow)"


def test_nothing_to_move_keeps_one_workflow_and_two_ends_are_reported():
    from backend.app.recommendation.workflow_builder.subflow import split_into_sub_workflow
    flat = {"recommended_dag": {"nodes": [{"id": "s", "recipe_id": "csv_loader"}], "edges": [], "node_configs": {}}}
    out = split_into_sub_workflow(flat, [{"node_id": "s", "recipe_id": "csv_loader"}], "x")
    assert "sub_workflow" not in out and "Kept as one workflow" in out["warnings"][0]
    two = {"recommended_dag": {"nodes": [{"id": "s", "recipe_id": "csv_loader"}, {"id": "a", "recipe_id": "sort"},
                                         {"id": "b", "recipe_id": "sort"}, {"id": "c", "recipe_id": "limit"}],
                               "edges": [{"source": "s", "target": "a"}, {"source": "a", "target": "b"},
                                         {"source": "s", "target": "c"}], "node_configs": {}}}
    out = split_into_sub_workflow(two, [{"node_id": "s", "recipe_id": "csv_loader"}], "x")
    assert any(e["source"] == "b" and e["target"] == "sub_output" for e in out["sub_workflow"]["edges"])
    assert "returns the result of 'b' only; c still run" in out["warnings"][0]


@pytest.mark.asyncio
async def test_endpoint_passes_as_sub_workflow():
    fake = FakeLLM({"pattern": "transform"}, [PLAN])
    with patch(LLM, side_effect=fake):
        resp = await _post({"query": USER_PROMPT, "sources": SOURCES, "as_sub_workflow": True,
                            "sub_workflow_name": "Sales analytics"})
    body = resp.json()
    assert body["status"] == "ok" and body["sub_workflow"]["name"] == "Sales analytics"
    assert body["recommended_dag"]["nodes"][-1]["recipe_id"] == "add_workflow"


def test_a_one_column_date_table_does_not_break_profiling():
    """AdventureWorks' calendar lookup is a single Date column; profiling it used to raise."""
    from backend.app.profiling.profiler import DataProfiler
    df = pd.DataFrame({"Date": ["2020-01-01", "2020-01-02", "2020-01-03"]})
    assert DataProfiler.profile_dataframe(df)["row_count"] == 3
    assert [c["name"] for c in wctx.summarize_dataframe(df)["columns"]] == ["Date"]
    with patch("backend.app.profiling.profiler.DataProfiler.profile_dataframe", side_effect=RuntimeError("boom")):
        cols = wctx.summarize_dataframe(pd.DataFrame({"a": [1, 2], "b": ["x", "y"]}))["columns"]
    assert [(c["name"], c["type"]) for c in cols] == [("a", "numeric"), ("b", "categorical")]
