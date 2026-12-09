"""
Phase B: the draft is run on a sample of the real data before it is shown. Errors that only show
at run time go back to the planner; nothing that sends, writes, costs or runs generated code is
ever run; the engine's run state is removed afterwards.
"""
import json
import time
import uuid
from unittest.mock import patch

import pandas as pd
import pytest

from backend.app.recommendation.workflow_builder import build_pipeline
from backend.app.recommendation.workflow_builder import dryrun
from backend.tests.test_rollout_step2_workflow_builder import CHURN_ROWS, CHURN_SOURCE, LLM, FakeLLM

CHURN = pd.DataFrame(CHURN_ROWS)
GOOD_SQL = "SELECT contract, COUNT(*) AS customers, AVG(monthly_charges) AS avg_charges FROM df GROUP BY contract"
BAD_SQL = "SELECT contract, COUNT(revenue) AS customers FROM df GROUP BY contract"     # no column 'revenue'


def _plan(sql, extra_nodes=(), extra_edges=()):
    return {"explanation": "Totals per contract.",
            "nodes": [{"id": "node_sql", "recipe_id": "sql_step", "label": "Totals", "config": {"query": sql}},
                      {"id": "node_sort", "recipe_id": "sort", "label": "Sort",
                       "config": {"columns": ["customers"], "ascending": False}}, *extra_nodes],
            "edges": [{"source": "src_customers", "target": "node_sql"}, {"source": "node_sql", "target": "node_sort"},
                      *extra_edges]}


# ── What may run ───────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("recipe,ok", [
    ("sql_step", True), ("sort", True), ("xgboost_trainer", True), ("dataset_join", True), ("manual_data_entry", True),
    ("gmail", False), ("telegram", False), ("llm_agent", False), ("custom_python_step", False),
    ("code_execution_sandbox", False), ("telegram_trigger", False), ("csv_loader", False), ("export_writer", False),
    ("automl_search", False), ("add_workflow", False), ("no_such_recipe", False)])
def test_what_may_run_in_a_preview(recipe, ok):
    assert dryrun.safe_to_try(recipe)[0] is ok


def test_sample_is_capped():
    assert len(dryrun.sample(pd.DataFrame({"a": range(1200)}))) == dryrun.SAMPLE_ROWS
    assert dryrun.sample(pd.DataFrame()) is None and dryrun.sample("x") is None


# ── The dry run itself ─────────────────────────────────────────────────────────────────
def _nodes(plan):
    return plan["nodes"], plan["edges"]


def test_a_sound_draft_passes_with_row_counts():
    rep = dryrun.dry_run(*_nodes(_plan(GOOD_SQL)), {"src_customers": CHURN}, ["src_customers"])
    assert rep["status"] == "passed" and rep["problems"] == [] and rep["sample_rows"] == len(CHURN)
    assert {n["node_id"]: (n["status"], n.get("rows_out")) for n in rep["nodes"]} == {
        "node_sql": ("ok", CHURN["contract"].nunique()), "node_sort": ("ok", CHURN["contract"].nunique())}


def test_a_runtime_error_is_a_problem_and_later_steps_are_not_reached():
    rep = dryrun.dry_run(*_nodes(_plan(BAD_SQL)), {"src_customers": CHURN}, ["src_customers"])
    assert rep["status"] == "failed"
    assert rep["problems"][0].startswith(f"Node 'node_sql' (sql_step) failed on a {len(CHURN)}-row sample")
    assert "revenue" in rep["problems"][0]
    assert [n["status"] for n in rep["nodes"]] == ["failed", "not_reached"]


def test_a_join_that_matches_nothing_is_a_problem_a_filter_that_does_is_a_warning():
    left = pd.DataFrame({"order_ref": ["SO-1", "SO-2"], "qty": [1, 2]})
    right = pd.DataFrame({"invoice_ref": ["INV-1", "INV-2"], "paid": [1, 1]})      # keys from different systems
    nodes = [{"id": "j", "recipe_id": "dataset_join",
              "config": {"join_type": "inner", "conditions": [{"left": "order_ref", "right": "invoice_ref", "operator": "="}]}},
             {"id": "f", "recipe_id": "row_filter", "config": {"conditions": [{"column": "qty", "operator": ">", "value": 99}]}}]
    edges = [{"source": "a", "target": "j", "target_handle": "left"}, {"source": "b", "target": "j", "target_handle": "right"},
             {"source": "a", "target": "f"}]
    rep = dryrun.dry_run(nodes, edges, {"a": left, "b": right}, ["a", "b"])
    assert any("Node 'j' (dataset_join) produced 0 rows from inputs of 2, 2 rows" in p for p in rep["problems"])
    assert rep["warnings"] == ["Step 'f' removed every row of the 2-row sample."]


def test_unsafe_steps_and_what_follows_them_are_never_run():
    unsafe = [{"id": "node_py", "recipe_id": "custom_python_step", "config": {"code": "import os; os.remove('x')"}},
              {"id": "node_after", "recipe_id": "sort", "config": {"columns": ["contract"]}},
              {"id": "node_mail", "recipe_id": "gmail", "config": {"to_email": "a@b.co"}}]
    plan = _plan(GOOD_SQL, unsafe, [{"source": "node_sql", "target": "node_py"}, {"source": "node_py", "target": "node_after"},
                                    {"source": "node_sort", "target": "node_mail"}])
    from backend.app.recipes.base.registry import recipe_registry
    boom = AssertionError("must never run in a preview")
    with patch.object(type(recipe_registry.get("custom_python_step")), "execute", side_effect=boom), \
            patch.object(type(recipe_registry.get("gmail")), "execute", side_effect=boom):
        rep = dryrun.dry_run(*_nodes(plan), {"src_customers": CHURN}, ["src_customers"])
    status = {n["node_id"]: n for n in rep["nodes"]}
    assert rep["status"] == "passed"
    assert status["node_py"]["status"] == "not_tried" and "generated code" in status["node_py"]["reason"]
    assert status["node_after"]["reason"] == "not tried (a step before it was not tried)"
    assert "sends or writes data" in status["node_mail"]["reason"]


def test_nothing_to_run_or_no_data_is_skipped_with_a_reason():
    rep = dryrun.dry_run(*_nodes(_plan(GOOD_SQL)), {}, ["src_customers"])
    assert rep["status"] == "skipped" and "No sample data" in rep["reason"]
    assert all(n["reason"] == "not tried (no sample data for its source)" for n in rep["nodes"][:1])
    mail = [{"id": "m", "recipe_id": "gmail", "config": {}}]
    rep = dryrun.dry_run(mail, [{"source": "s", "target": "m"}], {"s": CHURN}, ["s"])
    assert rep["status"] == "skipped" and "can be tried safely" in rep["reason"]


def test_a_slow_run_is_skipped_not_failed(monkeypatch):
    from backend.app.engine.execution.executor import DAGExecutor
    monkeypatch.setattr(dryrun, "DRY_RUN_TIMEOUT_S", 0.2)
    with patch.object(DAGExecutor, "execute_workflow", side_effect=lambda **kw: time.sleep(1)):
        rep = dryrun.dry_run(*_nodes(_plan(GOOD_SQL)), {"src_customers": CHURN}, ["src_customers"])
    assert rep["status"] == "skipped" and "took over 0.2s" in rep["reason"] and rep["problems"] == []


def test_no_run_state_is_left_behind():
    from backend.app.engine.execution.run_state import state_dir
    fixed = uuid.UUID("12345678123456781234567812345678")
    with patch.object(dryrun.uuid, "uuid4", return_value=fixed):
        dryrun.dry_run(*_nodes(_plan(BAD_SQL)), {"src_customers": CHURN}, ["src_customers"])
    assert not state_dir(f"dryrun_{fixed.hex[:12]}").parent.exists()


# ── In the builder ─────────────────────────────────────────────────────────────────────
def _build(plans, sources=(CHURN_SOURCE,), intent=None):
    fake = FakeLLM(intent or {"pattern": "transform"}, plans)
    with patch(LLM, side_effect=fake):
        return build_pipeline("Count customers and average charges per contract", list(sources)), fake


SOURCE = dict(CHURN_SOURCE, node_id="src_customers")


def test_a_runtime_error_goes_back_to_the_planner():
    out, fake = _build([_plan(BAD_SQL), _plan(GOOD_SQL)], [SOURCE])
    assert out["status"] == "ok" and out["repairs"] == 1
    problems = fake.plan_calls()[1]["user"].split("problems")[1]
    assert "Node 'node_sql' (sql_step) failed on a" in problems and "revenue" in problems
    assert out["dry_run"]["status"] == "passed" and out["dry_run"]["sample_rows"] == len(CHURN)
    assert "user1@acme.com" not in json.dumps(fake.calls)          # sample rows never reach the LLM


def test_a_draft_that_still_fails_is_shown_flagged():
    out, _ = _build([_plan(BAD_SQL)] * 3, [SOURCE])
    assert out["status"] == "partial" and out["repairs"] == 2
    assert out["dry_run"]["status"] == "failed"
    assert any("failed on a" in w for w in out["warnings"])
    assert out["recommended_dag"]["nodes"]                          # still drawn, with the problem shown


def test_trigger_sources_have_no_preview():
    trig = {"node_id": "tg", "recipe_id": "telegram_trigger", "config": {"bot_token": "x"}}
    plan = {"nodes": [{"id": "node_sort", "recipe_id": "sort", "config": {"columns": ["message"]}}],
            "edges": [{"source": "tg", "target": "node_sort"}]}
    out, _ = _build([plan], [trig], intent={"pattern": "trigger_reply"})
    assert out["dry_run"] == {"status": "skipped",
                              "reason": "No sample data: the sources are triggers, outside services or could not be read."}


# ── extend_from_node / configure_node ──────────────────────────────────────────────────
CANVAS = {"nodes": [{"id": "src", "recipe_id": "manual_data_entry", "config": {"data": CHURN_ROWS}},
                    {"id": "imp", "recipe_id": "missing_value_imputer", "config": {"strategy": "median"}},
                    {"id": "q", "recipe_id": "sql_step", "config": {"query": GOOD_SQL}}],
          "edges": [{"source": "src", "target": "imp"}, {"source": "src", "target": "q"}]}


def _mode(mode, target, replies, intent=None, session_id=None, query="Then keep only month-to-month contracts"):
    fake = FakeLLM(intent, replies)
    with patch(LLM, side_effect=fake):
        return build_pipeline(query, [], mode=mode, canvas=CANVAS, target_node_id=target, session_id=session_id), fake


def test_extend_from_a_source_is_previewed():
    plan = {"nodes": [{"id": "node_f", "recipe_id": "sql_step", "config": {"query": BAD_SQL}}],
            "edges": [{"source": "src", "target": "node_f"}]}
    fixed = {"nodes": [{"id": "node_f", "recipe_id": "sql_step", "config": {"query": GOOD_SQL}}],
             "edges": [{"source": "src", "target": "node_f"}]}
    out, _ = _mode("extend_from_node", "src", [plan, fixed], intent={"pattern": "transform"})
    assert out["status"] == "ok" and out["repairs"] == 1 and out["dry_run"]["status"] == "passed"


def test_extend_from_an_untested_step_says_how_to_get_a_preview_and_uses_a_session_when_there_is_one():
    plan = {"nodes": [{"id": "node_f", "recipe_id": "sql_step", "config": {"query": "SELECT * FROM df"}}],
            "edges": [{"source": "imp", "target": "node_f"}]}
    out, _ = _mode("extend_from_node", "imp", [plan], intent={"pattern": "transform"})
    assert out["dry_run"]["status"] == "skipped" and "run the pipeline up to it on the canvas" in out["dry_run"]["reason"]
    from backend.app.engine.execution.step_executor import NodeStepExecutor
    with patch.object(NodeStepExecutor, "load_node_output", return_value={"dataframe": CHURN}):
        out, _ = _mode("extend_from_node", "imp", [plan], intent={"pattern": "transform"}, session_id="sess-1")
    assert out["dry_run"]["status"] == "passed" and out["dry_run"]["sample_rows"] == len(CHURN)


def test_configure_tries_the_new_settings_on_the_nodes_input():
    bad = {"config": {"query": BAD_SQL}, "understood": [{"does": "total revenue", "fields": ["query"]}]}
    good = {"config": {"query": GOOD_SQL + " ORDER BY customers DESC"}, "understood": [{"does": "sort", "fields": ["query"]}]}
    out, fake = _mode("configure_node", "q", [bad, good], query="Order the totals by customers")
    assert out["status"] == "ok" and out["repairs"] == 1 and out["dry_run"]["status"] == "passed"
    assert "failed on a" in fake.calls[1]["user"]
    out, _ = _mode("configure_node", "q", [bad, bad, bad], query="Order the totals by customers")
    assert out["status"] == "partial" and out["dry_run"]["status"] == "failed"


def test_configure_without_input_rows_is_skipped_with_a_reason():
    canvas_node = {"config": {"strategy": "mean"}, "understood": [{"does": "use the mean", "fields": ["strategy"]}]}
    out, _ = _mode("configure_node", "imp", [canvas_node], query="Use the mean")
    assert out["dry_run"]["status"] == "passed"                 # its input is the source: previewed
    canvas = json.loads(json.dumps(CANVAS))
    canvas["edges"].append({"source": "imp", "target": "q"})
    canvas["edges"] = [e for e in canvas["edges"] if not (e["source"] == "src" and e["target"] == "q")]
    fake = FakeLLM(None, [{"config": {"query": GOOD_SQL}, "understood": [{"does": "x", "fields": ["query"]}]}])
    with patch(LLM, side_effect=fake):
        out = build_pipeline("Count per contract", [], mode="configure_node", canvas=canvas, target_node_id="q")
    assert out["dry_run"]["status"] == "skipped" and "run the pipeline up to it" in out["dry_run"]["reason"]
