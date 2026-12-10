"""From the 'which product will sell most' test: the builder now runs each recipe's own check
(validate_config, what /validate runs), shows the planner the item format of list settings, corrects
'D' to 'D (Daily)' itself, counts the sources as the 'load the data' step, reports a dry run the engine
refused as failed (not passed), and asks the planner once more when its reply cannot be read."""
import copy
from unittest.mock import patch

import pandas as pd

from backend.app.recommendation.workflow_builder import build_pipeline, catalog, checker, dryrun, planner, spec
from backend.app.recommendation.workflow_builder.checker import CheckResult, check_plan, match_enum
from backend.tests.test_rollout_step2_workflow_builder import LLM, FakeLLM

ROWS = [{"Date": f"2016-{1 + i % 12:02d}-{1 + i % 28:02d}", "Product": ["P1", "P2", "P3"][i % 3],
         "Order_Quantity": 1 + i % 5, "Revenue": float(10 * (1 + i % 5))} for i in range(90)]
SRC = {"node_id": "src_1", "recipe_id": "manual_data_entry", "label": "Source 1", "config": {"data": ROWS}}
INFO = [{"node_id": "src_1", "column_source": "data", "columns": [{"name": c} for c in ROWS[0]], "row_count": 90}]
BAD_AGG = {"group_by": ["Product"], "aggregations": [{"name": "sum", "column": "Revenue", "alias": "total"}]}
GOOD_AGG = {"group_by": ["Product"], "aggregations": [{"column": "Revenue", "func": "sum"}]}


def _plan(agg_cfg, handle_na="Keep_NaN"):
    return {"explanation": "x", "nodes": [
        {"id": "n_lag", "recipe_id": "lag_feature_engineering", "label": "Lags", "step": "s2",
         "config": {"date_column": "Date", "target_column": "Order_Quantity", "handle_na": handle_na, "lag_periods": "1"}},
        {"id": "n_agg", "recipe_id": "aggregate", "label": "Totals", "step": "s3", "config": agg_cfg}],
        "edges": [{"source": "src_1", "target": "n_lag"}, {"source": "n_lag", "target": "n_agg"}]}


INTENT = {"pattern": "transform", "goal": "Revenue per product",
          "steps": [{"id": "s1", "does": "Load the CSV data from src_1"}, {"id": "s2", "does": "Add lag features"},
                    {"id": "s3", "does": "Sum revenue per product"}]}


# ── allowed values corrected without a repair round ─────────────────────────────────────
def test_enum_values_are_matched_to_what_was_meant():
    freq = ["D (Daily)", "W (Weekly)", "M (Monthly)", "H (Hourly)"]
    assert match_enum("D", freq) == "D (Daily)" and match_enum("daily", freq) == "D (Daily)"
    assert match_enum("m (monthly)", freq) == "M (Monthly)" and match_enum("Keep_NaN", ["drop_rows", "keep_nan"]) == "keep_nan"
    assert match_enum("Y", freq) is None and match_enum("", freq) is None
    assert match_enum("a", ["A (x)", "a (y)"]) is None                  # two fit: not guessed
    assert match_enum("a", ["A (x)", "a (y)", "B (a)"]) is None         # ambiguous code: stop, no later guess
    r = CheckResult()
    cfg = checker.check_settings("n", "prophet_forecaster", {"frequency": {"type": "string", "enum": freq}}, set(),
                                 {"frequency": "D"}, "", r)
    assert cfg == {"frequency": "D (Daily)"} and r.errors == []
    checker.check_settings("n", "prophet_forecaster", {"frequency": {"type": "string", "enum": freq}}, set(),
                           {"frequency": "Y"}, "", r)
    assert r.errors and "must be one of" in r.errors[0]


# ── the planner sees what list items look like ──────────────────────────────────────────
def test_catalog_shows_item_formats_and_enum_defaults():
    metas = {m.recipe_id: m for m in catalog.available_metas()}
    line = catalog.recipe_line(metas["aggregate"])
    assert "aggregations*(array of {column*, func*:sum|mean|" in line
    assert "destination(string:export_store|custom_path=export_store)" in catalog.recipe_line(metas["export_writer"])
    assert checker.item_format({"type": "array", "items": {"type": "string"}}) == ""
    assert checker.item_format({"type": "object", "properties": {"a": {}, "b": {"enum": [1, 2]}}, "required": ["a"]}) == \
        "{a*, b:1|2}"


# ── the recipe's own check ──────────────────────────────────────────────────────────────
def test_recipe_check_finds_wrong_list_items_with_the_format_to_use():
    r = check_plan(_plan(BAD_AGG), [SRC], INFO, "revenue per product")
    errs = [e for e in r.errors if "n_agg" in e]
    assert len(errs) == 1 and "At least one aggregation definition is required" in errs[0]
    assert "Each item of 'aggregations' must be {column*, func*:sum|mean|" in errs[0]
    assert check_plan(_plan(GOOD_AGG), [SRC], INFO, "revenue per product").ok


def test_recipe_check_skips_warnings_user_only_fields_and_broken_checks():
    class Fake:
        def __init__(self, errs):
            self.errs = errs

        def validate_config(self, cfg):
            if isinstance(self.errs, Exception):
                raise self.errs
            return self.errs

    props = {"aggregations": {"type": "array", "items": {"properties": {"column": {}}}}}
    cases = [(["⚠️ just a hint", "💡 tip"], []), (["SMTP password is required."], []), (["API key missing"], []),
             (["'to_email' is required."], []), (RuntimeError("boom"), []),
             (["Bad aggregations list"], ["Node 'n' (x): Bad aggregations list Each item of 'aggregations' must be {column}."])]
    for errs, expected in cases:
        with patch.object(checker.recipe_registry, "get", return_value=Fake(errs)):
            assert checker.recipe_errors("n", "x", {}, props, {"to_email"}) == expected, errs


def test_recipe_check_is_not_added_on_top_of_an_error_the_node_already_has():
    calls = []
    with patch.object(checker, "recipe_errors", side_effect=lambda nid, *a: calls.append(nid) or []):
        check_plan(_plan(GOOD_AGG, handle_na="sideways"), [SRC], INFO, "x")     # n_lag: bad allowed value
    assert calls == ["n_agg"]


def test_export_without_a_path_writes_to_the_export_store():
    plan = {"nodes": [{"id": "n_out", "recipe_id": "export_writer", "label": "Export",
                       "config": {"file_format": "csv", "destination": "custom_path", "custom_file_path": ""}}],
            "edges": [{"source": "src_1", "target": "n_out"}]}
    r = check_plan(plan, [SRC], INFO, "export it")
    cfg = r.nodes[0]["config"]
    assert cfg["destination"] == "export_store" and "custom_file_path" not in cfg and r.ok
    assert any("export store" in w for w in r.warnings)
    plan["nodes"][0]["config"]["custom_file_path"] = "/data/out.csv"
    assert check_plan(plan, [SRC], INFO, "export to /data/out.csv").nodes[0]["config"]["destination"] == "custom_path"


# ── 'load the data' is done by the sources ──────────────────────────────────────────────
def test_load_steps_are_covered_by_the_sources():
    words = {"src_1", "source", "1", "sales_data"}
    for does in ("Load the CSV data from src_1", "Read the sales_data dataset", "Ingest the uploaded file",
                 "load source 1"):
        assert spec.is_source_step(does, words), does
    for does in ("Load and clean the data", "Load the data and train a model", "Clean the data", "",
                 "the source data"):                                     # no load verb
        assert not spec.is_source_step(does, words), does
    steps = [{"id": "s1", "does": "Load the CSV data from src_1"}, {"id": "s2", "does": "Load and clean the data"}]
    status, problems = spec.coverage(steps, {"nodes": []}, set(), [{"node_id": "src_1", "label": "Source 1"}])
    assert status[0]["status"] == "built" and status[0]["node_ids"] == ["src_1"]
    assert status[1]["status"] == "missing" and len(problems) == 1
    status, _ = spec.coverage(steps[:1], {"nodes": []}, set())               # no sources given: unchanged
    assert status[0]["status"] == "missing"
    assert "never list loading or reading them as a step" in spec.SPEC_RULES


# ── a refused dry run is a failure ──────────────────────────────────────────────────────
def test_dry_run_refused_by_the_engine_is_reported_as_failed():
    nodes = [{"id": "n_agg", "recipe_id": "aggregate", "config": BAD_AGG}]
    edges = [{"source": "src_1", "target": "n_agg"}]
    rep = dryrun.dry_run(nodes, edges, {"src_1": pd.DataFrame(ROWS)}, ["src_1"])
    assert rep["status"] == "failed", rep
    assert rep["nodes"] == [{"node_id": "n_agg", "status": "failed",
                             "error": "At least one aggregation definition is required in 'aggregations'."}]
    assert rep["problems"] and "n_agg" in rep["problems"][0]
    good = dryrun.dry_run([{"id": "n_agg", "recipe_id": "aggregate", "config": GOOD_AGG}], edges,
                          {"src_1": pd.DataFrame(ROWS)}, ["src_1"])
    assert good["status"] == "passed" and good["nodes"][0]["status"] == "ok" and good["nodes"][0]["rows_out"] == 3


def test_refused_before_start_reading():
    class R:
        def __init__(self, status, results, logs):
            self.status, self.node_results, self.logs = status, results, logs
    assert dryrun.refused_before_start(R("SUCCESS", [], [])) is None
    assert dryrun.refused_before_start(R("FAILED", ["x"], ["❌ boom"])) is None           # it started
    by_node, general = dryrun.refused_before_start(R("FAILED", [], ["❌ DAG Resolution Error: cycle found"]))
    assert by_node == {} and general == "DAG Resolution Error: cycle found"
    by_node, _ = dryrun.refused_before_start(R("FAILED", [], [
        "❌ DAG Resolution Error: Invalid: ❌ Configuration Error for 'a' [Agg]: needs x. "
        "❌ Configuration Error for 'b' [Sort]: needs y."]))
    assert set(by_node) == {"a", "b"} and by_node["a"].startswith("needs x")
    by_node, general = dryrun.refused_before_start(R("FAILED", [], []))
    assert by_node == {} and general == "the engine did not run it"
    # a general refusal still fails the report
    nodes = [{"id": "n_agg", "recipe_id": "aggregate", "config": GOOD_AGG}]
    with patch("backend.app.engine.execution.executor.DAGExecutor.execute_workflow",
               return_value=R("FAILED", [], ["❌ DAG Resolution Error: cycle found"])):
        rep = dryrun.dry_run(nodes, [{"source": "src_1", "target": "n_agg"}], {"src_1": pd.DataFrame(ROWS)}, ["src_1"])
    assert rep["status"] == "failed" and rep["nodes"][0]["status"] == "not_reached"
    assert rep["problems"] == ["The pipeline could not start on the sample data: DAG Resolution Error: cycle found"]


# ── end to end: the user's case, no prophet needed ──────────────────────────────────────
def test_end_to_end_only_the_real_problem_is_repaired_and_the_sample_run_passes():
    fake = FakeLLM(INTENT, [_plan(BAD_AGG), _plan(GOOD_AGG)])
    with patch(LLM, side_effect=fake):
        out = build_pipeline("Sum revenue per product with lag features", [SRC])
    assert out["status"] == "ok" and out["repairs"] == 1, (out.get("status"), out.get("warnings"))
    repair_prompt = fake.plan_calls()[1]["user"]
    assert "Each item of 'aggregations' must be {column*, func*" in repair_prompt
    assert "handle_na" not in repair_prompt.split("It has these problems")[1]          # fixed without asking
    assert "Step s1" not in repair_prompt                                               # the source covers it
    lag = next(n for n in out["recommended_dag"]["nodes"] if n["id"] == "n_lag")
    assert lag["config"]["handle_na"] == "keep_nan"
    assert [s["status"] for s in out["understanding"]["steps"]] == ["built", "built", "built"]
    assert out["understanding"]["steps"][0]["node_ids"] == ["src_1"]
    assert out["dry_run"]["status"] == "passed" and {n["status"] for n in out["dry_run"]["nodes"]} == {"ok"}


# ── unreadable plans: one more try ──────────────────────────────────────────────────────
def test_unreadable_plan_is_asked_once_more_then_explained():
    good = copy.deepcopy(_plan(GOOD_AGG))
    fake = FakeLLM(INTENT, ['{"explanation": "cut off', good])
    with patch(LLM, side_effect=fake):
        out = build_pipeline("Sum revenue per product with lag features", [SRC])
    assert out["status"] == "ok"
    calls = fake.plan_calls()
    assert len(calls) == 2 and planner.UNREADABLE_RETRY_NOTE.strip() in calls[1]["user"]
    assert planner.UNREADABLE_RETRY_NOTE.strip() not in calls[0]["user"]

    fake = FakeLLM(INTENT, ["not json", "still not json"])
    with patch(LLM, side_effect=fake):
        out = build_pipeline("Sum revenue per product with lag features", [SRC])
    assert out["status"] == "error" and "twice: its reply was not valid JSON" in out["message"]

    seen = []

    def plan_pipeline(system, user, max_tokens=2500):
        seen.append(max_tokens)
        return None, {"content": "{\"nodes\": [", "truncated": True, "provider_used": "groq"}

    with patch.object(planner, "plan_pipeline", side_effect=plan_pipeline), \
            patch(LLM, side_effect=FakeLLM(INTENT, [])):
        out = build_pipeline("Sum revenue per product with lag features", [SRC])
    assert "cut off" in out["message"] and seen == [2500, 3500]                 # the retry gets more room


def test_configure_preview_refused_for_the_canvas_wiring_is_not_a_failure():
    class R:
        status, node_results = "FAILED", []

        def __init__(self, logs):
            self.logs = logs
    nodes = [{"id": "n_agg", "recipe_id": "aggregate", "config": GOOD_AGG}]
    edges = [{"source": "src_1", "target": "n_agg"}]
    wiring = R(["❌ DAG Resolution Error: ❌ Incompatible Connection for 'n_agg': trainers expect split partitions"])
    with patch("backend.app.engine.execution.executor.DAGExecutor.execute_workflow", return_value=wiring):
        rep = dryrun.dry_run(nodes, edges, {"src_1": pd.DataFrame(ROWS)}, ["src_1"], refusal_is_problem=False)
    assert rep["status"] == "skipped" and rep["problems"] == [] and "could not start" in rep["reason"]
    assert rep["nodes"][0] == {"node_id": "n_agg", "status": "not_reached", "reason": "the preview could not start"}
    settings = R(["❌ Configuration Error for 'n_agg' [Aggregate]: needs a func."])
    with patch("backend.app.engine.execution.executor.DAGExecutor.execute_workflow", return_value=settings):
        rep = dryrun.dry_run(nodes, edges, {"src_1": pd.DataFrame(ROWS)}, ["src_1"], refusal_is_problem=False)
    assert rep["status"] == "failed" and rep["problems"] == ["Node 'n_agg' (aggregate): needs a func."]
