"""
The builder does not propose pipelines that cannot run on the data, from a real failing case:
a 1-row lead list where the planner one-hot encoded names and sentences, used the person's name as
the model target, and the split then failed; and an extend request whose clarification offered
invented columns, asked about choices the builder should make, and could not add a second source.
"""
import json
from unittest.mock import patch

import pandas as pd
import pytest

from backend.app.recommendation.workflow_builder import build_pipeline
from backend.app.recommendation.workflow_builder import clarify
from backend.app.recommendation.workflow_builder import context as wctx
from backend.app.recommendation.workflow_builder import node_modes as nm
from backend.app.recommendation.workflow_builder.checker import check_plan
from backend.tests.test_rollout_step2_workflow_builder import LLM, FakeLLM

ONE_LEAD = [{"lead_name": "Sara Khan", "phone": "+917298449558",
             "inquiry": "Looking for a 2BR apartment in Marina around $450k, ready to view this week.",
             "document": "Listing M-204: 2BR Marina View, $440,000, available for immediate viewing Tue/Thu."}]
LEADS = [{"lead_name": f"Lead {i}", "phone": f"+9170000{i:05d}", "budget_k": 300 + i * 5,
          "inquiry": f"Looking for a {1 + i % 3}BR apartment in Marina around ${400 + i}k, ready to view soon.",
          "status": ["hot", "warm", "cold"][i % 3]} for i in range(30)]
SRC = {"node_id": "src", "recipe_id": "manual_data_entry", "label": "Leads", "config": {"data": LEADS}}
ONE_SRC = {"node_id": "src", "recipe_id": "manual_data_entry", "config": {"data": json.dumps(ONE_LEAD)}}

BAD_PLAN = {   # what the planner produced in the failing run
    "nodes": [{"id": "enc", "recipe_id": "categorical_encoder", "config": {"method": "one_hot", "columns": ["lead_name", "inquiry", "status"]}},
              {"id": "split", "recipe_id": "stratified_split", "config": {"target_column": "lead_name", "test_size": 0.2}},
              {"id": "rf", "recipe_id": "random_forest_trainer", "config": {"task_type": "classification", "target_column": "lead_name"}}],
    "edges": [{"source": "src", "target": "enc"}, {"source": "enc", "target": "split"}, {"source": "split", "target": "rf"}]}
GOOD_PLAN = {
    "nodes": [{"id": "enc", "recipe_id": "categorical_encoder", "config": {"method": "label", "columns": ["status"]}},
              {"id": "split", "recipe_id": "stratified_split", "config": {"target_column": "status", "test_size": 0.2}},
              {"id": "rf", "recipe_id": "random_forest_trainer", "config": {"task_type": "classification", "target_column": "status"}}],
    "edges": BAD_PLAN["edges"]}


def _infos(rows):
    return [{"node_id": "src", **wctx.summarize_dataframe(pd.DataFrame(rows))}]


# ── Column hints ───────────────────────────────────────────────────────────────────────
def test_columns_are_marked_identifier_or_free_text_even_with_one_row():
    cols = {c["name"]: c for c in _infos(ONE_LEAD)[0]["columns"]}
    assert cols["lead_name"]["hint"] == "identifier" and cols["phone"]["hint"] == "identifier"
    assert cols["inquiry"]["hint"] == "free_text" and cols["document"]["hint"] == "free_text"
    many = {c["name"]: c for c in _infos(LEADS)[0]["columns"]}
    assert "hint" not in many["status"] and "hint" not in many["budget_k"]
    assert wctx.column_hint("order_ref", "categorical", 50, 50, 8.0) == "identifier"     # different in every row


# ── Clarification ──────────────────────────────────────────────────────────────────────
def test_misspelt_target_is_matched_to_the_real_column():
    assert clarify.resolve_column("query", ["lead_name", "phone", "inquiry", "document"]) == "inquiry"
    assert clarify.resolve_column("Status", ["status", "budget_k"]) == "status"
    assert clarify.resolve_column("budget", ["budget_k", "lead_name"]) == "budget_k"
    assert clarify.resolve_column("xyz", ["status"]) is None
    assert clarify._cue_words("run a model keeping query as target variable") == ["query"]
    assert clarify._cue_words("predict the status of each lead") == ["status"]


def test_too_few_rows_is_asked_alone_and_answers_are_applied():
    intent = {"pattern": "ml_supervised", "source": "llm", "clear": False,
              "questions": [{"question": "Which merge?", "options": ["join", "append"]}]}
    qs = clarify.gate(dict(intent), _infos(ONE_LEAD), [], "predict inquiry")
    assert [q["field"] for q in qs] == ["ml_anyway"] and "1 row" in qs[0]["question"]
    assert qs[0]["options"] == [clarify.ML_SKIP, clarify.ML_BUILD]
    skip = dict(intent)
    assert clarify.gate(skip, _infos(ONE_LEAD), [{"question": "", "answer": clarify.ML_SKIP, "field": "ml_anyway"}]) == []
    assert skip["pattern"] == "transform" and "Left out the model" in skip["assumptions"][0]
    build = {"pattern": "ml_supervised", "source": "llm", "target_column": "status"}
    assert clarify.data_questions(build, _infos(LEADS[:5]), "", [{"answer": clarify.ML_BUILD, "field": "ml_anyway"}]) == []
    assert "load at least 20 rows" in build["assumptions"][0]


def test_builder_decided_questions_are_dropped_and_options_are_real_columns():
    intent = {"pattern": "transform", "source": "llm", "clear": False, "questions": [
        {"question": "Which column should be the target?", "field": "target_column", "options": ["query_result", "numbers"]},
        {"question": "What type of merge should be performed?", "options": ["join", "append"]},
        {"question": "Which columns should be used as keys for merging?", "options": ["lead_name"]},
        {"question": "Classification or regression?", "field": "task_type"},
        {"question": "Should replies go to Slack or email?", "options": ["Slack", "Email"]}]}
    qs = clarify.llm_questions(intent, _infos(LEADS))
    assert [q["question"] for q in qs] == ["Which column should be the target?", "Should replies go to Slack or email?"]
    assert qs[0]["options"] == ["budget_k", "status"]                  # real, label-like columns only
    only_dropped = dict(intent, questions=intent["questions"][1:4])
    assert clarify.llm_questions(only_dropped, _infos(LEADS)) == []   # nothing left to ask: build


def test_identifier_or_free_text_target_is_asked_unless_the_user_chose_it():
    for target in ("lead_name", "inquiry"):
        qs = clarify.data_questions({"pattern": "ml_supervised", "source": "llm", "target_column": target}, _infos(LEADS))
        assert qs[0]["field"] == "target_column" and target not in qs[0]["options"]
        assert "cannot learn to predict" in qs[0]["reason"]
    chosen = [{"question": "q", "answer": "inquiry", "field": "target_column"}]
    assert clarify.data_questions({"pattern": "ml_supervised", "source": "llm", "target_column": "inquiry"},
                                  _infos(LEADS), "", chosen) == []
    assert clarify.data_questions({"pattern": "ml_supervised", "source": "llm"}, _infos(LEADS),
                                  "train a model keeping stats as target")[0:0] == []


def test_target_from_a_misspelling_in_the_request_is_used_with_a_note():
    intent = {"pattern": "ml_supervised", "source": "llm"}
    assert clarify.data_questions(intent, _infos(LEADS), "train a model keeping stats as target") == []
    assert intent["target_column"] == "status" and "Took 'stats' to mean the column 'status'." in intent["assumptions"]


# ── Checker ────────────────────────────────────────────────────────────────────────────
def _check(plan, rows=LEADS, **kw):
    return check_plan(plan, [SRC], _infos(rows), "train a model", **kw)


def test_checker_refuses_the_failing_pipeline():
    errs = " | ".join(_check(BAD_PLAN).errors)
    assert "'lead_name' is a name or id" in errs                         # target of split and trainer
    assert "'inquiry' is free text" in errs and "Leave it out of 'columns'" in errs
    assert "node 'enc' before it already encodes 'lead_name'" in errs     # the target was encoded away


def test_checker_accepts_a_sound_pipeline_and_a_target_the_user_chose():
    assert _check(GOOD_PLAN).ok
    chosen = json.loads(json.dumps(GOOD_PLAN))
    for n in chosen["nodes"][1:]:
        n["config"]["target_column"] = "lead_name"
    assert not _check(chosen).ok and _check(chosen, targets_ok={"lead_name"}).ok


def test_encoder_with_no_columns_would_encode_free_text():
    plan = {"nodes": [{"id": "enc", "recipe_id": "categorical_encoder", "config": {"method": "one_hot"}}],
            "edges": [{"source": "src", "target": "enc"}]}
    errs = " | ".join(_check(plan).errors)
    assert "'inquiry' is free text" in errs and "Set 'columns' to only the short categorical columns" in errs
    label = {"nodes": [{"id": "enc", "recipe_id": "categorical_encoder", "config": {"method": "label", "columns": ["status"]}},
                       {"id": "f", "recipe_id": "row_filter", "config": {"conditions": [{"column": "status", "operator": "==", "value": 1}]}}],
             "edges": [{"source": "src", "target": "enc"}, {"source": "enc", "target": "f"}]}
    assert _check(label).ok                     # label encoding keeps the column name


def test_build_repairs_the_failing_plan():
    fake = FakeLLM({"pattern": "ml_supervised", "target_column": "status"}, [BAD_PLAN, GOOD_PLAN])
    with patch(LLM, side_effect=fake):
        out = build_pipeline("Predict each lead's status", [SRC])
    assert out["status"] == "ok" and out["repairs"] == 1
    assert "encodes 'lead_name'" in fake.plan_calls()[1]["user"]
    assert "Sara" not in json.dumps(fake.calls) and "+9170000" not in json.dumps(fake.calls)


def test_one_row_source_asks_before_planning():
    fake = FakeLLM({"pattern": "ml_supervised", "target_column": "inquiry"}, [BAD_PLAN])
    with patch(LLM, side_effect=fake):
        out = build_pipeline("Train a model keeping query as target variable", [ONE_SRC])
    assert out["status"] == "needs_clarification" and out["questions"][0]["field"] == "ml_anyway"
    assert fake.plan_calls() == []


# ── extend_from_node: the user's request ───────────────────────────────────────────────
USER_QUERY = ("I want to add another manual data entry node and use the same data as this manual data entry node and "
              "join or merge them then I want to run some sql query on in maybe let' say get all numbers afterwards "
              "I want to run a ML model on it keeping query as target varaible")
CANVAS = {"nodes": [{"id": "processor_manual_data_entry_1", "recipe_id": "manual_data_entry", "label": "Manual Data Entry",
                     "position": {"x": 155.5, "y": 46.6},
                     "config": {"data_format": "json_records", "data": json.dumps(ONE_LEAD)}}],
          "edges": [], "node_configs": {"processor_manual_data_entry_1": {"data_format": "json_records",
                                                                          "data": json.dumps(ONE_LEAD)}}}
TARGET = "processor_manual_data_entry_1"
MERGE_PLAN = {
    "explanation": "Joins the two lead lists on phone, keeps rows with a phone number.",
    "nodes": [{"id": "node_copy", "recipe_id": "manual_data_entry", "label": "Leads (copy)", "config": {"data": "[1 rows]"}},
              {"id": "node_join", "recipe_id": "dataset_join", "label": "Join",
               "config": {"join_type": "inner", "conditions": [{"left": "phone", "right": "phone", "operator": "="}]}},
              {"id": "node_sql", "recipe_id": "sql_step", "label": "Numbers",
               "config": {"query": "SELECT * FROM df WHERE phone IS NOT NULL"}}],
    "edges": [{"source": TARGET, "target": "node_join", "target_handle": "left"},
              {"source": "node_copy", "target": "node_join", "target_handle": "right"},
              {"source": "node_join", "target": "node_sql"}]}


def _extend(fake, answers=None, query=USER_QUERY, canvas=CANVAS):
    with patch(LLM, side_effect=fake):
        return build_pipeline(query, [], mode="extend_from_node", canvas=canvas, target_node_id=TARGET,
                              answers=answers, session_id="f6baff98")


def test_users_extend_request_asks_one_real_question():
    intent = {"pattern": "ml_supervised", "clear": False, "target_column": "query", "questions": [
        {"question": "Which column should be used as the target variable?", "field": "target_column",
         "options": ["query_result", "numbers"]},
        {"question": "What type of merge should be performed?", "options": ["join", "append"]}]}
    out = _extend(FakeLLM(intent, [MERGE_PLAN]))
    assert out["status"] == "needs_clarification" and out["mode"] == "extend_from_node"
    assert [q["field"] for q in out["questions"]] == ["ml_anyway"]
    assert "query_result" not in json.dumps(out)


def test_users_extend_request_builds_with_a_copied_source_after_skipping_the_model():
    fake = FakeLLM({"pattern": "ml_supervised", "target_column": "query"}, [MERGE_PLAN])
    out = _extend(fake, answers=[{"question": "rows", "answer": clarify.ML_SKIP, "field": "ml_anyway"}])
    assert out["status"] == "ok", out.get("warnings")
    dag = out["recommended_dag"]
    assert [n["id"] for n in dag["nodes"]] == ["node_copy", "node_join", "node_sql"]
    copy = dag["node_configs"]["node_copy"]["config"]
    assert copy["data"] == json.dumps(ONE_LEAD) and copy["data_format"] == "json_records"   # same data, copied
    assert out["warnings"][0].startswith("New node 'node_copy' uses the same data")
    assert any("Left out the model" in w for w in out["warnings"])
    assert "Sara" not in json.dumps(fake.calls) and "917298449558" not in json.dumps(fake.calls)
    plan_call = fake.plan_calls()[0]
    assert "manual_data_entry |" in plan_call["system"] + plan_call["user"]      # offered as a new source
    pos = {n["id"]: n["position"] for n in dag["nodes"]}
    assert pos["node_join"]["x"] > 155 and pos["node_copy"]["x"] < pos["node_join"]["x"]


def test_new_sources_only_when_asked_and_never_wired_into():
    from backend.app.recipes.base.registry import recipe_registry
    mde = recipe_registry.get_metadata("manual_data_entry")
    assert nm.requested_sources(USER_QUERY, mde) == {"manual_data_entry"}
    assert nm.requested_sources("then train a model", mde) == set()
    assert "csv_loader" in nm.requested_sources("also load a Data Ingestion node and join", mde)
    wired = json.loads(json.dumps(MERGE_PLAN))
    wired["edges"].append({"source": "node_sql", "target": "node_copy"})
    fake = FakeLLM({"pattern": "transform"}, [wired, MERGE_PLAN])
    out = _extend(fake, query="Add another manual data entry with the same data and join them")
    assert out["status"] == "ok" and out["repairs"] == 1
    assert "node_sql -> node_copy: sources take no incoming edges" in fake.plan_calls()[1]["user"]
    fake = FakeLLM({"pattern": "transform"}, [MERGE_PLAN, MERGE_PLAN, MERGE_PLAN])
    out = _extend(fake, query="Join it with itself and keep the numbers")        # no source asked for
    assert out["status"] == "partial" and any("do not add sources" in w for w in out["warnings"])


def test_new_empty_source_goes_to_setup_not_to_errors():
    plan = json.loads(json.dumps(MERGE_PLAN))
    plan["nodes"][0] = {"id": "node_csv", "recipe_id": "csv_loader", "config": {}}
    plan["edges"][1]["source"] = "node_csv"
    fake = FakeLLM({"pattern": "transform"}, [plan])
    out = _extend(fake, query="Add a Data Ingestion node and join it with this data")
    assert out["status"] == "ok", out.get("warnings")
    assert any(s["node_id"] == "node_csv" for s in out["setup_steps"])


# ── configure_node ─────────────────────────────────────────────────────────────────────
def test_configure_never_keeps_a_name_as_target():
    canvas = {"nodes": [{"id": "src", "recipe_id": "manual_data_entry", "config": {"data": LEADS}},
                        {"id": "split", "recipe_id": "stratified_split", "config": {"target_column": "status"}}],
              "edges": [{"source": "src", "target": "split"}]}
    bad = {"config": {"target_column": "lead_name"}}
    with patch(LLM, side_effect=FakeLLM(None, [bad, bad, bad])):
        out = build_pipeline("Split on the lead name", [], mode="configure_node", canvas=canvas, target_node_id="split")
    assert out["status"] == "partial" and out["config"]["target_column"] == "status" and out["changes"] == []


# ── Recipes ────────────────────────────────────────────────────────────────────────────
def test_manual_data_entry_keeps_phone_numbers_and_postcodes_as_text():
    from backend.app.recipes.ingestion.manual_data_entry import ManualDataEntryRecipe
    rows = [{"phone": "+917298449558", "zip": "02134", "amount": "12", "customer_no": "007"},
            {"phone": "+919800000000", "zip": "10001", "amount": "15", "customer_no": "010"}]
    df = ManualDataEntryRecipe().execute({}, {"data_format": "json_records", "data": json.dumps(rows)})["dataframe"]
    assert list(df["phone"]) == ["+917298449558", "+919800000000"]
    assert list(df["zip"]) == ["02134", "10001"] and list(df["customer_no"]) == ["007", "010"]
    assert pd.api.types.is_numeric_dtype(df["amount"])


@pytest.mark.parametrize("recipe", ["stratified_split", "train_test_split"])
def test_splitters_explain_too_few_rows(recipe):
    from backend.app.engine.execution.executor import diagnose_execution_error
    from backend.app.recipes.base.registry import recipe_registry
    r = recipe_registry.get(recipe)
    df = pd.DataFrame([{"a": 1, "y": "x"}])
    with pytest.raises(ValueError, match="Not enough rows to split: the data has 1 row") as exc:
        r.execute({"dataframe": df}, {"target_column": "y", "test_size": 0.2})
    diag = diagnose_execution_error(r, exc.value, {}, {}, {})
    assert diag["title"] == "Not Enough Data" and "Load more rows" in diag["suggestion"]
    two = r.execute({"dataframe": pd.DataFrame([{"a": 1, "y": "x"}, {"a": 2, "y": "z"}])},
                    {"target_column": "y", "test_size": 0.5})
    assert len(two["X_train"]) == 1 and len(two["X_test"]) == 1


def test_same_data_without_naming_the_recipe_adds_the_selected_nodes_recipe():
    from backend.app.recipes.base.registry import recipe_registry
    mde = recipe_registry.get_metadata("manual_data_entry")
    assert nm.requested_sources("Add a copy of this with the same data and join them", mde) == {"manual_data_entry"}
    hub = recipe_registry.get_metadata("chatbot_endpoint")
    assert nm.requested_sources("Add a copy of this with the same data", hub) == set()   # not a source


def test_a_target_the_user_chose_in_an_answer_is_built():
    chosen = json.loads(json.dumps(GOOD_PLAN))
    for n in chosen["nodes"][1:]:
        n["config"]["target_column"] = "lead_name"
    chosen["nodes"][0]["config"]["columns"] = ["status"]
    fake = FakeLLM({"pattern": "ml_supervised", "target_column": "lead_name"}, [chosen])
    with patch(LLM, side_effect=fake):
        out = build_pipeline("Predict the lead name", [SRC],
                             answers=[{"question": "Which column should the model predict?", "answer": "lead_name",
                                       "field": "target_column"}])
    assert out["status"] == "ok" and out["repairs"] == 0
