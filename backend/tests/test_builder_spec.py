"""
Phase A: the builder writes down what it understood (goal, steps, column meanings, open choices),
settles what the data can settle before asking, asks only about choices that change the result,
and checks that every step of the request was built (or says it was not).
"""
import json
from unittest.mock import patch

import pytest

from backend.app.recommendation.workflow_builder import build_pipeline
from backend.app.recommendation.workflow_builder import spec
from backend.app.recommendation.workflow_builder.node_modes import configure_coverage
from backend.tests.test_rollout_step2_workflow_builder import CHURN_PLAN, CHURN_SOURCE, LLM, FakeLLM

COLS = ["customer_id", "email", "tenure_months", "monthly_charges", "contract", "churn"]
STEPS = [{"id": "s1", "does": "fill missing values"}, {"id": "s2", "does": "train a churn model"},
         {"id": "s3", "does": "evaluate the model"}]
INTENT = {"pattern": "ml_supervised", "target_column": "churn", "goal": "Predict churn and evaluate it", "steps": STEPS}


def _tagged(plan, tags):
    p = json.loads(json.dumps(plan))
    p["nodes"] = [dict(n, step=tags[n["id"]]) for n in p["nodes"] if n["id"] in tags]
    p["edges"] = [e for e in p["edges"] if e["target"] in tags]
    return p


FULL = _tagged(CHURN_PLAN, {"node_impute": "s1", "node_split": "s2", "node_model": "s2", "node_eval": "s3"})
NO_EVAL = _tagged(CHURN_PLAN, {"node_impute": "s1", "node_split": "s2", "node_model": "s2"})


def _build(intent, plans, query="Fill gaps, train a churn model and evaluate it", answers=None):
    fake = FakeLLM(intent, plans)
    with patch(LLM, side_effect=fake):
        return build_pipeline(query, [CHURN_SOURCE], answers=answers), fake


# ── Spec parts ─────────────────────────────────────────────────────────────────────────
def test_normalize_spec():
    out = spec.normalize_spec({"steps": ["load", {"id": "s2", "does": "join"}, {"id": "s2", "does": "dup"}, {"does": ""}],
                               "column_refs": [{"said": "query", "column": "inquiry", "confidence": 3},
                                               {"said": "x", "confidence": "bad"}, "junk"],
                               "ambiguities": [{"question": "Which region?", "blocking": "yes", "options": ["N"]}, {"q": 1}]})
    assert out["steps"] == [{"id": "s1", "does": "load"}, {"id": "s2", "does": "join"}]
    assert out["column_refs"] == [{"said": "query", "column": "inquiry", "confidence": 1.0},
                                  {"said": "x", "column": None, "confidence": 0.5}]
    assert out["ambiguities"][0]["blocking"] is False and len(out["ambiguities"]) == 1
    assert spec.normalize_spec({})["steps"] == [] and spec.normalize_spec({})["goal"] == ""


def test_heuristic_steps():
    steps = spec.heuristic_steps("Union the years, then remove duplicates; join products. Afterwards sort by revenue")
    assert [s["does"] for s in steps] == ["Union the years", "remove duplicates", "join products", "Afterwards sort by revenue"]


def test_column_words_are_mapped_or_asked():
    intent = {"column_refs": [{"said": "churn", "column": "churn", "confidence": 1},
                              {"said": "charges", "column": None, "confidence": 0.6},
                              {"said": "region", "column": None, "confidence": 0.2}]}
    qs = spec.resolve_spec(intent, COLS, [])
    assert intent["column_map"] == {"churn": "churn", "charges": "monthly_charges"}
    assert "Took 'charges' to mean the column 'monthly_charges'." in intent["assumptions"]
    assert qs == [{"question": "Which column do you mean by 'region'?", "reason": "No column in your sources is called 'region'.",
                   "field": "column:region", "options": COLS}]
    answered = {"column_refs": intent["column_refs"]}
    assert spec.resolve_spec(answered, COLS, [{"question": "", "answer": "contract", "field": "column:region"}]) == []
    assert answered["column_map"]["region"] == "contract"


def test_only_blocking_open_choices_are_asked_and_only_once():
    amb = [{"question": "Email the top 20 or all at-risk customers?", "reason": "changes who is emailed",
            "options": ["Top 20", "All"], "blocking": True, "default": "Top 20"},
           {"question": "Round charges to 2 decimals?", "reason": "cosmetic", "options": ["Yes", "No"],
            "blocking": False, "default": "Yes"},
           {"question": "Join or append the tables?", "reason": "", "blocking": True, "default": "join"},
           {"question": "Which column is the target?", "field": "target_column", "blocking": True}]
    intent = spec.normalize_spec({"ambiguities": amb})
    qs = spec.resolve_spec(intent, COLS, [])
    assert [q["question"] for q in qs] == ["Email the top 20 or all at-risk customers?"]
    assert qs[0]["options"] == ["Top 20", "All"]
    assert intent["assumptions"] == ["Assumed 'Yes' for: Round charges to 2 decimals."]
    later = spec.normalize_spec({"ambiguities": amb})            # after a round of answers: assume, never ask again
    assert spec.resolve_spec(later, COLS, [{"question": "other", "answer": "x", "field": ""}]) == []
    assert "Assumed 'Top 20' for: Email the top 20 or all at-risk customers." in later["assumptions"]


def test_coverage():
    plan = {"nodes": [{"id": "a", "step": "s1"}, {"id": "b", "step": ["s2", "s3"]}, {"id": "gone", "step": "s4"}],
            "unsupported": ["s5: no recipe sends faxes"]}
    steps = [{"id": f"s{i}", "does": f"thing {i}"} for i in range(1, 7)]
    status, problems = spec.coverage(steps, plan, {"a", "b"})
    assert [s["status"] for s in status] == ["built", "built", "built", "missing", "not_supported", "missing"]
    assert status[1]["node_ids"] == ["b"] and len(problems) == 2
    assert problems[0].startswith("Step s4 ('thing 4') has no node")
    assert spec.coverage([{"id": "s1", "does": "x"}], {"nodes": [{"id": "a", "step": "s1, s10"}]}, {"a"})[0][0]["status"] == "built"


# ── In the builder ─────────────────────────────────────────────────────────────────────
def test_every_step_is_built_and_reported():
    out, fake = _build(INTENT, [FULL])
    assert out["status"] == "ok" and out["repairs"] == 0
    u = out["understanding"]
    assert u["goal"] == "Predict churn and evaluate it"
    assert [(s["id"], s["status"], s["node_ids"]) for s in u["steps"]] == [
        ("s1", "built", ["node_impute"]), ("s2", "built", ["node_split", "node_model"]), ("s3", "built", ["node_eval"])]
    plan_user = fake.plan_calls()[0]["user"]
    assert "Understood request:" in plan_user and "s3: evaluate the model" in plan_user
    assert "tag each node with the step id" in fake.plan_calls()[0]["system"]


def test_a_missing_step_goes_back_to_the_planner():
    out, fake = _build(INTENT, [NO_EVAL, FULL])
    assert out["status"] == "ok" and out["repairs"] == 1
    assert "Step s3 ('evaluate the model') has no node" in fake.plan_calls()[1]["user"]


def test_a_step_never_built_is_reported_not_dropped():
    out, _ = _build(INTENT, [NO_EVAL, NO_EVAL, NO_EVAL])
    assert out["status"] == "partial" and out["repairs"] == 2
    assert any(u.startswith("s3: evaluate the model (not built") for u in out["unsupported"])
    assert out["understanding"]["steps"][2]["status"] == "missing"
    assert "Not included" in out["explanation"]


def test_a_step_declared_unsupported_needs_no_repair():
    plan = dict(NO_EVAL, unsupported=["s3: evaluation is done elsewhere"])
    out, _ = _build(INTENT, [plan])
    assert out["repairs"] == 0 and out["status"] == "partial"
    assert out["understanding"]["steps"][2]["status"] == "not_supported"


def test_column_meanings_reach_the_planner():
    intent = dict(INTENT, column_refs=[{"said": "charges", "column": None, "confidence": 0.7}])
    out, fake = _build(intent, [FULL], query="Fill gaps, train a churn model on charges and evaluate it")
    assert "'charges' = column 'monthly_charges'" in fake.plan_calls()[0]["user"]
    assert "Took 'charges' to mean the column 'monthly_charges'." in out["warnings"]
    assert out["understanding"]["column_map"] == {"charges": "monthly_charges"}


def test_unknown_column_word_is_asked_then_used():
    intent = dict(INTENT, column_refs=[{"said": "region", "column": None, "confidence": 0.1}])
    query = "Fill gaps, train a churn model per region and evaluate it"     # the word must be in the request
    out, fake = _build(intent, [FULL], query=query)
    assert out["status"] == "needs_clarification" and out["questions"][0]["field"] == "column:region"
    assert fake.plan_calls() == []
    out, fake = _build(intent, [FULL], query=query,
                       answers=[{"question": "Which column do you mean by 'region'?",
                                 "answer": "contract", "field": "column:region"}])
    assert out["status"] == "ok" and "'region' = column 'contract'" in fake.plan_calls()[0]["user"]


def test_blocking_choice_is_asked_and_small_ones_are_assumed():
    amb = [{"question": "Top 20 or all at-risk customers?", "reason": "who is emailed", "options": ["Top 20", "All"],
            "blocking": True, "default": "Top 20"},
           {"question": "Sort by risk?", "reason": "", "blocking": False, "default": "Yes"}]
    out, _ = _build(dict(INTENT, ambiguities=amb), [FULL])
    assert out["status"] == "needs_clarification" and [q["question"] for q in out["questions"]] == ["Top 20 or all at-risk customers?"]
    out, fake = _build(dict(INTENT, ambiguities=amb), [FULL],
                       answers=[{"question": "Top 20 or all at-risk customers?", "answer": "All"}])
    assert out["status"] == "ok" and "Assumed 'Yes' for: Sort by risk." in out["warnings"]
    assert "Top 20 or all at-risk customers?: All" in fake.plan_calls()[0]["user"]


def test_without_an_llm_intent_there_is_no_coverage_check():
    out, _ = _build(None, [CHURN_PLAN])      # intent reply is not JSON: keyword fallback, no steps
    assert out["status"] in ("ok", "partial") and out["understanding"]["steps"] == []
    assert out["repairs"] == 0 or "has no node" not in json.dumps(out)


# ── configure_node ─────────────────────────────────────────────────────────────────────
def test_configure_coverage():
    reply = {"understood": [{"does": "favour recall", "fields": ["scale_pos_weight"]},
                            {"does": "use 300 trees", "fields": ["n_estimators"]},
                            {"does": "email the report", "fields": []},
                            {"does": "set the password", "fields": ["smtp_password"]}],
             "asks_for_new_steps": True}
    items, gaps = configure_coverage(reply, {"scale_pos_weight": 3}, {"smtp_password"})
    assert [i["status"] for i in items] == ["changed", "not_done", "later_step", "needs_setup"]
    assert gaps == ["'use 300 trees' changed no setting (n_estimators were not accepted). Set the setting(s) that do it, "
                    "or mark it as a later step (asks_for_new_steps)."]


CANVAS = {"nodes": [{"id": "src", "recipe_id": "manual_data_entry", "config": {"data": CHURN_SOURCE["config"]["data"]}},
                    {"id": "model", "recipe_id": "xgboost_trainer", "config": {"task_type": "classification",
                                                                               "target_column": "churn"}}],
          "edges": [{"source": "src", "target": "model"}]}


def _configure(replies, query="Favour recall and use 300 trees", answers=None):
    fake = FakeLLM(None, replies)
    with patch(LLM, side_effect=fake):
        return build_pipeline(query, [], mode="configure_node", canvas=CANVAS, target_node_id="model", answers=answers), fake


def test_configure_repairs_a_part_it_skipped():
    half = {"config": {"scale_pos_weight": 3}, "understood": [
        {"does": "favour recall", "fields": ["scale_pos_weight"]}, {"does": "use 300 trees", "fields": []}]}
    full = {"config": {"scale_pos_weight": 3, "n_estimators": 300}, "understood": [
        {"does": "favour recall", "fields": ["scale_pos_weight"]}, {"does": "use 300 trees", "fields": ["n_estimators"]}]}
    out, fake = _configure([half, full])
    assert out["status"] == "ok" and out["repairs"] == 1 and out["config"]["n_estimators"] == 300
    assert "'use 300 trees' changed no setting" in fake.calls[1]["user"]
    assert [c["status"] for c in out["understanding"]["changes"]] == ["changed", "changed"]
    out, _ = _configure([half, half, half])
    assert out["status"] == "partial" and "Not done: use 300 trees." in out["warnings"]


def test_configure_asks_a_blocking_choice_once():
    amb = {"config": {}, "ambiguities": [{"question": "Recall or precision?", "reason": "opposite settings",
                                          "options": ["Recall", "Precision"], "blocking": True, "default": "Recall"}]}
    out, _ = _configure([amb], query="Make the model better for us")
    assert out["status"] == "needs_clarification" and out["questions"][0]["options"] == ["Recall", "Precision"]
    ok = dict(amb, config={"scale_pos_weight": 3}, understood=[{"does": "favour recall", "fields": ["scale_pos_weight"]}])
    out, _ = _configure([ok], query="Make the model better for us",
                        answers=[{"question": "Recall or precision?", "answer": "Recall"}])
    assert out["status"] == "ok" and out["understanding"]["changes"][0]["status"] == "changed"


def test_unknown_column_word_is_not_asked_again_after_a_round_of_answers():
    intent = {"column_refs": [{"said": "region", "column": None, "confidence": 0.1}]}
    assert spec.resolve_spec(intent, COLS, [{"question": "Something else?", "answer": "yes", "field": ""}]) == []
    assert "region" not in intent["column_map"]
