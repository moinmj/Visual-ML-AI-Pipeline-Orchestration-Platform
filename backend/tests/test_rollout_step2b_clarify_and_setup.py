"""
Recommend AI v2, follow-up to Step 2: clarification gate (needs_clarification, like AI Plan),
setup_steps + "Before you run" in the explanation, the top dataset kept next to other sources,
and paid APIs never called while building a recommendation.
"""
import json
from unittest.mock import patch

import pandas as pd
import pytest

from backend.app.recommendation.workflow_builder import build_pipeline
from backend.app.recommendation.workflow_builder import clarify
from backend.app.recommendation.workflow_builder import context as wctx
from backend.tests.test_rollout_step2_workflow_builder import (CHURN_PLAN, CHURN_ROWS, CHURN_SOURCE, LLM, FakeLLM,
                                                                _build, _post)

SALES = {"node_id": "src_sales", "recipe_id": "manual_data_entry",
         "config": {"data": [{"region": "N", "amount": 10.0 + i, "product": "p"} for i in range(30)]}}


# ── Precheck: no LLM call for empty requests ───────────────────────────────────────────
@pytest.mark.parametrize("query", ["asdf", "do something", "  Build a pipeline! ", "zxcvbnm qwrtp", "???"])
def test_bogus_query_asks_before_any_llm_call(query):
    fake = FakeLLM({"pattern": "transform"}, [CHURN_PLAN])
    out = _build(fake, query=query)
    assert out["status"] == "needs_clarification" and fake.calls == []
    q = out["questions"][0]
    assert q["question"] and q["reason"]


@pytest.mark.parametrize("query", ["forecast", "Summarize", "Classify churn"])
def test_short_real_requests_pass_the_precheck(query):
    assert clarify.precheck(query) == []


def test_source_problems_come_before_questions():
    assert build_pipeline("asdf", [])["status"] == "needs_source"
    out = build_pipeline("asdf", [{"node_id": "s", "recipe_id": "csv_loader", "config": {}}])
    assert out["status"] == "needs_source_config"


# ── LLM says the request is unclear ────────────────────────────────────────────────────
UNCLEAR = {"pattern": "transform", "clear": False, "unclear_reason": "Weather is not in these sources",
           "questions": [{"question": "Which column holds the values to forecast?", "reason": "No weather data",
                          "field": "target_column", "options": ["monthly_charges"]},
                         "Should I add a weather API?"]}


def test_unclear_request_returns_questions_and_never_plans():
    fake = FakeLLM(UNCLEAR, [CHURN_PLAN])
    out = _build(fake, query="Forecast the weather for next week")
    assert out["status"] == "needs_clarification" and fake.plan_calls() == []
    assert out["questions"][0] == {"question": "Which column holds the values to forecast?", "reason": "No weather data",
                                   "field": "target_column", "options": ["monthly_charges"]}
    assert out["questions"][1]["question"] == "Should I add a weather API?"


def test_answers_are_used_and_the_llm_is_not_asked_again():
    fake = FakeLLM(UNCLEAR, [CHURN_PLAN])
    answers = [{"question": "Which column?", "answer": "churn", "field": "target_column"},
               {"question": "Should I add a weather API?", "answer": "No, predict churn and email the list"},
               {"question": "empty", "answer": "  "}]
    with patch(LLM, side_effect=fake):
        out = build_pipeline("Forecast the weather for next week", [CHURN_SOURCE], answers=answers)
    assert out["status"] == "ok", out.get("questions") or out.get("warnings")
    plan_user = fake.plan_calls()[0]["user"]
    assert "No, predict churn and email the list" in plan_user and '"target_column": "churn"' in plan_user
    assert "empty" not in plan_user


def test_clarification_markers_without_questions_get_a_generic_question():
    out = _build(FakeLLM({"pattern": "transform", "clear": False}, [CHURN_PLAN]), query="Make my data better somehow")
    assert out["status"] == "needs_clarification" and len(out["questions"]) == 1


def test_clear_request_is_not_asked():
    out = _build(FakeLLM({"pattern": "ml_supervised", "clear": True, "questions": [{"question": "ignored?"}]},
                         [CHURN_PLAN]))
    assert out["status"] == "ok"


# ── Data questions ─────────────────────────────────────────────────────────────────────
def test_target_named_in_the_request_is_used_without_asking():
    fake = FakeLLM({"pattern": "ml_supervised"}, [CHURN_PLAN])
    out = _build(fake, query="Train a model on monthly charges")
    assert out["status"] == "ok"
    assert '"target_column": "monthly_charges"' in fake.plan_calls()[0]["user"]


def test_missing_target_is_asked_with_label_like_options():
    fake = FakeLLM({"pattern": "ml_supervised"}, [CHURN_PLAN])
    out = _build(fake, query="Train a good model and email me the results")
    assert out["status"] == "needs_clarification" and fake.plan_calls() == []
    q = out["questions"][0]
    assert q["field"] == "target_column"
    assert "churn" in q["options"] and "contract" in q["options"]
    assert "customer_id" not in q["options"] and "email" not in q["options"]
    # Answering it builds the pipeline with that target.
    fake2 = FakeLLM({"pattern": "ml_supervised"}, [CHURN_PLAN])
    with patch(LLM, side_effect=fake2):
        out2 = build_pipeline("Train a good model and email me the results", [CHURN_SOURCE],
                              answers=[{"question": q["question"], "answer": "churn", "field": "target_column"}])
    assert out2["status"] == "ok" and '"target_column": "churn"' in fake2.plan_calls()[0]["user"]


def test_unknown_target_from_the_llm_is_asked():
    out = _build(FakeLLM({"pattern": "ml_supervised", "target_column": "revenue"}, [CHURN_PLAN]),
                 query="Predict revenue")
    assert out["status"] == "needs_clarification" and "'revenue' is not a column" in out["questions"][0]["reason"]


def test_forecast_without_a_date_column_is_asked():
    fake = FakeLLM({"pattern": "ml_forecast", "target_column": "amount"}, [CHURN_PLAN])
    out = _build(fake, sources=[SALES], query="Forecast next month's amount by region")
    assert out["status"] == "needs_clarification"
    assert out["questions"][0]["field"] == "time_column" and "amount" in out["questions"][0]["options"]
    dated = dict(SALES, config={"data": [dict(r, order_date="2026-01-0%d" % (i % 9 + 1))
                                         for i, r in enumerate(SALES["config"]["data"])]})
    assert clarify.data_questions({"pattern": "ml_forecast", "target_column": "amount"},
                                  [wctx.summarize_dataframe(pd.DataFrame(dated["config"]["data"]))]) == []


def test_no_data_questions_when_columns_are_unknown_or_cut():
    intent = {"pattern": "ml_supervised", "source": "llm"}
    assert clarify.data_questions(dict(intent), [{"column_source": "unknown", "columns": []}]) == []
    assert clarify.data_questions(dict(intent), [{"columns": [{"name": "a"}], "more_columns": 30}]) == []
    assert clarify.data_questions(dict(intent), [{"columns": [{"name": "a"}]}], "x")[0]["field"] == "target_column"
    # No LLM verdict (keyword fallback): the planner picks the target, no question.
    assert clarify.data_questions({"pattern": "ml_supervised", "source": "heuristic"}, [{"columns": [{"name": "a"}]}]) == []


def test_answered_question_is_not_asked_again():
    intent = {"pattern": "ml_supervised", "source": "llm", "target_column": "ghost"}
    infos = [{"columns": [{"name": "a"}]}]
    assert clarify.gate(dict(intent), infos, [{"question": "x", "answer": "a", "field": "target_column"}]) == []
    assert len(clarify.gate(dict(intent), infos, [])) == 1


# ── Setup steps and "Before you run" ───────────────────────────────────────────────────
def test_setup_steps_and_before_you_run_in_explanation():
    plan = json.loads(json.dumps(CHURN_PLAN))
    split = next(n for n in plan["nodes"] if n["id"] == "node_split")
    del split["config"]["target_column"]             # required, still empty after the repairs
    plan["unsupported"] = ["Post to Microsoft Teams: no recipe for it"]
    out = _build(FakeLLM({"pattern": "ml_supervised"}, [plan, plan, plan]))
    steps = {s["node_id"]: s for s in out["setup_steps"]}
    assert set(steps) == {"node_mail", "node_split"}
    items = {i["field"]: i for i in steps["node_mail"]["items"]}
    assert items["to_email"]["how"] == "Open the node and type it in."
    assert items["to_email"]["why"].startswith("Not given in the request")
    split_item = steps["node_split"]["items"][0]
    assert split_item["field"] == "target_column" and "choose a column" in split_item["how"]
    assert steps["node_mail"]["label"] == "Email" and steps["node_mail"]["recipe_id"] == "gmail"
    exp = out["explanation"]
    assert exp.startswith(CHURN_PLAN["explanation"])
    assert "Before you run, configure these nodes:" in exp and "- Email:" in exp
    assert "Not included (no recipe can do it yet):\n- Post to Microsoft Teams" in exp


def test_no_setup_section_when_nothing_to_configure():
    plan = json.loads(json.dumps(CHURN_PLAN))
    plan["nodes"] = [n for n in plan["nodes"] if n["id"] != "node_mail"]
    plan["edges"] = [e for e in plan["edges"] if e["target"] != "node_mail"]
    out = _build(FakeLLM({"pattern": "ml_supervised"}, [plan]))
    assert out["status"] == "ok" and out["setup_steps"] == []
    assert "Before you run" not in out["explanation"]


def test_how_text_by_field_kind():
    assert "saved credential" in clarify._how("api_password", {"input_type": "password"})
    assert "saved credential" in clarify._how("bot_token", {})
    assert "choose a column" in clarify._how("query_column", {"input_type": "column_select"})
    assert "pick one of: a, b" in clarify._how("mode", {"enum": ["a", "b"]})
    assert clarify._how("threshold", {}) == "Open the node and fill it in."


def test_before_you_run_is_capped():
    steps = [{"label": f"N{i}", "items": [{"title": "t", "why": "w.", "how": "h"}]} for i in range(15)]
    text = clarify.before_you_run(steps, [], limit=10)
    assert text.count("\n- N") == 10 and "...and 5 more" in text


# ── Paid APIs are not called while recommending ────────────────────────────────────────
def test_metered_source_is_never_run():
    from backend.app.recipes.base.registry import recipe_registry
    recipe = recipe_registry.get("dataforseo_connector")
    with patch.object(type(recipe), "execute", side_effect=AssertionError("must not call a paid API")), \
            patch("httpx.post", side_effect=AssertionError("no network")):
        info = wctx.read_source({"node_id": "seo", "config": {"default_query": "mes software"}}, recipe, {})
    assert info["column_source"] in ("declared", "unknown")
    assert not wctx._runnable(recipe_registry.get_metadata("dataforseo_connector"))
    assert wctx._runnable(recipe_registry.get_metadata("hubspot_connector"))       # free reads still run


# ── Endpoint ───────────────────────────────────────────────────────────────────────────
BUILDER = "backend.app.recommendation.workflow_builder.build_pipeline"


def _capture():
    seen = {}

    def fake(query, sources, mode="build", hints=None, answers=None, *node_mode_args):
        seen.update(query=query, sources=sources, answers=answers)
        return {"status": "needs_clarification", "recommendation_source": "workflow_builder", "questions": []}
    return seen, fake


@pytest.mark.asyncio
async def test_top_dataset_is_kept_next_to_added_sources_and_answers_pass_through():
    seen, fake = _capture()
    with patch(BUILDER, side_effect=fake):
        resp = await _post({"query": "Join and predict churn", "dataset_id": "ds-1", "sources": [CHURN_SOURCE],
                            "answers": [{"question": "Which column?", "answer": "churn", "field": "target_column"}]})
    assert resp.status_code == 200 and resp.json()["status"] == "needs_clarification"
    assert [s["recipe_id"] for s in seen["sources"]] == ["csv_loader", "manual_data_entry"]
    assert seen["sources"][0]["config"] == {"dataset_id": "ds-1"}
    assert seen["answers"][0]["answer"] == "churn"


@pytest.mark.asyncio
async def test_top_dataset_is_not_added_twice():
    seen, fake = _capture()
    src = {"node_id": "a", "recipe_id": "csv_loader", "config": {"dataset_id": "ds-1"}}
    with patch(BUILDER, side_effect=fake):
        await _post({"query": "Predict churn", "dataset_id": "ds-1", "sources": [src]})
    assert [s["node_id"] for s in seen["sources"]] == ["a"]
    seen2, fake2 = _capture()
    with patch(BUILDER, side_effect=fake2):          # an old-style request still maps to one source
        await _post({"query": "Predict churn", "dataset_id": "ds-2"})
    assert seen2["sources"] == [{"node_id": "node_csv", "recipe_id": "csv_loader", "config": {"dataset_id": "ds-2"}}]


def test_after_answers_a_new_llm_question_does_not_start_a_loop():
    reworded = dict(UNCLEAR, questions=[{"question": "Something new to ask?", "reason": "still unsure"}])
    fake = FakeLLM(reworded, [CHURN_PLAN])
    with patch(LLM, side_effect=fake):
        out = build_pipeline("Forecast the weather for next week", [CHURN_SOURCE],
                             answers=[{"question": "Should I add a weather API?", "answer": "No, classify churn"}])
    assert out["status"] == "ok" and len(fake.plan_calls()) == 1


def test_question_answered_by_text_without_field():
    q = {"question": "Should I add a weather API?", "reason": ""}
    assert clarify._answered(q, [{"question": "should i add a WEATHER api?", "answer": "no", "field": ""}])
    assert not clarify._answered(q, [{"question": "Other?", "answer": "no", "field": ""}])


def test_target_options_skip_id_and_contact_columns():
    cols = [{"name": "store_id", "distinct": 3}, {"name": "customer_name", "distinct": 4},
            {"name": "phone", "type": "numeric"}, {"name": "segment", "distinct": 4}, {"name": "spend", "type": "numeric"}]
    assert clarify._target_options(cols) == ["segment", "spend"]
