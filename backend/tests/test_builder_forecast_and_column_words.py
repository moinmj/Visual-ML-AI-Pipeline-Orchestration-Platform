"""From manual testing: a forecast over data with no numeric column offered text columns as the
target (and the plan then failed); verbs of the request ('run') were asked about as columns; and the
LLM's column words that are not in the request ('customer') became 'Took ... to mean' warnings."""
from unittest.mock import patch

from backend.app.recommendation.workflow_builder import build_pipeline, clarify, spec
from backend.tests.test_rollout_step2_workflow_builder import CHURN_SOURCE, LLM, FakeLLM

PRODUCT_ROWS = [{"order_date": f"2025-{1 + i % 12:02d}-{1 + i % 28:02d}", "category": ["Shoes", "Bags"][i % 2],
                 "brand": ["Acme", "Zed", "Kay"][i % 3], "gender": ["F", "M"][i % 2]} for i in range(60)]
PRODUCTS = {"node_id": "src_orders", "recipe_id": "manual_data_entry", "label": "Orders", "config": {"data": PRODUCT_ROWS}}
QUERY = "what product will run for next 10 years"
FORECAST_INTENT = {
    "pattern": "ml_forecast", "time_column": "order_date", "target_column": "brand",
    "clear": False, "goal": "Forecast products for the next 10 years",
    "steps": [{"id": "s1", "does": "forecast the next 10 years"}],
    "questions": [{"question": "Which column should be forecast?", "field": "target_column",
                   "options": ["category", "brand", "gender"]}],
    "column_refs": [{"said": "run", "column": None, "confidence": 0.2},
                    {"said": "product", "column": None, "confidence": 0.3}],
}
COUNT_PLAN = {
    "explanation": "Counts orders per month and forecasts the count.",
    "nodes": [
        {"id": "n_count", "recipe_id": "sql_step", "label": "Orders per day", "step": "s1",
         "config": {"query": "SELECT order_date, COUNT(*) AS row_count FROM input GROUP BY order_date ORDER BY order_date"}},
        {"id": "n_fc", "recipe_id": "prophet_forecaster", "label": "Forecast", "step": "s1",
         "config": {"date_column": "order_date", "target_column": "row_count", "horizon_periods": 120}},
    ],
    "edges": [{"source": "src_orders", "target": "n_count"}, {"source": "n_count", "target": "n_fc"}],
}


def _ask_first():
    fake = FakeLLM(FORECAST_INTENT, [])
    with patch(LLM, side_effect=fake):
        out = build_pipeline(QUERY, [PRODUCTS])
    return out, fake


# ── forecast with nothing numeric ───────────────────────────────────────────────────────
def test_no_numeric_column_asks_count_or_skip_never_text_columns():
    out, fake = _ask_first()
    assert out["status"] == "needs_clarification" and not fake.plan_calls()
    q = out["questions"]
    fields = [x["field"] for x in q]
    assert fields[0] == "forecast_measure" and "target_column" not in fields, q   # no text columns offered
    assert fields == ["forecast_measure", "column:product"]          # 'product' is a real unknown column word
    assert q[0]["options"] == [clarify.FORECAST_COUNT, clarify.FORECAST_SKIP]
    assert "'brand' is text" in q[0]["reason"]
    assert not any("run" in x["question"] for x in q)                  # the verb is not a column question


def test_count_answer_builds_a_count_then_forecast():
    out, _ = _ask_first()
    fake = FakeLLM(FORECAST_INTENT, [COUNT_PLAN])
    with patch(LLM, side_effect=fake):
        res = build_pipeline(QUERY, [PRODUCTS], clarification_id=out["clarification_id"],
                             answers=[{"question": out["questions"][0]["question"], "field": "forecast_measure",
                                       "answer": clarify.FORECAST_COUNT}])
    assert res["status"] in ("ok", "partial"), (res.get("status"), res.get("warnings"))
    plan_prompt = fake.plan_calls()[0]["user"]
    assert "COUNT(*) AS row_count" in plan_prompt and '"target_column": "row_count"' in plan_prompt
    fc = next(n for n in res["recommended_dag"]["nodes"] if n["id"] == "n_fc")
    assert fc["config"]["target_column"] == "row_count"
    assert not any("row_count" in str(e) for e in res.get("errors") or [])


def test_skip_answer_leaves_the_forecast_out():
    intent = {"pattern": "ml_forecast", "time_column": "order_date", "target_column": None}
    answers = [{"question": "q", "field": "forecast_measure", "answer": clarify.FORECAST_SKIP}]
    infos = [{"columns": [{"name": "order_date", "type": "datetime"}, {"name": "brand", "type": "string", "distinct": 3}],
              "row_count": 60}]
    assert clarify.data_questions(intent, infos, QUERY, answers) == []
    assert intent["pattern"] == "transform" and intent["target_column"] is None
    assert any("Left out the forecast" in n for n in intent["assumptions"])


def test_with_numbers_a_text_target_is_asked_with_numeric_options_only():
    infos = [{"columns": [{"name": "order_date", "type": "datetime"}, {"name": "brand", "type": "string", "distinct": 3},
                          {"name": "revenue", "type": "numeric"}, {"name": "customer_id", "type": "numeric", "hint": "identifier"},
                          {"name": "store_id", "type": "numeric"}], "row_count": 60}]
    intent = {"pattern": "ml_forecast", "time_column": "order_date", "target_column": "brand"}
    q = clarify.data_questions(intent, infos, "forecast brand", [])
    assert [x["field"] for x in q] == ["target_column"] and q[0]["options"] == ["revenue"]
    assert "not a number" in q[0]["reason"]
    ok = {"pattern": "ml_forecast", "time_column": "order_date", "target_column": "revenue"}
    assert clarify.data_questions(ok, infos, "forecast revenue", []) == []
    # the LLM's own target question keeps only numeric measures
    llm = {"source": "llm", "clear": False, "pattern": "ml_forecast",
           "questions": [{"question": "Which value?", "field": "target_column", "options": ["brand", "revenue"]}]}
    assert clarify.llm_questions(llm, infos)[0]["options"] == ["revenue"]
    llm["questions"][0]["options"] = ["brand"]
    assert clarify.llm_questions(llm, infos)[0]["options"] == ["revenue"]
    no_num = [{"columns": [{"name": "brand", "type": "string"}], "row_count": 60}]
    assert clarify.llm_questions(llm, no_num) == []           # the data check asks (count or skip)
    supervised = {**llm, "pattern": "ml_supervised"}
    assert clarify.llm_questions(supervised, no_num)[0]["options"] == ["brand"]       # unchanged elsewhere


# ── column words ────────────────────────────────────────────────────────────────────────
def test_verbs_and_time_words_are_not_asked_about_as_columns():
    intent = {"column_refs": [{"said": w, "column": None, "confidence": 0.2} for w in ("run", "next", "years", "region")]}
    qs = spec.resolve_spec(intent, ["order_date", "brand"], [], [], query="which brand will run in the region next years")
    assert [q["field"] for q in qs] == ["column:region"]
    # a verb that IS a column is still matched
    intent = {"column_refs": [{"said": "run", "column": None, "confidence": 0.5}]}
    spec.resolve_spec(intent, ["run", "brand"], [], [], query="sum the run per brand")
    assert intent["column_map"] == {"run": "run"}


def test_column_words_not_in_the_request_are_dropped():
    intent = {"column_map": {"customer": "customer_id", "charges": "monthly_charges"},
              "column_refs": [{"said": "customer", "column": "customer_id", "confidence": 0.9},
                              {"said": "monthly charges", "column": "monthly_charges", "confidence": 0.9},
                              {"said": "segment", "column": None, "confidence": 0.2}]}
    names = ["customer_id", "monthly_charges", "contract"]
    qs = spec.resolve_spec(intent, names, [], [], query="Average Monthly-Charges per contract")
    assert intent["column_map"] == {"charges": "monthly_charges", "monthly charges": "monthly_charges"}
    assert not any("customer" in n for n in intent["assumptions"]) and qs == []
    # forms of a word count: 'customers' in the request matches 'customer'
    intent = {"column_refs": [{"said": "customer", "column": "customer_id", "confidence": 0.9}]}
    spec.resolve_spec(intent, names, [], [], query="email the customers")
    assert intent["column_map"] == {"customer": "customer_id"}
    intent = {"column_refs": [{"said": "customers", "column": "customer_id", "confidence": 0.9}]}
    spec.resolve_spec(intent, names, [], [], query="score each customer")      # and the other way round
    assert intent["column_map"] == {"customers": "customer_id"}
    # without the request (configure mode) nothing is filtered
    intent = {"column_map": {"customer": "customer_id"}, "column_refs": []}
    spec.resolve_spec(intent, None, [])
    assert intent["column_map"] == {"customer": "customer_id"}


def test_phantom_warning_gone_end_to_end():
    intent = {"pattern": "transform", "steps": [{"id": "s1", "does": "sort by tenure"}],
              "column_refs": [{"said": "customer", "column": "customer_id", "confidence": 0.9},
                              {"said": "tenure", "column": "tenure_months", "confidence": 0.9}]}
    plan = {"explanation": "x", "nodes": [{"id": "n", "recipe_id": "sort", "label": "Sort", "step": "s1",
                                           "config": {"columns": ["tenure_months"]}}],
            "edges": [{"source": "src_churn", "target": "n"}]}
    with patch(LLM, side_effect=FakeLLM(intent, [plan])):
        out = build_pipeline("Sort by tenure", [CHURN_SOURCE])
    assert out["status"] == "ok"
    warn = " ".join(map(str, out.get("warnings") or []))
    assert "'customer'" not in warn and "'tenure' to mean the column 'tenure_months'" in warn
    assert out["understanding"]["column_map"] == {"tenure": "tenure_months"}
