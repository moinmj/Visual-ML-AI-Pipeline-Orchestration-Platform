"""Fixes from the first live evaluation run (22 cases, 64%): question cap, nonsense requests, table
names taken for columns, plural column words, dedupe/fill/outlier questions, formula output columns,
configure target questions, and a report that says what was asked and warned."""
from unittest.mock import patch

from backend.app.recommendation.workflow_builder import build_pipeline, clarify, spec
from backend.app.recommendation.workflow_builder import evaluation as ev
from backend.app.recommendation.workflow_builder.checker import check_plan, column_errors, created_columns
from backend.tests.test_rollout_step2_workflow_builder import CHURN_SOURCE, LLM, FakeLLM


def _sales_sources():
    c = ev.materialize({"id": "x", "sources": [
        {"node_id": "src_s21", "label": "Sales 2021", "data": {"generate": "sales", "n": 30, "year": 2021}},
        {"node_id": "src_prod", "label": "Products", "data": {"generate": "products"}}]})
    return c["sources"]


# ── formula output columns ──────────────────────────────────────────────────────────────
def test_formula_target_column_is_a_new_column_that_later_steps_may_use():
    cfg = {"target_column": "revenue", "formula": "OrderQuantity * ProductPrice"}
    assert created_columns(cfg, "formula_calculator") == {"revenue"}
    assert column_errors("n", cfg, {"OrderQuantity"}, recipe_id="formula_calculator") == []
    # the same setting on a model still names a column it reads
    assert created_columns({"target_column": "revenue"}, "xgboost_trainer") == set()
    assert column_errors("n", {"target_column": "revenue"}, {"x"}, recipe_id="xgboost_trainer") == [("n", "target_column", "revenue")]
    batch = {"formulas": [{"target_column": "margin", "formula": "a - b"}, {"target_column": " ", "formula": "1"}, "junk"]}
    assert created_columns(batch, "formula_calculator") == {"margin"}
    assert created_columns(batch, "sort") == set()


def test_adventureworks_plan_with_a_formula_passes_the_checks_and_the_dry_run():
    sources = _sales_sources()
    intent = {"pattern": "transform", "capabilities": [], "goal": "g",
              "steps": [{"id": "s1", "does": "join"}, {"id": "s2", "does": "revenue"}, {"id": "s3", "does": "sort"}]}
    plan = {"explanation": "x", "nodes": [
        {"id": "n_join", "recipe_id": "dataset_join", "label": "Join", "step": "s1",
         "config": {"join_type": "left", "conditions": [{"left_column": "ProductKey", "right_column": "ProductKey", "operator": "=="}]}},
        {"id": "n_rev", "recipe_id": "formula_calculator", "label": "Revenue", "step": "s2",
         "config": {"target_column": "revenue", "formula": "OrderQuantity * ProductPrice"}},
        {"id": "n_sort", "recipe_id": "sort", "label": "Sort", "step": "s3", "config": {"columns": ["revenue"], "ascending": False}}],
        "edges": [{"source": "src_s21", "target": "n_join"}, {"source": "src_prod", "target": "n_join"},
                  {"source": "n_join", "target": "n_rev"}, {"source": "n_rev", "target": "n_sort"}]}
    fake = FakeLLM(intent, [plan])
    with patch(LLM, side_effect=fake):
        out = build_pipeline("Join sales with products, compute revenue and sort by it", sources)
    assert out["status"] == "ok" and out["repairs"] == 0 and out["needs_setup"] == [], out.get("warnings")
    assert out["dry_run"]["status"] == "passed" and all(n["status"] == "ok" for n in out["dry_run"]["nodes"])


# ── question cap ────────────────────────────────────────────────────────────────────────
def test_never_more_than_three_questions_per_round():
    many = [{"question": f"Question {i} about the report?", "reason": "r"} for i in range(6)]
    assert len(clarify.llm_questions({"source": "llm", "clear": False, "questions": many})) == 3
    assert len(clarify.gate({"source": "llm", "clear": False, "questions": many}, [], [])) == 3
    intent = {"pattern": "transform", "clear": False, "questions": many,
              "column_refs": [{"said": w, "column": None, "confidence": 0.2} for w in ("zone", "tier")]}
    with patch(LLM, side_effect=FakeLLM(intent, [])):
        out = build_pipeline("Make the weekly report for the regional zone and tier", [CHURN_SOURCE])
    assert out["status"] == "needs_clarification" and len(out["questions"]) == spec.MAX_QUESTIONS == 3


# ── nonsense and vague requests ─────────────────────────────────────────────────────────
def test_keyboard_mash_is_asked_about_without_any_llm_call():
    for q in ("asdf qwer zxcv", "hjkl uiop", "do something with this", "Do something useful with the data"):
        fake = FakeLLM({"pattern": "transform"}, [])
        with patch(LLM, side_effect=fake):
            out = build_pipeline(q, [CHURN_SOURCE])
        assert out["status"] == "needs_clarification" and len(out["questions"]) == 1 and fake.calls == [], q


def test_real_requests_pass_including_column_names_and_tuning_words():
    for q in ("forecast", "Predict churnd", "mujhe churn predict karna hai", "favour recall", "Use 300 trees",
              "do something to fix the dates", "Summarise each inquiry", "Forecast revenue next quarter"):
        assert clarify.precheck(q) == [], q
    assert clarify.no_known_words("totalrevenue zorbs", ["totalrevenue"]) is False
    assert clarify.no_known_words("totalrevenue zorbs") is True
    assert clarify.no_known_words("Qlorp vs Zandu", ["Qlorp Sales"]) is False     # a source name counts
    assert clarify.no_known_words("123 456") is False                           # no words: other rules decide


def test_a_request_of_column_names_is_not_stopped():
    src = {"node_id": "src", "recipe_id": "manual_data_entry", "label": "Kpis",
           "config": {"data": [{"zorbmetric": i, "qlix": i % 3} for i in range(30)]}}
    fake = FakeLLM({"pattern": "transform", "steps": [{"id": "s1", "does": "sort"}]},
                   [{"explanation": "x", "nodes": [{"id": "n", "recipe_id": "sort", "label": "Sort", "step": "s1",
                                                    "config": {"columns": ["zorbmetric"]}}],
                     "edges": [{"source": "src", "target": "n"}]}])
    with patch(LLM, side_effect=fake):
        out = build_pipeline("zorbmetric qlix", [src])
    assert fake.calls and out["status"] == "ok"


def test_without_a_catalog_the_word_check_does_not_guess(monkeypatch):
    monkeypatch.setattr(clarify, "_catalog_words", lambda: frozenset())
    assert clarify.no_known_words("asdf qwer zxcv") is False


# ── column words ────────────────────────────────────────────────────────────────────────
def test_a_source_name_is_not_asked_about_as_a_column():
    intent = {"column_refs": [{"said": "sales", "column": None, "confidence": 0.3},
                              {"said": "products", "column": None, "confidence": 0.3},
                              {"said": "region", "column": None, "confidence": 0.3}]}
    qs = spec.resolve_spec(intent, ["OrderDate", "ProductKey", "TerritoryKey"], [], ["Sales 2021", "Product"])
    assert [q["field"] for q in qs] == ["column:region"]
    assert spec.resolve_spec({"column_refs": [{"said": "sales", "column": None, "confidence": 0.3}]},
                             ["OrderDate"], [])[0]["field"] == "column:sales"     # no labels: still asked


def test_join_two_named_sources_builds_without_asking():
    intent = {"pattern": "transform", "steps": [{"id": "s1", "does": "join"}],
              "column_refs": [{"said": "sales", "column": None, "confidence": 0.2}, {"said": "ProductKey", "column": "ProductKey", "confidence": 1}]}
    plan = {"explanation": "x", "nodes": [{"id": "n_join", "recipe_id": "dataset_join", "label": "Join", "step": "s1",
            "config": {"join_type": "inner", "conditions": [{"left_column": "ProductKey", "right_column": "ProductKey", "operator": "=="}]}}],
            "edges": [{"source": "src_s21", "target": "n_join"}, {"source": "src_prod", "target": "n_join"}]}
    with patch(LLM, side_effect=FakeLLM(intent, [plan])):
        out = build_pipeline("Join sales with products on ProductKey", _sales_sources())
    assert out["status"] == "ok", out.get("questions")


def test_plural_column_words_match():
    assert clarify.resolve_column("emails", ["lead_name", "email", "phone"]) == "email"
    assert clarify.resolve_column("phones", ["lead_name", "email", "phone"]) == "phone"
    assert clarify.resolve_column("categories", ["category", "price"]) == "category"
    assert clarify.resolve_column("statuses", ["status"]) == "status"
    # fuzzy matching would pick 'cities_visited' here; the singular is an exact column
    assert clarify.resolve_column("cities", ["city", "cities_visited", "citizen"]) == "city"


# ── choices the builder makes itself ────────────────────────────────────────────────────
def test_dedupe_fill_and_outlier_choices_are_never_asked():
    for q in ("Which column should be used to identify duplicate customers?", "How should missing values be imputed?",
              "What threshold defines an outlier?", "Should filling the missing values use the median?"):
        intent = {"ambiguities": [{"question": q, "reason": "r", "blocking": True, "default": "x"}]}
        assert spec.resolve_spec(spec.normalize_spec(intent), ["a"], []) == [], q
        assert clarify.llm_questions({"source": "llm", "clear": False, "questions": [q]}) == [], q
    still = {"ambiguities": [{"question": "Which region's customers should be emailed?", "reason": "r", "blocking": True}]}
    assert len(spec.resolve_spec(spec.normalize_spec(still), ["a"], [])) == 1


# ── configure: a name, id or contact as the target ──────────────────────────────────────
CANVAS = {"nodes": [{"id": "src", "recipe_id": "manual_data_entry", "label": "Customers", "config": CHURN_SOURCE["config"]},
                    {"id": "xgb", "recipe_id": "xgboost_trainer", "label": "XGBoost", "config": {"task_type": "classification"}}],
          "edges": [{"source": "src", "target": "xgb"}]}


def test_configure_asks_for_a_real_target_before_any_llm_call():
    fake = FakeLLM(None, [{"config": {"target_column": "email"}}])
    with patch(LLM, side_effect=fake):
        out = build_pipeline("Predict the customer's email", [], mode="configure_node", canvas=CANVAS, target_node_id="xgb")
    assert out["status"] == "needs_clarification" and fake.calls == []
    q = out["questions"][0]
    assert q["field"] == "target_column" and "churn" in q["options"]
    assert not {"email", "customer_id"} & set(q["options"])


def test_configure_target_question_is_not_asked_for_good_targets_or_other_nodes():
    cols = [{"name": "email", "hint": "identifier"}, {"name": "churn", "type": "boolean", "distinct": 2},
            {"name": "inquiry", "hint": "free_text"}]
    assert clarify.target_question("Predict churn", cols) == []
    assert clarify.target_question("Favour recall, then email the report", cols) == []
    assert clarify.target_question("Split on the email", cols) == []                  # no predict verb
    assert clarify.target_question("Predict the label from the email column", cols)[0]["field"] == "target_column"
    assert "free text" in clarify.target_question("predict inquiry", cols)[0]["reason"]
    assert clarify.target_question("predict churn", []) == []
    # a column made earlier in the pipeline has no hint; its name still gives it away
    made = [{"name": "customer_email", "type": "string"}, {"name": "churn", "type": "boolean", "distinct": 2}]
    assert clarify.target_question("predict customer_email", made)[0]["options"] == ["churn"]
    canvas = {"nodes": [CANVAS["nodes"][0], {"id": "srt", "recipe_id": "sort", "config": {}}],
              "edges": [{"source": "src", "target": "srt"}]}
    fake = FakeLLM(None, [{"config": {"columns": ["tenure_months"]}}])
    with patch(LLM, side_effect=fake):
        out = build_pipeline("Predict email then sort by tenure", [], mode="configure_node", canvas=canvas, target_node_id="srt")
    assert out["status"] != "needs_clarification" and fake.calls        # not a model node: no target question
    canvas = {"nodes": [CANVAS["nodes"][0], {"id": "f", "recipe_id": "formula_calculator", "config": {}}],
              "edges": [{"source": "src", "target": "f"}]}
    fake = FakeLLM(None, [{"config": {"target_column": "email_domain", "formula": "1"}}])
    with patch(LLM, side_effect=fake):
        out = build_pipeline("Predict the email domain", [], mode="configure_node", canvas=canvas, target_node_id="f")
    assert out["status"] != "needs_clarification" and fake.calls        # formula target_column is an output


def test_configure_llm_question_about_the_target_gets_the_field_and_real_options():
    reply = {"clear": False, "questions": [{"question": "Which column should the model predict?"}]}
    with patch(LLM, side_effect=FakeLLM(None, [reply])):
        out = build_pipeline("Train it on the right thing", [], mode="configure_node", canvas=CANVAS, target_node_id="xgb")
    q = out["questions"][0]
    assert out["status"] == "needs_clarification" and q["field"] == "target_column" and "churn" in q["options"]


# ── the report ──────────────────────────────────────────────────────────────────────────
def test_report_records_questions_warnings_and_dry_run_reason():
    case = {"id": "mash", "mode": "build", "query": "asdf qwer zxcv",
            "sources": [{"node_id": "s", "label": "Customers", "data": {"generate": "churn", "n": 30}}],
            "expect": {"status_in": ["needs_clarification"]}}
    rep = ev.run_suite([case], llm=FakeLLM({"pattern": "transform"}, []))
    r = rep["cases"][0]
    assert r["passed"] and r["questions"] == ["What should the pipeline do with your sources?"] and r["warnings"] == []
    assert "What should the pipeline do" in ev.to_csv(rep["cases"])
    assert "email" in ev.rows({"generate": "leads", "n": 1})[0]
