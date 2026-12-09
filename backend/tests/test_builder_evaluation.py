"""Phase D: the evaluation harness (scoring, auto-answering, suite report) with a fake LLM, plus an
opt-in live run: RUN_LIVE_LLM_EVAL=1 [LIVE_EVAL_MIN_PASS=0.7] pytest backend/tests/test_builder_evaluation.py"""
import json
import os

import pytest

from backend.app.recommendation.workflow_builder import evaluation as ev
from backend.tests.test_rollout_step2_workflow_builder import CHURN_PLAN, FakeLLM

CHURN_CASE = {
    "id": "churn", "mode": "build", "query": "Predict churn and email the at-risk customers to the team",
    "sources": [{"node_id": "src_churn", "label": "Customers", "data": {"generate": "churn", "n": 60}}],
}
INTENT = {"pattern": "ml_supervised", "capabilities": ["notify"], "target_column": "churned", "task_type": "classification",
          "goal": "Predict churn and email at-risk customers", "steps": [
              {"id": "s1", "does": "train a churn model"}, {"id": "s2", "does": "email the at-risk customers"}]}


def _plan(target="churned"):
    plan = json.loads(json.dumps(CHURN_PLAN).replace('"churn"', f'"{target}"'))
    for n in plan["nodes"]:
        n["step"] = "s2" if n["recipe_id"] == "gmail" else "s1"
    return plan


def test_generators_are_deterministic_and_sized():
    assert ev.rows({"generate": "churn", "n": 7}) == ev.rows({"generate": "churn", "n": 7})
    assert len(ev.rows({"generate": "one_lead"})) == 1
    assert ev.rows([{"a": 1}]) == [{"a": 1}]
    s21, s22 = ev.rows({"generate": "sales", "year": 2021}), ev.rows({"generate": "sales", "year": 2022})
    assert s21[0]["OrderDate"].startswith("2021") and s22[0]["OrderDate"].startswith("2022")


def test_materialize_puts_rows_in_config_and_leaves_case_alone():
    case = {"id": "x", "sources": [{"node_id": "s", "data": {"generate": "reviews", "n": 3}}],
            "canvas": {"nodes": [{"id": "n", "recipe_id": "manual_data_entry", "data": {"generate": "leads", "n": 2}}], "edges": []}}
    m = ev.materialize(case)
    assert len(m["sources"][0]["config"]["data"]) == 3 and m["sources"][0]["recipe_id"] == "manual_data_entry"
    assert len(m["canvas"]["nodes"][0]["config"]["data"]) == 2 and "data" not in m["canvas"]["nodes"][0]
    assert "config" not in case["sources"][0]


def test_script_answers_by_field_and_by_question_text():
    qs = [{"question": "Which column should the model predict?", "field": "target_column"},
          {"question": "What does 'segment' mean here?", "field": "column:segment"},
          {"question": "Something unscripted?"}]
    got = ev._script_answers(qs, [{"field": "target_column", "answer": "churned"},
                                  {"question_contains": "SEGMENT", "answer": "contract"}])
    assert got == [{"question": qs[0]["question"], "answer": "churned", "field": "target_column"},
                   {"question": qs[1]["question"], "answer": "contract", "field": "column:segment"}]


def test_run_case_builds_and_counts_llm_calls():
    fake = FakeLLM(INTENT, [_plan()])
    run = ev.run_case(CHURN_CASE, llm=fake)
    assert run["error"] is None and run["llm_calls"] == len(fake.calls) >= 2
    assert run["final"]["status"] in ("ok", "partial") and len(run["replies"]) == 1
    checks = ev.score({**CHURN_CASE, "expect": {"status_in": ["ok", "partial"], "target_column": "churned",
                                                 "recipes_include": ["xgboost_trainer|random_forest_trainer", "gmail"],
                                                 "recipes_exclude": ["clustering"], "asks_nothing": True,
                                                 "needs_setup_fields": ["to_email"], "max_seconds": 120}}, run)
    assert all(c["passed"] for c in checks), [c for c in checks if not c["passed"]]


def test_run_case_answers_questions_and_resumes_with_clarification_id():
    case = {**CHURN_CASE, "query": "Train a model to predict lead_name",
            "answers": [{"field": "target_column", "answer": "churned"}]}
    fake = FakeLLM({**INTENT, "target_column": "email"}, [_plan()])
    run = ev.run_case(case, llm=fake)
    assert len(run["replies"]) == 2, [r.get("status") for r in run["replies"]]
    first, final = run["replies"]
    assert first["status"] == "needs_clarification" and first.get("clarification_id")
    assert final.get("resumed_from_clarification") is True
    assert final["target_column"] == "churned"
    checks = {c["check"]: c["passed"] for c in ev.score({**case, "expect": {"first_asks_field": "target_column",
                                                                              "asks_nothing": True}}, run)}
    assert checks == {"no_crash": True, "first_asks_field": True, "asks_nothing": False}


def test_run_case_stops_when_a_question_has_no_scripted_answer():
    case = {**CHURN_CASE, "query": "Train a model to predict lead_name"}
    run = ev.run_case(case, llm=FakeLLM({**INTENT, "target_column": "email"}, [_plan()]))
    assert len(run["replies"]) == 1 and run["final"]["status"] == "needs_clarification"


def test_a_crash_is_scored_not_raised(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("provider exploded")
    import backend.app.recommendation.workflow_builder as wb
    monkeypatch.setattr(wb, "build_pipeline", boom)
    run = ev.run_case(CHURN_CASE, llm=FakeLLM(INTENT, []))
    assert "provider exploded" in run["error"]
    assert ev.score({**CHURN_CASE, "expect": {"status_in": ["ok"]}}, run) == [
        {"check": "no_crash", "passed": False, "detail": "RuntimeError: provider exploded"}]


def _run(final, replies=None, seconds=1.0):
    return {"final": final, "replies": replies or [final], "seconds": seconds, "llm_calls": 2, "error": None}


def test_score_each_expectation_can_fail():
    final = {"status": "partial", "target_column": "x", "recommended_dag": {"nodes": [{"recipe_id": "sort"}]},
             "understanding": {"column_map": {"seg": "region"}, "steps": [{"status": "built"}, {"status": "unsupported"}]},
             "dry_run": {"status": "failed"}, "needs_setup": [{"field": "to_email"}], "changes": [{"field": "max_depth"}],
             "config": {"n_estimators": 100}}
    ask = {"status": "needs_clarification", "questions": [{"question": "Which algorithm?", "field": "task_type"},
                                                          {"question": "a?"}, {"question": "b?"}, {"question": "c?"}]}
    exp = {"status_in": ["ok"], "first_asks_field": "target_column", "asks_nothing": True, "max_questions": 3,
           "never_asks_about": ["algorithm"], "recipes_include": ["gmail|telegram"], "recipes_exclude": ["sort"],
           "target_column": "y", "column_map": {"seg": "contract"}, "steps_built_min": 0.6, "dry_run_status_in": ["passed"],
           "needs_setup_fields": ["webhook_url"], "sub_workflow": True, "suggest_mode": "extend_from_node",
           "changed_fields_any": ["scale_pos_weight"], "config_equals": {"n_estimators": 300}, "max_seconds": 5}
    checks = ev.score({"id": "c", "expect": exp}, _run(final, [ask, final], seconds=9))
    assert [c["check"] for c in checks if c["passed"]] == ["no_crash"]
    assert len(checks) == 1 + len(exp)


def test_score_passing_side_and_sub_workflow_recipes_count():
    final = {"status": "ok", "recommended_dag": {"nodes": [{"recipe_id": "add_workflow"}]},
             "sub_workflow": {"nodes": [{"recipe_id": "workflow_start"}, {"recipe_id": "sort"}]},
             "understanding": {"steps": [{"status": "built"}, {"status": "built"}, {"status": "unsupported"}]}}
    checks = ev.score({"id": "c", "expect": {"recipes_include": ["sort", "add_workflow"], "sub_workflow": True,
                                             "steps_built_min": 0.66, "never_asks_about": ["algo"]}}, _run(final))
    assert all(c["passed"] for c in checks), checks
    # word match, not substring: "algorithmic" is not "algo"
    ask = {"questions": [{"question": "Is this algorithmic?"}]}
    assert all(c["passed"] for c in ev.score({"id": "c", "expect": {"never_asks_about": ["algo"]}}, _run(final, [ask, final])))


def test_suite_summary_and_csv():
    cases = [{**CHURN_CASE, "expect": {"status_in": ["ok", "partial"]}},
             {**CHURN_CASE, "id": "wrong", "expect": {"status_in": ["needs_clarification"]}}]
    plans = iter([_plan(), _plan()])

    class Fake(FakeLLM):
        def __call__(self, system_prompt="", user_prompt="", **kw):
            if "You classify a request" not in system_prompt and not self.plans:
                self.plans.append(next(plans))
            return super().__call__(system_prompt, user_prompt, **kw)

    lines = []
    report = ev.run_suite(cases, llm=Fake(INTENT, []), progress=lines.append)
    s = report["summary"]
    assert s["runs"] == 2 and s["pass_rate"] == 0.5 and s["failed_cases"] == ["wrong"] and s["crashes"] == 0
    assert s["pass_rate_by_mode"] == {"build": 0.5} and s["check_pass_rates"]["status_in"] == 0.5
    assert len(lines) == 2 and "PASS" in lines[0] and "FAIL" in lines[1]
    csv_text = ev.to_csv(report["cases"])
    assert csv_text.splitlines()[0].startswith("id,mode,round,passed") and "status_in (" in csv_text


def test_shipped_cases_are_valid():
    cases = ev.load_cases()
    assert len(cases) >= 20 and len({c["id"] for c in cases}) == len(cases)
    known = {"status_in", "first_asks_field", "asks_nothing", "max_questions", "never_asks_about", "recipes_include",
             "recipes_exclude", "target_column", "column_map", "steps_built_min", "dry_run_status_in", "needs_setup_fields",
             "sub_workflow", "suggest_mode", "changed_fields_any", "config_equals", "max_seconds"}
    from backend.app.recommendation.workflow_builder import catalog
    ids = {m.recipe_id for m in catalog.available_metas()} | {"add_workflow", "workflow_start", "workflow_end", "manual_data_entry"}
    for c in cases:
        assert c["mode"] in ("build", "configure_node", "extend_from_node") and set(c["expect"]) <= known, c["id"]
        m = ev.materialize(c)
        assert m["sources"] or m.get("canvas"), c["id"]
        for want in c["expect"].get("recipes_include", []) + c["expect"].get("recipes_exclude", []):
            assert set(want.split("|")) <= ids, (c["id"], want)
        if c["mode"] != "build":
            assert c["target_node_id"] in {n["id"] for n in c["canvas"]["nodes"]}, c["id"]
    assert ev.load_cases(only=["bogus_query"])[0]["id"] == "bogus_query"


def test_cli_prints_scorecard_and_fails_below_threshold(monkeypatch, tmp_path, capsys):
    from backend.scripts import eval_recommend
    fake_report = {"summary": ev.summarize([{"id": "a", "mode": "build", "passed": False, "questions_asked": 0,
                                             "seconds": 1, "llm_calls": 2, "repairs": 0, "error": None,
                                             "checks": [{"check": "status_in", "passed": False, "detail": "error"}]}]),
                   "cases": [{"id": "a", "round": 1, "mode": "build", "passed": False,
                              "checks": [{"check": "status_in", "passed": False, "detail": "error"}]}]}
    monkeypatch.setattr(ev, "run_suite", lambda cases, repeat=1, progress=None: fake_report)
    out = tmp_path / "r.json"
    assert eval_recommend.main(["--only", "bogus_query", "--out", str(out), "--min-pass-rate", "0.5"]) == 1
    text = capsys.readouterr().out
    assert "a #1: status_in -> error" in text and "pass rate" in text
    assert json.loads(out.read_text())["summary"]["pass_rate"] == 0.0
    assert eval_recommend.main(["--only", "no_such_case"]) == 1


@pytest.mark.skipif(os.environ.get("RUN_LIVE_LLM_EVAL") != "1", reason="live LLM evaluation is opt-in: RUN_LIVE_LLM_EVAL=1")
def test_live_llm_evaluation():
    report = ev.run_suite(ev.load_cases(), progress=print)
    print(json.dumps(report["summary"], indent=2))
    assert report["summary"]["crashes"] == 0
    assert report["summary"]["pass_rate"] >= float(os.environ.get("LIVE_EVAL_MIN_PASS", "0.7"))
