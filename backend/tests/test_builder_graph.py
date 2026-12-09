"""
Phase C: the builder's stages run as a graph (LangGraph when installed, the same routing in a loop
otherwise), and clarification rounds continue from what was understood: an answer resumes the
saved understanding (no new understanding call, sources not read again) instead of starting over.
"""
import json
from unittest.mock import patch

import pytest

from backend.app.recommendation.workflow_builder import build_pipeline
from backend.app.recommendation.workflow_builder import graph, sessions
from backend.tests.test_rollout_step2_workflow_builder import CHURN_PLAN, CHURN_SOURCE, LLM, FakeLLM, _post

STEPS = [{"id": "s1", "does": "fill missing values"}, {"id": "s2", "does": "train a churn model"},
         {"id": "s3", "does": "evaluate the model"}]
FULL = json.loads(json.dumps(CHURN_PLAN))
FULL["nodes"] = [dict(n, step={"node_impute": "s1", "node_split": "s2", "node_model": "s2", "node_eval": "s3"}[n["id"]])
                 for n in FULL["nodes"] if n["id"] != "node_mail"]
FULL["edges"] = [e for e in FULL["edges"] if e["target"] != "node_mail"]
REGION = {"pattern": "ml_supervised", "target_column": "churn", "steps": STEPS,
          "column_refs": [{"said": "region", "column": None, "confidence": 0.1}]}
QUERY = "Fill gaps, train a churn model per region and evaluate it"


def _intent_calls(fake):
    return [c for c in fake.calls if "You classify a request" in c["system"]]


@pytest.fixture(autouse=True)
def _fresh_sessions():
    sessions.clear()
    yield
    sessions.clear()


def _run(intent, plans, **kw):
    fake = FakeLLM(intent, plans)
    with patch(LLM, side_effect=fake):
        return build_pipeline(kw.pop("query", QUERY), kw.pop("sources", [CHURN_SOURCE]), **kw), fake


# ── The graph ──────────────────────────────────────────────────────────────────────────
def test_langgraph_runs_the_stages():
    assert graph.engine() == "langgraph"
    out, _ = _run({"pattern": "ml_supervised", "target_column": "churn", "steps": STEPS}, [FULL])
    assert out["status"] == "ok" and out["understanding"]["steps"][2]["status"] == "built"


@pytest.mark.parametrize("plans", [[FULL], [dict(FULL, nodes=FULL["nodes"][:3]), FULL]])
def test_langgraph_and_the_loop_give_the_same_result(plans):
    intent = {"pattern": "ml_supervised", "target_column": "churn", "steps": STEPS}
    results = []
    for use in (True, False):
        real = graph.run
        with patch.object(graph, "run", side_effect=lambda S, _u=use: real(S, use_langgraph=_u)):
            out, _ = _run(intent, json.loads(json.dumps(plans)))
        results.append(out)
    assert results[0] == results[1]
    assert results[0]["repairs"] == len(plans) - 1


def test_without_langgraph_the_loop_is_used(monkeypatch):
    monkeypatch.setattr(graph, "_compiled", None)
    monkeypatch.setattr(graph, "_langgraph_failed", False)
    with patch.object(graph, "_build_langgraph", side_effect=ImportError("no langgraph")):
        assert graph.engine() == "loop"
        out, _ = _run({"pattern": "ml_supervised", "target_column": "churn", "steps": STEPS}, [FULL])
    assert out["status"] == "ok"


def test_routing():
    S = {"repairs": 0, "checked": type("R", (), {"all_errors": lambda self: ["x"], "coverage_problems": []})()}
    assert graph.route("understand", {}) == "resolve" and graph.route("resolve", {}) == "plan"
    assert graph.route("plan", {}) == "check" and graph.route("check", S) == "repair"
    assert graph.route("check", dict(S, repairs=graph.MAX_REPAIRS)) == "finalize"
    assert graph.route("repair", {"gave_up": True}) == "finalize" and graph.route("repair", {}) == "check"
    assert graph.route("plan", {"result": {"status": "error"}}) == graph.END_


# ── Sessions ───────────────────────────────────────────────────────────────────────────
def test_sessions_are_kept_per_tenant_mode_and_sources(monkeypatch):
    cid = sessions.save({"intent": {"a": 1}, "frames": {"s": "df"}}, "build", "sig1")
    got = sessions.load(cid, "build", "sig1")
    assert got["intent"] == {"a": 1} and got["frames"] == {"s": "df"}
    got["intent"]["a"] = 2
    assert sessions.load(cid, "build", "sig1")["intent"] == {"a": 1}          # copies, never shared
    assert sessions.load(cid, "extend_from_node", "sig1") is None
    assert sessions.load(cid, "build", "other-sources") is None
    assert sessions.load("clar_unknown", "build", "sig1") is None and sessions.load(None, "build", "sig1") is None
    monkeypatch.setattr(sessions, "_tenant", lambda: 999)
    assert sessions.load(cid, "build", "sig1") is None
    assert sessions.save({}, "build", "sig1", cid) != cid                    # another tenant never reuses an id...


def test_sessions_expire_and_are_capped(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(sessions.time, "time", lambda: now[0])
    cid = sessions.save({"intent": {}}, "build", "s")
    now[0] += sessions.SESSION_TTL_S + 1
    assert sessions.load(cid, "build", "s") is None
    monkeypatch.setattr(sessions, "MAX_SESSIONS", 3)
    ids = [sessions.save({"intent": {}}, "build", "s") for _ in range(5)]
    assert sessions.load(ids[0], "build", "s") is None and sessions.load(ids[-1], "build", "s") is not None


# ── Resuming a clarification round ─────────────────────────────────────────────────────
ANSWER = [{"question": "Which column do you mean by 'region'?", "answer": "contract", "field": "column:region"}]


def test_answers_continue_from_what_was_understood():
    first, fake1 = _run(REGION, [FULL])
    assert first["status"] == "needs_clarification" and first["clarification_id"].startswith("clar_")
    assert len(_intent_calls(fake1)) == 1
    from backend.app.recommendation.workflow_builder import builder
    with patch.object(builder, "read_source", side_effect=AssertionError("sources must not be read again")):
        out, fake2 = _run({"pattern": "transform"}, [FULL], answers=ANSWER, clarification_id=first["clarification_id"])
    assert out["status"] == "ok" and out["resumed_from_clarification"] is True
    assert _intent_calls(fake2) == []                                       # no second understanding call
    assert out["understanding"]["steps"][0]["does"] == "fill missing values"   # the first round's understanding
    assert "'region' = column 'contract'" in fake2.plan_calls()[0]["user"]
    assert out["dry_run"]["status"] == "passed"                             # samples kept in the session


def test_an_unknown_or_stale_session_simply_starts_fresh():
    out, fake = _run(REGION, [FULL], answers=ANSWER, clarification_id="clar_gone")
    assert out["status"] == "ok" and out["resumed_from_clarification"] is False and len(_intent_calls(fake)) == 1
    first, _ = _run(REGION, [FULL])
    changed = dict(CHURN_SOURCE, config={"data": CHURN_SOURCE["config"]["data"][:30]})
    out, fake = _run(REGION, [FULL], sources=[changed], answers=ANSWER, clarification_id=first["clarification_id"])
    assert out["resumed_from_clarification"] is False and len(_intent_calls(fake)) == 1


def test_several_rounds_keep_earlier_answers_and_the_same_id():
    rows = CHURN_SOURCE["config"]["data"][:8]                             # too few rows for a model
    small = dict(CHURN_SOURCE, config={"data": rows})
    intent = {"pattern": "ml_supervised", "steps": STEPS}                  # and no target named
    query = "Train a model to predict who leaves us"
    r1, _ = _run(intent, [FULL], sources=[small], query=query)
    assert [q["field"] for q in r1["questions"]] == ["ml_anyway"]
    cid = r1["clarification_id"]
    r2, fake2 = _run(None, [FULL], sources=[small], query=query, clarification_id=cid,
                     answers=[{"question": r1["questions"][0]["question"], "answer": "Build it anyway", "field": "ml_anyway"}])
    assert r2["status"] == "needs_clarification" and r2["clarification_id"] == cid
    assert [q["field"] for q in r2["questions"]] == ["target_column"] and _intent_calls(fake2) == []
    target = [{"question": "Which column should the model predict?", "answer": "churn", "field": "target_column"}]
    r3, fake3 = _run(None, [FULL], sources=[small], query=query, clarification_id=cid, answers=target)  # only the latest
    assert r3["status"] in ("ok", "partial") and r3["resumed_from_clarification"] is True
    assert any("Model steps built anyway" in w for w in r3["warnings"])       # the round-1 answer still applies
    assert _intent_calls(fake3) == [] and '"target_column": "churn"' in fake3.plan_calls()[0]["user"]


def test_extend_mode_resumes_too():
    canvas = {"nodes": [{"id": "src", "recipe_id": "manual_data_entry", "config": {"data": CHURN_SOURCE["config"]["data"]}}],
              "edges": []}
    plan = {"nodes": [{"id": "node_f", "recipe_id": "sql_step", "step": "s1",
                       "config": {"query": "SELECT contract, COUNT(*) AS n FROM df GROUP BY contract"}}],
            "edges": [{"source": "src", "target": "node_f"}]}
    intent = {"pattern": "transform", "steps": [{"id": "s1", "does": "count per region"}],
              "column_refs": [{"said": "region", "column": None}]}
    first, _ = _run(intent, [plan], query="Count customers per region", sources=[], mode="extend_from_node",
                    canvas=canvas, target_node_id="src")
    assert first["status"] == "needs_clarification" and first["clarification_id"]
    out, fake = _run(None, [plan], query="Count customers per region", sources=[], mode="extend_from_node",
                     canvas=canvas, target_node_id="src", answers=ANSWER, clarification_id=first["clarification_id"])
    assert out["status"] == "ok" and out["resumed_from_clarification"] is True and _intent_calls(fake) == []


@pytest.mark.asyncio
async def test_endpoint_round_trip():
    fake = FakeLLM(REGION, [FULL])
    with patch(LLM, side_effect=fake):
        first = (await _post({"query": QUERY, "sources": [CHURN_SOURCE]})).json()
    assert first["status"] == "needs_clarification"
    fake = FakeLLM(None, [FULL])
    with patch(LLM, side_effect=fake):
        out = (await _post({"query": QUERY, "sources": [CHURN_SOURCE], "answers": ANSWER,
                            "clarification_id": first["clarification_id"]})).json()
    assert out["status"] == "ok" and out["resumed_from_clarification"] is True


def test_the_compiled_langgraph_is_what_runs(monkeypatch):
    from unittest.mock import MagicMock
    graph.engine()
    spy = MagicMock(wraps=graph._compiled)
    monkeypatch.setattr(graph, "_compiled", spy)
    out, _ = _run({"pattern": "ml_supervised", "target_column": "churn", "steps": STEPS}, [FULL])
    assert out["status"] == "ok" and spy.invoke.call_count == 1


def test_a_saved_session_is_not_changed_by_later_edits():
    data = {"intent": {"steps": [1]}, "infos": [{"a": 1}]}
    cid = sessions.save(data, "build", "s")
    data["intent"]["steps"].append(2)
    data["infos"][0]["a"] = 9
    assert sessions.load(cid, "build", "s") == {"intent": {"steps": [1]}, "infos": [{"a": 1}]}
