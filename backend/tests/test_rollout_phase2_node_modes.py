"""
Recommend AI v2, phase 2: node-level modes on the user's canvas.

configure_node: settings for ONE node from the request and the columns reaching it; nothing else
changes; asks for new steps are answered with suggest_mode, never acted on silently.
extend_from_node: new nodes and edges after the selected node; existing nodes are never changed or
wired to; the branch is placed next to the node, below any branch it already has.
"""
import json
from unittest.mock import patch

import pytest

from backend.app.recommendation.workflow_builder import build_pipeline
from backend.app.recommendation.workflow_builder import node_modes as nm
from backend.tests.test_rollout_step2_workflow_builder import CHURN_ROWS, LLM, FakeLLM, _post, _reply

CANVAS = {
    "nodes": [
        {"id": "src", "recipe_id": "manual_data_entry", "label": "Customers", "position": {"x": 40, "y": 100},
         "config": {"data": CHURN_ROWS}},
        {"id": "imp", "recipe_id": "missing_value_imputer", "position": {"x": 300, "y": 100}, "config": {"strategy": "median"}},
        {"id": "split", "recipe_id": "stratified_split", "position": {"x": 560, "y": 100}, "config": {"target_column": "churn"}},
        {"id": "model", "recipe_id": "xgboost_trainer", "label": "XGBoost", "position": {"x": 820, "y": 100},
         "config": {"task_type": "classification", "target_column": "churn", "n_estimators": 100}},
        {"id": "eval", "recipe_id": "model_evaluator", "position": {"x": 1080, "y": 160}, "config": {}},
        {"id": "mail", "recipe_id": "gmail", "label": "Email", "position": {"x": 1340, "y": 160},
         "config": {"to_email": "ops@acme.com", "subject": "Report", "body": "See attached", "smtp_password": "hunter2-real"}},
        {"id": "note", "recipe_id": "canvas_note", "position": {"x": 40, "y": 400}, "config": {"content": "todo"}},
    ],
    "edges": [{"source": "src", "target": "imp"}, {"source": "imp", "target": "split"},
              {"source": "split", "target": "model"}, {"source": "split", "target": "eval"},
              {"source": "model", "target": "eval"}, {"source": "eval", "target": "mail"}],
}


class NodeLLM(FakeLLM):
    """FakeLLM that also answers the configure prompt from the same script."""

    def configure_calls(self):
        return [c for c in self.calls if "You configure ONE node" in c["system"]]


def _run(mode, fake, target, query="Predict churn and favour recall", canvas=None, **kw):
    with patch(LLM, side_effect=fake):
        return build_pipeline(query, [], mode=mode, canvas=canvas if canvas is not None else CANVAS,
                              target_node_id=target, **kw)


# ── Canvas columns ─────────────────────────────────────────────────────────────────────
def test_columns_flow_from_the_source_to_the_selected_node():
    nodes, edges = nm._normalize_canvas(CANVAS)
    front = nm._ancestors("model", edges)
    assert front == {"src", "imp", "split"}
    schemas, summaries, unknown = nm.canvas_columns(nodes, edges, front | {"model"})
    assert not unknown
    assert "churn" in nm._columns_into("model", edges, schemas)
    assert summaries["email"]["samples_masked"] and "@acme.com" not in json.dumps(summaries["email"])   # masked


def test_node_configs_override_and_react_flow_data_shape():
    canvas = {"nodes": [{"id": "a", "data": {"recipe_id": "row_filter", "config": {"action": "keep"}, "label": "F"}}],
              "edges": [], "node_configs": {"a": {"config": {"combine_with": "or"}}}}
    nodes, _ = nm._normalize_canvas(canvas)
    assert nodes["a"]["recipe_id"] == "row_filter" and nodes["a"]["config"] == {"action": "keep", "combine_with": "or"}


# ── configure_node ─────────────────────────────────────────────────────────────────────
def test_configure_changes_only_that_node_and_lists_changes():
    fake = NodeLLM(None, [{"config": {"n_estimators": "300", "scale_pos_weight": 2, "made_up": 1},
                           "explanation": "More trees and a positive-class weight favour recall."}])
    out = _run("configure_node", fake, "model")
    assert out["status"] == "ok" and out["mode"] == "configure_node" and out["node_id"] == "model"
    assert out["config"] == {"task_type": "classification", "target_column": "churn", "n_estimators": 300,
                             "scale_pos_weight": 2}
    assert {c["field"]: (c["old"], c["new"]) for c in out["changes"]} == {"n_estimators": (100, 300),
                                                                         "scale_pos_weight": (None, 2)}
    assert any("made_up" in w for w in out["warnings"])
    assert "recommended_dag" not in out and "churn" in out["input_columns"]
    assert len(fake.configure_calls()) == 1 and fake.plan_calls() == []


def test_configure_prompt_has_columns_settings_and_pipeline_but_no_secrets_or_raw_values():
    fake = NodeLLM(None, [{"config": {"subject": "Churn report"}}])
    _run("configure_node", fake, "mail", query="Use the subject Churn report")
    prompt = json.dumps(fake.calls)
    assert "hunter2-real" not in prompt and "user1@acme.com" not in prompt
    user = fake.configure_calls()[0]["user"]
    assert "Input columns" in user and "tenure_months" in user
    assert "- model (xgboost_trainer, XGBoost)" in user and "note" not in user.split("Pipeline in front")[1]
    assert "to_email*" in user and "Current settings" in user


def test_configure_keeps_secrets_and_never_takes_invented_contacts():
    fake = NodeLLM(None, [{"config": {"smtp_password": "[set]", "subject": "Churn", "to_email": "ceo@bigcorp.com",
                                      "smtp_user": "bot@bigcorp.com"}}])
    out = _run("configure_node", fake, "mail", query="Send it with subject Churn")
    assert out["config"]["smtp_password"] == "hunter2-real" and out["config"]["to_email"] == "ops@acme.com"
    assert out["config"]["subject"] == "Churn" and "smtp_user" not in out["config"]
    assert {x["field"] for x in out["needs_setup"]} == {"to_email", "smtp_user"}
    assert [c["field"] for c in out["changes"]] == ["subject"]
    assert "Before you run" in out["explanation"] and out["setup_steps"][0]["node_id"] == "mail"


def test_configure_contact_named_in_the_request_is_used():
    fake = NodeLLM(None, [{"config": {"to_email": "cfo@acme.com"}}])
    out = _run("configure_node", fake, "mail", query="Send it to cfo@acme.com")
    assert out["config"]["to_email"] == "cfo@acme.com" and out["changes"][0]["old"] == "ops@acme.com"


def test_configure_secret_old_value_is_never_returned():
    fake = NodeLLM(None, [{"config": {"smtp_password": "newpass"}}])
    out = _run("configure_node", fake, "mail", query="Change the password")
    assert out["config"]["smtp_password"] == "hunter2-real" and out["changes"] == []
    assert any(x["field"] == "smtp_password" for x in out["needs_setup"])


def test_configure_unknown_column_is_repaired():
    fake = NodeLLM(None, [{"config": {"target_column": "revenue"}}, {"config": {"target_column": "contract"}}])
    out = _run("configure_node", fake, "split", query="Stratify on the contract type")
    assert out["status"] == "ok" and out["repairs"] == 1 and out["config"]["target_column"] == "contract"
    assert "revenue" in fake.configure_calls()[1]["user"].split("problems")[1]


def test_configure_still_unknown_column_keeps_the_old_value_and_asks():
    bad = {"config": {"target_column": "revenue", "test_size": 0.3}}
    fake = NodeLLM(None, [bad, bad, bad])
    out = _run("configure_node", fake, "split", query="Stratify on revenue with 30% test")
    assert out["status"] == "partial" and out["repairs"] == 2
    assert out["config"]["target_column"] == "churn" and out["config"]["test_size"] == 0.3
    assert any(x["field"] == "target_column" and "revenue" in x["why"] for x in out["needs_setup"])


def test_configure_request_for_new_steps_suggests_extend():
    fake = NodeLLM(None, [{"config": {"scale_pos_weight": 3}, "asks_for_new_steps": True,
                           "new_steps": "explain the model and email the report"}])
    out = _run("configure_node", fake, "model", query="Favour recall, then explain the model and email the report")
    assert out["status"] == "ok" and out["suggest_mode"] == "extend_from_node"
    assert "explain the model" in out["suggest_message"] and "recommended_dag" not in out


def test_configure_clarification():
    fake = NodeLLM(None, [])
    out = _run("configure_node", fake, "model", query="asdf")
    assert out["status"] == "needs_clarification" and out["questions"][0]["question"] == "What should this node do?"
    assert fake.calls == []
    fake = NodeLLM(None, [{"clear": False, "questions": [{"question": "Recall or precision?", "reason": "unclear"}]}])
    out = _run("configure_node", fake, "model", query="Make it better somehow please")
    assert out["status"] == "needs_clarification" and out["questions"][0]["question"] == "Recall or precision?"
    fake = NodeLLM(None, [{"clear": False, "config": {"scale_pos_weight": 2}}])         # answered: not asked again
    out = _run("configure_node", fake, "model", query="Make it better somehow please",
               answers=[{"question": "Recall or precision?", "answer": "Recall"}])
    assert out["status"] == "ok" and "Recall" in fake.configure_calls()[0]["user"]


def test_configure_errors_and_llm_unavailable():
    assert _run("configure_node", NodeLLM(None, []), "model", canvas={})["status"] == "needs_canvas"
    assert "not on the canvas" in _run("configure_node", NodeLLM(None, []), "ghost")["message"]
    assert "canvas note" in _run("configure_node", NodeLLM(None, []), "note")["message"]
    odd = {"nodes": [{"id": "x", "recipe_id": "no_such_recipe"}], "edges": []}
    assert "unknown recipe" in _run("configure_node", NodeLLM(None, []), "x", canvas=odd)["message"]
    offline = lambda **kw: {"content": None, "execution_mode": "OFFLINE", "provider_used": "none", "model_used": "none",
                            "fallback_reason": "no keys", "truncated": False}
    assert _run("configure_node", offline, "model")["status"] == "llm_unavailable"
    assert _run("configure_node", NodeLLM(None, ["not json at all"]), "model")["status"] == "error"


# ── extend_from_node ───────────────────────────────────────────────────────────────────
EXPLAIN_PLAN = {
    "explanation": "Explains the model, then posts the report.",
    "nodes": [{"id": "node_explain", "recipe_id": "model_explainability", "label": "Explain", "config": {"method": "SHAP"}},
              {"id": "node_filter", "recipe_id": "row_filter", "label": "Top risk",
               "config": {"conditions": [{"column": "churn", "operator": "==", "value": True}]}}],
    "edges": [{"source": "eval", "target": "node_explain"}, {"source": "node_explain", "target": "node_filter"}],
}


def test_extend_returns_only_new_nodes_placed_after_the_node():
    fake = NodeLLM({"pattern": "transform"}, [EXPLAIN_PLAN])
    out = _run("extend_from_node", fake, "eval", query="Then explain the model and keep the churners")
    assert out["status"] == "ok", out.get("warnings")
    assert out["mode"] == "extend_from_node" and out["from_node_id"] == "eval"
    dag = out["recommended_dag"]
    assert [n["id"] for n in dag["nodes"]] == ["node_explain", "node_filter"]
    assert set(dag["node_configs"]) == {"node_explain", "node_filter"}
    assert {(e["source"], e["target"]) for e in dag["edges"]} == {("eval", "node_explain"), ("node_explain", "node_filter")}
    xs = [n["position"]["x"] for n in dag["nodes"]]
    assert xs[0] > 1080 and xs[1] > xs[0]
    assert "sources" not in out and "hunter2-real" not in json.dumps(out)


def test_extend_prompt_says_continue_and_lists_the_pipeline_in_front():
    fake = NodeLLM({"pattern": "transform"}, [EXPLAIN_PLAN])
    _run("extend_from_node", fake, "eval", query="Then explain the model and keep the churners")
    plan = fake.plan_calls()[0]
    assert "you add the NEXT steps after it" in plan["system"] and "re-declare a source node" not in plan["system"]
    assert "Existing pipeline in front of the node" in plan["user"] and "- model (xgboost_trainer" in plan["user"]
    assert '"node_id": "eval"' in plan["user"] and "tenure_months" in plan["user"]
    assert "user1@acme.com" not in json.dumps(fake.calls)


def test_extend_never_reuses_or_wires_to_existing_nodes():
    bad = {"nodes": [{"id": "model", "recipe_id": "row_filter", "config": {"conditions": []}},
                     {"id": "node_f", "recipe_id": "row_filter", "config": {"conditions": [{"column": "churn"}]}}],
           "edges": [{"source": "eval", "target": "node_f"}, {"source": "node_f", "target": "mail"}]}
    fake = NodeLLM({"pattern": "transform"}, [bad, EXPLAIN_PLAN])
    out = _run("extend_from_node", fake, "eval", query="Then explain the model and keep the churners")
    assert out["status"] == "ok" and out["repairs"] == 1
    problems = fake.plan_calls()[1]["user"].split("problems")[1]
    assert "'model' is already used on the canvas" in problems
    assert "Edge node_f -> mail: connect only new nodes" in problems


def test_extend_setup_items_are_only_for_new_nodes():
    plan = dict(EXPLAIN_PLAN, needs_setup=[{"node_id": "eval", "field": "report_type", "why": "pick one"},
                                           {"node_id": "node_explain", "field": "target_column", "why": "pick one"}])
    out = _run("extend_from_node", NodeLLM({"pattern": "transform"}, [plan]), "eval",
               query="Then explain the model and keep the churners")
    assert [s["node_id"] for s in out["setup_steps"]] == ["node_explain"]
    assert [x["node_id"] for x in out["needs_setup"]] == ["node_explain"]
    assert "report_type" not in out["explanation"] and "Explain: " in out["explanation"]


def test_extend_from_a_node_with_a_branch_goes_below_it():
    fake = NodeLLM({"pattern": "transform"}, [{"nodes": [{"id": "node_f", "recipe_id": "row_filter",
                                                         "config": {"conditions": [{"column": "churn"}]}}],
                                               "edges": [{"source": "split", "target": "node_f"}]}])
    out = _run("extend_from_node", fake, "split", query="Also keep only the churners")
    pos = out["recommended_dag"]["nodes"][0]["position"]
    assert pos["x"] > 560 and pos["y"] > 160                  # under eval / mail, the lowest node to the right


def test_extend_asks_when_the_target_is_unclear():
    fake = NodeLLM({"pattern": "ml_supervised"}, [EXPLAIN_PLAN])
    out = _run("extend_from_node", fake, "imp", query="Train a good model and email me")
    assert out["status"] == "needs_clarification" and out["questions"][0]["field"] == "target_column"
    assert out["mode"] == "extend_from_node"


# ── Endpoint ───────────────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_endpoint_node_modes():
    fake = NodeLLM(None, [{"config": {"n_estimators": 250}}])
    with patch(LLM, side_effect=fake):
        resp = await _post({"mode": "configure_node", "query": "Use 250 trees", "canvas": CANVAS, "target_node_id": "model"})
    body = resp.json()
    assert resp.status_code == 200 and body["status"] == "ok" and body["config"]["n_estimators"] == 250
    fake = NodeLLM({"pattern": "transform"}, [EXPLAIN_PLAN])
    with patch(LLM, side_effect=fake):
        resp = await _post({"mode": "extend_from_node", "query": "Then explain the model and keep the churners",
                            "canvas": CANVAS, "target_node_id": "eval"})
    assert resp.json()["status"] == "ok" and len(resp.json()["recommended_dag"]["nodes"]) == 2
    resp = await _post({"mode": "configure_node", "query": "Use 250 trees", "target_node_id": "model"})
    assert resp.json()["status"] == "needs_canvas"
