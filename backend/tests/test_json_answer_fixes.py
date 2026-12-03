"""
Round 9: the orchestrator's final reply was broken JSON (a missing "}" and the briefing
double-encoded inside "answer"), and the Structured Output Enforcer read that column instead
of the LLM Agent's valid agent_answer.
"""
import json
import uuid
from collections import Counter
from unittest.mock import patch

import pandas as pd

from backend.app.engine.dag.graph import WorkflowEdge, WorkflowGraph, WorkflowNode
from backend.app.engine.execution.executor import DAGExecutor
from backend.app.recipes.agents import agent_routing as ar
from backend.app.recipes.agents.multi_agent_orchestrator import MultiAgentOrchestratorRecipe
from backend.app.recipes.agents.structured_output_enforcer import StructuredOutputEnforcerRecipe

LLM = "backend.app.recipes.agents.llm_client.call_live_llm"
KEYS = ("competitor", "pricing_summary", "key_differentiators", "recommended_action")
SCHEMA = {"properties": {k: {"type": "string"} for k in KEYS}, "required": list(KEYS)}
BRIEFING = {"competitor": "Groq", "pricing_summary": {"public_info": "not on the page"},
            "key_differentiators": ["LPU inference"], "recommended_action": {"positioning": ["be transparent"]}}
# Same shape as the real run: '{"Editor": "..."]' is missing its "}".
BROKEN = ('{"plan":[{"Researcher":"Gather data."},{"Editor":"Format the briefing JSON."],'
          '"contributions":{},"answer":"{\\"competitor\\":\\"Groq\\"}","next_node_id":"FINISH"}')


def _llm(content):
    return {"content": content, "execution_mode": "ONLINE_LIVE", "provider_used": "groq",
            "model_used": "fake", "fallback_reason": "None (Live Online LLM)", "truncated": False}


def _hub_ctx():
    return {"current_node_id": "hub",
            "available_agents": [{"node_id": "web", "recipe_id": "web_browsing_agent"},
                                 {"node_id": "writer", "recipe_id": "llm_agent"}],
            "agent_observations": [{"node_id": "web", "observation": "page text"}]}


def test_json_error():
    assert ar.json_error("Plain prose answer") is None
    assert ar.json_error('{"a": 1}') is None
    assert ar.json_error('```json\n{"a": 1}\n```') is None
    assert "delimiter" in ar.json_error(BROKEN)


# ── Enforcer: choose the column that parses ────────────────────────────────────────────
def test_enforcer_skips_broken_json_column_and_reads_agent_answer():
    df = pd.DataFrame([{"synthesized_response": BROKEN, "final_synthesis": BROKEN,
                        "agent_answer": "```json\n" + json.dumps(BRIEFING) + "\n```"}])
    cfg = {"expected_schema": SCHEMA, "handle_malformed": "raise_error", "fail_on_schema_invalid": True}
    res = StructuredOutputEnforcerRecipe().execute({"input": df}, cfg)
    assert res["metrics"]["source_column_used"] == "agent_answer"
    row = res["dataframe"].iloc[0]
    assert row["competitor"] == "Groq" and bool(row["schema_valid"])
    assert json.loads(row["pricing_summary"]) == {"public_info": "not on the page"}


def test_enforcer_prefers_first_parsing_column_in_order():
    df = pd.DataFrame([{"synthesized_response": json.dumps({"competitor": "A"}),
                        "agent_answer": json.dumps({"competitor": "B"})}])
    res = StructuredOutputEnforcerRecipe().execute({"input": df}, {})
    assert res["metrics"]["source_column_used"] == "synthesized_response"


def test_enforcer_configured_column_is_still_used_as_is():
    df = pd.DataFrame([{"synthesized_response": BROKEN, "agent_answer": json.dumps(BRIEFING)}])
    res = StructuredOutputEnforcerRecipe().execute({"input": df}, {"source_column": "synthesized_response"})
    assert res["metrics"]["source_column_used"] == "synthesized_response"
    assert not bool(res["dataframe"]["is_valid_json"].iloc[0])


# ── Orchestrator: retry broken JSON, answer may be an object ───────────────────────────
def test_orchestrator_retries_broken_json_once():
    good = json.dumps({"plan": ["Editor: format"], "contributions": {"Editor": "done"},
                       "answer": BRIEFING, "next_node_id": "FINISH"})
    with patch(LLM, side_effect=[_llm(BROKEN), _llm(good)]) as m:
        res = MultiAgentOrchestratorRecipe().execute({"dataframe": pd.DataFrame([{"goal": "g"}])}, {}, _hub_ctx())
    assert m.call_count == 2
    assert "not valid JSON" in m.call_args_list[1].kwargs["user_prompt"]
    out = res["dataframe"].iloc[0]
    assert json.loads(out["synthesized_response"]) == BRIEFING   # object answer -> real JSON text
    assert out["plan_source"] == "llm" and res["route_source"] == "llm"
    assert "not a string containing JSON" in m.call_args_list[0].kwargs["system_prompt"]


def test_orchestrator_still_broken_after_retry_is_labelled():
    with patch(LLM, side_effect=[_llm(BROKEN), _llm(BROKEN)]):
        res = MultiAgentOrchestratorRecipe().execute({"dataframe": pd.DataFrame([{"goal": "g"}])}, {}, _hub_ctx())
    assert res["route_source"] == "invalid_json" and res["next_node_id"] == "FINISH"
    assert res["dataframe"]["plan_source"].iloc[0] == "llm_invalid_json"


def test_orchestrator_prose_reply_is_not_retried():
    with patch(LLM, return_value=_llm("All done, here is the summary.")) as m:
        res = MultiAgentOrchestratorRecipe().execute({"dataframe": pd.DataFrame([{"goal": "g"}])}, {}, _hub_ctx())
    assert m.call_count == 1 and res["route_source"] == "llm_no_decision"


# ── The run from the logs, with the Enforcer column left empty ─────────────────────────
def test_pipeline_succeeds_when_hub_final_reply_is_broken_json():
    nodes = [
        WorkflowNode(id="ingest", recipe_id="manual_data_entry", config={"data": [{"goal": "Groq briefing JSON"}]}),
        WorkflowNode(id="hub", recipe_id="multi_agent_orchestrator", config={"max_iterations": 5}),
        WorkflowNode(id="writer", recipe_id="llm_agent", config={}),
        WorkflowNode(id="other", recipe_id="llm_agent", config={}),
        WorkflowNode(id="enforce", recipe_id="structured_output_enforcer",
                     config={"expected_schema": SCHEMA, "handle_malformed": "raise_error",
                             "fail_on_schema_invalid": True}),
        WorkflowNode(id="end", recipe_id="workflow_end", config={}),
    ]
    edges = [WorkflowEdge(source="ingest", target="hub"),
             WorkflowEdge(source="hub", target="writer"), WorkflowEdge(source="writer", target="hub"),
             WorkflowEdge(source="hub", target="other"), WorkflowEdge(source="other", target="hub"),
             WorkflowEdge(source="hub", target="enforce"), WorkflowEdge(source="enforce", target="end")]
    hub_calls = iter([_llm(json.dumps({"plan": [], "contributions": {}, "answer": "Write the briefing JSON",
                                       "next_node_id": "writer"}))])

    def fake(system_prompt="", user_prompt="", **kw):
        if "Multi-Agent Supervisor" in system_prompt:
            return next(hub_calls, _llm(BROKEN))          # every later hub reply is broken JSON
        return _llm("```json\n" + json.dumps(BRIEFING) + "\n```")

    events = []
    with patch(LLM, side_effect=fake):
        res = DAGExecutor.execute_workflow(execution_id=f"t_{uuid.uuid4().hex[:6]}",
                                           workflow=WorkflowGraph(nodes=nodes, edges=edges), on_event=events.append)
    assert res.status == "SUCCESS", res.logs[-5:]
    assert any("decided by: invalid_json" in l for l in res.logs), res.logs
    runs = Counter(e["node_id"] for e in events if e.get("type") == "node_finished")
    assert runs["enforce"] == 1 and runs["end"] == 1
    assert res.step_snapshots["enforce"]["preview_rows"][0]["competitor"] == "Groq"
