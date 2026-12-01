"""
Follow-up fixes from the live "Agentic Customer Support Concierge" run:
  - Gemini 2.5 Flash thinking tokens no longer eat the output budget; truncation is flagged
  - chatbot reply length is a node setting (default 1024, was a hard-coded 300)
  - chatbot keeps the incoming session_id across every round of a loop
  - every routing decision records whether the LLM or the offline fallback chose it
"""
import json
import uuid
from collections import Counter
from unittest.mock import MagicMock, patch

import pandas as pd

import backend.app.recipes  # noqa: F401
from backend.app.recipes.agents import llm_client
from backend.app.recipes.agents import agent_routing as ar
from backend.app.recipes.base.registry import recipe_registry
from backend.app.engine.dag.graph import WorkflowGraph, WorkflowNode, WorkflowEdge
from backend.app.engine.execution.executor import DAGExecutor


def _resp(payload):
    r = MagicMock()
    r.status_code = 200
    r.json.return_value = payload
    return r


def test_gemini_flash_turns_thinking_off_and_flags_truncation(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    sent = {}

    def fake_post(url, headers=None, json=None, timeout=None):
        sent.update(json)
        return _resp({"candidates": [{"content": {"parts": [{"text": "Thank you for reaching out. I've successfully"}]},
                                      "finishReason": "MAX_TOKENS"}]})

    with patch.object(llm_client.httpx, "post", side_effect=fake_post):
        res = llm_client.call_live_llm("sys", "user", provider="gemini", model="gemini-2.5-flash", max_tokens=300)
    assert sent["generationConfig"]["thinkingConfig"] == {"thinkingBudget": 0}
    assert res["truncated"] is True


def test_gemini_pro_keeps_thinking(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    sent = {}

    def fake_post(url, headers=None, json=None, timeout=None):
        sent.update(json)
        return _resp({"candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}]})

    with patch.object(llm_client.httpx, "post", side_effect=fake_post):
        res = llm_client.call_live_llm("sys", "user", provider="gemini", model="gemini-2.5-pro")
    assert "thinkingConfig" not in sent["generationConfig"]
    assert res["truncated"] is False


def test_groq_length_finish_is_flagged(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    with patch.object(llm_client.httpx, "post", return_value=_resp(
            {"choices": [{"message": {"content": "cut"}, "finish_reason": "length"}]})):
        res = llm_client.call_live_llm("sys", "user", provider="groq")
    assert res["truncated"] is True


def _llm(content):
    return {"content": content, "execution_mode": "ONLINE_LIVE", "provider_used": "fake",
            "model_used": "fake", "fallback_reason": "", "truncated": False}


def test_chatbot_reply_budget_is_configurable():
    seen = {}

    def fake(system_prompt="", user_prompt="", **kw):
        seen.setdefault("max_tokens", kw.get("max_tokens"))
        return _llm("A full reply.")

    recipe = recipe_registry.get("chatbot_endpoint")
    df = pd.DataFrame([{"message": "hi"}])
    with patch("backend.app.recipes.agents.llm_client.call_live_llm", side_effect=fake):
        recipe.execute({"dataframe": df}, {}, {})
    assert seen["max_tokens"] == 1024
    seen.clear()
    with patch("backend.app.recipes.agents.llm_client.call_live_llm", side_effect=fake):
        recipe.execute({"dataframe": df}, {"max_tokens": 2048}, {})
    assert seen["max_tokens"] == 2048


def test_chatbot_uses_session_id_column():
    recipe = recipe_registry.get("chatbot_endpoint")
    df = pd.DataFrame([{"message": "refund please", "session_id": "cust_1042"}])
    with patch("backend.app.recipes.agents.llm_client.call_live_llm", return_value=_llm("ok")):
        out = recipe.execute({"dataframe": df}, {}, {})
    assert out["dataframe"]["session_id"].tolist() == ["cust_1042"]


def test_chatbot_hub_keeps_one_session_across_rounds_and_logs_route_source():
    nodes = [
        WorkflowNode(id="ingest", recipe_id="manual_data_entry",
                     config={"data": [{"message": "I was charged twice", "session_id": "cust_1042"}]}),
        WorkflowNode(id="bot", recipe_id="chatbot_endpoint", config={"max_iterations": 5}),
        WorkflowNode(id="qa", recipe_id="document_qa_agent", config={}),
        WorkflowNode(id="guard", recipe_id="agent_guardrail", config={}),
        WorkflowNode(id="end", recipe_id="workflow_end", config={}),
    ]
    edges = [WorkflowEdge(source="ingest", target="bot"),
             WorkflowEdge(source="bot", target="qa"), WorkflowEdge(source="qa", target="bot"),
             WorkflowEdge(source="bot", target="guard"), WorkflowEdge(source="guard", target="bot"),
             WorkflowEdge(source="bot", target="end")]
    script = iter(["qa", "guard", "FINISH"])
    sessions = []

    def fake(system_prompt="", user_prompt="", **kw):
        if "Connected Downstream Agents" in system_prompt:
            return _llm(json.dumps({"next_node_id": next(script, "FINISH"), "answer": "check the refund policy"}))
        return _llm("We will refund the duplicate charge within 24 hours.")

    events = []
    with patch("backend.app.recipes.agents.llm_client.call_live_llm", side_effect=fake):
        res = DAGExecutor.execute_workflow(execution_id=f"t_{uuid.uuid4().hex[:6]}",
                                           workflow=WorkflowGraph(nodes=nodes, edges=edges), on_event=events.append)
    assert res.status == "SUCCESS"
    runs = Counter(e["node_id"] for e in events if e.get("type") == "node_finished")
    assert (runs["bot"], runs["qa"], runs["guard"], runs["end"]) == (3, 1, 1, 1), dict(runs)
    route_lines = [l for l in res.logs if l.startswith("🧭 `bot`")]
    assert len(route_lines) == 3 and all("decided by: llm" in l for l in route_lines), route_lines
    for snap_key, snap in (res.step_snapshots or {}).items():
        if snap_key == "bot":
            sessions.append(json.dumps(snap, default=str))
    assert all("cust_1042" in s for s in sessions)


def test_decide_route_reports_source():
    ctx = {"available_agents": [{"node_id": "a", "recipe_id": "x"}, {"node_id": "b", "recipe_id": "y"}],
           "agent_observations": []}
    with patch("backend.app.recipes.agents.llm_client.call_live_llm",
               return_value=_llm(json.dumps({"next_node_id": "b", "answer": "go"}))):
        assert ar.decide_route(ctx, "goal", "own", "role")[::2] == ("b", "llm")
    with patch("backend.app.recipes.agents.llm_client.call_live_llm",
               return_value=_llm('{"next_node_id": "a", "ans')):  # cut off mid-JSON
        nxt, _, src = ar.decide_route(ctx, "goal", "own", "role")
        assert (nxt, src) == ("a", "llm_unparseable")
    with patch("backend.app.recipes.agents.llm_client.call_live_llm",
               return_value={**_llm(None), "execution_mode": "OFFLINE_FALLBACK"}):
        assert ar.decide_route(ctx, "goal", "own", "role")[2] == "offline_fallback"