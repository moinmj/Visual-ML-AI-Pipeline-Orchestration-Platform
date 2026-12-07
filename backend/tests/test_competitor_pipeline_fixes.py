"""
Round 7: fixes found in the competitor-research pipeline
(Manual Data Entry -> Multi-Agent Orchestrator <-> Web-Browsing Agent / LLM Agent
 -> Structured Output Enforcer -> Gmail).
"""
import json
import uuid
from collections import Counter
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from backend.app.core.exceptions import ValidationException
from backend.app.engine.execution.executor import DAGExecutor
from backend.app.recipes.agents import agent_routing as ar
from backend.app.recipes.agents import web_browsing_agent as web
from backend.app.recipes.agents.llm_agent import LlmAgentRecipe
from backend.app.recipes.agents.multi_agent_orchestrator import MultiAgentOrchestratorRecipe
from backend.app.recipes.agents.structured_output_enforcer import StructuredOutputEnforcerRecipe
from backend.app.recipes.integrations import gmail_notifier
from backend.app.recipes.integrations.gmail_notifier import GmailRecipe
from backend.app.engine.dag.graph import WorkflowEdge, WorkflowGraph, WorkflowNode

LLM = "backend.app.recipes.agents.llm_client.call_live_llm"


def _llm(content):
    return {"content": content, "execution_mode": "ONLINE_LIVE", "provider_used": "fake",
            "model_used": "fake", "fallback_reason": "", "truncated": False}


def _hub_ctx(visited=()):
    return {
        "available_agents": [
            {"node_id": "web", "label": "Web Researcher", "recipe_id": "web_browsing_agent"},
            {"node_id": "writer", "label": "Writer", "recipe_id": "llm_agent"},
        ],
        "agent_observations": [{"node_id": v, "output": "done"} for v in visited] or [{"node_id": "ingest", "output": "x"}],
    }


def _resp(status=200, json_body=None, text=""):
    r = MagicMock()
    r.status_code = status
    r.text = text
    r.content = b"x" if json_body is not None else b""
    r.json.return_value = json_body or {}
    return r


# ── 1-3. Orchestrator answer / plan / JSON text ─────────────────────────────────────────
def test_answer_text_uses_json_not_python_repr():
    assert ar.answer_text({"a": "it's"}) == '{"a": "it\'s"}'
    assert ar.answer_text(["x", 1]) == '["x", 1]'
    assert ar.answer_text(None) == ""
    nxt, ans = ar.parse_route('{"next_node_id": "FINISH", "answer": {"company": "Acme", "price": 10}}')
    assert nxt == "FINISH" and json.loads(ans) == {"company": "Acme", "price": 10}


def test_plan_steps_given_as_objects_are_readable():
    assert ar.plan_step_text({"role": "Researcher", "task": "find pricing"}) == "Researcher: find pricing"
    assert ar.plan_step_text({"Researcher": "find pricing"}) == "Researcher: find pricing"
    assert ar.plan_step_text("Writer: draft") == "Writer: draft"


def test_orchestrator_empty_answer_while_delegating_does_not_leak_raw_json():
    reply = json.dumps({
        "plan": [{"role": "Researcher", "task": "find competitor pricing"}, {"role": "Writer", "task": "summarize"}],
        "contributions": {"Researcher": "pending"},
        "answer": "",
        "next_node_id": "web",
    })
    df = pd.DataFrame([{"goal": "Compare Acme vs Globex pricing"}])
    with patch(LLM, return_value=_llm(reply)):
        res = MultiAgentOrchestratorRecipe().execute({"dataframe": df}, {}, _hub_ctx())
    out = res["dataframe"]
    assert res["next_node_id"] == "web"
    assert res["hub_instruction"] == "Compare Acme vs Globex pricing"
    assert "{" not in out["synthesized_response"].iloc[0]
    assert out["supervisor_plan"].iloc[0] == "Researcher: find competitor pricing -> Writer: summarize"


def test_orchestrator_answer_is_instruction_when_delegating():
    reply = json.dumps({"plan": ["Researcher: look"], "contributions": {}, "answer": "Find Globex's 2026 price list",
                        "next_node_id": "web"})
    with patch(LLM, return_value=_llm(reply)) as m:
        res = MultiAgentOrchestratorRecipe().execute({"dataframe": pd.DataFrame([{"goal": "g"}])}, {}, _hub_ctx())
    assert res["hub_instruction"] == "Find Globex's 2026 price list"
    # The prompt now tells the LLM what "answer" means in each case.
    assert "specific instruction for that agent" in m.call_args.kwargs["system_prompt"]


# ── 9. Required agents ──────────────────────────────────────────────────────────────────
def test_orchestrator_required_agents_block_early_finish():
    reply = json.dumps({"plan": [], "contributions": {"x": "y"}, "answer": "done", "next_node_id": "FINISH"})
    cfg = {"required_agents": ["Web Researcher", "llm_agent"]}
    df = pd.DataFrame([{"goal": "Research Acme"}])
    with patch(LLM, return_value=_llm(reply)):
        res = MultiAgentOrchestratorRecipe().execute({"dataframe": df}, cfg, _hub_ctx())
    assert (res["next_node_id"], res["route_source"]) == ("web", "required_agent")
    assert res["hub_instruction"] == "Research Acme"
    with patch(LLM, return_value=_llm(reply)):
        res = MultiAgentOrchestratorRecipe().execute({"dataframe": df}, cfg, _hub_ctx(visited=["web"]))
    assert res["next_node_id"] == "writer"
    with patch(LLM, return_value=_llm(reply)):
        res = MultiAgentOrchestratorRecipe().execute({"dataframe": df}, cfg, _hub_ctx(visited=["web", "writer"]))
    assert (res["next_node_id"], res["route_source"]) == ("FINISH", "llm")


def test_llm_agent_required_agents_and_string_setting():
    reply = json.dumps({"next_node_id": "FINISH", "answer": "all done"})
    df = pd.DataFrame([{"task": "Research Acme"}])
    with patch(LLM, return_value=_llm(reply)):
        res = LlmAgentRecipe().execute({"dataframe": df}, {"required_agents": "web"}, _hub_ctx())
    assert (res["next_node_id"], res["route_source"]) == ("web", "required_agent")
    assert res["hub_instruction"] == "Research Acme"


def test_required_agents_setting_is_in_both_hub_schemas():
    for recipe in (MultiAgentOrchestratorRecipe(), LlmAgentRecipe()):
        assert recipe.get_schema()["properties"]["required_agents"]["type"] == "array"


def test_orchestrator_loop_visits_required_agents_end_to_end():
    nodes = [
        WorkflowNode(id="ingest", recipe_id="manual_data_entry", config={"data": [{"goal": "Compare Acme and Globex"}]}),
        WorkflowNode(id="hub", recipe_id="multi_agent_orchestrator",
                     config={"max_iterations": 6, "required_agents": ["web_browsing_agent", "writer"]}),
        WorkflowNode(id="web", recipe_id="web_browsing_agent", config={}),
        WorkflowNode(id="writer", recipe_id="llm_agent", config={}),
        WorkflowNode(id="end", recipe_id="workflow_end", config={}),
    ]
    edges = [WorkflowEdge(source="ingest", target="hub"),
             WorkflowEdge(source="hub", target="web"), WorkflowEdge(source="web", target="hub"),
             WorkflowEdge(source="hub", target="writer"), WorkflowEdge(source="writer", target="hub"),
             WorkflowEdge(source="hub", target="end")]

    def fake(system_prompt="", user_prompt="", **kw):
        if "Connected Downstream Agents" in system_prompt:  # the hub always tries to stop at once
            return _llm(json.dumps({"plan": [], "contributions": {}, "answer": "", "next_node_id": "FINISH"}))
        return _llm("worker result")

    events = []
    with patch(LLM, side_effect=fake):
        res = DAGExecutor.execute_workflow(execution_id=f"t_{uuid.uuid4().hex[:6]}",
                                           workflow=WorkflowGraph(nodes=nodes, edges=edges), on_event=events.append)
    assert res.status == "SUCCESS", res.logs[-5:]
    runs = Counter(e["node_id"] for e in events if e.get("type") == "node_finished")
    assert runs["web"] == 1 and runs["writer"] == 1 and runs["end"] == 1, dict(runs)
    assert any("required_agent" in l for l in res.logs if l.startswith("🧭 `hub`")), res.logs


# ── 4-5. Structured Output Enforcer ─────────────────────────────────────────────────────
SCHEMA = {"properties": {"company": {"type": "string"}, "features": {"type": "string"},
                         "price": {"type": "number"}}, "required": ["company"]}


def test_enforcer_configured_column_missing_is_an_error():
    df = pd.DataFrame([{"goal": "Compare Acme"}])
    with pytest.raises(ValidationException, match="'llm_output' not found.*goal"):
        StructuredOutputEnforcerRecipe().execute({"input": df}, {"source_column": "llm_output", "expected_schema": SCHEMA})


def test_enforcer_unset_column_uses_upstream_agent_answer_not_goal():
    df = pd.DataFrame([{"goal": "Compare Acme", "synthesized_response": '{"company": "Acme", "price": 9}'}])
    res = StructuredOutputEnforcerRecipe().execute({"input": df}, {"expected_schema": SCHEMA})
    assert res["metrics"]["source_column_used"] == "synthesized_response"
    assert res["dataframe"]["company"].iloc[0] == "Acme"
    with pytest.raises(ValidationException):
        StructuredOutputEnforcerRecipe().execute({"input": pd.DataFrame([{"goal": "x"}])}, {})


def test_enforcer_schema_valid_false_when_json_invalid_and_none_without_schema():
    df = pd.DataFrame([{"llm_output": "company: Acme, price: 5"}])
    out = StructuredOutputEnforcerRecipe().execute({"input": df}, {"source_column": "llm_output", "expected_schema": SCHEMA})["dataframe"]
    assert out["company"].iloc[0] == "Acme"          # recovered by regex
    assert not out["is_valid_json"].iloc[0]
    assert out["schema_valid"].iloc[0] is False or out["schema_valid"].iloc[0] == False  # noqa: E712
    res = StructuredOutputEnforcerRecipe().execute({"input": pd.DataFrame([{"llm_output": '{"a": 1}'}])},
                                                   {"source_column": "llm_output"})
    assert res["dataframe"]["schema_valid"].iloc[0] is None
    assert res["metrics"]["schema_compliant_count"] == 0


def test_enforcer_parses_python_dict_and_joins_lists_for_string_fields():
    raw = "{'company': \"Globex's Inc\", 'features': ['SSO', 'API'], 'price': 12.5, 'active': True}"
    out = StructuredOutputEnforcerRecipe().execute({"input": pd.DataFrame([{"llm_output": raw}])},
                                                   {"source_column": "llm_output", "expected_schema": SCHEMA})["dataframe"]
    assert bool(out["is_valid_json"].iloc[0]) and bool(out["schema_valid"].iloc[0])
    assert out["company"].iloc[0] == "Globex's Inc"
    assert out["features"].iloc[0] == "SSO; API"
    assert out["price"].iloc[0] == 12.5


# ── 6-8. Web-Browsing Agent ────────────────────────────────────────────────────────────
def test_web_fetch_failure_is_reported_and_llm_not_asked_to_invent(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    with patch("httpx.get", return_value=_resp(403)), patch(LLM) as llm:
        res = web.WebBrowsingAgentRecipe().execute(
            {"dataframe": pd.DataFrame([{"query": "Acme pricing", "url": "https://acme.example/pricing"}])},
            {"url_column": "url"})
    row = res["dataframe"].iloc[0]
    assert llm.call_count == 0
    assert row["fetch_status"] == "http_403" and "HTTP 403" in row["fetch_error"]
    assert row["content_source"] == "none" and row["scraped_content_length"] == 0
    assert "High-priority domain information" not in row["research_summary"]
    assert "No web content retrieved" in row["research_summary"]
    assert any("Fetch problem" in f for f in res["key_findings"])


def test_web_page_sends_up_to_6000_chars_to_llm():
    page = "<html><body>" + ("Acme Enterprise plan costs 49 dollars. " * 400) + "</body></html>"
    with patch("httpx.get", return_value=_resp(200, text=page)), patch(LLM, return_value=_llm("Acme: $49")) as llm:
        res = web.WebBrowsingAgentRecipe().execute({"url": "https://acme.example/pricing"}, {})
    prompt = llm.call_args.kwargs["user_prompt"]
    assert 5000 < len(prompt) < 6500
    assert res["dataframe"]["fetch_status"].iloc[0] == "200_OK"
    assert res["extracted_content"] == "Acme: $49"


def test_web_search_without_key_has_no_fabricated_sources(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.setattr(web, "_tavily_search", lambda *a, **k: pytest.fail("must not search without a key"))
    with patch(LLM) as llm:
        res = web.WebBrowsingAgentRecipe().execute({"query": "Globex pricing"}, {})
    row = res["dataframe"].iloc[0]
    assert json.loads(row["sources_visited"]) == []
    assert row["fetch_status"] == "no_search_key" and "TAVILY_API_KEY" in row["fetch_error"]
    assert "wikipedia" not in res["extracted_content"].lower()
    assert llm.call_count == 0


def test_web_search_uses_tavily_results(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")
    body = {"answer": "Globex Pro is $30/user.",
            "results": [{"url": "https://globex.example/pricing", "title": "Globex Pricing", "content": "Pro $30 per user"}]}
    with patch("httpx.post", return_value=_resp(200, json_body=body)) as post, \
            patch(LLM, return_value=_llm("Globex Pro costs $30/user [globex.example]")) as llm:
        res = web.WebBrowsingAgentRecipe().execute({"query": "Globex pricing"}, {"max_results": 3})
    assert post.call_args.args[0] == web.TAVILY_URL
    assert post.call_args.kwargs["headers"]["Authorization"] == "Bearer tvly-test"
    assert post.call_args.kwargs["json"]["max_results"] == 3
    row = res["dataframe"].iloc[0]
    assert json.loads(row["sources_visited"])[0]["url"] == "https://globex.example/pricing"
    assert row["content_source"] == "search"
    assert "Pro $30 per user" in llm.call_args.kwargs["user_prompt"]


def test_web_node_key_overrides_env_and_search_error_is_reported(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "env-key")
    with patch("httpx.post", return_value=_resp(401, json_body={"detail": "Invalid API key"})) as post:
        res = web.WebBrowsingAgentRecipe().execute({"query": "Acme"}, {"search_api_key": "node-key"})
    assert post.call_args.kwargs["headers"]["Authorization"] == "Bearer node-key"
    row = res["dataframe"].iloc[0]
    assert row["fetch_status"] == "search_failed" and "401" in row["fetch_error"]


# ── 10. Gmail ─────────────────────────────────────────────────────────────────────────
def test_gmail_without_smtp_login_fails_unless_demo_mode():
    cfg = {"to_email": "a@b.com", "subject": "s", "body": "b"}
    with pytest.raises(ValueError, match="sender email, app password"):
        GmailRecipe().execute({"dataframe": pd.DataFrame([{"a": 1}])}, cfg)
    res = GmailRecipe().execute({"dataframe": pd.DataFrame([{"a": 1}])}, {**cfg, "demo_mode": True})
    assert res["metrics"]["delivery_status"] == "SIMULATED"


def test_gmail_attachment_drops_internal_columns_or_uses_chosen_ones():
    df = pd.DataFrame([{"company": "Acme", "price": 9, "next_node_id": "FINISH", "execution_mode": "ONLINE_LIVE",
                        "route_source": "llm", "provider_used": "groq", "schema_valid": True}])
    assert list(gmail_notifier.attachment_frame(df).columns) == ["company", "price"]
    assert list(gmail_notifier.attachment_frame(df, "price, company").columns) == ["price", "company"]
    with pytest.raises(ValueError, match="nope"):
        gmail_notifier.attachment_frame(df, ["nope"])


def test_gmail_smtp_error_fails_node_unless_turned_off():
    cfg = {"to_email": "a@b.com", "subject": "s", "body": "b", "smtp_user": "me@x.com", "smtp_password": "pw",
           "attach_csv": True}
    df = pd.DataFrame([{"company": "Acme", "next_node_id": "FINISH"}])
    server = MagicMock()
    server.login.side_effect = OSError("connection reset")
    with patch.object(gmail_notifier.smtplib, "SMTP", return_value=server):
        with pytest.raises(RuntimeError, match="connection reset"):
            GmailRecipe().execute({"dataframe": df}, cfg)
        res = GmailRecipe().execute({"dataframe": df}, {**cfg, "fail_on_error": False})
    assert res["metrics"]["delivery_status"] == "FAILED"

    sent = MagicMock()
    with patch.object(gmail_notifier.smtplib, "SMTP", return_value=sent):
        res = GmailRecipe().execute({"dataframe": df}, cfg)
    assert res["metrics"]["delivery_status"] == "SENT"
    msg = sent.send_message.call_args.args[0]
    csv_part = [p for p in msg.walk() if p.get_filename() == "pipeline_data.csv"][0]
    csv_text = csv_part.get_payload(decode=True).decode()
    assert "company" in csv_text and "next_node_id" not in csv_text