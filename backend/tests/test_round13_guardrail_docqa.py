"""
Round 13: from the support-triage run where a leaked key (gsk_...) in the ticket reached the
LLMs, the Tavily search and the email, because the Guardrail scanned ticket_id instead of goal,
did not know Groq/Tavily keys, and never replaced the text it scanned. Also: Document Q&A read
the ticket id as its "document", and the chatbot dropped columns such as a trigger's policy text.
"""
import json
import uuid
from unittest.mock import MagicMock, patch

import pandas as pd

from backend.app.engine.dag.graph import WorkflowEdge, WorkflowGraph, WorkflowNode
from backend.app.engine.execution.executor import DAGExecutor
from backend.app.recipes.agents import web_browsing_agent as web
from backend.app.recipes.agents.agent_guardrail import _PII_PATTERNS, _longest_text_column, AgentGuardrailRecipe
from backend.app.recipes.agents.chatbot_endpoint import ChatbotEndpointRecipe
from backend.app.recipes.agents.document_qa_agent import DocumentQaAgentRecipe

LLM = "backend.app.recipes.agents.llm_client.call_live_llm"
KEY = "gsk_test1234567890abcdef"
GOAL = (f"Customer reports: 'My Groq API calls keep returning HTTP 429 rate limit errors on the free tier "
        f"and my key {KEY} leaked in logs.' Diagnose the cause and produce a triage JSON.")
ROW = {"ticket_id": "SUP-409", "customer_name": "Alex Rivera", "goal": GOAL}
SOP = "Support SOP: P1 if an API key is leaked - revoke it immediately. P2 if HTTP 429 is hit - explain tier limits."


def _llm(content="ok"):
    return {"content": content, "execution_mode": "ONLINE_LIVE", "provider_used": "groq",
            "model_used": "fake", "fallback_reason": "None (Live Online LLM)", "truncated": False}


# ── Guardrail: key patterns ─────────────────────────────────────────────────────────────
def test_api_key_pattern_covers_common_providers():
    keys = [KEY, "tvly-dev-AbCdEf1234567890xyz", "sk-proj-Ab12_Cd34-Ef56Gh78Ij90Kl12", "sk-ant-api03-AbCdEf1234567890XyZ",
            "sk-" + "a" * 32, "ghp_" + "A1" * 18, "AIza" + "B" * 35, "AKIAABCDEFGHIJKLMNOP", "xoxb-12345-67890-abcdef"]
    for k in keys:
        assert _PII_PATTERNS["api_key"].search(f"key: {k} end"), k
    for ok in ("task-force meeting", "sk-short", "risk-assessment", "gsk_tiny"):
        assert not _PII_PATTERNS["api_key"].search(ok), ok


# ── Guardrail: column choice + replacing the original ───────────────────────────────────
def test_guardrail_scans_goal_not_ticket_id_and_replaces_it():
    out = AgentGuardrailRecipe().execute({"dataframe": pd.DataFrame([ROW])}, {})
    df = out["dataframe"]
    assert out["summary"]["target_column"] == "goal"
    assert KEY not in df["goal"].iloc[0] and "[REDACTED_API_KEY]" in df["goal"].iloc[0]
    assert KEY not in df["sanitized_content"].iloc[0]
    assert bool(df["is_safe"].iloc[0]) is False and "pii_api_key" in df["violations_found"].iloc[0]
    assert "HTTP 429" in df["goal"].iloc[0]                     # the rest of the text is kept
    assert df["ticket_id"].iloc[0] == "SUP-409"
    assert out["summary"]["original_text_replaced_rows"] == 1


def test_guardrail_prefers_goal_even_when_another_column_is_longer():
    df = pd.DataFrame([{"goal": f"Rotate {KEY}", "customer_history": "Long history of past tickets. " * 20}])
    out = AgentGuardrailRecipe().execute({"dataframe": df}, {})
    assert out["summary"]["target_column"] == "goal"
    assert KEY not in out["dataframe"]["goal"].iloc[0]


def test_guardrail_can_keep_original_or_only_log():
    for cfg in ({"replace_scanned_column": False}, {"action_on_violation": "log_only"}):
        df = AgentGuardrailRecipe().execute({"dataframe": pd.DataFrame([ROW])}, cfg)["dataframe"]
        assert KEY in df["goal"].iloc[0], cfg


def test_guardrail_block_replaces_whole_text():
    df = AgentGuardrailRecipe().execute({"dataframe": pd.DataFrame([ROW])},
                                        {"action_on_violation": "block_and_flag", "blocked_fallback_message": "[BLOCKED]"})["dataframe"]
    assert df["goal"].iloc[0] == "[BLOCKED]"


def test_guardrail_leaves_safe_rows_whole_even_past_max_length():
    long_safe = "Please summarise our quarterly roadmap. " * 50
    df = pd.DataFrame([{"goal": long_safe}, {"goal": f"key {KEY}"}])
    out = AgentGuardrailRecipe().execute({"dataframe": df}, {"max_input_length": 100})["dataframe"]
    assert out["goal"].iloc[0] == long_safe
    assert KEY not in out["goal"].iloc[1]


def test_longest_text_column_skips_id_columns():
    df = pd.DataFrame([{"ticket_id": "SUP-409-LONG-ID-VALUE", "customer_name": "Alex", "notes": "x" * 40}])
    assert _longest_text_column(df) == "notes"
    out = AgentGuardrailRecipe().execute({"dataframe": df}, {})
    assert out["summary"]["target_column"] == "notes"


def test_key_never_reaches_the_orchestrator_llm():
    nodes = [WorkflowNode(id="ingest", recipe_id="manual_data_entry", config={"data": [ROW]}),
             WorkflowNode(id="guard", recipe_id="agent_guardrail", config={}),
             WorkflowNode(id="hub", recipe_id="multi_agent_orchestrator", config={}),
             WorkflowNode(id="end", recipe_id="workflow_end", config={})]
    edges = [WorkflowEdge(source="ingest", target="guard"), WorkflowEdge(source="guard", target="hub"),
             WorkflowEdge(source="hub", target="end")]
    with patch(LLM, return_value=_llm(json.dumps({"plan": [], "contributions": {}, "answer": "triage"}))) as m:
        res = DAGExecutor.execute_workflow(execution_id=f"t_{uuid.uuid4().hex[:6]}",
                                           workflow=WorkflowGraph(nodes=nodes, edges=edges))
    assert res.status == "SUCCESS", res.logs[-4:]
    assert m.call_count >= 1
    for call in m.call_args_list:
        assert KEY not in call.kwargs["user_prompt"] and KEY not in call.kwargs["system_prompt"]


# ── Document Q&A ────────────────────────────────────────────────────────────────────────
def test_doc_qa_uses_pasted_document_text():
    with patch(LLM, return_value=_llm("P1: revoke the key")) as m:
        out = DocumentQaAgentRecipe().execute({"dataframe": pd.DataFrame([ROW])}, {"document_text": SOP},
                                              {"hub_instruction": "What severity is a leaked key?"})
    prompt = m.call_args.kwargs["user_prompt"]
    assert SOP in prompt and "SUP-409" not in prompt.split("Question:")[0]
    assert out["dataframe"]["document_answer"].iloc[0] == "P1: revoke the key"


def test_doc_qa_without_a_document_does_not_read_the_ticket_id():
    with patch(LLM) as m:
        out = DocumentQaAgentRecipe().execute({"dataframe": pd.DataFrame([ROW])}, {},
                                              {"hub_instruction": "What severity is a leaked key?"})
    assert m.call_count == 0
    df = out["dataframe"]
    assert df["document_answer"].iloc[0].startswith("No document to answer from")
    assert df["execution_mode"].iloc[0] == "no_document" and df["confidence_score"].iloc[0] == 0.0


def test_doc_qa_finds_document_text_column_and_combines_with_pasted_text():
    df = pd.DataFrame([{**ROW, "document_text": "Escalation: page on-call for P1."}])
    with patch(LLM, return_value=_llm("ok")) as m:
        DocumentQaAgentRecipe().execute({"dataframe": df}, {"document_text": SOP}, {"hub_instruction": "q"})
    prompt = m.call_args.kwargs["user_prompt"]
    assert SOP in prompt and "page on-call for P1" in prompt


def test_doc_qa_question_falls_back_to_goal_not_customer_name():
    df = pd.DataFrame([{**ROW, "document": SOP}])
    with patch(LLM, return_value=_llm("ok")) as m:
        DocumentQaAgentRecipe().execute({"dataframe": df}, {}, {})
    assert m.call_args.kwargs["user_prompt"].endswith(f"Question: {GOAL}")


# ── Chatbot keeps incoming columns ─────────────────────────────────────────────────────
def test_chatbot_reply_keeps_incoming_columns():
    df = pd.DataFrame([{"message": "Refund?", "document": SOP, "chat_id": "42"}])
    with patch(LLM, return_value=_llm("Sure")):
        out = ChatbotEndpointRecipe().execute({"dataframe": df, "message": "Refund?"}, {}, {})["dataframe"]
    row = out.iloc[0]
    assert row["document"] == SOP and row["chat_id"] == "42" and row["assistant_reply"] == "Sure"


# ── Web agent: excluded domains ────────────────────────────────────────────────────────
def _resp(body):
    r = MagicMock()
    r.status_code = 200
    r.content = b"x"
    r.json.return_value = body
    return r


def test_excluded_domains_apply_to_preferred_and_fallback_search(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "k")
    hit = {"results": [{"url": "https://console.groq.com/docs/rate-limits", "title": "Rate limits", "content": "30 RPM"}]}
    with patch("httpx.post", side_effect=[_resp({"results": []}), _resp(hit)]) as post, patch(LLM, return_value=_llm("s")):
        web.WebBrowsingAgentRecipe().execute({"query": "Groq free tier rate limits"},
                                             {"preferred_domains": "docs.groq.com",
                                              "excluded_domains": "community.groq.com, https://reddit.com/r/x"})
    first, second = (c.kwargs["json"] for c in post.call_args_list)
    assert first["include_domains"] == ["docs.groq.com"]
    assert first["exclude_domains"] == second["exclude_domains"] == ["community.groq.com", "reddit.com"]
    assert "include_domains" not in second
