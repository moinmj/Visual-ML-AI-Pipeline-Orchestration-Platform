"""
Round 9b: "Facts From Sources Only" setting on the hubs, and a Target JSON Schema the
current key/value editor can produce (flat key list, JSON text), with an empty default.
"""
import json
from unittest.mock import patch

import pandas as pd
import pytest

from backend.app.core.exceptions import ValidationException
from backend.app.recipes.agents import agent_routing as ar
from backend.app.recipes.agents import web_browsing_agent as web
from backend.app.recipes.agents.llm_agent import LlmAgentRecipe
from backend.app.recipes.agents.multi_agent_orchestrator import MultiAgentOrchestratorRecipe
from backend.app.recipes.agents.structured_output_enforcer import (
    StructuredOutputEnforcerRecipe, normalize_schema)

LLM = "backend.app.recipes.agents.llm_client.call_live_llm"


def _llm(content):
    return {"content": content, "execution_mode": "ONLINE_LIVE", "provider_used": "groq",
            "model_used": "fake", "fallback_reason": "None (Live Online LLM)", "truncated": False}


def _hub_ctx(**extra):
    return {"current_node_id": "hub",
            "available_agents": [{"node_id": "web", "recipe_id": "web_browsing_agent"},
                                 {"node_id": "writer", "recipe_id": "llm_agent"}],
            "agent_observations": [{"node_id": "ingest", "observation": "row"}], **extra}


# ── Target JSON Schema ──────────────────────────────────────────────────────────────────
def test_normalize_schema_forms():
    full = {"properties": {"a": {"type": "string"}}, "required": ["a"]}
    assert normalize_schema(full) == full
    assert normalize_schema(json.dumps(full)) == full
    assert normalize_schema(None) == {} and normalize_schema({}) == {} and normalize_schema("") == {}
    flat = normalize_schema({"competitor": "string", "score": "Number", "notes": ""})
    assert flat == {"properties": {"competitor": {"type": "string"}, "score": {"type": "number"},
                                   "notes": {"type": "string"}},
                    "required": ["competitor", "score", "notes"]}
    assert normalize_schema({"properties": {"a": {}}, "required": "a, b"})["required"] == ["a", "b"]


def test_normalize_schema_reports_stringified_objects():
    with pytest.raises(ValidationException, match=r"\[object Object\]"):
        normalize_schema({"competitor": "[object Object]"})
    with pytest.raises(ValidationException, match="saved as text"):
        normalize_schema({"properties": "[object Object]"})
    with pytest.raises(ValidationException, match="not valid JSON"):
        normalize_schema("{not json")


def test_enforcer_flat_key_list_checks_required_keys():
    cfg = {"source_column": "llm_output",
           "expected_schema": {k: "string" for k in ("competitor", "pricing_summary",
                                                      "key_differentiators", "recommended_action")}}
    full = {"competitor": "Groq", "pricing_summary": "x", "key_differentiators": ["a", "b"], "recommended_action": "y"}
    df = pd.DataFrame([{"llm_output": json.dumps(full)}, {"llm_output": json.dumps({"competitor": "Groq"})}])
    out = StructuredOutputEnforcerRecipe().execute({"input": df}, cfg)["dataframe"]
    assert [bool(v) for v in out["schema_valid"]] == [True, False]
    assert out["key_differentiators"].iloc[0] == "a; b"


def test_enforcer_default_schema_is_empty():
    prop = StructuredOutputEnforcerRecipe().get_schema()["properties"]["expected_schema"]
    assert prop["default"] == {}
    res = StructuredOutputEnforcerRecipe().execute({"input": pd.DataFrame([{"llm_output": '{"x": 1}'}])},
                                                   {"source_column": "llm_output"})
    assert res["dataframe"]["schema_valid"].iloc[0] is None


# ── Facts From Sources Only ─────────────────────────────────────────────────────────────
def test_orchestrator_sources_only_rule_in_prompt_and_sent_to_worker():
    reply = json.dumps({"plan": [], "contributions": {}, "answer": "Analyze Groq pricing", "next_node_id": "writer"})
    with patch(LLM, return_value=_llm(reply)) as m:
        res = MultiAgentOrchestratorRecipe().execute({"dataframe": pd.DataFrame([{"goal": "g"}])},
                                                     {"sources_only": True}, _hub_ctx())
    assert "SOURCES ONLY" in m.call_args.kwargs["system_prompt"]
    assert res["hub_instruction"].startswith("Analyze Groq pricing") and ar.SOURCES_TAG in res["hub_instruction"]
    with patch(LLM, return_value=_llm(reply)) as m:
        res = MultiAgentOrchestratorRecipe().execute({"dataframe": pd.DataFrame([{"goal": "g"}])}, {}, _hub_ctx())
    assert "SOURCES ONLY" not in m.call_args.kwargs["system_prompt"]
    assert res["hub_instruction"] == "Analyze Groq pricing"


def test_llm_agent_follows_rule_from_hub_without_tag_in_task():
    ctx = {"hub_instruction": f"Write the briefing JSON\n{ar.SOURCES_TAG}"}
    with patch(LLM, return_value=_llm('{"competitor": "Groq"}')) as m:
        LlmAgentRecipe().execute({"dataframe": pd.DataFrame([{"task": "row task"}])}, {}, ctx)
    kw = m.call_args.kwargs
    assert "SOURCES ONLY" in kw["system_prompt"]
    assert "Task: Write the briefing JSON\n" in kw["user_prompt"] and ar.SOURCES_TAG not in kw["user_prompt"]


def test_llm_agent_own_setting():
    with patch(LLM, return_value=_llm("ok")) as m:
        LlmAgentRecipe().execute({"dataframe": pd.DataFrame([{"task": "t"}])}, {"sources_only": True}, {})
    assert "SOURCES ONLY" in m.call_args.kwargs["system_prompt"]


def test_web_agent_query_has_no_sources_tag(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "k")
    seen = {}

    def fake_search(query, *a, **k):
        seen["q"] = query
        return {"ok": True, "results": [{"url": "https://g.example", "title": "t", "content": "c"}], "answer": "", "error": ""}

    monkeypatch.setattr(web, "_tavily_search", fake_search)
    ctx = {"hub_instruction": f"Groq API pricing per token\n{ar.SOURCES_TAG}"}
    with patch(LLM, return_value=_llm("summary")):
        web.WebBrowsingAgentRecipe().execute({"query": "row query"}, {}, ctx)
    assert seen["q"] == "Groq API pricing per token"


def test_repeat_guard_ignores_the_tag():
    ctx = {"current_node_id": "hub",
           "delegation_history": [{"hub": "hub", "target": "web", "instruction": f"Fetch X\n{ar.SOURCES_TAG}"}]}
    assert ar.is_repeat_delegation(ctx, "web", "Fetch X")
    assert ar.with_sources_rule("Fetch X", False) == "Fetch X"
    once = ar.with_sources_rule("Fetch X", True)
    assert ar.with_sources_rule(once, True) == once
