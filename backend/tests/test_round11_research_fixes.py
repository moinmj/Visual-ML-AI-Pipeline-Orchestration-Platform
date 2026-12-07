"""
Round 11: agents now see whole research summaries (not the first 600 characters), the
sources-only rule allows analysis and recommendations built on sourced facts, the Web agent's
summary is no longer silently cut at 700 tokens, and searches can prefer official domains.
"""
import json
import uuid
from unittest.mock import MagicMock, patch

import pandas as pd

from backend.app.engine.dag.graph import WorkflowEdge, WorkflowGraph, WorkflowNode
from backend.app.engine.execution.executor import DAGExecutor
from backend.app.recipes.agents import agent_routing as ar
from backend.app.recipes.agents import web_browsing_agent as web

LLM = "backend.app.recipes.agents.llm_client.call_live_llm"
PRICING = "| Plan | Cost |\n" + "| Free tier | no charge, 30 req/min |\n" * 60      # ~1,800 chars
FEATURES = "Key features: LPU inference stack; Batch API with 50% discount; built-in tools."


def _llm(content, truncated=False):
    return {"content": content, "execution_mode": "ONLINE_LIVE", "provider_used": "groq",
            "model_used": "fake", "fallback_reason": "None (Live Online LLM)", "truncated": truncated}


def _resp(body):
    r = MagicMock()
    r.status_code = 200
    r.content = b"x"
    r.json.return_value = body
    return r


# ── 1. Observation limits ───────────────────────────────────────────────────────────────
def test_long_result_is_seen_whole_up_to_item_limit():
    ctx = {"agent_observations": [{"node_id": "web", "observation": PRICING + FEATURES}]}
    assert FEATURES in ar.format_observations(ctx)
    huge = {"agent_observations": [{"node_id": "web", "observation": "x" * 10000}]}
    text = ar.format_observations(huge)
    assert "...[cut]" in text and len(text) < 3300


def test_observation_budget_setting():
    obs = [{"node_id": f"n{i}", "observation": "y" * 1500} for i in range(10)]
    small = ar.format_observations({"agent_observations": obs}, budget=ar.observation_budget({"observation_budget": 4000}))
    big = ar.format_observations({"agent_observations": obs}, budget=ar.observation_budget({}))
    assert small.count('"node_id"') < big.count('"node_id"')
    assert ar.observation_budget({"observation_budget": 10}) == 1000
    assert ar.observation_budget({"observation_budget": "bad"}) == ar.OBS_BUDGET


def test_hub_sees_features_after_a_long_pricing_table():
    nodes = [
        WorkflowNode(id="ingest", recipe_id="manual_data_entry", config={"data": [{"goal": "Groq briefing"}]}),
        WorkflowNode(id="hub", recipe_id="multi_agent_orchestrator", config={"max_iterations": 4}),
        WorkflowNode(id="web", recipe_id="web_browsing_agent", config={}),
        WorkflowNode(id="writer", recipe_id="llm_agent", config={}),
        WorkflowNode(id="end", recipe_id="workflow_end", config={}),
    ]
    edges = [WorkflowEdge(source="ingest", target="hub"),
             WorkflowEdge(source="hub", target="web"), WorkflowEdge(source="web", target="hub"),
             WorkflowEdge(source="hub", target="writer"), WorkflowEdge(source="writer", target="hub"),
             WorkflowEdge(source="hub", target="end")]
    hub_prompts = []

    def fake(system_prompt="", user_prompt="", **kw):
        if "Multi-Agent Supervisor" in system_prompt:
            hub_prompts.append(user_prompt)
            if len(hub_prompts) == 1:
                return _llm(json.dumps({"plan": [], "contributions": {}, "next_node_id": "web",
                                        "answer": "Fetch https://groq.example/pricing"}))
            return _llm(json.dumps({"plan": [], "contributions": {}, "next_node_id": "FINISH", "answer": "done"}))
        if "Web Research Agent" in system_prompt:
            return _llm(PRICING + FEATURES)
        return _llm("ok")

    page = MagicMock(status_code=200, text="<p>pricing page</p>")
    with patch(LLM, side_effect=fake), patch("httpx.get", return_value=page):
        res = DAGExecutor.execute_workflow(execution_id=f"t_{uuid.uuid4().hex[:6]}",
                                           workflow=WorkflowGraph(nodes=nodes, edges=edges))
    assert res.status == "SUCCESS", res.logs[-4:]
    assert "Batch API with 50% discount" in hub_prompts[1]


# ── 2. Sources-only rule allows analysis ───────────────────────────────────────────────
def test_sources_rule_allows_recommendations_but_not_new_facts():
    rule = ar.SOURCES_ONLY_RULE.lower()
    assert "never from your own memory" in rule
    assert "recommendations" in rule and "analysis is allowed" in rule
    assert "only for a fact the sources do not contain" in rule
    assert "recommendations" in ar.SOURCES_TAG.lower()
    # The tag is still stripped from instructions and ignored by the repeat guard.
    assert ar.hub_instruction({"hub_instruction": f"Do X\n{ar.SOURCES_TAG}"}) == "Do X"


# ── 3. Web summary: tokens, continue, truncated ────────────────────────────────────────
def test_web_summary_uses_2048_tokens_continues_and_reports_truncation():
    page = MagicMock(status_code=200, text="<p>" + "pricing " * 200 + "</p>")
    with patch("httpx.get", return_value=page), \
            patch(LLM, side_effect=[_llm("| Plan | GroqCloud", truncated=True), _llm(" tier |", truncated=True)]) as m:
        res = web.WebBrowsingAgentRecipe().execute({"url": "https://groq.example/pricing"}, {})
    assert m.call_count == 2 and m.call_args_list[0].kwargs["max_tokens"] == 2048
    row = res["dataframe"].iloc[0]
    assert bool(row["truncated"]) is True and row["research_summary"] == "| Plan | GroqCloud tier |"


def test_web_max_tokens_setting():
    page = MagicMock(status_code=200, text="<p>pricing</p>")
    with patch("httpx.get", return_value=page), patch(LLM, return_value=_llm("ok")) as m:
        res = web.WebBrowsingAgentRecipe().execute({"url": "https://groq.example/pricing"}, {"max_tokens": 4096})
    assert m.call_args.kwargs["max_tokens"] == 4096
    assert bool(res["dataframe"]["truncated"].iloc[0]) is False


# ── 4. Preferred domains ────────────────────────────────────────────────────────────────
def test_parse_domains():
    assert web.parse_domains("groq.com, https://console.groq.com/docs/models; GROQ.com") == ["groq.com", "console.groq.com"]
    assert web.parse_domains(["a.com", "b.com/x"]) == ["a.com", "b.com"]
    assert web.parse_domains("") == []


def test_preferred_domains_searched_first(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "k")
    official = {"results": [{"url": "https://console.groq.com/docs/models", "title": "Models", "content": "$0.075/M"}]}
    with patch("httpx.post", return_value=_resp(official)) as post, patch(LLM, return_value=_llm("s")):
        res = web.WebBrowsingAgentRecipe().execute({"query": "Groq pricing"},
                                                   {"preferred_domains": "groq.com, console.groq.com"})
    assert post.call_count == 1
    assert post.call_args.kwargs["json"]["include_domains"] == ["groq.com", "console.groq.com"]
    assert json.loads(res["dataframe"]["sources_visited"].iloc[0])[0]["url"].startswith("https://console.groq.com")


def test_preferred_domains_fall_back_to_open_web(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "k")
    blog = {"results": [{"url": "https://blog.example/groq", "title": "Blog", "content": "pricing"}]}
    with patch("httpx.post", side_effect=[_resp({"results": []}), _resp(blog)]) as post, patch(LLM, return_value=_llm("s")):
        res = web.WebBrowsingAgentRecipe().execute({"query": "Groq pricing"}, {"preferred_domains": "groq.com"})
    assert post.call_count == 2 and "include_domains" not in post.call_args_list[1].kwargs["json"]
    assert res["dataframe"]["content_source"].iloc[0] == "search"


def test_no_preferred_domains_is_one_open_search(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "k")
    blog = {"results": [{"url": "https://blog.example/groq", "title": "Blog", "content": "pricing"}]}
    with patch("httpx.post", return_value=_resp(blog)) as post, patch(LLM, return_value=_llm("s")):
        web.WebBrowsingAgentRecipe().execute({"query": "Groq pricing"}, {})
    assert post.call_count == 1 and "include_domains" not in post.call_args.kwargs["json"]


def test_excluded_domains_post_filtered(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "k")
    mixed = {"results": [
        {"url": "https://www.youtube.com/watch?v=123", "title": "YT", "content": "video"},
        {"url": "https://www.reddit.com/r/mfg/1", "title": "Reddit", "content": "thread"},
        {"url": "https://blog.example/listicle", "title": "Top 10", "content": "listicle"},
    ]}
    with patch("httpx.post", return_value=_resp(mixed)), patch(LLM, return_value=_llm("s")):
        res = web.WebBrowsingAgentRecipe().execute({"query": "best tools"}, {"excluded_domains": "youtube.com, reddit.com"})
    visited = [s["url"] for s in json.loads(res["dataframe"]["sources_visited"].iloc[0])]
    assert visited == ["https://blog.example/listicle"]


def test_llm_agent_retries_non_json_when_json_requested():
    import pandas as pd
    from backend.app.recipes.agents.llm_agent import LlmAgentRecipe
    prose = _llm("**Top Platforms**\n- Tool A\n- Tool B")
    valid = _llm('{"angle": "top tools", "listicle_count": "2"}')
    with patch("backend.app.recipes.agents.llm_client.call_llm_complete", side_effect=[prose, valid]) as m:
        res = LlmAgentRecipe().execute(
            {"dataframe": pd.DataFrame([{"research_summary": "## Summary\nTool A and Tool B"}])},
            {
                "task_column": "research_summary",
                "system_prompt": "Return ONLY a valid JSON object with keys angle and listicle_count.",
            },
            {},
        )
    assert m.call_count == 2
    assert json.loads(res["dataframe"]["agent_final_answer"].iloc[0])["listicle_count"] == "2"


def test_llm_client_json_mode_payloads(monkeypatch):
    from backend.app.recipes.agents.llm_client import call_live_llm
    monkeypatch.setenv("GEMINI_API_KEY", "gk")
    monkeypatch.setenv("GROQ_API_KEY", "qk")
    gem_resp = MagicMock(status_code=200)
    gem_resp.json.return_value = {"candidates": [{"content": {"parts": [{"text": '{"ok": true}'}]}, "finishReason": "STOP"}]}
    with patch("httpx.post", return_value=gem_resp) as post:
        res = call_live_llm("Return JSON", "hi", provider="gemini", json_mode=True)
    assert res["ok"] if "ok" in res else res["content"] == '{"ok": true}'
    assert post.call_args.kwargs["json"]["generationConfig"]["responseMimeType"] == "application/json"

    groq_resp = MagicMock(status_code=200)
    groq_resp.json.return_value = {"choices": [{"message": {"content": '{"ok": true}'}, "finish_reason": "stop"}]}
    with patch("httpx.post", return_value=groq_resp) as post:
        res2 = call_live_llm("Return JSON", "hi", provider="groq", json_mode=True)
    assert res2["content"] == '{"ok": true}'
    assert post.call_args.kwargs["json"]["response_format"] == {"type": "json_object"}


def test_chatbot_fallback_never_leaks_system_persona():
    from backend.app.recipes.agents.chatbot_endpoint import _generate_assistant_reply
    reply, _ = _generate_assistant_reply(
        "So the issue is that I am not feeling good",
        bot_name="Datarept",
        system_persona="Polite enterprise billing specialist. Check policy via Document Q&A Agent, then FINISH.",
    )
    assert "Polite enterprise billing specialist" not in reply
    assert "Document Q&A Agent" not in reply
    assert "pipeline intelligence core" not in reply
