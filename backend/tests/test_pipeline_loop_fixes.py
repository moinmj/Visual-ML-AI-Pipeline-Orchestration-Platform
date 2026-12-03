"""
Round 8: fixes from the Groq competitor-briefing run
(orchestrator re-sent the Web agent to the same page until the loop cap, the exit got a
"please fetch" instruction instead of an answer, the LLM Agent's JSON was cut off).
"""
import json
import uuid
from collections import Counter
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from backend.app.core.exceptions import ValidationException
from backend.app.engine.dag.graph import WorkflowEdge, WorkflowGraph, WorkflowNode
from backend.app.engine.execution.executor import DAGExecutor
from backend.app.recipes.agents import agent_routing as ar
from backend.app.recipes.agents import llm_client
from backend.app.recipes.agents import web_browsing_agent as web
from backend.app.recipes.agents.llm_agent import LlmAgentRecipe
from backend.app.recipes.agents.structured_output_enforcer import StructuredOutputEnforcerRecipe

LLM = "backend.app.recipes.agents.llm_client.call_live_llm"
GOAL = ("Research Groq API pricing, key AI features, and target audience, then produce an executive "
        "briefing JSON with keys: competitor, pricing_summary, key_differentiators, recommended_action.")
SCHEMA = {"properties": {k: {"type": "string"} for k in
                         ("competitor", "pricing_summary", "key_differentiators", "recommended_action")},
          "required": ["competitor", "pricing_summary", "key_differentiators", "recommended_action"]}
BRIEFING = {"competitor": "Groq", "pricing_summary": "Per-token pricing per model",
            "key_differentiators": ["LPU inference", "low latency"], "recommended_action": "Benchmark latency"}
FETCH_ASK = "Please fetch https://groq.com/pricing and https://groq.com/features. Summarize pricing."


def _llm(content, truncated=False, provider="groq"):
    return {"content": content, "execution_mode": "ONLINE_LIVE", "provider_used": provider,
            "model_used": "fake", "fallback_reason": "None (Live Online LLM)", "truncated": truncated}


def _page(url, **kw):
    r = MagicMock()
    r.status_code = 200
    r.text = f"<html><body>Content of {url}. Groq LPU inference, pricing per million tokens.</body></html>"
    return r


def _pipeline(max_iter=6, enforcer_cfg=None):
    nodes = [
        WorkflowNode(id="ingest", recipe_id="manual_data_entry",
                     config={"data": [{"goal": GOAL, "url": "https://groq.com/pricing", "audience": "VP of Product"}]}),
        WorkflowNode(id="hub", recipe_id="multi_agent_orchestrator", config={"max_iterations": max_iter}),
        WorkflowNode(id="web", recipe_id="web_browsing_agent", config={}),
        WorkflowNode(id="writer", recipe_id="llm_agent", config={}),
        WorkflowNode(id="enforce", recipe_id="structured_output_enforcer",
                     config=enforcer_cfg or {"expected_schema": SCHEMA, "fail_on_schema_invalid": True}),
        WorkflowNode(id="end", recipe_id="workflow_end", config={}),
    ]
    edges = [WorkflowEdge(source="ingest", target="hub"),
             WorkflowEdge(source="hub", target="web"), WorkflowEdge(source="web", target="hub"),
             WorkflowEdge(source="hub", target="writer"), WorkflowEdge(source="writer", target="hub"),
             WorkflowEdge(source="hub", target="enforce"), WorkflowEdge(source="enforce", target="end")]
    return WorkflowGraph(nodes=nodes, edges=edges)


def _run(graph, fake):
    events = []
    with patch(LLM, side_effect=fake), patch("httpx.get", side_effect=_page) as get:
        res = DAGExecutor.execute_workflow(execution_id=f"t_{uuid.uuid4().hex[:6]}", workflow=graph,
                                           on_event=events.append)
    runs = Counter(e["node_id"] for e in events if e.get("type") == "node_finished")
    return res, runs, get


def _hub_reply(nxt, answer):
    return _llm(json.dumps({"plan": ["Researcher: fetch", "Editor: write"], "contributions": {},
                            "answer": answer, "next_node_id": nxt}))


# ── The run from the logs: web -> writer -> web (same ask) ... ────────────────────────────
def test_repeat_delegation_is_refused_and_hub_writes_final_answer():
    hub_script = iter([("web", FETCH_ASK), ("writer", "Write the briefing JSON"), ("web", FETCH_ASK)])

    def fake(system_prompt="", user_prompt="", **kw):
        if "Multi-Agent Supervisor" in system_prompt:
            if "FINAL TURN" in system_prompt:
                assert "Connected Downstream Agents" not in system_prompt
                return _llm(json.dumps({"plan": [], "contributions": {}, "answer": BRIEFING}))
            return _hub_reply(*next(hub_script))
        if "Web Research Agent" in system_prompt:
            return _llm("Groq sells LPU inference; pricing is per million tokens.")
        return _llm(json.dumps(BRIEFING))

    res, runs, get = _run(_pipeline(), fake)
    assert res.status == "SUCCESS", res.logs[-6:]
    hub_lines = [l for l in res.logs if l.startswith("🧭 `hub`")]
    assert "repeat_guard" in hub_lines[2] and "forced_final" in hub_lines[3], hub_lines
    # web once, writer once, hub 3 decisions + 1 final turn; exit steps once.
    assert (runs["web"], runs["writer"], runs["hub"], runs["enforce"], runs["end"]) == (1, 1, 4, 1, 1), dict(runs)
    # The Web agent fetched the pages the hub asked for, not only the row's URL.
    assert {c.args[0] for c in get.call_args_list} == {"https://groq.com/pricing", "https://groq.com/features"}
    out = res.step_snapshots["enforce"]["preview_rows"][0]
    assert out["competitor"] == "Groq" and out["is_valid_json"] is True and out["schema_valid"] is True
    assert out["synthesized_response"].startswith("{") and "Please fetch" not in out["synthesized_response"]


def test_loop_cap_gives_the_hub_a_final_turn_before_exit_steps():
    n = iter(range(100))

    def fake(system_prompt="", user_prompt="", **kw):
        if "Multi-Agent Supervisor" in system_prompt:
            if "FINAL TURN" in system_prompt:
                return _llm(json.dumps({"plan": [], "contributions": {}, "answer": BRIEFING}))
            return _hub_reply("web", f"Fetch https://groq.com/page{next(n)}")  # always new: no repeat
        return _llm("page summary")

    res, runs, _ = _run(_pipeline(max_iter=3), fake)
    assert res.status == "SUCCESS", res.logs[-6:]
    assert any("Loop cap reached (3/3)" in l and "final turn" in l for l in res.logs)
    assert runs["hub"] == 4 and runs["enforce"] == 1
    assert res.step_snapshots["enforce"]["preview_rows"][0]["competitor"] == "Groq"


def test_invalid_briefing_stops_the_steps_after_the_enforcer():
    def fake(system_prompt="", user_prompt="", **kw):
        if "Multi-Agent Supervisor" in system_prompt:
            if "FINAL TURN" in system_prompt or "Connected Downstream Agents" not in system_prompt:
                return _llm(json.dumps({"plan": [], "contributions": {}, "answer": "Sorry, no data."}))
            return _hub_reply("FINISH", "Sorry, no data.")
        return _llm("x")

    res, runs, _ = _run(_pipeline(), fake)
    assert res.status != "SUCCESS"
    assert runs["end"] == 0


# ── Repeat guard helpers ─────────────────────────────────────────────────────────────────
def test_is_repeat_delegation_matches_same_hub_target_and_text():
    ctx = {"current_node_id": "hub",
           "delegation_history": [{"hub": "hub", "target": "web", "instruction": "Fetch  X\n now"},
                                  {"hub": "other", "target": "web", "instruction": "Fetch Y"}]}
    assert ar.is_repeat_delegation(ctx, "web", "fetch x now")
    assert not ar.is_repeat_delegation(ctx, "web", "Fetch Y")        # sent by another hub
    assert not ar.is_repeat_delegation(ctx, "writer", "Fetch X now")
    assert not ar.is_repeat_delegation(ctx, "FINISH", "Fetch X now")


def test_final_turn_disables_routing():
    ctx = {"available_agents": [{"node_id": "a"}, {"node_id": "b"}], "force_finish": True}
    assert not ar.can_route(ctx)
    assert "FINAL TURN" in ar.final_turn_note(ctx)
    assert ar.final_turn_note({}) == ""


# ── LLM continuation + LLM Agent ─────────────────────────────────────────────────────────
def test_cut_off_reply_is_continued_once_on_the_same_provider():
    replies = iter([_llm('{"competitor": "Groq", "pricing', truncated=True, provider="gemini"),
                    _llm('_summary": "per token"}')])
    with patch.object(llm_client, "call_live_llm", side_effect=lambda **kw: next(replies)) as m:
        res = llm_client.call_llm_complete("sys", "user", provider="auto", max_tokens=100)
    assert json.loads(res["content"]) == {"competitor": "Groq", "pricing_summary": "per token"}
    assert res["truncated"] is False and res["continuations"] == 1
    second = m.call_args_list[1].kwargs
    assert second["provider"] == "gemini" and "cut off" in second["user_prompt"]


def test_llm_agent_reports_truncation_and_shows_no_canned_trace():
    with patch(LLM, return_value=_llm('{"competitor": "Gro', truncated=True)) as m:
        out = LlmAgentRecipe().execute({"dataframe": pd.DataFrame([{"task": "Write the briefing JSON"}])}, {}, {})
    df = out["dataframe"]
    assert bool(df["truncated"].iloc[0]) is True
    assert m.call_count == 2                                         # first reply + one "continue"
    assert m.call_args_list[0].kwargs["max_tokens"] == 2048
    thought = df["thought_process"].iloc[0]
    assert "direct_reasoning" not in thought and "Synthesized logical breakdown" not in thought
    assert "still incomplete" in thought
    assert "direct_reasoning" not in m.call_args_list[0].kwargs["user_prompt"]
    assert df["tools_called_count"].iloc[0] == 0


def test_llm_agent_max_tokens_setting():
    with patch(LLM, return_value=_llm("ok")) as m:
        LlmAgentRecipe().execute({"dataframe": pd.DataFrame([{"task": "t"}])}, {"max_tokens": 4096}, {})
    assert m.call_args.kwargs["max_tokens"] == 4096
    assert LlmAgentRecipe().get_schema()["properties"]["max_tokens"]["default"] == 2048


# ── Web agent: links from the hub's instruction ─────────────────────────────────────────
def test_urls_in_text():
    text = "Fetch:\n1. https://groq.com/pricing\n2. https://groq.com/features, and (https://groq.com/blog)."
    assert web.urls_in_text(text) == ["https://groq.com/pricing", "https://groq.com/features", "https://groq.com/blog"]


def test_web_agent_fetches_hub_links_and_reports_partial_failures():
    def get(url, **kw):
        r = MagicMock()
        r.status_code = 404 if url.endswith("/blog") else 200
        r.text = f"<p>page {url}</p>"
        return r

    df = pd.DataFrame([{"goal": "g", "url": "https://groq.com/pricing"}])
    ctx = {"hub_instruction": "Fetch https://groq.com/features and https://groq.com/blog"}
    with patch("httpx.get", side_effect=get) as g, patch(LLM, return_value=_llm("summary")) as llm:
        res = web.WebBrowsingAgentRecipe().execute({"dataframe": df}, {}, ctx)
    assert [c.args[0] for c in g.call_args_list] == ["https://groq.com/features", "https://groq.com/blog"]
    row = res["dataframe"].iloc[0]
    assert row["fetch_status"] == "partial" and "404" in row["fetch_error"]
    assert "page https://groq.com/features" in llm.call_args.kwargs["user_prompt"]
    assert len(json.loads(row["sources_visited"])) == 2


def test_web_agent_max_pages():
    ctx = {"hub_instruction": " ".join(f"https://x.example/{i}" for i in range(6))}
    with patch("httpx.get", side_effect=_page) as g, patch(LLM, return_value=_llm("s")):
        web.WebBrowsingAgentRecipe().execute({"query": "q"}, {"max_pages": 2}, ctx)
    assert g.call_count == 2


# ── Enforcer: column choice + fail option ──────────────────────────────────────────────
def test_enforcer_picks_the_column_that_holds_json():
    df = pd.DataFrame([{"goal": GOAL, "synthesized_response": "Please fetch the following URLs: ...",
                        "agent_answer": "```json\n" + json.dumps(BRIEFING) + "\n```"}])
    res = StructuredOutputEnforcerRecipe().execute({"input": df}, {"expected_schema": SCHEMA})
    assert res["metrics"]["source_column_used"] == "agent_answer"
    assert res["dataframe"]["competitor"].iloc[0] == "Groq"


def test_enforcer_fail_when_schema_not_met():
    cfg = {"source_column": "llm_output", "expected_schema": SCHEMA, "fail_on_schema_invalid": True}
    with pytest.raises(ValidationException, match="1 of 1 row"):
        StructuredOutputEnforcerRecipe().execute({"input": pd.DataFrame([{"llm_output": '{"competitor": "Groq"}'}])}, cfg)
    ok = StructuredOutputEnforcerRecipe().execute({"input": pd.DataFrame([{"llm_output": json.dumps(BRIEFING)}])}, cfg)
    assert bool(ok["dataframe"]["schema_valid"].iloc[0])
