"""
Round 10: no pretend data_lookup on ordinary wording ("target audience"), a visible provider
switch in fallback_reason, and cleaner plan / contributions from the orchestrator.
"""
import json
from unittest.mock import MagicMock, patch

import pandas as pd

from backend.app.recipes.agents import agent_routing as ar
from backend.app.recipes.agents import llm_client
from backend.app.recipes.agents.llm_agent import LlmAgentRecipe, _simulate_react_cycle
from backend.app.recipes.agents.multi_agent_orchestrator import MultiAgentOrchestratorRecipe

LLM = "backend.app.recipes.agents.llm_client.call_live_llm"
GOAL = ("Research Groq API pricing, key AI features, and target audience, then produce an executive "
        "briefing JSON with keys: competitor, pricing_summary, key_differentiators, recommended_action.")


def _llm(content):
    return {"content": content, "execution_mode": "ONLINE_LIVE", "provider_used": "groq",
            "model_used": "fake", "fallback_reason": "None (Live Online LLM)", "truncated": False}


# ── 2. data_lookup only on a real request for a real field ─────────────────────────────
def test_target_audience_is_not_a_lookup():
    row = {"goal": GOAL, "url": "https://groq.com/pricing", "audience": "VP of Product"}
    ans, trace, n_tools, _ = _simulate_react_cycle(GOAL, ["calculator", "data_lookup"], row, 5)
    assert n_tools == 0 and "data_lookup" not in trace


def test_lookup_still_works_for_a_real_field():
    row = {"region": "North America"}
    ans, trace, n_tools, _ = _simulate_react_cycle("Look up region for the target customer",
                                                   ["data_lookup"], row, 5)
    assert n_tools == 1 and "North America" in ans


def test_lookup_of_a_field_the_row_lacks_is_not_called():
    _, trace, n_tools, _ = _simulate_react_cycle("Find pricing details", ["data_lookup"], {"goal": "x"}, 5)
    assert n_tools == 0


def test_llm_agent_row_from_the_run_reports_no_tools():
    df = pd.DataFrame([{"goal": GOAL, "url": "https://groq.com/pricing", "audience": "VP of Product"}])
    with patch(LLM, return_value=_llm('{"competitor": "Groq"}')) as m:
        out = LlmAgentRecipe().execute({"dataframe": df}, {"task_column": "goal"}, {})["dataframe"]
    assert out["tools_called_count"].iloc[0] == 0
    assert "data_lookup" not in out["thought_process"].iloc[0]
    assert "Action 1: data_lookup" not in m.call_args.kwargs["user_prompt"]
    assert "(no local tool was run)" in m.call_args.kwargs["user_prompt"]


# ── 4. provider switch is visible ─────────────────────────────────────────────────────
def test_fallback_reason_names_the_provider_that_failed():
    groq = {"ok": False, "reason": "groq: HTTP 429 rate limit"}
    gem = {"ok": True, "content": "hi", "provider_used": "gemini", "model_used": "gemini-2.5-flash", "truncated": False}
    with patch.object(llm_client, "_call_groq", return_value=groq), \
            patch.object(llm_client, "_call_gemini", return_value=gem):
        res = llm_client.call_live_llm("sys", "user", provider="auto")
    assert res["provider_used"] == "gemini"
    assert res["fallback_reason"].startswith("Used gemini after:") and "429" in res["fallback_reason"]


def test_fallback_reason_unchanged_when_first_provider_answers():
    ok = {"ok": True, "content": "hi", "provider_used": "groq", "model_used": "m", "truncated": False}
    with patch.object(llm_client, "_call_groq", return_value=ok):
        res = llm_client.call_live_llm("sys", "user", provider="auto")
    assert res["fallback_reason"] == "None (Live Online LLM)"


# ── Cosmetic: plan tense, empty contributions ──────────────────────────────────────────
def test_empty_contributions_are_left_out():
    reply = json.dumps({"plan": ["Researcher: fetch"], "next_node_id": "web", "answer": "Fetch the pricing page",
                        "contributions": {"Researcher": {}, "Analyst": "", "Editor": "{}", "QA": "found 3 plans"}})
    ctx = {"available_agents": [{"node_id": "web"}, {"node_id": "writer"}],
           "agent_observations": [{"node_id": "ingest", "observation": "row"}]}
    with patch(LLM, return_value=_llm(reply)) as m:
        res = MultiAgentOrchestratorRecipe().execute({"dataframe": pd.DataFrame([{"goal": "g"}])}, {}, ctx)
    assert json.loads(res["dataframe"]["worker_contributions"].iloc[0]) == {"QA": "found 3 plans"}
    sys_prompt = m.call_args.kwargs["system_prompt"]
    assert "present tense" in sys_prompt and "never credit a role" in sys_prompt


def test_is_empty_value():
    for v in (None, "", " ", {}, [], "{}", "[]", "N/A", "pending", "None"):
        assert ar.is_empty_value(v), v
    for v in ("found it", {"a": 1}, [0], 0):
        assert not ar.is_empty_value(v), v
