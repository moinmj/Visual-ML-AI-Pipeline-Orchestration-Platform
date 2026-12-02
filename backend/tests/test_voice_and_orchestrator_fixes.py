"""
Fixes found in the first live Bland call's Data Preview:
  1. Bland's "success" (request accepted) is reported as call_status "queued"
  2. phone numbers are normalised to E.164 before dialling (and before the no-redial check)
  3. the node's prompt stays the call script; a hub's instruction is added as the task
  4. the Multi-Agent Orchestrator's plan and worker contributions come from the LLM;
     the fixed template is used only without an LLM, and plan_source says which
"""
import json
from unittest.mock import MagicMock, patch

import pandas as pd

import backend.app.recipes  # noqa: F401
from backend.app.recipes.agents.voice_ai_agent import VoiceAiAgentRecipe, normalise_phone
from backend.app.recipes.base.registry import recipe_registry

POST = "backend.app.recipes.agents.voice_ai_agent.httpx.post"
LLM = "backend.app.recipes.agents.llm_client.call_live_llm"


def _bland(spy):
    def post(url, headers=None, json=None, timeout=None):
        spy.append(json)
        r = MagicMock()
        r.status_code = 200
        r.json.return_value = {"status": "success", "call_id": f"c{len(spy)}"}   # Bland's real reply shape
        return r
    return post


def _ctx():
    return {"workflow_id": "wf", "execution_id": "ex", "current_node_id": "voice"}


def test_bland_accepted_call_reads_queued():
    spy = []
    with patch(POST, side_effect=_bland(spy)):
        out = VoiceAiAgentRecipe().execute({"dataframe": pd.DataFrame([{"phone": "+15016133988"}])},
                                           {"provider": "bland", "api_key": "k"}, _ctx())
    assert out["dataframe"].iloc[0]["call_status"] == "queued"


def test_normalise_phone():
    assert normalise_phone("+1(501)6133988") == "+15016133988"
    assert normalise_phone("+1 501-613-3988") == "+15016133988"
    assert normalise_phone("0044 20 7946 0000") == "+442079460000"
    assert normalise_phone("15016133988") == "+15016133988"
    assert normalise_phone(15016133988.0) == "+15016133988"
    assert normalise_phone("tel:+971501234567") == "+971501234567"
    assert normalise_phone("12345") == "" and normalise_phone(None) == "" and normalise_phone("call me") == ""
    assert normalise_phone(None, default="+15016133988") == "+15016133988"


def test_same_person_in_two_formats_is_called_once_and_bad_numbers_are_skipped():
    spy = []
    df = pd.DataFrame([{"phone": "+1(501)6133988"}, {"phone": "+1 501 613 3988"}, {"phone": "12345"}, {"phone": None}])
    with patch(POST, side_effect=_bland(spy)):
        out = VoiceAiAgentRecipe().execute({"dataframe": df}, {"provider": "bland", "api_key": "k"}, _ctx())
    assert [r["phone_number"] for r in spy] == ["+15016133988"]
    assert out["dataframe"]["call_status"].tolist() == ["queued", "skipped_already_called", "skipped_invalid_number", "skipped_no_number"]


def test_hub_instruction_is_added_to_the_script_not_replacing_it():
    spy = []
    ctx = {**_ctx(), "hub_instruction": "Qualify Sara for listing M-204 and book a viewing."}
    script = "You are Maya from Marina Homes. Say the call is recorded. Be brief."
    with patch(POST, side_effect=_bland(spy)):
        VoiceAiAgentRecipe().execute({"dataframe": pd.DataFrame([{"phone": "+15016133988"}])},
                                     {"provider": "bland", "api_key": "k", "system_prompt": script}, ctx)
    task = spy[0]["task"]
    assert task.startswith(script)
    assert task.endswith("Task for this call: Qualify Sara for listing M-204 and book a viewing.")


# ── Multi-Agent Orchestrator ──────────────────────────────────────────────────

def _llm(content):
    return {"content": content, "execution_mode": "ONLINE_LIVE" if content else "OFFLINE_FALLBACK",
            "provider_used": "fake", "model_used": "fake", "fallback_reason": "", "truncated": False}


def _run(content, config=None, context=None):
    rec = recipe_registry.get("multi_agent_orchestrator")
    df = pd.DataFrame([{"inquiry": "Looking for a 2BR apartment in Marina around $450k, ready to view this week."}])
    with patch(LLM, return_value=_llm(content)):
        return rec.execute({"dataframe": df}, {"task_column": "inquiry", "worker_roles": ["Researcher", "Analyst"], **(config or {})},
                           context or {})


def test_plan_and_contributions_come_from_the_llm():
    reply = json.dumps({
        "plan": ["Researcher: match listings under $450k in Marina", "Analyst: check viewing slots this week"],
        "contributions": {"Researcher": "M-204 2BR, $440k fits.", "Analyst": "Viewings Tue/Thu available."},
        "answer": "Offer M-204 ($440k) with a Tue or Thu viewing.",
    })
    out = _run(f"```json\n{reply}\n```")
    row = out["dataframe"].iloc[0]
    assert row["plan_source"] == "llm"
    assert row["supervisor_plan"] == "Researcher: match listings under $450k in Marina -> Analyst: check viewing slots this week"
    assert json.loads(row["worker_contributions"])["Researcher"] == "M-204 2BR, $440k fits."
    assert row["final_synthesis"] == "Offer M-204 ($440k) with a Tue or Thu viewing."


def test_without_llm_the_template_is_labelled_and_not_cut_mid_word():
    row = _run(None)["dataframe"].iloc[0]
    assert row["plan_source"] == "template"
    assert "'Looking for a 2BR apartment in Marina around $450k, ready…'" in row["supervisor_plan"]   # whole words + …
    assert "Marina around '" not in row["supervisor_plan"]          # the old 45-character cut


def test_prose_reply_has_no_invented_team_output():
    row = _run("Offer listing M-204; it fits the budget.")["dataframe"].iloc[0]
    assert row["plan_source"] == "llm_unstructured"
    assert row["supervisor_plan"] == "" and json.loads(row["worker_contributions"]) == {}
    assert row["final_synthesis"] == "Offer listing M-204; it fits the budget."


def test_routing_hub_gets_plan_and_route_from_one_reply():
    ctx = {"available_agents": [{"node_id": "voice", "recipe_id": "voice_ai_agent"}, {"node_id": "qa", "recipe_id": "document_qa_agent"}],
           "agent_observations": [], "current_node_id": "hub"}
    reply = json.dumps({"next_node_id": "voice", "answer": "Call Sara about M-204.",
                        "plan": ["Researcher: find listing"], "contributions": {"Researcher": "M-204"}})
    out = _run(reply, context=ctx)
    assert out["next_node_id"] == "voice" and out["hub_instruction"] == "Call Sara about M-204."
    assert out["dataframe"].iloc[0]["plan_source"] == "llm"