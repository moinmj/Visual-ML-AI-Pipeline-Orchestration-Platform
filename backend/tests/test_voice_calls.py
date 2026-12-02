"""
Voice AI Agent: honest call results, call limits, and transcripts stored when each call ends.

Providers are faked (no real calls, no network). Payload shapes follow Bland's post-call webhook
and Vapi's end-of-call-report.
"""
import time
import uuid
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from httpx import ASGITransport, AsyncClient

import backend.app.recipes  # noqa: F401
from backend.app.core.config import settings
from backend.app.core.security import get_current_user, TokenData
from backend.app.core.tenant_context import set_current_tenant_id
from backend.app.recipes.agents.voice_ai_agent import VoiceAiAgentRecipe
from backend.app.voice import callbacks
from backend.app.voice.service import parse_bland, parse_vapi

ROLES = ["Tenant Admin", "Data Scientist", "ML Engineer"]
POST = "backend.app.recipes.agents.voice_ai_agent.httpx.post"


class ProviderSpy:
    """Stands in for httpx.post to Bland / Vapi: records each call request; `fail` lists numbers to reject."""

    def __init__(self, fail=()):
        self.requests = []
        self.fail = set(fail)

    def __call__(self, url, headers=None, json=None, timeout=None):
        self.requests.append({"url": url, "json": json})
        number = (json or {}).get("phone_number") or ((json or {}).get("customer") or {}).get("number")
        resp = MagicMock()
        if number in self.fail:
            resp.status_code, resp.text = 402, '{"message": "insufficient credits"}'
            return resp
        resp.status_code = 200
        cid = f"call_{len(self.requests)}"
        resp.json.return_value = {"call_id": cid, "id": cid, "status": "queued"}
        return resp


def _leads(*numbers):
    return {"dataframe": pd.DataFrame([{"phone": n, "name": f"Lead {i}"} for i, n in enumerate(numbers)])}


def _ctx():
    return {"workflow_id": "wf-1", "execution_id": "exec-1", "current_node_id": "voice"}


# ── the agent ─────────────────────────────────────────────────────────────────

def test_bland_call_is_queued_not_answered_and_asks_for_the_transcript():
    spy = ProviderSpy()
    with patch(POST, side_effect=spy):
        out = VoiceAiAgentRecipe().execute(_leads("+14155550101"), {"provider": "bland", "api_key": "k", "record_calls": True}, _ctx())
    row = out["dataframe"].iloc[0]
    assert row["call_status"] == "queued" and row["call_answered"] is None
    assert row["execution_mode"] == "ONLINE_LIVE" and row["transcript_status"] == "pending"
    body = spy.requests[0]["json"]
    assert body["webhook"].startswith("https://") and "/api/v1/voice/callback/" in body["webhook"]
    assert body["record"] is True and body["metadata"]["execution_id"] == "exec-1"
    claims = callbacks.read_callback_token(body["webhook"].rsplit("/", 1)[1])
    assert claims["w"] == "wf-1" and claims["e"] == "exec-1" and claims["p"] == "bland"


def test_vapi_gets_a_server_url_for_the_end_of_call_report():
    spy = ProviderSpy()
    with patch(POST, side_effect=spy):
        VoiceAiAgentRecipe().execute(_leads("+14155550102"), {"provider": "vapi", "api_key": "k", "phone_number_id": "pn"}, _ctx())
        VoiceAiAgentRecipe().execute(_leads("+14155550103"), {"provider": "vapi", "api_key": "k", "assistant_id": "asst"}, _ctx())
    transient, saved = spy.requests[0]["json"], spy.requests[1]["json"]
    assert transient["assistant"]["server"]["url"].startswith("https://")
    assert transient["assistant"]["serverMessages"] == ["end-of-call-report"]
    assert saved["assistantId"] == "asst" and saved["assistantOverrides"]["serverMessages"] == ["end-of-call-report"]


def test_max_calls_per_run_and_no_duplicate_numbers():
    spy = ProviderSpy()
    nums = ["+14155550111", "+14155550112", "+14155550111", "+14155550113", "+14155550114"]
    with patch(POST, side_effect=spy):
        out = VoiceAiAgentRecipe().execute(_leads(*nums), {"provider": "bland", "api_key": "k", "max_calls_per_run": 2}, _ctx())
    assert len(spy.requests) == 2
    assert out["dataframe"]["call_status"].tolist() == ["queued", "queued", "skipped_already_called", "skipped_limit", "skipped_limit"]
    assert out["summary"]["calls_placed"] == 2 and out["summary"]["calls_skipped"] == 3


def test_running_again_in_the_same_run_does_not_redial():
    """A hub in an agent loop routing back to the voice node must not call the same people again."""
    spy, ctx = ProviderSpy(), _ctx()
    with patch(POST, side_effect=spy):
        VoiceAiAgentRecipe().execute(_leads("+14155550121", "+14155550122"), {"provider": "bland", "api_key": "k"}, ctx)
        again = VoiceAiAgentRecipe().execute(_leads("+14155550121", "+14155550122"), {"provider": "bland", "api_key": "k"}, ctx)
    assert len(spy.requests) == 2
    assert set(again["dataframe"]["call_status"]) == {"skipped_already_called"}


def test_a_failed_call_fails_the_node_and_names_calls_already_placed():
    spy = ProviderSpy(fail={"+14155550132"})
    with patch(POST, side_effect=spy):
        with pytest.raises(RuntimeError) as err:
            VoiceAiAgentRecipe().execute(_leads("+14155550131", "+14155550132"), {"provider": "bland", "api_key": "k"}, _ctx())
    msg = str(err.value)
    assert "1 call(s) could not be placed" in msg and "+14155550132" in msg
    assert "1 call(s) WERE placed: call_1" in msg


def test_demo_mode_simulates_without_inventing_an_answer():
    out = VoiceAiAgentRecipe().execute(_leads("+14155550141", "+14155550142"), {"provider": "bland", "api_key": "", "demo_mode": True}, _ctx())
    df = out["dataframe"]
    assert set(df["call_status"]) == {"simulated"} and df["call_answered"].isna().all()
    assert all(s.startswith("[Simulated - no real call]") for s in df["call_summary"])
    sim = VoiceAiAgentRecipe().execute(_leads("+14155550143"), {"provider": "simulation"}, _ctx())
    assert sim["dataframe"].iloc[0]["call_status"] == "simulated"


def test_transcript_status_when_it_cannot_arrive(monkeypatch):
    spy = ProviderSpy()
    monkeypatch.setattr(settings, "BACKEND_PUBLIC_URL", "http://localhost:9368")
    with patch(POST, side_effect=spy):
        out = VoiceAiAgentRecipe().execute(_leads("+14155550151"), {"provider": "bland", "api_key": "k"}, _ctx())
    assert out["dataframe"].iloc[0]["transcript_status"] == "no_public_https_url"
    assert "webhook" not in spy.requests[0]["json"]
    monkeypatch.undo()
    with patch(POST, side_effect=spy):
        off = VoiceAiAgentRecipe().execute(_leads("+14155550152"), {"provider": "bland", "api_key": "k", "save_transcripts": False}, _ctx())
        retell = VoiceAiAgentRecipe().execute(_leads("+14155550153"), {"provider": "retell", "api_key": "k"}, _ctx())
    assert off["dataframe"].iloc[0]["transcript_status"] == "not_requested"
    assert retell["dataframe"].iloc[0]["transcript_status"] == "unsupported_provider"


# ── signed callback tokens ────────────────────────────────────────────────────

def test_callback_token_is_signed_and_expires(monkeypatch):
    tok = callbacks.make_callback_token(1, "wf", "ex", "n", "bland")
    assert callbacks.read_callback_token(tok)["t"] == 1
    body, sig = tok.rsplit(".", 1)
    forged_body = callbacks.make_callback_token(2, "wf", "ex", "n", "bland").rsplit(".", 1)[0]
    assert callbacks.read_callback_token(f"{forged_body}.{sig}") is None      # other tenant, old signature
    assert callbacks.read_callback_token("garbage") is None
    later = time.time() + callbacks.TOKEN_TTL_SECONDS + 60
    monkeypatch.setattr(callbacks.time, "time", lambda: later)
    assert callbacks.read_callback_token(tok) is None


# ── provider payloads ─────────────────────────────────────────────────────────

BLAND_DONE = {
    "call_id": "bl-1", "to": "+14155550161", "from": "+14155559999", "completed": True, "status": "completed",
    "answered_by": "human", "call_length": 1.5, "corrected_duration": "88",
    "concatenated_transcript": "assistant: Hi! \n user: Yes, budget is 50k.", "summary": "Qualified: 50k budget.",
    "recording_url": "https://rec.example/bl-1.mp3", "end_at": "2026-12-02T10:00:00Z",
}


def test_parse_bland():
    d = parse_bland(BLAND_DONE)
    assert d["answered"] == "yes" and d["duration_seconds"] == 88.0 and d["summary"].startswith("Qualified")
    assert parse_bland({**BLAND_DONE, "answered_by": "voicemail"})["answered"] == "no"
    assert parse_bland({**BLAND_DONE, "corrected_duration": None})["duration_seconds"] == 90.0   # 1.5 minutes
    assert parse_bland({"call_id": "x", "event_type": "call_started"}) is None


VAPI_REPORT = {"message": {
    "type": "end-of-call-report", "endedReason": "customer-ended-call",
    "call": {"id": "va-1", "customer": {"number": "+14155550171"}, "phoneNumber": {"number": "+14155558888"}},
    "artifact": {"transcript": "AI: Hello\nUser: I'm interested.", "recordingUrl": "https://rec.example/va-1.wav"},
    "analysis": {"summary": "Interested."}, "durationSeconds": 42.5,
}}


def test_parse_vapi():
    d = parse_vapi(VAPI_REPORT)
    assert (d["call_id"], d["answered"], d["duration_seconds"], d["summary"]) == ("va-1", "yes", 42.5, "Interested.")
    assert d["recording_url"] == "https://rec.example/va-1.wav"
    no = {"message": {**VAPI_REPORT["message"], "endedReason": "customer-did-not-answer", "artifact": {}}}
    assert parse_vapi(no)["answered"] == "no"
    assert parse_vapi({"message": {"type": "status-update", "call": {"id": "va-1"}}}) is None


# ── end to end: HTTP + database ───────────────────────────────────────────────

def _as(tenant_id):
    async def _user():
        set_current_tenant_id(tenant_id)
        return TokenData(f"user-t{tenant_id}", tenant_id, ROLES, ["*"])
    return _user


@pytest.fixture(autouse=True)
def _restore_override():
    from backend.app.main import app
    saved = app.dependency_overrides.get(get_current_user)
    yield
    if saved is not None:
        app.dependency_overrides[get_current_user] = saved
    else:
        app.dependency_overrides.pop(get_current_user, None)


@pytest.mark.asyncio
async def test_call_placed_by_a_workflow_lands_in_call_transcripts():
    from backend.app.main import app
    from backend.app.infrastructure.database.session import engine, init_db
    from backend.app.engine.dag.graph import WorkflowGraph, WorkflowNode, WorkflowEdge
    from backend.app.engine.execution.executor import DAGExecutor

    await engine.dispose()
    await init_db()
    set_current_tenant_id(1)
    call_id = f"bl-{uuid.uuid4().hex[:10]}"
    spy = ProviderSpy()

    def provider(url, headers=None, json=None, timeout=None):
        spy.requests.append({"url": url, "json": json})
        r = MagicMock()
        r.status_code = 200
        r.json.return_value = {"call_id": call_id, "status": "queued"}
        return r

    graph = WorkflowGraph(nodes=[
        WorkflowNode(id="leads", recipe_id="manual_data_entry", config={"data": [{"phone": "+14155550181", "name": "Ravi"}]}),
        WorkflowNode(id="voice", recipe_id="voice_ai_agent", config={"provider": "bland", "api_key": "k"}),
    ], edges=[WorkflowEdge(source="leads", target="voice")])
    with patch(POST, side_effect=provider):
        res = DAGExecutor.execute_workflow(execution_id="exec-voice-e2e", workflow=graph)
    assert res.status == "SUCCESS", [n.error_message for n in res.node_results if n.status == "FAILED"]
    hook = spy.requests[0]["json"]["webhook"]
    path = hook[len(settings.BACKEND_PUBLIC_URL.rstrip("/")):]

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        # forged token: rejected
        assert (await client.post("/api/v1/voice/callback/abc.def", json=BLAND_DONE)).status_code == 401
        # the call ends: Bland posts the report (and retries it once)
        payload = {**BLAND_DONE, "call_id": call_id, "to": "+14155550181"}
        r = await client.post(path, json=payload)
        assert r.status_code == 200 and r.json()["stored"] is True
        r2 = await client.post(path, json={**payload, "summary": "Qualified (final)."})
        assert r2.json()["stored"] is True

        app.dependency_overrides[get_current_user] = _as(1)
        listed = (await client.get("/api/v1/voice/calls", params={"execution_id": "exec-voice-e2e"})).json()
        assert [c["call_id"] for c in listed["data"]].count(call_id) == 1          # retry updated, not duplicated
        one = (await client.get(f"/api/v1/voice/calls/{call_id}")).json()
        assert one["transcript"].endswith("budget is 50k.") and one["answered"] == "yes"
        assert one["summary"] == "Qualified (final)." and one["node_id"] == "voice"
        assert one["duration_seconds"] == 88.0 and one["recording_url"].endswith("bl-1.mp3")

        # another tenant can't see it
        app.dependency_overrides[get_current_user] = _as(2)
        assert (await client.get(f"/api/v1/voice/calls/{call_id}")).status_code == 404

    # a Vapi message that is not the end-of-call report is acknowledged but not stored
    vtok = callbacks.make_callback_token(1, "wf", "ex", "voice", "vapi")
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        r = await client.post(f"/api/v1/voice/callback/{vtok}", json={"message": {"type": "status-update", "call": {"id": "v"}}})
    assert r.status_code == 200 and r.json()["stored"] is False