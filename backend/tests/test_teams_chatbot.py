"""
Two-way Microsoft Teams chatbot, through the HTTP API, the database and a real workflow run:

  Azure Bot:        POST /api/v1/teams/{id}/messages (Bot Framework token) -> workflow runs in the
                    background -> the reply goes into the SAME conversation as a reply to the user
  Outgoing Webhook: POST /api/v1/teams/{id}/outgoing (HMAC signature) -> instant acknowledgement ->
                    workflow runs -> the answer is posted through the Reply Webhook URL

Teams and the LLM are faked; nothing leaves the machine. Token and signature checks are tested
with real cryptography (a generated RSA key, a real HMAC).
"""
import asyncio
import base64
import hashlib
import hmac
import json
import time
import uuid
from unittest.mock import patch

import pandas as pd
import pytest
from httpx import ASGITransport, AsyncClient

from backend.app.core.security import TokenData, get_current_user
from backend.app.core.tenant_context import set_current_tenant_id
from backend.app.infrastructure.database.session import engine, init_db
from backend.app.main import app
from backend.app.recipes.integrations.ms_teams_notifier import MSTeamsNotifierRecipe
from backend.app.recipes.triggers.teams_trigger import (MODE_BOT, MODE_OUTGOING, TeamsTriggerRecipe, allowed_user,
                                                        clean_teams_text, teams_activity_to_row)
from backend.app.workflows import teams_client as tc
from backend.app.workflows import teams_router as tr

ROLES = ["Tenant Admin", "Data Scientist", "ML Engineer"]
POLICY = "Refund Policy: Duplicate charges over $100 are Priority P1. Approve a full refund within 24 hours."
APP_ID = "11111111-2222-3333-4444-555555555555"
HOOK_SECRET = base64.b64encode(b"teams-outgoing-webhook-test-key-32b").decode()
SERVICE_URL = "https://smba.trafficmanager.net/amer/"


def _as(tenant_id):
    async def _user():
        set_current_tenant_id(tenant_id)
        return TokenData(f"user-t{tenant_id}", tenant_id, ROLES, ["*"])
    return _user


@pytest.fixture(autouse=True)
def _restore_override():
    saved = app.dependency_overrides.get(get_current_user)
    yield
    if saved is not None:
        app.dependency_overrides[get_current_user] = saved
    else:
        app.dependency_overrides.pop(get_current_user, None)


def _activity(text, act_id, conv=None, name="Asha", conv_type="personal"):
    conv = conv or f"a:1{uuid.uuid4().hex[:10]}"
    return {"type": "message", "id": act_id, "text": text, "serviceUrl": SERVICE_URL, "channelId": "msteams",
            "from": {"id": "29:user", "name": name, "aadObjectId": "aad-asha"},
            "recipient": {"id": f"28:{APP_ID}", "name": "Concierge"},
            "conversation": {"id": conv, "conversationType": conv_type}}


# ── Parsing and the trigger node ───────────────────────────────────────────────────────
def test_activity_to_row_strips_mention_and_html():
    act = _activity("<at>Concierge</at> I was <b>charged</b> twice&nbsp;!<br>Invoice #8821", "m1", conv="19:abc@thread.tacv2;messageid=9",
                    conv_type="channel")
    act["channelData"] = {"team": {"id": "team-1"}, "channel": {"id": "19:abc"}}
    row = teams_activity_to_row(act)
    assert row["message"] == "I was charged twice !\nInvoice #8821"
    assert row["session_id"] == "teams_19:abc@thread.tacv2;messageid=9" and row["conversation_type"] == "channel"
    assert row["user_id"] == "aad-asha" and row["team_id"] == "team-1" and row["channel"] == "teams"
    assert teams_activity_to_row({"type": "conversationUpdate", "conversation": {"id": "x"}}) is None
    assert teams_activity_to_row(_activity("<at>Concierge</at>", "m2")) is None
    assert clean_teams_text("a &amp; b<p>c</p>") == "a & bc"


def test_trigger_node_outputs_the_message_or_the_test_message():
    act = _activity("Refund please", "m1", conv="a:conv1")
    out = TeamsTriggerRecipe().execute({}, {"extra_columns": {"document": POLICY}},
                                       {"teams_activity": act, "chat_history": [{"role": "user", "content": "x"}]})
    row = out["dataframe"].iloc[0]
    assert row["message"] == "Refund please" and row["conversation_id"] == "a:conv1" and row["document"] == POLICY
    assert out["summary"]["source"] == "teams" and out["summary"]["history_turns_loaded"] == 1
    test = TeamsTriggerRecipe().execute({}, {"test_message": "Hi there"}, {})
    assert test["dataframe"].iloc[0]["message"] == "Hi there" and test["summary"]["source"] == "test_message"
    assert TeamsTriggerRecipe().validate_config({"connection_mode": "Pigeon"}) != []


def test_allowed_users():
    row = {"user_id": "AAD-1", "user_name": "Asha Rao"}
    assert allowed_user(row, {}) and allowed_user(row, {"allowed_users": "aad-1, bob"})
    assert allowed_user(row, {"allowed_users": "asha rao"}) and not allowed_user(row, {"allowed_users": "bob"})


# ── Signature and token checks ─────────────────────────────────────────────────────────
def _sign(body: bytes, secret: str = HOOK_SECRET) -> str:
    return "HMAC " + base64.b64encode(hmac.new(base64.b64decode(secret), body, hashlib.sha256).digest()).decode()


def test_outgoing_webhook_hmac():
    body = b'{"type":"message"}'
    assert tc.verify_outgoing_hmac(HOOK_SECRET, body, _sign(body))
    assert not tc.verify_outgoing_hmac(HOOK_SECRET, body + b" ", _sign(body))
    assert not tc.verify_outgoing_hmac(HOOK_SECRET, body, None)
    assert not tc.verify_outgoing_hmac(HOOK_SECRET, body, "Bearer x")
    assert not tc.verify_outgoing_hmac("", body, _sign(body))


def _rsa():
    from cryptography.hazmat.primitives.asymmetric import rsa
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    nums = key.public_key().public_numbers()
    b64 = lambda i: base64.urlsafe_b64encode(i.to_bytes((i.bit_length() + 7) // 8, "big")).rstrip(b"=").decode()
    return key, {"kid": "k1", "kty": "RSA", "n": b64(nums.n), "e": b64(nums.e)}


def _jwt(key, claims, kid="k1"):
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import padding
    enc = lambda d: base64.urlsafe_b64encode(json.dumps(d).encode()).rstrip(b"=").decode()
    head, body = enc({"alg": "RS256", "kid": kid, "typ": "JWT"}), enc(claims)
    sig = key.sign(f"{head}.{body}".encode(), padding.PKCS1v15(), hashes.SHA256())
    return f"Bearer {head}.{body}.{base64.urlsafe_b64encode(sig).rstrip(b'=').decode()}"


def _claims(**over):
    now = time.time()
    return {"iss": tc.BOT_ISSUER, "aud": APP_ID, "exp": now + 3600, "nbf": now - 10, "serviceurl": SERVICE_URL, **over}


@pytest.mark.asyncio
async def test_bot_token_is_verified():
    key, jwk = _rsa()
    other, _ = _rsa()

    async def keys(force=False):
        return {"k1": jwk}
    with patch.object(tc, "_signing_keys", side_effect=keys) as fetch:
        assert (await tc.verify_bot_token(_jwt(key, _claims()), APP_ID, SERVICE_URL))["aud"] == APP_ID
        bad = [
            (_jwt(other, _claims()), "signature"),
            (_jwt(key, _claims(aud="someone-else")), "another bot"),
            (_jwt(key, _claims(iss="https://evil.example")), "not issued"),
            (_jwt(key, _claims(exp=time.time() - 3600)), "expired"),
            (_jwt(key, _claims(serviceurl="https://evil.example/")), "service URL"),
            (_jwt(key, _claims(), kid="unknown"), "signature"),
            ("Bearer not.a.jwt", "Malformed"),
            (None, "Missing"),
        ]
        for token, why in bad:
            with pytest.raises(tc.TeamsAuthError, match=why):
                await tc.verify_bot_token(token, APP_ID, SERVICE_URL)
        assert any(c.kwargs.get("force") for c in fetch.call_args_list)       # unknown kid: keys refetched once
    with pytest.raises(tc.TeamsAuthError, match="no Microsoft App ID"):
        await tc.verify_bot_token(_jwt(key, _claims()), "", SERVICE_URL)


def test_adaptive_card_reply_shape():
    msg = tc.adaptive_card_message("Answer", title="Reply to Asha")
    content = msg["attachments"][0]["content"]
    assert msg["type"] == "message" and content["type"] == "AdaptiveCard"
    assert [b["text"] for b in content["body"]] == ["Reply to Asha", "Answer"]


# ── Teams node ─────────────────────────────────────────────────────────────────────────
def test_teams_node_replies_to_the_sender_without_posting():
    ctx = {"teams_conversation": {"user_name": "Asha"}, "conversation": {}}
    df = pd.DataFrame([{"assistant_reply": "Refund approved."}])
    with patch("urllib.request.urlopen", side_effect=AssertionError("must not post to the channel")):
        out = MSTeamsNotifierRecipe().execute({"dataframe": df}, {"webhook_url": "https://x.webhook.office.com/a"}, ctx)
    assert ctx["conversation"]["teams_reply"] == "Refund approved."
    assert out["metrics"]["delivery_status"] == "REPLY_QUEUED" and out["dataframe"] is df
    ctx2 = {"teams_conversation": {}, "conversation": {}}
    MSTeamsNotifierRecipe().execute({"input": pd.DataFrame([{"answer": "A"}])}, {"message_column": "answer"}, ctx2)
    assert ctx2["conversation"]["teams_reply"] == "A"
    with pytest.raises(ValueError, match="not in the incoming data"):
        MSTeamsNotifierRecipe().execute({"dataframe": df}, {"message_column": "nope"}, {"teams_conversation": {}})


def test_teams_node_without_a_webhook_no_longer_claims_sent():
    out = MSTeamsNotifierRecipe().execute({}, {"credential_id": "cred-1", "message": "hi"}, {})
    assert out["output_summary"]["status"] == "FAILED" and "no webhook URL" in out["output_summary"]["message"]
    out = MSTeamsNotifierRecipe().execute({}, {"message": "hi"}, {})
    assert out["output_summary"]["status"] == "SIMULATED"


# ── End to end ─────────────────────────────────────────────────────────────────────────
def _llm(content):
    return {"content": content, "execution_mode": "ONLINE_LIVE", "provider_used": "fake",
            "model_used": "fake", "fallback_reason": "", "truncated": False}


class World:
    def __init__(self):
        self.final_prompts, self.replies, self.typing, self.channel_posts = [], [], [], []
        self._route = {}

    def llm(self, system_prompt="", user_prompt="", **kw):
        if "Connected Downstream Agents" in system_prompt:
            step = self._route.setdefault(user_prompt[:40], iter(["qa", "FINISH"]))
            return _llm(json.dumps({"next_node_id": next(step, "FINISH"), "answer": "What does the policy say?"}))
        if "Write the final reply" in system_prompt:
            self.final_prompts.append(user_prompt)
            return _llm(f"Reply #{len(self.final_prompts)}: full refund approved within 24 hours.")
        return _llm("Duplicate charges over $100: full refund within 24 hours.")

    async def token(self, app_id, password, tenant=""):
        assert app_id == APP_ID and password == "s3cret-value"
        return "bot-token"

    async def send_typing(self, activity, token):
        self.typing.append(activity["conversation"]["id"])

    async def send_reply(self, activity, text, token):
        self.replies.append((activity["conversation"]["id"], activity["id"], text))
        return {}

    async def post(self, url, text, title=""):
        self.channel_posts.append((url, title, text))


async def _drain():
    while tr._background:
        await asyncio.gather(*list(tr._background), return_exceptions=True)


async def _create(client, mode, with_teams_node=True, allowed="", teams_column="assistant_reply"):
    wf_id = str(uuid.uuid4())
    nodes = ["trigger", "bot", "qa"] + (["teams"] if with_teams_node else [])
    recipes = ["teams_trigger", "chatbot_endpoint", "document_qa_agent"] + (["ms_teams_notifier"] if with_teams_node else [])
    edges = [{"source": "trigger", "target": "bot"}, {"source": "bot", "target": "qa"}, {"source": "qa", "target": "bot"}]
    if with_teams_node:
        edges.append({"source": "bot", "target": "teams"})
    trig = {"connection_mode": mode, "extra_columns": {"document": POLICY}, "history_turns": 10, "allowed_users": allowed}
    if mode == MODE_BOT:
        trig.update(app_id=APP_ID, app_password="s3cret-value")
    else:
        trig.update(outgoing_webhook_secret=HOOK_SECRET, reply_webhook_url="https://acme.webhook.office.com/reply")
    resp = await client.post("/api/v1/workflows/", json={
        "id": wf_id, "name": f"Teams concierge {wf_id[:6]}",
        "nodes": [{"id": n, "recipe_id": r} for n, r in zip(nodes, recipes)], "edges": edges,
        "node_configs": {"trigger": trig, "bot": {"max_iterations": 4}, "qa": {},
                         **({"teams": {"message_column": teams_column, "message": "fixed text"}} if with_teams_node else {})},
    })
    assert resp.status_code in (200, 201), resp.text
    return wf_id


def _patches(world):
    return [patch("backend.app.recipes.agents.llm_client.call_live_llm", side_effect=world.llm),
            patch.object(tc, "bot_access_token", side_effect=world.token),
            patch.object(tc, "send_typing", side_effect=world.send_typing),
            patch.object(tc, "send_reply", side_effect=world.send_reply),
            patch.object(tc, "post_to_channel", side_effect=world.post),
            patch("urllib.request.urlopen", side_effect=AssertionError("the Teams node must not post a card"))]


async def _fresh():
    await engine.dispose()
    await init_db()
    app.dependency_overrides[get_current_user] = _as(1)


@pytest.mark.asyncio
async def test_user_chats_with_the_azure_bot():
    await _fresh()
    world = World()
    conv = f"a:1{uuid.uuid4().hex[:12]}"
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        wf_id = await _create(client, MODE_BOT)
        url = f"/api/v1/teams/{wf_id}/messages"
        ps = _patches(world)
        for p in ps:
            p.start()
        try:
            # no token: refused by the real check, nothing runs
            assert (await client.post(url, json=_activity("hi", "x0", conv))).status_code == 401
            # wrong endpoint for this mode
            assert (await client.post(f"/api/v1/teams/{wf_id}/outgoing", content=b"{}")).status_code == 409

            async def ok(*a, **k):
                return {}
            with patch.object(tc, "verify_bot_token", side_effect=ok):
                r = await client.post(url, json=_activity("I was charged $499 twice! Refund?", "m1", conv),
                                      headers={"Authorization": "Bearer t"})
                assert r.json() == {"ok": True}
                await _drain()
                dup = await client.post(url, json=_activity("I was charged $499 twice! Refund?", "m1", conv),
                                        headers={"Authorization": "Bearer t"})
                assert dup.json()["ignored"] == "duplicate activity"
                await client.post(url, json=_activity("Thanks! When exactly?", "m2", conv), headers={"Authorization": "Bearer t"})
                await _drain()
                skip = await client.post(url, json={"type": "conversationUpdate", "conversation": {"id": conv},
                                                    "serviceUrl": SERVICE_URL}, headers={"Authorization": "Bearer t"})
                assert skip.json()["ignored"] == "not a text message"
        finally:
            for p in ps:
                p.stop()

    # replies went into the same conversation, as replies to each message, from the Teams node
    assert [(c, a) for c, a, _ in world.replies] == [(conv, "m1"), (conv, "m2")]
    assert world.replies[0][2].startswith("Reply #1") and world.replies[1][2].startswith("Reply #2")
    assert world.typing == [conv, conv] and world.channel_posts == []
    # grounded on the trigger's Extra Columns, and the 2nd turn saw the 1st
    assert "full refund within 24 hours" in world.final_prompts[0]
    assert "Customer: I was charged $499 twice! Refund?" in world.final_prompts[1]

    from backend.app.conversations.service import load_history
    from backend.app.infrastructure.database.session import AsyncSessionLocal
    set_current_tenant_id(1)
    async with AsyncSessionLocal() as db:
        hist = await load_history(db, 1, f"teams_{conv}", limit=50)
    assert [h["role"] for h in hist][-4:] == ["user", "assistant", "user", "assistant"]
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        app.dependency_overrides[get_current_user] = _as(1)
        wf = (await client.get(f"/api/v1/workflows/{wf_id}")).json()
        status = (await client.get(f"/api/v1/teams/{wf_id}/status")).json()
    assert (wf.get("last_execution") or {}).get("trigger_type") == "teams"
    assert status["mode"] == MODE_BOT and status["endpoint_url"].endswith(f"/teams/{wf_id}/messages")
    assert status["missing_settings"] == [] and "Messaging endpoint" in status["paste_into"]


@pytest.mark.asyncio
async def test_channel_mention_through_an_outgoing_webhook():
    await _fresh()
    world = World()
    thread = f"19:{uuid.uuid4().hex[:8]}@thread.tacv2;messageid=1"
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        wf_id = await _create(client, MODE_OUTGOING, with_teams_node=False)
        url = f"/api/v1/teams/{wf_id}/outgoing"
        body = json.dumps(_activity("<at>Concierge</at> Refund for invoice #8821?", "c1", thread, conv_type="channel")).encode()
        ps = _patches(world)
        for p in ps:
            p.start()
        try:
            assert (await client.post(url, content=body, headers={"Authorization": "HMAC bad="})).status_code == 401
            assert (await client.post(f"/api/v1/teams/{wf_id}/messages", json={})).status_code == 409
            r = await client.post(url, content=body, headers={"Authorization": _sign(body)})
            assert r.json() == {"type": "message", "text": "Got it - working on your answer..."}
            await _drain()
            empty = json.dumps(_activity("<at>Concierge</at>", "c2", thread)).encode()
            r2 = await client.post(url, content=empty, headers={"Authorization": _sign(empty)})
            assert "after the @mention" in r2.json()["text"]
        finally:
            for p in ps:
                p.stop()
        status = (await client.get(f"/api/v1/teams/{wf_id}/status")).json()
    # no Teams node in this workflow: the chatbot's final reply is posted to the channel
    assert world.channel_posts == [("https://acme.webhook.office.com/reply", "Reply to Asha",
                                    "Reply #1: full refund approved within 24 hours.")]
    assert world.replies == [] and world.typing == []
    assert status["endpoint_url"].endswith("/outgoing") and status["ready"] is True


@pytest.mark.asyncio
async def test_user_not_allowed_is_ignored_and_status_lists_missing_settings():
    await _fresh()
    world = World()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        wf_id = await _create(client, MODE_BOT, allowed="someone-else")
        ps = _patches(world)
        for p in ps:
            p.start()
        try:
            async def ok(*a, **k):
                return {}
            with patch.object(tc, "verify_bot_token", side_effect=ok):
                await client.post(f"/api/v1/teams/{wf_id}/messages", json=_activity("hello", "z1"),
                                  headers={"Authorization": "Bearer t"})
                await _drain()
        finally:
            for p in ps:
                p.stop()
        assert world.replies == [] and world.final_prompts == []
        bare = str(uuid.uuid4())
        await client.post("/api/v1/workflows/", json={"id": bare, "name": "bare teams", "edges": [],
                                                      "nodes": [{"id": "t", "recipe_id": "teams_trigger"}],
                                                      "node_configs": {"t": {}}})
        status = (await client.get(f"/api/v1/teams/{bare}/status")).json()
    assert status["missing_settings"] == ["app_id", "app_password"] and status["ready"] is False


@pytest.mark.asyncio
async def test_teams_node_text_wins_over_the_chatbot_reply():
    await _fresh()
    world = World()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        wf_id = await _create(client, MODE_BOT, teams_column="document")
        ps = _patches(world)
        for p in ps:
            p.start()
        try:
            async def ok(*a, **k):
                return {}
            with patch.object(tc, "verify_bot_token", side_effect=ok):
                await client.post(f"/api/v1/teams/{wf_id}/messages", json=_activity("Policy?", "w1"),
                                  headers={"Authorization": "Bearer t"})
                await _drain()
        finally:
            for p in ps:
                p.stop()
    assert [text for _, _, text in world.replies] == [POLICY]


@pytest.mark.asyncio
async def test_failed_run_still_answers_politely():
    world = World()
    act = _activity("hi", "f1")
    row = teams_activity_to_row(act)
    cfg = {"connection_mode": MODE_OUTGOING, "reply_webhook_url": "https://acme.webhook.office.com/reply"}
    with patch.object(tc, "post_to_channel", side_effect=world.post):
        await tr._deliver(cfg, act, row, tr.SORRY)
    assert world.channel_posts[0][2] == tr.SORRY
    with pytest.raises(RuntimeError, match="https://"):
        await tc.post_to_channel("http://insecure", "x")
