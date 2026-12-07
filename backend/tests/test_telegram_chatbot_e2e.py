"""
Two-way Telegram chatbot, end to end through the HTTP API and the database:

  customer message -> POST /api/v1/telegram/{id}/webhook -> workflow runs in the background
  (Telegram Trigger -> Chatbot hub <-> Document Q&A / Guardrail -> Telegram node)
  -> the grounded reply goes back to the SAME chat, both turns are saved, and the next
  message from that chat sees the earlier conversation.

Telegram (both directions) and the LLM are faked; nothing leaves the machine.
"""
import asyncio
import json
import uuid
from unittest.mock import patch

import pytest
from httpx import ASGITransport, AsyncClient

from backend.app.main import app
from backend.app.core.security import get_current_user, TokenData
from backend.app.core.tenant_context import set_current_tenant_id
from backend.app.infrastructure.database.session import engine, init_db
from backend.app.workflows import telegram_router as tr

ROLES = ["Tenant Admin", "Data Scientist", "ML Engineer"]
POLICY = "Refund Policy: Duplicate charges over $100 are Priority P1. Approve a full refund within 24 hours."
CUSTOMER_CHAT = str(500000000 + uuid.uuid4().int % 99999999)  # fresh chat per test run (the DB persists)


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


def _llm(content):
    return {"content": content, "execution_mode": "ONLINE_LIVE", "provider_used": "fake",
            "model_used": "fake", "fallback_reason": "", "truncated": False}


class World:
    """Fake LLM + fake Telegram, recording what the bot did."""

    def __init__(self):
        self.final_prompts = []
        self.sent = []          # sendMessage payloads from the Telegram node (urllib)
        self.api_calls = []     # (method, payload) from the endpoint itself (httpx)
        self._route = {}

    def llm(self, system_prompt="", user_prompt="", **kw):
        if "Connected Downstream Agents" in system_prompt:
            # per conversation turn: Q&A, then guardrail, then finish
            step = self._route.setdefault(user_prompt[:40], iter(["qa", "guard", "FINISH"]))
            return _llm(json.dumps({"next_node_id": next(step, "FINISH"), "answer": "What does the policy say?"}))
        if "Write the final reply" in system_prompt:
            self.final_prompts.append(user_prompt)
            return _llm(f"Reply #{len(self.final_prompts)}: full refund approved within 24 hours.")
        return _llm("Duplicate charges over $100: full refund within 24 hours.")

    def urlopen(self, req, timeout=None):
        self.sent.append(json.loads(req.data.decode("utf-8")))

        class _R:
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False
        return _R()

    async def telegram_api(self, token, method, payload, timeout=10.0):
        self.api_calls.append((method, payload))
        if method == "getMe":
            return {"ok": True, "result": {"username": "demo_bot"}}
        if method == "getWebhookInfo":
            return {"ok": True, "result": {"url": tr.webhook_url(self.wf_id), "pending_update_count": 0}}
        return {"ok": True, "result": True}


def _update(text, update_id, chat=CUSTOMER_CHAT):
    return {"update_id": update_id, "message": {
        "message_id": update_id, "date": 0, "text": text,
        "chat": {"id": int(chat), "type": "private"}, "from": {"id": int(chat), "first_name": "Asha"}}}


async def _drain():
    while tr._background:
        await asyncio.gather(*list(tr._background), return_exceptions=True)


async def _create_workflow(client, allowed=""):
    wf_id = str(uuid.uuid4())
    nodes = ["trigger", "bot", "qa", "guard", "tg"]
    recipes = ["telegram_trigger", "chatbot_endpoint", "document_qa_agent", "agent_guardrail", "telegram"]
    resp = await client.post("/api/v1/workflows/", json={
        "id": wf_id, "name": f"Telegram concierge {wf_id[:6]}",
        "nodes": [{"id": n, "recipe_id": r} for n, r in zip(nodes, recipes)],
        "edges": [{"source": "trigger", "target": "bot"},
                  {"source": "bot", "target": "qa"}, {"source": "qa", "target": "bot"},
                  {"source": "bot", "target": "guard"}, {"source": "guard", "target": "bot"},
                  {"source": "bot", "target": "tg"}],
        "node_configs": {
            "trigger": {"bot_token": "123456:TESTTOKEN", "extra_columns": {"document": POLICY},
                        "allowed_chat_ids": allowed, "history_turns": 10},
            "bot": {"max_iterations": 5},
            "qa": {}, "guard": {},
            "tg": {"bot_token": "123456:TESTTOKEN", "chat_id": "999999", "message_column": "assistant_reply"},
        },
    })
    assert resp.status_code in (200, 201), resp.text
    return wf_id


@pytest.mark.asyncio
async def test_customer_chats_with_the_bot_over_telegram():
    await engine.dispose()
    await init_db()
    app.dependency_overrides[get_current_user] = _as(1)
    world = World()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        wf_id = await _create_workflow(client)
        world.wf_id = wf_id
        hook = f"/api/v1/telegram/{wf_id}/webhook"
        good = {"X-Telegram-Bot-Api-Secret-Token": tr.webhook_secret(wf_id)}

        with patch("backend.app.recipes.agents.llm_client.call_live_llm", side_effect=world.llm), \
                patch("urllib.request.urlopen", side_effect=world.urlopen), \
                patch.object(tr, "_telegram", side_effect=world.telegram_api):
            # wrong or missing secret: rejected, nothing runs
            assert (await client.post(hook, json=_update("hi", 1))).status_code == 401
            assert (await client.post(hook, json=_update("hi", 1),
                                      headers={"X-Telegram-Bot-Api-Secret-Token": "nope"})).status_code == 401

            # 1st message
            r = await client.post(hook, json=_update("I was charged $499 twice! Refund?", 101), headers=good)
            assert r.status_code == 200 and r.json() == {"ok": True}
            await _drain()

            # duplicate delivery of the same update: ignored
            r = await client.post(hook, json=_update("I was charged $499 twice! Refund?", 101), headers=good)
            assert r.json().get("ignored") == "duplicate update"

            # 2nd message from the same chat
            await client.post(hook, json=_update("Thanks! When exactly will I see it?", 102), headers=good)
            await _drain()

    # the reply went back to the customer who wrote (not the node's fixed chat id), as plain text
    assert [m["chat_id"] for m in world.sent] == [CUSTOMER_CHAT, CUSTOMER_CHAT]
    assert world.sent[0]["text"].startswith("Reply #1") and world.sent[1]["text"].startswith("Reply #2")
    # "typing…" was shown for each message
    assert [m for m, _ in world.api_calls].count("sendChatAction") == 2
    # the policy (via the trigger's Extra Columns -> Q&A agent) grounded the reply
    assert "full refund within 24 hours" in world.final_prompts[0]
    # the 2nd turn saw the 1st turn's conversation
    assert "Conversation so far" not in world.final_prompts[0]
    assert "Customer: I was charged $499 twice! Refund?" in world.final_prompts[1]
    assert "Assistant: Reply #1" in world.final_prompts[1]

    # both turns of both messages are stored for this tenant and chat, in order
    from backend.app.conversations.service import load_history
    from backend.app.infrastructure.database.session import AsyncSessionLocal
    set_current_tenant_id(1)
    async with AsyncSessionLocal() as db:
        hist = await load_history(db, 1, f"tg_{CUSTOMER_CHAT}", limit=50)
    mine = [h for h in hist if h["content"].startswith(("I was charged", "Thanks!", "Reply #"))]
    assert [h["role"] for h in mine][-4:] == ["user", "assistant", "user", "assistant"]

    # the run is in the workflow's history like any other run
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        app.dependency_overrides[get_current_user] = _as(1)
        wf = (await client.get(f"/api/v1/workflows/{wf_id}")).json()
    assert (wf.get("last_execution") or {}).get("trigger_type") == "telegram"
    # another tenant cannot read this chat's history
    set_current_tenant_id(2)
    async with AsyncSessionLocal() as db:
        assert await load_history(db, 1, f"tg_{CUSTOMER_CHAT}", limit=50) == []


@pytest.mark.asyncio
async def test_chat_not_in_allowed_list_is_ignored():
    await engine.dispose()
    await init_db()
    app.dependency_overrides[get_current_user] = _as(1)
    world = World()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        wf_id = await _create_workflow(client, allowed="111,222")
        world.wf_id = wf_id
        with patch("backend.app.recipes.agents.llm_client.call_live_llm", side_effect=world.llm), \
                patch("urllib.request.urlopen", side_effect=world.urlopen), \
                patch.object(tr, "_telegram", side_effect=world.telegram_api):
            r = await client.post(f"/api/v1/telegram/{wf_id}/webhook", json=_update("hello", 7),
                                  headers={"X-Telegram-Bot-Api-Secret-Token": tr.webhook_secret(wf_id)})
            assert r.status_code == 200
            await _drain()
    assert world.sent == [] and world.final_prompts == []


@pytest.mark.asyncio
async def test_register_points_the_bot_at_this_workflow():
    await engine.dispose()
    await init_db()
    app.dependency_overrides[get_current_user] = _as(1)
    world = World()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        wf_id = await _create_workflow(client)
        world.wf_id = wf_id
        with patch.object(tr, "_telegram", side_effect=world.telegram_api):
            r = await client.post(f"/api/v1/telegram/{wf_id}/register")
            assert r.status_code == 200, r.text
            assert r.json()["bot"] == "@demo_bot"
            status = (await client.get(f"/api/v1/telegram/{wf_id}/status")).json()
            assert status["points_to_this_workflow"] is True
    method, payload = world.api_calls[0]
    assert method == "setWebhook"
    assert payload["url"].endswith(f"/api/v1/telegram/{wf_id}/webhook")
    assert payload["secret_token"] == tr.webhook_secret(wf_id)