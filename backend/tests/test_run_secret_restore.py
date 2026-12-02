"""
A secret saved in a workflow (e.g. the Telegram bot_token) must survive the browser round trip:
GET shows it as '••••••••', and whatever the browser sends back (the mask, an empty value, or no
key at all) must keep the stored secret on save and use it on every run.
"""
import io
import json
import urllib.error
import uuid
from types import SimpleNamespace
from unittest import mock

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker

import backend.app.infrastructure.database.tenant_guard  # noqa: F401  (registers the tenant filter)
from backend.app.core.crypto import (
    MASK_PLACEHOLDER,
    decrypt_node_config_secrets,
    is_encrypted_token,
    mask_node_config_secrets,
)
from backend.app.core.tenant_context import set_current_tenant_id
from backend.app.engine.dag.graph import WorkflowGraph, WorkflowNode
from backend.app.infrastructure.database.session import Base
from backend.app.recipes.integrations.telegram_notifier import TelegramRecipe
from backend.app.workflows.models import Workflow
from backend.app.workflows.router import (
    _find_workflow_id_by_name,
    restore_run_secrets,
    restore_stored_secrets,
    sanitize_vaulted_node_configs,
)

TOKEN = "123456789:AAH-real-telegram-token"


def _telegram_node(config):
    return {"id": "tg", "recipe_id": "telegram", "data": {"config": dict(config), "label": "Telegram"},
            "config": dict(config)}


def _save(config, existing=None):
    nodes, configs = sanitize_vaulted_node_configs([_telegram_node(config)], {"tg": dict(config)},
                                                   existing_wf=existing)
    return SimpleNamespace(nodes=nodes, node_configs=configs)


def _stored_token(wf):
    return wf.node_configs["tg"].get("bot_token"), wf.nodes[0]["config"].get("bot_token")


@pytest.mark.parametrize("sent_back", [
    {"bot_token": MASK_PLACEHOLDER},       # the mask from GET
    {"bot_token": ""},                     # cleared field
    {},                                    # key left out entirely (what the reported request did)
])
def test_saved_bot_token_survives_a_second_save(sent_back):
    first = _save({"chat_id": "1188747203", "bot_token": TOKEN})
    stored = _stored_token(first)
    assert all(is_encrypted_token(v) for v in stored)
    assert mask_node_config_secrets(first.node_configs["tg"])["bot_token"] == MASK_PLACEHOLDER

    second = _save({"chat_id": "1188747203", **sent_back}, existing=first)
    assert _stored_token(second) == stored
    assert decrypt_node_config_secrets(second.node_configs["tg"])["bot_token"] == TOKEN


def test_a_new_token_typed_by_the_user_replaces_the_old_one():
    first = _save({"chat_id": "1", "bot_token": TOKEN})
    second = _save({"chat_id": "1", "bot_token": "999:NEW"}, existing=first)
    assert decrypt_node_config_secrets(second.node_configs["tg"])["bot_token"] == "999:NEW"


def test_restore_keeps_normal_settings_from_the_request():
    restored = restore_stored_secrets({"chat_id": "2", "message": "new text"},
                                      {"chat_id": "1", "message": "old", "bot_token": "enc"})
    assert restored == {"chat_id": "2", "message": "new text", "bot_token": "enc"}


def test_run_uses_the_stored_token_when_the_browser_sends_none():
    saved = _save({"chat_id": "1188747203", "bot_token": TOKEN})
    graph = WorkflowGraph(nodes=[
        WorkflowNode(id="tg", recipe_id="telegram", config={"chat_id": "1188747203", "message": "hi"}),
        WorkflowNode(id="other", recipe_id="manual_data_entry", config={"data": "[]"}),
    ], edges=[])
    assert restore_run_secrets(graph, saved) == 1
    run_cfg = decrypt_node_config_secrets(graph.nodes[0].config)
    assert run_cfg["bot_token"] == TOKEN and run_cfg["message"] == "hi"


def test_run_restore_skips_vaulted_nodes_and_replaced_steps():
    saved = _save({"chat_id": "1", "bot_token": TOKEN})
    vaulted = WorkflowNode(id="tg", recipe_id="telegram", config={"credential_id": "c1"})
    replaced = WorkflowNode(id="tg", recipe_id="slack", config={})
    for node in (vaulted, replaced):
        graph = WorkflowGraph(nodes=[node], edges=[])
        assert restore_run_secrets(graph, saved) == 0
        assert "bot_token" not in graph.nodes[0].config


# ── Finding the saved workflow for a run named '<name> (Run #1)' ──────────

@pytest_asyncio.fixture
async def db():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)()
    set_current_tenant_id(1)
    yield session
    await session.close()
    await engine.dispose()
    set_current_tenant_id(None)


@pytest.mark.asyncio
async def test_run_label_in_the_name_still_finds_the_saved_workflow(db):
    wf = Workflow(id=str(uuid.uuid4()), name="Agentic Customer Support Concierge", is_active=True,
                  nodes=[], edges=[], node_configs={})
    db.add(wf)
    await db.commit()
    assert await _find_workflow_id_by_name(db, "Agentic Customer Support Concierge (Run #1)") == wf.id
    assert await _find_workflow_id_by_name(db, "Agentic Customer Support Concierge") == wf.id
    assert await _find_workflow_id_by_name(db, "Something else (Run #2)") is None
    set_current_tenant_id(2)
    assert await _find_workflow_id_by_name(db, "Agentic Customer Support Concierge (Run #1)") is None


# ── Telegram: a message that isn't valid Markdown is still delivered ──────

class _Ok:
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _parse_error(req):
    body = json.dumps({"ok": False, "description": "Bad Request: can't parse entities: Can't find end of "
                                                   "the entity starting at byte offset 19"}).encode()
    return urllib.error.HTTPError(req.full_url, 400, "Bad Request", {}, io.BytesIO(body))


def test_telegram_resends_as_plain_text_when_markdown_is_rejected():
    sent = []

    def fake_urlopen(req, timeout=10):
        payload = json.loads(req.data)
        sent.append(payload)
        if "parse_mode" in payload:
            raise _parse_error(req)
        return _Ok()

    with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
        out = TelegramRecipe().execute(
            inputs={}, config={"bot_token": TOKEN, "chat_id": "1", "parse_mode": "Markdown",
                               "message": "Support ticket cust_1042 resolved"})
    assert out["metrics"]["delivery_status"] == "SENT"
    assert sent[0]["parse_mode"] == "Markdown" and "parse_mode" not in sent[1]
    assert sent[1]["text"] == "Support ticket cust_1042 resolved"


def test_telegram_other_errors_fail_the_step_without_retrying():
    calls = []

    def fake_urlopen(req, timeout=10):
        calls.append(1)
        body = json.dumps({"description": "Unauthorized"}).encode()
        raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {}, io.BytesIO(body))

    with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
        with pytest.raises(RuntimeError, match=r"Telegram error \(401\): Unauthorized"):
            TelegramRecipe().execute(inputs={}, config={"bot_token": TOKEN, "chat_id": "1", "message": "hi"})
    assert len(calls) == 1


def test_telegram_without_a_token_fails_instead_of_pretending_to_send():
    with pytest.raises(ValueError, match="no bot token"):
        TelegramRecipe().execute(inputs={}, config={"chat_id": "1", "message": "hi"})
