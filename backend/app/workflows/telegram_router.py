"""
Two-way Telegram chatbot: a customer messages your bot, a saved workflow runs, the bot replies.

    Customer -> Telegram -> POST /api/v1/telegram/{workflow_id}/webhook   (this module, no login)
                              |  checks Telegram's secret header, answers 200 at once
                              v
                 background: load the chat's history -> run the workflow on the job pool
                              |  (Telegram Trigger -> Chatbot hub <-> workers -> Telegram node)
                              v
                 save the customer's message + the bot's reply as conversation history

Set up once per workflow with POST /api/v1/telegram/{workflow_id}/register (logged in).
The workflow needs a Telegram Trigger node (its Bot Token is used to register the webhook and
to show "typing…"); the Telegram node at the end replies to whoever wrote in.
"""
import asyncio
import hashlib
import hmac
import uuid
from collections import OrderedDict
from typing import Any, Dict, Optional, Set, Tuple

import httpx
from fastapi import APIRouter, Depends, Header, HTTPException, Request
from sqlalchemy.future import select

from backend.app.core.config import settings
from backend.app.core.crypto import decrypt_node_config_secrets
from backend.app.core.logging import logger
from backend.app.core.security import require_role
from backend.app.core.tenant_context import get_current_tenant_id, set_current_tenant_id, set_current_user_id
from backend.app.infrastructure.database.session import AsyncSessionLocal
from backend.app.workflows.models import Workflow

telegram_router = APIRouter(prefix="/telegram", tags=["Telegram Chatbot"])

TRIGGER_RECIPE = "telegram_trigger"
TELEGRAM_API = "https://api.telegram.org"
_MAX_TEXT = 4000            # longer incoming messages are cut
_SEEN_MAX = 5000            # remembered update ids (Telegram re-sends an update it thinks failed)

_seen_updates: "OrderedDict[Tuple[str, int], None]" = OrderedDict()
_chat_locks: Dict[Tuple[str, str], asyncio.Lock] = {}
_background: Set[asyncio.Task] = set()


def webhook_secret(workflow_id: str) -> str:
    """The secret Telegram must send in X-Telegram-Bot-Api-Secret-Token for this workflow.
    Derived from the server's SECRET_KEY, so nothing has to be stored."""
    return hmac.new(settings.SECRET_KEY.encode(), f"telegram-webhook:{workflow_id}".encode(), hashlib.sha256).hexdigest()


def _already_seen(workflow_id: str, update_id: Any) -> bool:
    if update_id is None:
        return False
    key = (workflow_id, int(update_id))
    if key in _seen_updates:
        return True
    _seen_updates[key] = None
    while len(_seen_updates) > _SEEN_MAX:
        _seen_updates.popitem(last=False)
    return False


def _trigger_node(graph) -> Optional[Any]:
    return next((n for n in graph.nodes if n.recipe_id == TRIGGER_RECIPE), None)


def _allowed(chat_id: str, cfg: Dict[str, Any]) -> bool:
    raw = str(cfg.get("allowed_chat_ids") or "").strip()
    if not raw:
        return True
    return chat_id in {c.strip() for c in raw.split(",") if c.strip()}


async def _telegram(bot_token: str, method: str, payload: Dict[str, Any], timeout: float = 10.0) -> Dict[str, Any]:
    async with httpx.AsyncClient(timeout=timeout) as client:
        resp = await client.post(f"{TELEGRAM_API}/bot{bot_token}/{method}", json=payload)
    try:
        return resp.json()
    except Exception:
        return {"ok": False, "description": f"HTTP {resp.status_code}"}


async def _load_workflow_graph(db, workflow_id: str, tenant_id: Optional[int], skip_tenant: bool):
    """The saved workflow as a runnable graph, with datasets, vault credentials and
    sub-workflows loaded (the same preparation a scheduled run gets)."""
    from backend.app.workflows.router import db_workflow_to_graph, preload_workflow_datasets
    from backend.app.workflows.sub_workflows import preload_sub_workflows

    stmt = select(Workflow).where(Workflow.id == workflow_id)
    if skip_tenant:
        stmt = stmt.execution_options(skip_tenant_filter=True)
    wf = (await db.execute(stmt)).scalar_one_or_none()
    if not wf or not wf.is_active or wf.deleted_at is not None:
        return None, None
    graph = db_workflow_to_graph(wf)
    await preload_workflow_datasets(workflow=graph, db=db, tenant_id=wf.tenant_id if skip_tenant else tenant_id)
    await preload_sub_workflows(graph, db=db, tenant_id=wf.tenant_id if skip_tenant else tenant_id, call_stack=[str(workflow_id)])
    return wf, graph


# ── Inbound: Telegram calls this ──────────────────────────────────────────────

@telegram_router.post("/{workflow_id}/webhook")
async def telegram_webhook(
    workflow_id: str,
    request: Request,
    x_telegram_bot_api_secret_token: Optional[str] = Header(default=None),
):
    """Receives one Telegram update. Answers immediately; the workflow runs in the background
    (Telegram re-sends updates that are not answered within a few seconds)."""
    if not x_telegram_bot_api_secret_token or not hmac.compare_digest(
        x_telegram_bot_api_secret_token, webhook_secret(workflow_id)
    ):
        raise HTTPException(status_code=401, detail="Invalid webhook secret.")
    try:
        update = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Body must be a Telegram update (JSON).")

    from backend.app.recipes.triggers.telegram_trigger import telegram_update_to_row

    row = telegram_update_to_row(update if isinstance(update, dict) else {})
    if row is None:
        return {"ok": True, "ignored": "no text message"}
    if _already_seen(workflow_id, update.get("update_id")):
        return {"ok": True, "ignored": "duplicate update"}

    task = asyncio.create_task(_handle_update(workflow_id, update, row))
    _background.add(task)
    task.add_done_callback(_background.discard)
    return {"ok": True}


async def _handle_update(workflow_id: str, update: Dict[str, Any], row: Dict[str, Any]) -> None:
    """Runs the workflow for one customer message, one message per chat at a time (in order)."""
    lock = _chat_locks.setdefault((workflow_id, row["chat_id"]), asyncio.Lock())
    async with lock:
        try:
            await _run_for_message(workflow_id, update, row)
        except Exception as ex:
            logger.error(f"Telegram chatbot: run for workflow '{workflow_id}' chat {row['chat_id']} failed: {ex}", exc_info=True)


async def _run_for_message(workflow_id: str, update: Dict[str, Any], row: Dict[str, Any]) -> None:
    from backend.app.conversations.service import append_turns, load_history
    from backend.app.engine.execution.job_manager import job_manager
    from backend.app.workflows.scheduler import persist_background_run

    async with AsyncSessionLocal() as db:
        set_current_tenant_id(None)
        wf, graph = await _load_workflow_graph(db, workflow_id, None, skip_tenant=True)
        if wf is None:
            logger.warning(f"Telegram chatbot: workflow '{workflow_id}' not found or inactive; message ignored.")
            return
        set_current_tenant_id(wf.tenant_id)
        set_current_user_id("telegram")

        trigger = _trigger_node(graph)
        if trigger is None:
            logger.warning(f"Telegram chatbot: workflow '{workflow_id}' has no Telegram Trigger node; message ignored.")
            return
        trigger_cfg = decrypt_node_config_secrets(dict(trigger.config or {}))
        if not _allowed(row["chat_id"], trigger_cfg):
            logger.info(f"Telegram chatbot: chat {row['chat_id']} is not in Allowed Chat IDs of workflow '{workflow_id}'.")
            return

        bot_token = str(trigger_cfg.get("bot_token") or "").strip()
        if bot_token:
            # Best effort: show "typing…" while the workflow runs.
            try:
                await _telegram(bot_token, "sendChatAction", {"chat_id": row["chat_id"], "action": "typing"}, timeout=5)
            except Exception:
                pass

        try:
            turns = max(0, min(50, int(trigger_cfg.get("history_turns", 10))))
        except (TypeError, ValueError):
            turns = 10
        history = await load_history(db, wf.tenant_id, row["session_id"], limit=turns)
        message = row["message"][:_MAX_TEXT]

        conversation: Dict[str, Any] = {}
        context = {
            "telegram_update": update,
            "telegram_chat_id": row["chat_id"],
            "chat_history": history,
            "conversation": conversation,   # the chatbot writes its final reply here
            "session_id": row["session_id"],
            "trigger_type": "telegram",
        }
        exec_id = f"tg_{uuid.uuid4().hex[:12]}"
        job_id = job_manager.submit_job(
            workflow=graph,
            context=context,
            trigger_type="telegram",
            trigger_id=row["chat_id"],
            include_node_outputs=False,
            workflow_id=workflow_id,
            job_id=exec_id,
            allow_parallel=True,     # one run per message; each chat is already locked on its own
        )
        future = job_manager.job_futures.get(job_id)
        if future is not None:
            await asyncio.wrap_future(future)

        job = job_manager.get_job(job_id) or {}
        result = job.get("result")
        reply = conversation.get("final_reply")
        await append_turns(
            db, wf.tenant_id, row["session_id"],
            [{"role": "user", "content": message}, {"role": "assistant", "content": reply or ""}],
            workflow_id=workflow_id, channel="telegram", execution_id=exec_id,
        )
        sends_itself = any(n.recipe_id == "telegram" for n in graph.nodes)
        if result is None or getattr(result, "status", "") == "FAILED":
            logger.error(f"Telegram chatbot: run {exec_id} of '{wf.name}' failed: {job.get('error') or 'see run log'}")
            if bot_token and not reply:
                await _telegram(bot_token, "sendMessage", {
                    "chat_id": row["chat_id"],
                    "text": "Sorry, something went wrong on our side. Please try again in a moment.",
                })
            if result is None:
                return
        elif reply and bot_token and not sends_itself:
            # No Telegram node in the workflow: deliver the chatbot's reply directly.
            await _telegram(bot_token, "sendMessage", {"chat_id": row["chat_id"], "text": reply[:4096]})
        await persist_background_run(
            db=db, wf=wf, workflow_id=workflow_id, graph=graph, result=result, job_id=job_id,
            run_label=f"Telegram message from {row.get('user_name') or row['chat_id']}",
            last_execution_extra={"trigger_type": "telegram", "chat_id": row["chat_id"]},
        )
        logger.info(f"Telegram chatbot: '{wf.name}' answered chat {row['chat_id']} ({result.status}).")


# ── Setup: called from the app by a logged-in user ────────────────────────────

_EDITORS = Depends(require_role("Tenant Admin", "Data Scientist", "ML Engineer"))


async def _bot_token_for(workflow_id: str) -> str:
    async with AsyncSessionLocal() as db:
        wf, graph = await _load_workflow_graph(db, workflow_id, get_current_tenant_id(), skip_tenant=False)
        if wf is None:
            raise HTTPException(status_code=404, detail="Workflow not found.")
        trigger = _trigger_node(graph)
        if trigger is None:
            raise HTTPException(status_code=400, detail="Add a Telegram Trigger node to this workflow and save it first.")
        token = str(decrypt_node_config_secrets(dict(trigger.config or {})).get("bot_token") or "").strip()
        if not token:
            raise HTTPException(status_code=400, detail="Set the Bot Token on the Telegram Trigger node (or pick a vault credential).")
        return token


def webhook_url(workflow_id: str) -> str:
    return f"{settings.BACKEND_PUBLIC_URL.rstrip('/')}{settings.API_V1_STR}/telegram/{workflow_id}/webhook"


@telegram_router.post("/{workflow_id}/register", dependencies=[_EDITORS])
async def register_telegram_webhook(workflow_id: str):
    """Points the bot's webhook at this workflow. Messages sent to the bot from now on run it."""
    token = await _bot_token_for(workflow_id)
    url = webhook_url(workflow_id)
    res = await _telegram(token, "setWebhook", {
        "url": url,
        "secret_token": webhook_secret(workflow_id),
        "allowed_updates": ["message", "edited_message"],
        "drop_pending_updates": True,
    })
    if not res.get("ok"):
        raise HTTPException(status_code=502, detail=f"Telegram refused the webhook: {res.get('description')}")
    me = await _telegram(token, "getMe", {})
    username = (me.get("result") or {}).get("username")
    return {"ok": True, "webhook_url": url, "bot": f"@{username}" if username else None,
            "message": "Webhook set. Message the bot on Telegram to start a conversation."}


@telegram_router.get("/{workflow_id}/status", dependencies=[_EDITORS])
async def telegram_webhook_status(workflow_id: str):
    """What Telegram reports for this bot: where it delivers messages, queued updates, last error."""
    token = await _bot_token_for(workflow_id)
    info = (await _telegram(token, "getWebhookInfo", {})).get("result") or {}
    return {
        "registered_url": info.get("url") or None,
        "points_to_this_workflow": info.get("url") == webhook_url(workflow_id),
        "pending_update_count": info.get("pending_update_count"),
        "last_error_message": info.get("last_error_message"),
        "last_error_date": info.get("last_error_date"),
    }


@telegram_router.delete("/{workflow_id}/register", dependencies=[_EDITORS])
async def unregister_telegram_webhook(workflow_id: str):
    """Stops delivering the bot's messages to this server."""
    token = await _bot_token_for(workflow_id)
    res = await _telegram(token, "deleteWebhook", {"drop_pending_updates": False})
    if not res.get("ok"):
        raise HTTPException(status_code=502, detail=f"Telegram error: {res.get('description')}")
    return {"ok": True}