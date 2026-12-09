"""
Two-way Microsoft Teams chatbot: someone writes to your bot in Teams, a saved workflow runs, the
bot answers. Same flow as the Telegram chatbot (telegram_router.py), two ways in:

  Azure Bot:         Teams -> POST /api/v1/teams/{workflow_id}/messages   (Bot Framework JWT checked)
                     answers 200 at once; shows "typing..."; the reply goes into the same chat
                     as a reply to the user's message (1-on-1, group chat or channel thread)
  Outgoing Webhook:  Teams -> POST /api/v1/teams/{workflow_id}/outgoing   (HMAC signature checked)
                     answers at once with the trigger's acknowledgement (Teams waits 5 seconds);
                     the answer is posted to the channel through the Reply Webhook URL

Then, in the background: load the conversation's history -> run the workflow on the job pool ->
deliver the reply -> save both turns as conversation history.

The reply is the chatbot's final reply (context["conversation"]["final_reply"]) or, when the
workflow ends in a Microsoft Teams node set to reply to the sender, that node's message
(context["conversation"]["teams_reply"]). Credentials stay in the trigger's settings and in
this module; recipes never see them.

GET /api/v1/teams/{workflow_id}/status (logged in) shows the URLs to paste into Azure / Teams.
"""
import asyncio
import json
import uuid
from collections import OrderedDict
from typing import Any, Dict, Optional, Set, Tuple

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from fastapi.responses import JSONResponse

from backend.app.core.config import settings
from backend.app.core.crypto import decrypt_node_config_secrets
from backend.app.core.logging import logger
from backend.app.core.security import require_role
from backend.app.core.tenant_context import get_current_tenant_id, set_current_tenant_id, set_current_user_id
from backend.app.infrastructure.database.session import AsyncSessionLocal
from backend.app.recipes.triggers.teams_trigger import (MODE_BOT, MODE_OUTGOING, allowed_user,
                                                        teams_activity_to_row)
from backend.app.workflows import teams_client as tc

teams_router = APIRouter(prefix="/teams", tags=["Microsoft Teams Chatbot"])

TRIGGER_RECIPE = "teams_trigger"
_MAX_TEXT = 4000
_SEEN_MAX = 5000
SORRY = "Sorry, something went wrong on our side. Please try again in a moment."

_seen: "OrderedDict[Tuple[str, str], None]" = OrderedDict()
_locks: Dict[Tuple[str, str], asyncio.Lock] = {}
_background: Set[asyncio.Task] = set()


def _already_seen(workflow_id: str, activity_id: str) -> bool:
    """Teams re-sends an activity it thinks failed."""
    if not activity_id:
        return False
    key = (workflow_id, activity_id)
    if key in _seen:
        return True
    _seen[key] = None
    while len(_seen) > _SEEN_MAX:
        _seen.popitem(last=False)
    return False


def _trigger_node(graph) -> Optional[Any]:
    return next((n for n in graph.nodes if n.recipe_id == TRIGGER_RECIPE), None)


def _mode(cfg: Dict[str, Any]) -> str:
    return str(cfg.get("connection_mode") or MODE_BOT)


async def _load(workflow_id: str):
    """(workflow, graph, decrypted trigger settings) for an inbound call, or HTTPException."""
    from backend.app.workflows.telegram_router import _load_workflow_graph
    async with AsyncSessionLocal() as db:
        set_current_tenant_id(None)
        wf, graph = await _load_workflow_graph(db, workflow_id, None, skip_tenant=True)
    if wf is None:
        raise HTTPException(status_code=404, detail="Workflow not found or inactive.")
    trigger = _trigger_node(graph)
    if trigger is None:
        raise HTTPException(status_code=404, detail="This workflow has no Microsoft Teams Trigger.")
    set_current_tenant_id(wf.tenant_id)
    return wf, graph, decrypt_node_config_secrets(dict(trigger.config or {}))


def _start(workflow_id: str, activity: Dict[str, Any], row: Dict[str, Any]) -> None:
    task = asyncio.create_task(_handle(workflow_id, activity, row))
    _background.add(task)
    task.add_done_callback(_background.discard)


# ── Inbound ─────────────────────────────────────────────────────────────────────────────
@teams_router.post("/{workflow_id}/messages")
async def teams_bot_messages(workflow_id: str, request: Request, authorization: Optional[str] = Header(default=None)):
    """Bot Framework calls this for every activity sent to the bot (Azure Bot > Messaging endpoint)."""
    try:
        activity = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Body must be a Bot Framework activity (JSON).")
    if not isinstance(activity, dict):
        raise HTTPException(status_code=400, detail="Body must be a Bot Framework activity (JSON).")
    wf, graph, cfg = await _load(workflow_id)
    if _mode(cfg) != MODE_BOT:
        raise HTTPException(status_code=409, detail="The Teams Trigger is set to Outgoing Webhook; use /outgoing.")
    try:
        await tc.verify_bot_token(authorization, str(cfg.get("app_id") or "").strip(), str(activity.get("serviceUrl") or ""))
    except tc.TeamsAuthError as e:
        logger.warning(f"Teams bot: refused a call for workflow '{workflow_id}': {e}")
        raise HTTPException(status_code=401, detail="Invalid Bot Framework token.")
    row = teams_activity_to_row(activity)
    if row is None:
        return {"ok": True, "ignored": "not a text message"}
    if _already_seen(workflow_id, row["activity_id"]):
        return {"ok": True, "ignored": "duplicate activity"}
    _start(workflow_id, activity, row)
    return {"ok": True}


@teams_router.post("/{workflow_id}/outgoing")
async def teams_outgoing_webhook(workflow_id: str, request: Request, authorization: Optional[str] = Header(default=None)):
    """A Teams Outgoing Webhook calls this when someone @mentions it in a channel."""
    body = await request.body()
    wf, graph, cfg = await _load(workflow_id)
    if _mode(cfg) != MODE_OUTGOING:
        raise HTTPException(status_code=409, detail="The Teams Trigger is set to Azure Bot; use /messages.")
    if not tc.verify_outgoing_hmac(str(cfg.get("outgoing_webhook_secret") or "").strip(), body, authorization):
        logger.warning(f"Teams outgoing webhook: bad signature for workflow '{workflow_id}'.")
        raise HTTPException(status_code=401, detail="Invalid HMAC signature.")
    try:
        activity = json.loads(body or b"{}")
    except Exception:
        raise HTTPException(status_code=400, detail="Body must be a Teams activity (JSON).")
    row = teams_activity_to_row(activity if isinstance(activity, dict) else {})
    if row is None:
        return JSONResponse({"type": "message", "text": "Please write your question after the @mention."})
    if _already_seen(workflow_id, row["activity_id"]):
        return JSONResponse({"type": "message", "text": ""})
    _start(workflow_id, activity, row)
    return JSONResponse({"type": "message", "text": str(cfg.get("ack_message") or "Got it - working on your answer...")})


# ── Background run ──────────────────────────────────────────────────────────────────────
async def _handle(workflow_id: str, activity: Dict[str, Any], row: Dict[str, Any]) -> None:
    """One message per conversation at a time, in order."""
    lock = _locks.setdefault((workflow_id, row["conversation_id"]), asyncio.Lock())
    async with lock:
        try:
            await _run_for_message(workflow_id, activity, row)
        except Exception as ex:
            logger.error(f"Teams chatbot: run for workflow '{workflow_id}' conversation "
                         f"{row['conversation_id']} failed: {ex}", exc_info=True)


async def _deliver(cfg: Dict[str, Any], activity: Dict[str, Any], row: Dict[str, Any], text: str) -> None:
    if _mode(cfg) == MODE_OUTGOING:
        who = row.get("user_name")
        await tc.post_to_channel(str(cfg.get("reply_webhook_url") or ""), text, title=f"Reply to {who}" if who else "")
        return
    token = await tc.bot_access_token(str(cfg.get("app_id") or "").strip(), str(cfg.get("app_password") or "").strip(),
                                      str(cfg.get("app_tenant_id") or "").strip())
    await tc.send_reply(activity, text, token)


async def _run_for_message(workflow_id: str, activity: Dict[str, Any], row: Dict[str, Any]) -> None:
    from backend.app.conversations.service import append_turns, load_history
    from backend.app.engine.execution.job_manager import job_manager
    from backend.app.workflows.scheduler import persist_background_run
    from backend.app.workflows.telegram_router import _load_workflow_graph

    async with AsyncSessionLocal() as db:
        set_current_tenant_id(None)
        wf, graph = await _load_workflow_graph(db, workflow_id, None, skip_tenant=True)
        if wf is None:
            logger.warning(f"Teams chatbot: workflow '{workflow_id}' not found or inactive; message ignored.")
            return
        set_current_tenant_id(wf.tenant_id)
        set_current_user_id("teams")
        trigger = _trigger_node(graph)
        if trigger is None:
            return
        cfg = decrypt_node_config_secrets(dict(trigger.config or {}))
        if not allowed_user(row, cfg):
            logger.info(f"Teams chatbot: {row.get('user_name') or row.get('user_id')} is not in Allowed Users of '{workflow_id}'.")
            return
        if _mode(cfg) == MODE_BOT:
            try:   # best effort: "typing..." while the workflow runs
                token = await tc.bot_access_token(str(cfg.get("app_id") or "").strip(),
                                                  str(cfg.get("app_password") or "").strip(),
                                                  str(cfg.get("app_tenant_id") or "").strip())
                await tc.send_typing(activity, token)
            except Exception as e:
                logger.debug(f"Teams chatbot: typing indicator not sent: {e}")
        try:
            turns = max(0, min(50, int(cfg.get("history_turns", 10))))
        except (TypeError, ValueError):
            turns = 10
        history = await load_history(db, wf.tenant_id, row["session_id"], limit=turns)
        message = row["message"][:_MAX_TEXT]

        conversation: Dict[str, Any] = {}
        context = {
            "teams_activity": activity,
            "teams_conversation": {"conversation_id": row["conversation_id"], "user_name": row.get("user_name"),
                                   "conversation_type": row.get("conversation_type"), "mode": _mode(cfg)},
            "chat_history": history,
            "conversation": conversation,      # the chatbot / Teams node writes the reply here
            "session_id": row["session_id"],
            "trigger_type": "teams",
        }
        exec_id = f"teams_{uuid.uuid4().hex[:12]}"
        job_id = job_manager.submit_job(workflow=graph, context=context, trigger_type="teams",
                                        trigger_id=row["conversation_id"][:120], include_node_outputs=False,
                                        workflow_id=workflow_id, job_id=exec_id,
                                        allow_parallel=True)   # one run per message; each conversation is locked on its own
        future = job_manager.job_futures.get(job_id)
        if future is not None:
            await asyncio.wrap_future(future)
        job = job_manager.get_job(job_id) or {}
        result = job.get("result")
        reply = conversation.get("teams_reply") or conversation.get("final_reply")
        await append_turns(db, wf.tenant_id, row["session_id"],
                           [{"role": "user", "content": message}, {"role": "assistant", "content": reply or ""}],
                           workflow_id=workflow_id, channel="teams", execution_id=exec_id)
        failed = result is None or getattr(result, "status", "") == "FAILED"
        if failed:
            logger.error(f"Teams chatbot: run {exec_id} of '{wf.name}' failed: {job.get('error') or 'see run log'}")
        text = reply if reply else (SORRY if failed else "")
        if text:
            try:
                await _deliver(cfg, activity, row, text)
            except Exception as e:
                logger.error(f"Teams chatbot: could not deliver the reply for run {exec_id}: {e}")
        else:
            logger.warning(f"Teams chatbot: run {exec_id} of '{wf.name}' produced no reply. Add a Chatbot Endpoint "
                           "hub, or a Microsoft Teams node set to reply to the sender.")
        if result is None:
            return
        await persist_background_run(
            db=db, wf=wf, workflow_id=workflow_id, graph=graph, result=result, job_id=job_id,
            run_label=f"Teams message from {row.get('user_name') or row['conversation_id'][:40]}",
            last_execution_extra={"trigger_type": "teams", "conversation_id": row["conversation_id"][:200]},
        )
        logger.info(f"Teams chatbot: '{wf.name}' answered {row.get('user_name') or 'a user'} ({result.status}).")


# ── Setup help (logged in) ──────────────────────────────────────────────────────────────
_EDITORS = Depends(require_role("Tenant Admin", "Data Scientist", "ML Engineer"))


def endpoint_url(workflow_id: str, kind: str) -> str:
    return f"{settings.BACKEND_PUBLIC_URL.rstrip('/')}{settings.API_V1_STR}/teams/{workflow_id}/{kind}"


@teams_router.get("/{workflow_id}/status", dependencies=[_EDITORS])
async def teams_status(workflow_id: str):
    """What to paste where, and what is still missing on the Teams Trigger."""
    from backend.app.workflows.telegram_router import _load_workflow_graph
    async with AsyncSessionLocal() as db:
        wf, graph = await _load_workflow_graph(db, workflow_id, get_current_tenant_id(), skip_tenant=False)
    if wf is None:
        raise HTTPException(status_code=404, detail="Workflow not found.")
    trigger = _trigger_node(graph)
    if trigger is None:
        raise HTTPException(status_code=400, detail="Add a Microsoft Teams Trigger to this workflow and save it first.")
    cfg = decrypt_node_config_secrets(dict(trigger.config or {}))
    mode = _mode(cfg)
    missing = []
    if mode == MODE_BOT:
        missing += [f for f in ("app_id", "app_password") if not str(cfg.get(f) or "").strip()]
        url, where = endpoint_url(workflow_id, "messages"), "Azure portal > your Azure Bot > Configuration > Messaging endpoint"
    else:
        missing += [f for f in ("outgoing_webhook_secret", "reply_webhook_url") if not str(cfg.get(f) or "").strip()]
        url, where = endpoint_url(workflow_id, "outgoing"), "Teams > the team > Manage team > Apps > Create an outgoing webhook > Callback URL"
    return {"workflow_id": workflow_id, "mode": mode, "endpoint_url": url, "paste_into": where,
            "missing_settings": missing, "ready": not missing and bool(wf.is_active)}
