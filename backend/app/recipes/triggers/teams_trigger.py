"""
Microsoft Teams Trigger: starts a workflow when someone writes to your bot in Teams.

Two ways to connect (Connection Mode):
  Azure Bot          1-on-1 chats, group chats and channels. Teams (Bot Framework) calls
                     POST /api/v1/teams/{workflow_id}/messages; the reply goes back into the same
                     conversation, as a reply to the user's message. Needs an Azure Bot
                     (Microsoft App ID + client secret).
  Outgoing Webhook   No Azure needed: a team owner adds an Outgoing Webhook to a team, and people
                     @mention it in a channel. Teams calls POST /api/v1/teams/{workflow_id}/outgoing,
                     signed with the webhook's security token. Teams only waits 5 seconds, so a
                     short "working on it" note is returned at once and the answer is posted to
                     the channel through the Reply Webhook URL (an Incoming Webhook or a
                     Workflows "post to a channel" URL).

See workflows/teams_router.py. On the canvas (no incoming message) the node emits its Test
Message instead, so the rest of the workflow can be tried.
"""
import html
import re
from typing import Any, Dict, List, Optional

import pandas as pd

from backend.app.recipes.base.recipe import BaseRecipe

MODE_BOT = "Azure Bot"
MODE_OUTGOING = "Outgoing Webhook"
MODES = [MODE_BOT, MODE_OUTGOING]

_MENTION_RE = re.compile(r"<at>.*?</at>", re.IGNORECASE | re.DOTALL)
_TAG_RE = re.compile(r"<[^>]+>")


def clean_teams_text(text: Any) -> str:
    """Message text without the bot's @mention and Teams' HTML."""
    t = _MENTION_RE.sub(" ", str(text or ""))
    t = re.sub(r"<br\s*/?>|</p>|</div>", "\n", t, flags=re.IGNORECASE)
    t = html.unescape(_TAG_RE.sub("", t)).replace("\xa0", " ")
    return re.sub(r"[ \t]+", " ", re.sub(r"\n{3,}", "\n\n", t)).strip()


def teams_activity_to_row(activity: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The fields a chatbot needs from a Teams activity, or None when it is not a text message."""
    a = activity or {}
    if str(a.get("type") or "").lower() != "message":
        return None
    text = clean_teams_text(a.get("text"))
    conv = a.get("conversation") or {}
    conv_id = str(conv.get("id") or "").strip()
    if not text or not conv_id:
        return None
    sender = a.get("from") or {}
    channel_data = a.get("channelData") or {}
    return {
        "conversation_id": conv_id,
        "session_id": f"teams_{conv_id}"[:200],
        "message": text,
        "user_name": str(sender.get("name") or ""),
        "user_id": str(sender.get("aadObjectId") or sender.get("id") or ""),
        "activity_id": str(a.get("id") or ""),
        "conversation_type": str(conv.get("conversationType") or ("channel" if channel_data.get("channel") else "personal")),
        "team_id": str((channel_data.get("team") or {}).get("id") or ""),
        "channel": "teams",
    }


def allowed_user(row: Dict[str, Any], cfg: Dict[str, Any]) -> bool:
    """Allowed Users: Azure AD object ids or display names, comma-separated. Empty = everyone."""
    allowed = {x.strip().lower() for x in str(cfg.get("allowed_users") or "").split(",") if x.strip()}
    return not allowed or row.get("user_id", "").lower() in allowed or row.get("user_name", "").lower() in allowed


class TeamsTriggerRecipe(BaseRecipe):
    recipe_id = "teams_trigger"
    name = "Microsoft Teams Trigger"
    version = "1.0.0"
    category = "triggers"
    description = ("Starts the workflow when someone messages your bot in Microsoft Teams (Azure Bot for 1-on-1 "
                   "and group chats, or an Outgoing Webhook for channel @mentions); outputs conversation_id, "
                   "session_id and message.")
    input_types = []
    output_types = ["dataframe"]
    inputs = []
    outputs = []

    def get_schema(self) -> Dict[str, Any]:
        bot = {"field": "connection_mode", "equals": MODE_BOT}
        hook = {"field": "connection_mode", "equals": MODE_OUTGOING}
        return {
            "type": "object",
            "sections": [
                {"id": "connection", "title": "Connection", "description": "How Teams reaches this workflow"},
                {"id": "chat", "title": "Conversation", "description": "Who may use the bot and what it remembers"},
                {"id": "test", "title": "Canvas Test", "description": "Used when you run the workflow from the canvas"},
            ],
            "properties": {
                "connection_mode": {
                    "type": "string", "title": "Connection Mode", "input_type": "dropdown", "section": "connection",
                    "enum": MODES, "default": MODE_BOT,
                    "description": "Azure Bot: 1-on-1 and group chats, replies in the same chat. Outgoing Webhook: "
                                   "channel @mentions without Azure; replies are posted to the channel.",
                },
                "app_id": {
                    "type": "string", "title": "Microsoft App ID", "input_type": "text", "section": "connection",
                    "default": "", "visible_when": bot,
                    "description": "The Azure Bot's Microsoft App ID (Azure portal > your bot > Configuration).",
                },
                "app_password": {
                    "type": "string", "title": "Client Secret", "input_type": "password", "section": "connection",
                    "default": "", "visible_when": bot,
                    "description": "A client secret of that app registration. Store it in the credential vault.",
                },
                "app_tenant_id": {
                    "type": "string", "title": "App Tenant ID (single-tenant bots)", "input_type": "text",
                    "section": "connection", "default": "", "visible_when": bot,
                    "description": "Your Microsoft Entra tenant id when the bot is Single Tenant. Empty for Multi Tenant bots.",
                },
                "outgoing_webhook_secret": {
                    "type": "string", "title": "Outgoing Webhook Security Token", "input_type": "password",
                    "section": "connection", "default": "", "visible_when": hook,
                    "description": "The security token Teams shows once when you create the Outgoing Webhook.",
                },
                "reply_webhook_url": {
                    "type": "string", "title": "Reply Webhook URL", "input_type": "password", "section": "connection",
                    "default": "", "visible_when": hook,
                    "description": "Incoming Webhook (or Workflows 'post to a channel when a webhook request is "
                                   "received') URL of the same channel; the answer is posted there.",
                },
                "ack_message": {
                    "type": "string", "title": "Instant Acknowledgement", "input_type": "text", "section": "connection",
                    "default": "Got it - working on your answer...", "visible_when": hook,
                    "description": "Shown at once under the @mention (Teams waits only 5 seconds for an answer).",
                },
                "allowed_users": {
                    "type": "string", "title": "Allowed Users", "section": "chat", "default": "",
                    "description": "Comma-separated Azure AD object ids or display names allowed to use the bot. Empty = anyone.",
                },
                "history_turns": {
                    "type": "integer", "title": "Remembered Turns", "section": "chat", "default": 10,
                    "minimum": 0, "maximum": 50,
                    "description": "How many earlier messages of this conversation are given to the chatbot.",
                },
                "extra_columns": {
                    "type": "object", "title": "Extra Columns", "section": "chat", "default": {},
                    "description": 'Added to every incoming message, e.g. {"document": "Refund Policy: ..."} for a Document Q&A agent.',
                },
                "test_message": {
                    "type": "string", "title": "Test Message (canvas runs)", "section": "test",
                    "default": "I was charged $499 twice on invoice #8821! Can I get a refund today?",
                    "description": "Used as the user's message when you run the workflow from the canvas.",
                },
            },
        }

    def validate_config(self, config: Dict[str, Any]) -> List[str]:
        errors = []
        if config.get("connection_mode") not in (None, "", *MODES):
            errors.append(f"Connection Mode must be one of {MODES}.")
        extra = config.get("extra_columns")
        if extra not in (None, "") and not isinstance(extra, dict):
            errors.append("Extra Columns must be a JSON object, e.g. {\"document\": \"...\"}.")
        return errors

    def execute(self, inputs: Dict[str, Any], config: Dict[str, Any], context: Optional[Any] = None) -> Dict[str, Any]:
        ctx = context if isinstance(context, dict) else {}
        activity = ctx.get("teams_activity")
        row = teams_activity_to_row(activity) if activity else None
        source = "teams"
        if row is None:
            source = "test_message"
            row = {"conversation_id": "", "session_id": "teams_canvas_test",
                   "message": str(config.get("test_message") or "Hello"), "user_name": "", "user_id": "",
                   "activity_id": "", "conversation_type": "personal", "team_id": "", "channel": "teams"}
        extra = config.get("extra_columns") or {}
        if isinstance(extra, dict):
            for k, v in extra.items():
                row.setdefault(str(k), v)
        history = ctx.get("chat_history") or []
        return {
            "dataframe": pd.DataFrame([row]),
            "message": row["message"],
            "session_id": row["session_id"],
            "summary": {"source": source, "mode": config.get("connection_mode") or MODE_BOT,
                        "conversation_id": row["conversation_id"], "session_id": row["session_id"],
                        "history_turns_loaded": len(history)},
        }
