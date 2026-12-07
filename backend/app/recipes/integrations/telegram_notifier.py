import json
import re
import urllib.error
import urllib.request
from typing import Dict, Any, List, Optional

import pandas as pd
from backend.app.recipes.base.recipe import BaseRecipe, RecipePort
from backend.app.core.logging import logger


class TelegramRecipe(BaseRecipe):
    recipe_id = "telegram"
    name = "Telegram"
    version = "1.0.0"
    category = "integrations"
    description = "Sends instant alert messages, metrics summaries, or pipeline status to a Telegram chat/channel via Bot API."
    input_types = ["dataframe"]
    output_types = ["dataframe"]

    inputs = [
        RecipePort(
            id="input",
            label="Input Data / Metrics",
            type="dataframe",
            required=False,
            max_connections=1,
            description="Upstream dataset or metrics to summarize"
        )
    ]

    outputs = [
        RecipePort(
            id="output",
            label="Passthrough Output",
            type="dataframe",
            description="Passthrough dataset for downstream nodes"
        )
    ]

    def get_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "bot_token": {
                    "type": "string",
                    "title": "Telegram Bot Token",
                    "description": "Bot API token obtained from @BotFather (e.g. 123456789:ABCdefGhIJKlmNoPQRsTUVwxyZ)."
                },
                "chat_id": {
                    "type": "string",
                    "title": "Chat / Channel ID",
                    "description": "Telegram user ID, group ID, or @channel username."
                },
                "message": {
                    "type": "string",
                    "title": "Message Text",
                    "default": "🤖 *Pipeline Notification*\nExecution finished successfully!",
                    "description": "Message to send (supports Markdown or HTML formatting)."
                },
                "parse_mode": {
                    "type": "string",
                    "title": "Parse Mode",
                    "enum": ["Markdown", "HTML", "Plain"],
                    "default": "Markdown",
                    "description": "Message formatting mode ('Markdown', 'HTML', or 'Plain'). If Telegram can't parse the formatting, the message is re-sent as plain text."
                },
                "message_column": {
                    "type": "string",
                    "title": "Message Column",
                    "default": "",
                    "description": "Send the text in this column (e.g. assistant_reply) instead of Message Text. Leave empty to use Message Text, which can include {column} placeholders filled from the data."
                },
                "chat_id_column": {
                    "type": "string",
                    "title": "Chat ID Column",
                    "default": "",
                    "description": "Send to the chat id in this column (e.g. chat_id from an incoming Telegram message). Leave empty to use Chat / Channel ID."
                },
                "reply_to_sender": {
                    "type": "boolean",
                    "title": "Reply to Sender",
                    "default": True,
                    "description": "When the run was started by a Telegram Trigger, send to the chat that wrote in (overrides Chat / Channel ID)."
                },
                "send_mode": {
                    "type": "string",
                    "title": "Send Mode",
                    "enum": ["first_row", "each_row"],
                    "default": "first_row",
                    "description": "first_row: one message from the first row. each_row: one message per row (max 50)."
                },
                "demo_mode": {
                    "type": "boolean",
                    "title": "Demo Mode (simulate when no token)",
                    "default": False,
                    "description": "On: without a bot token or chat id, the node succeeds and reports SIMULATED. Off: the node fails, so a missing setup is never mistaken for a sent message."
                },
                "fail_on_error": {
                    "type": "boolean",
                    "title": "Fail Node When Sending Fails",
                    "default": True,
                    "description": "On: a Telegram error fails the node (and the run). Off: the error is recorded and the run continues."
                }
            },
            "required": ["message"]
        }

    MAX_LEN = 4096        # Telegram's limit per message
    MAX_ROWS = 50         # each_row safety limit

    @staticmethod
    def _fill(template: str, row: Dict[str, Any]) -> str:
        """Replaces {column} placeholders with values from the row; unknown ones stay as typed."""
        return re.sub(r"\{([A-Za-z0-9_ ]+)\}", lambda m: str(row.get(m.group(1), m.group(0))), template)

    def _post(self, bot_token: str, payload: Dict[str, Any]) -> None:
        req = urllib.request.Request(
            f"https://api.telegram.org/bot{bot_token}/sendMessage",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            if resp.status != 200:
                raise RuntimeError(f"Telegram returned HTTP {resp.status}")

    def _send(self, bot_token: str, chat_id: str, text: str, parse_mode: str) -> None:
        """Sends text (split at the 4096-character limit). If Telegram can't parse the Markdown/HTML,
        re-sends that part as plain text."""
        chunks = [text[i:i + self.MAX_LEN] for i in range(0, len(text), self.MAX_LEN)] or [""]
        for chunk in chunks:
            payload: Dict[str, Any] = {"chat_id": chat_id, "text": chunk}
            if parse_mode and parse_mode.lower() != "plain":
                payload["parse_mode"] = parse_mode
            try:
                self._post(bot_token, payload)
            except urllib.error.HTTPError as he:
                body = ""
                try:
                    body = json.loads(he.read().decode("utf-8")).get("description", "")
                except Exception:
                    pass
                if he.code == 400 and "parse" in body.lower() and "parse_mode" in payload:
                    payload.pop("parse_mode")
                    self._post(bot_token, payload)
                else:
                    raise RuntimeError(f"Telegram error ({he.code}): {body or he}") from he

    def execute(self, inputs: Dict[str, Any], config: Dict[str, Any], context: Optional[Any] = None) -> Dict[str, Any]:
        bot_token = str(config.get("bot_token", "")).strip().strip("'\"<>")
        if bot_token.lower().startswith("bot"):
            # Strip redundant 'bot' prefix if user typed 'bot123456:ABC...'
            bot_token = bot_token[3:].strip()
        static_chat_id = str(config.get("chat_id", "")).strip().strip("'\"<>")
        sender_chat_id = str((context or {}).get("telegram_chat_id") or "").strip() if isinstance(context, dict) else ""
        if sender_chat_id and config.get("reply_to_sender", True):
            static_chat_id = sender_chat_id  # a customer wrote to the bot: answer them
        template = str(config.get("message", "Pipeline Notification"))
        parse_mode = str(config.get("parse_mode", "Markdown") or "Plain")
        message_col = str(config.get("message_column") or "").strip()
        chat_col = str(config.get("chat_id_column") or "").strip()
        send_mode = str(config.get("send_mode") or "first_row")
        demo_mode = bool(config.get("demo_mode", False))
        fail_on_error = bool(config.get("fail_on_error", True))

        df = inputs.get("dataframe")
        if df is None and context and isinstance(context, dict):
            df = context.get("dataframe")

        # Build one message per target row.
        rows: List[Dict[str, Any]] = []
        if isinstance(df, pd.DataFrame) and len(df):
            take = df if send_mode == "each_row" else df.head(1)
            rows = take.head(self.MAX_ROWS).to_dict(orient="records")
        else:
            rows = [{}]
        for col in (message_col, chat_col):
            if col and isinstance(df, pd.DataFrame) and col not in df.columns:
                raise ValueError(f"Telegram: column '{col}' is not in the incoming data (columns: {list(df.columns)}).")

        messages = []
        for row in rows:
            text = str(row.get(message_col, "")) if message_col else self._fill(template, row)
            if message_col and parse_mode.lower() == "markdown":
                parse_mode_row = "Plain"  # AI text is not Telegram Markdown; send it as typed
            else:
                parse_mode_row = parse_mode
            chat = str(row.get(chat_col, "")).strip() if chat_col else static_chat_id
            messages.append((chat, text, parse_mode_row))

        missing = not bot_token or any(not chat for chat, _, _ in messages)
        if missing:
            what = "bot token" if not bot_token else "chat id"
            if not demo_mode:
                raise ValueError(f"Telegram: no {what} set, so nothing was sent. Add it in the node settings "
                                 "(store the token in the credential vault), or turn on Demo Mode to simulate.")
            delivery_status = "SIMULATED"
            status_msg = f"Telegram notification simulated (Demo Mode, no {what})."
            sent = 0
        else:
            sent, errors = 0, []
            for chat, text, pm in messages:
                try:
                    self._send(bot_token, chat, text, pm)
                    sent += 1
                except Exception as e:
                    logger.warning(f"Telegram send to {chat} failed: {e}")
                    errors.append(str(e))
            if errors and fail_on_error:
                raise RuntimeError(f"Telegram: {len(errors)} of {len(messages)} message(s) failed. First error: {errors[0]}")
            delivery_status = "SENT" if not errors else ("PARTIAL" if sent else "FAILED")
            status_msg = (f"Telegram: sent {sent} of {len(messages)} message(s)"
                          + (f"; first error: {errors[0]}" if errors else "."))

        result = {
            "output_summary": {
                "title": "Telegram Notification",
                "message": status_msg,
                "status": delivery_status,
                "preview": messages[0][1][:300] if messages else "",
            },
            "metrics": {
                "delivery_status": delivery_status,
                "notification_type": "telegram",
                "messages_sent": sent,
            }
        }
        if df is not None:
            result["dataframe"] = df

        return result