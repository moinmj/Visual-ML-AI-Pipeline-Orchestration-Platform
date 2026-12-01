import json
import urllib.request
from typing import Dict, Any, List, Optional
from backend.app.recipes.base.recipe import BaseRecipe, RecipePort
from backend.app.core.logging import logger


class _TelegramHTTPError(Exception):
    """An error reply from the Telegram API, with its description already read."""

    def __init__(self, code: int, text: str):
        super().__init__(f"{code}: {text}")
        self.code = code
        self.text = text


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
                    "enum": ["Markdown", "HTML"],
                    "default": "Markdown",
                    "description": "Message formatting mode ('Markdown', 'HTML', or 'Plain')."
                }
            },
            "required": ["message"]
        }

    def execute(self, inputs: Dict[str, Any], config: Dict[str, Any], context: Optional[Any] = None) -> Dict[str, Any]:
        bot_token = str(config.get("bot_token", "")).strip().strip("'\"<>")
        if bot_token.lower().startswith("bot"):
            # Strip redundant 'bot' prefix if user typed 'bot123456:ABC...'
            bot_token = bot_token[3:].strip()
        chat_id = str(config.get("chat_id", "")).strip().strip("'\"<>")
        message = str(config.get("message", "Pipeline Notification"))
        parse_mode = config.get("parse_mode", "Markdown")

        df = inputs.get("dataframe")
        if df is None and context and isinstance(context, dict):
            df = context.get("dataframe")

        delivery_status = "SIMULATED"
        status_msg = "Telegram notification simulated (Token or Chat ID not provided)."

        if bot_token and chat_id:
            url = f"https://api.telegram.org/bot{bot_token}/sendMessage"

            def _send(mode: Optional[str]) -> int:
                payload = {"chat_id": chat_id, "text": message}
                if mode and str(mode).lower() not in ("plain", "none", "text"):
                    payload["parse_mode"] = mode
                req = urllib.request.Request(
                    url,
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"}
                )
                with urllib.request.urlopen(req, timeout=10) as resp:
                    return resp.status

            def _error_text(he: urllib.error.HTTPError) -> str:
                try:
                    raw_body = he.read().decode("utf-8")
                    try:
                        return json.loads(raw_body).get("description", raw_body)
                    except Exception:
                        return raw_body
                except Exception:
                    return str(he)

            try:
                plain_fallback = False
                try:
                    status_code = _send(parse_mode)
                except urllib.error.HTTPError as first:
                    first_error = _error_text(first)     # the body can be read only once
                    # Text like 'cust_1042' or '*' breaks Markdown/HTML parsing: send it as plain text instead
                    if not (first.code == 400 and "parse entities" in first_error.lower() and parse_mode):
                        raise _TelegramHTTPError(first.code, first_error)
                    logger.info(f"Telegram rejected the {parse_mode} formatting ({first_error}); sending as plain text")
                    try:
                        status_code = _send(None)
                    except urllib.error.HTTPError as second:
                        raise _TelegramHTTPError(second.code, _error_text(second))
                    plain_fallback = True
                if status_code == 200:
                    delivery_status = "SENT"
                    status_msg = f"Telegram message sent to chat {chat_id}." + (
                        f" Sent as plain text: the message is not valid {parse_mode}." if plain_fallback else "")
            except _TelegramHTTPError as he:
                logger.warning(f"Telegram HTTP Error {he.code}: {he.text}")
                delivery_status = "FAILED"
                status_msg = f"Telegram error ({he.code}): {he.text}"
            except Exception as e:
                logger.warning(f"Telegram send failed: {e}")
                delivery_status = "FAILED"
                status_msg = f"Telegram error: {str(e)}"

        result = {
            "output_summary": {
                "title": "Telegram Notification",
                "message": status_msg,
                "status": delivery_status
            },
            "metrics": {
                "delivery_status": delivery_status,
                "notification_type": "telegram"
            }
        }
        if df is not None:
            result["dataframe"] = df

        return result
