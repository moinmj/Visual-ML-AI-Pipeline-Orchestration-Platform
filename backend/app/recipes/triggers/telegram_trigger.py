from typing import Any, Dict, List, Optional

import pandas as pd

from backend.app.recipes.base.recipe import BaseRecipe


def telegram_update_to_row(update: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The fields a chatbot needs from a Telegram update, or None when it carries no text message."""
    msg = (update or {}).get("message") or (update or {}).get("edited_message") or {}
    text = msg.get("text") or msg.get("caption")
    chat = msg.get("chat") or {}
    if not text or chat.get("id") is None:
        return None
    sender = msg.get("from") or {}
    chat_id = str(chat["id"])
    return {
        "chat_id": chat_id,
        "session_id": f"tg_{chat_id}",
        "message": str(text),
        "user_name": " ".join(p for p in (sender.get("first_name"), sender.get("last_name")) if p) or "",
        "username": sender.get("username") or "",
        "message_id": msg.get("message_id"),
        "update_id": update.get("update_id"),
        "chat_type": chat.get("type") or "",
        "channel": "telegram",
    }


class TelegramTriggerRecipe(BaseRecipe):
    """
    Starts a workflow when someone messages your Telegram bot.

    Telegram calls POST /api/v1/telegram/{workflow_id}/webhook (see workflows/telegram_router.py);
    that endpoint passes the message here as context["telegram_update"], together with the
    conversation so far (context["chat_history"]). On the canvas (no incoming message) the
    node emits its Test Message instead, so the rest of the workflow can be tried.
    """

    recipe_id = "telegram_trigger"
    name = "Telegram Trigger"
    version = "1.0.0"
    category = "triggers"
    description = "Starts the workflow when a customer messages your Telegram bot; outputs chat_id, session_id and message."
    input_types = []
    output_types = ["dataframe"]
    inputs = []
    outputs = []

    def get_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "bot_token": {
                    "type": "string",
                    "title": "Telegram Bot Token",
                    "description": "Token from @BotFather. Used to register the webhook and show 'typing…'. Store it in the credential vault.",
                },
                "allowed_chat_ids": {
                    "type": "string",
                    "title": "Allowed Chat IDs",
                    "default": "",
                    "description": "Comma-separated chat ids allowed to use the bot. Empty = anyone who finds the bot.",
                },
                "history_turns": {
                    "type": "integer",
                    "title": "Remembered Turns",
                    "default": 10,
                    "minimum": 0,
                    "maximum": 50,
                    "description": "How many earlier messages of this chat are given to the chatbot.",
                },
                "extra_columns": {
                    "type": "object",
                    "title": "Extra Columns",
                    "default": {},
                    "description": 'Added to every incoming message, e.g. {"document": "Refund Policy: ..."} for a Document Q&A agent.',
                },
                "test_message": {
                    "type": "string",
                    "title": "Test Message (canvas runs)",
                    "default": "I was charged $499 twice on invoice #8821! Can I get a refund today?",
                    "description": "Used as the customer's message when you run the workflow from the canvas.",
                },
                "test_chat_id": {
                    "type": "string",
                    "title": "Test Chat ID (canvas runs)",
                    "default": "",
                    "description": "Your own chat id, so a canvas run's reply reaches your phone.",
                },
            },
        }

    def validate_config(self, config: Dict[str, Any]) -> List[str]:
        errors = []
        extra = config.get("extra_columns")
        if extra not in (None, "") and not isinstance(extra, dict):
            errors.append("Extra Columns must be a JSON object, e.g. {\"document\": \"...\"}.")
        return errors

    def execute(self, inputs: Dict[str, Any], config: Dict[str, Any], context: Optional[Any] = None) -> Dict[str, Any]:
        ctx = context if isinstance(context, dict) else {}
        update = ctx.get("telegram_update")
        row = telegram_update_to_row(update) if update else None
        source = "telegram"
        if row is None:
            source = "test_message"
            chat_id = str(config.get("test_chat_id") or "").strip()
            row = {
                "chat_id": chat_id,
                "session_id": f"tg_{chat_id}" if chat_id else "tg_canvas_test",
                "message": str(config.get("test_message") or "Hello"),
                "user_name": "", "username": "", "message_id": None, "update_id": None,
                "chat_type": "private", "channel": "telegram",
            }
        extra = config.get("extra_columns") or {}
        if isinstance(extra, dict):
            for k, v in extra.items():
                row.setdefault(str(k), v)

        history = ctx.get("chat_history") or []
        df = pd.DataFrame([row])
        return {
            "dataframe": df,
            "message": row["message"],
            "session_id": row["session_id"],
            "summary": {
                "source": source,
                "chat_id": row["chat_id"],
                "session_id": row["session_id"],
                "history_turns_loaded": len(history),
            },
        }