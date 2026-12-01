"""Telegram Trigger recipe on its own, and the chatbot's outgoing-reply guard."""
from unittest.mock import patch

import pandas as pd

import backend.app.recipes  # noqa: F401
from backend.app.recipes.base.registry import recipe_registry
from backend.app.recipes.agents.chatbot_endpoint import _mask_sensitive
from backend.app.recipes.triggers.telegram_trigger import telegram_update_to_row


def test_update_parsing():
    row = telegram_update_to_row({"update_id": 9, "message": {
        "message_id": 3, "text": "hi", "chat": {"id": 42, "type": "private"},
        "from": {"first_name": "Asha", "last_name": "K", "username": "asha"}}})
    assert row["chat_id"] == "42" and row["session_id"] == "tg_42" and row["message"] == "hi"
    assert row["user_name"] == "Asha K" and row["username"] == "asha" and row["update_id"] == 9
    # stickers, joins, etc. carry no text: ignored
    assert telegram_update_to_row({"update_id": 1, "message": {"chat": {"id": 1}, "sticker": {}}}) is None
    assert telegram_update_to_row({}) is None


def test_trigger_uses_incoming_message_and_extra_columns():
    rec = recipe_registry.get("telegram_trigger")
    ctx = {"telegram_update": {"update_id": 1, "message": {"text": "refund?", "chat": {"id": 7}}},
           "chat_history": [{"role": "user", "content": "earlier"}]}
    out = rec.execute({}, {"extra_columns": {"document": "Refund Policy: ..."}}, ctx)
    df = out["dataframe"]
    assert df.iloc[0]["message"] == "refund?" and df.iloc[0]["chat_id"] == "7"
    assert df.iloc[0]["document"] == "Refund Policy: ..."
    assert out["summary"]["source"] == "telegram" and out["summary"]["history_turns_loaded"] == 1


def test_trigger_on_canvas_emits_the_test_message():
    out = recipe_registry.get("telegram_trigger").execute({}, {"test_message": "hello", "test_chat_id": "55"}, {})
    assert out["summary"]["source"] == "test_message"
    assert out["dataframe"].iloc[0]["chat_id"] == "55" and out["dataframe"].iloc[0]["session_id"] == "tg_55"


def test_trigger_rejects_non_object_extra_columns():
    assert recipe_registry.get("telegram_trigger").validate_config({"extra_columns": "document=x"})


def test_reply_guard_masks_only_what_must_never_be_sent():
    text = ("Card 4111 1111 1111 1111, SSN 123-45-6789, key sk-abcdefghijklmnopqrstuvwx, "
            "bot 123456789:AAHtEUFacGcjqprIbH-6M0jbcGjizd8ClCk. "
            "Invoice 882112345, write to support@acme.com or call +91 98765 43210.")
    masked, changed = _mask_sensitive(text)
    assert changed
    for secret in ("4111 1111 1111 1111", "123-45-6789", "sk-abcdefghijklmnopqrstuvwx", "AAHtEUFacGcjqprIbH"):
        assert secret not in masked
    # legitimate details a reply may contain stay
    for keep in ("882112345", "support@acme.com", "+91 98765 43210"):
        assert keep in masked
    assert _mask_sensitive("Your refund is approved.") == ("Your refund is approved.", False)


def test_chatbot_reply_is_screened_and_can_be_switched_off():
    rec = recipe_registry.get("chatbot_endpoint")
    leaky = {"content": "Sure, your card 4111 1111 1111 1111 is refunded.", "execution_mode": "ONLINE_LIVE",
             "provider_used": "fake", "model_used": "fake", "fallback_reason": "", "truncated": False}
    df = pd.DataFrame([{"message": "refund my card"}])
    with patch("backend.app.recipes.agents.llm_client.call_live_llm", return_value=leaky):
        out = rec.execute({"dataframe": df.copy()}, {}, {})
        raw = rec.execute({"dataframe": df.copy()}, {"guard_reply": False}, {})
    assert "4111" not in out["dataframe"].iloc[0]["assistant_reply"] and out["reply_guard"] == "masked"
    assert "4111" in raw["dataframe"].iloc[0]["assistant_reply"]


def test_chatbot_uses_saved_history_in_its_prompt():
    rec = recipe_registry.get("chatbot_endpoint")
    seen = {}

    def fake(system_prompt="", user_prompt="", **kw):
        seen["system"] = system_prompt
        return {"content": "ok", "execution_mode": "ONLINE_LIVE", "provider_used": "f", "model_used": "f",
                "fallback_reason": "", "truncated": False}

    ctx = {"chat_history": [{"role": "user", "content": "my order is #8821"},
                            {"role": "assistant", "content": "Thanks, checking #8821."}],
           "conversation": {}}
    with patch("backend.app.recipes.agents.llm_client.call_live_llm", side_effect=fake):
        rec.execute({"dataframe": pd.DataFrame([{"message": "any update?"}])}, {}, ctx)
    assert "Customer: my order is #8821" in seen["system"] and "Assistant: Thanks, checking #8821." in seen["system"]
    assert ctx["conversation"]["final_reply"] == "ok"   # handed back to the Telegram endpoint