import pytest
import pandas as pd
from backend.app.recipes.base.registry import recipe_registry
from backend.app.recipes.nlp.translation import (
    TranslationRecipe,
    translate_text_offline,
    normalize_lang_code,
    translate_text_online_google
)


def test_translation_recipe_registration():
    """Verifies that text_translation is properly registered, enabled, and aliased."""
    recipe = recipe_registry.get("text_translation")
    assert recipe is not None
    assert recipe.recipe_id == "text_translation"
    assert recipe.name == "Translation"
    assert recipe.category == "nlp"

    # Test alias
    aliased_recipe = recipe_registry.get("translation")
    assert aliased_recipe is recipe

    # Schema verification
    schema = recipe.get_schema()
    props = schema["properties"]
    assert "columns" in props
    assert "destination_language" in props
    assert "source_language" in props
    assert "engine" in props
    assert "append_columns" in props
    assert "output_suffix" in props

    # Metadata group and subgroup
    meta = recipe_registry.get_metadata("text_translation")
    assert meta.group == "Data Preparation & Transformation"
    assert meta.subgroup == "NLP/Text"
    assert meta.enabled is True


def test_normalize_lang_code():
    """Tests parsing and normalizing language strings into ISO codes."""
    assert normalize_lang_code("Spanish (es)") == "es"
    assert normalize_lang_code("French (fr)") == "fr"
    assert normalize_lang_code("de") == "de"
    assert normalize_lang_code("German") == "de"
    assert normalize_lang_code("Japanese (ja)") == "ja"
    assert normalize_lang_code("unknown_xyz") == "es"  # default fallback


def test_translate_text_offline_phrases_and_casing():
    """Tests offline dictionary translation for words, phrases, and capitalization."""
    # Greetings & phrases
    assert "hola" in translate_text_offline("hello", "es").lower()
    assert "gracias" in translate_text_offline("thank you", "es").lower()
    assert "merci" in translate_text_offline("thank you", "fr").lower()
    assert "danke" in translate_text_offline("thank you", "de").lower()
    assert "grazie" in translate_text_offline("thank you", "it").lower()
    assert "obrigado" in translate_text_offline("thank you", "pt").lower()

    # Title casing preservation
    res_title = translate_text_offline("Hello, Customer!", "es")
    assert res_title == "Hola, Cliente!"

    # UPPERCASE preservation
    res_upper = translate_text_offline("HELLO", "es")
    assert res_upper == "HOLA"

    # Complex customer feedback sentence
    sentence = "The product is broken and customer service was slow."
    translated_es = translate_text_offline(sentence, "es")
    assert "producto" in translated_es.lower()
    assert "roto" in translated_es.lower()
    assert "servicio al cliente" in translated_es.lower() or "cliente" in translated_es.lower()

    # Empty / whitespace / None handling
    assert translate_text_offline("", "es") == ""
    assert translate_text_offline(None, "es") == ""
    assert translate_text_offline("   ", "es") == "   "


def test_translation_execution_append_columns():
    """Tests DataFrame execution with append_columns=True."""
    recipe = TranslationRecipe()

    df = pd.DataFrame({
        "id": [1, 2, 3],
        "feedback": ["Excellent product and fast shipping!", "Broken item, horrible quality.", "Thank you very much."],
        "status": ["completed", "failed", "pending"]
    })

    result = recipe.execute(
        inputs={"dataframe": df},
        config={
            "columns": ["feedback", "status"],
            "target_language": "Spanish (es)",
            "engine": "Offline Dictionary (Fast & Deterministic)",
            "append_columns": True,
            "output_suffix": "_translated"
        }
    )

    out_df = result["dataframe"]
    assert "feedback_translated" in out_df.columns
    assert "status_translated" in out_df.columns
    assert "feedback" in out_df.columns  # Original preserved

    # Check content in row 0
    assert "excelente" in out_df.loc[0, "feedback_translated"].lower()
    assert "completado" in out_df.loc[0, "status_translated"].lower()

    # Check metrics
    metrics = result["metrics"]
    assert metrics["total_rows"] == 3
    assert "feedback" in metrics["translated_columns"]
    assert "status" in metrics["translated_columns"]
    assert metrics["target_language"] == "es"
    assert result["output_summary"]["status"] == "SUCCESS"


def test_translation_execution_replace_columns():
    """Tests in-place column replacement when append_columns=False."""
    recipe = TranslationRecipe()

    df = pd.DataFrame({
        "greeting": ["hello", "goodbye"]
    })

    result = recipe.execute(
        inputs={"dataframe": df},
        config={
            "columns": ["greeting"],
            "target_language": "French (fr)",
            "engine": "Offline Dictionary (Fast & Deterministic)",
            "append_columns": False
        }
    )

    out_df = result["dataframe"]
    assert "greeting" in out_df.columns
    assert "greeting_translated" not in out_df.columns
    assert "bonjour" in out_df.loc[0, "greeting"].lower()
    assert "au revoir" in out_df.loc[1, "greeting"].lower()


def test_translation_auto_detect_columns():
    """Tests auto-detection of text/string columns when columns config is omitted."""
    recipe = TranslationRecipe()

    df = pd.DataFrame({
        "numeric_val": [10, 20, 30],
        "message": ["Welcome to our service", "Thank you for the update", "Order pending"]
    })

    result = recipe.execute(
        inputs={"dataframe": df},
        config={
            "target_language": "German (de)",
            "engine": "Offline Dictionary (Fast & Deterministic)",
            "append_columns": True
        }
    )

    out_df = result["dataframe"]
    assert "message_translated" in out_df.columns
    assert "numeric_val_translated" not in out_df.columns
    assert "willkommen" in out_df.loc[0, "message_translated"].lower()


def test_translation_empty_dataframe_and_skipped():
    """Tests handling of empty DataFrames and DataFrames with no text columns."""
    recipe = TranslationRecipe()

    # 1. Empty DataFrame
    res_empty = recipe.execute(
        inputs={"dataframe": pd.DataFrame()},
        config={}
    )
    assert res_empty["dataframe"].empty
    assert res_empty["metrics"]["total_rows"] == 0

    # 2. DataFrame with no text columns
    num_df = pd.DataFrame({"a": [1, 2, 3], "b": [4.0, 5.5, 6.2]})
    res_skipped = recipe.execute(
        inputs={"dataframe": num_df},
        config={"columns": []}
    )
    assert res_skipped["output_summary"]["status"] == "SKIPPED"
    assert res_skipped["metrics"]["translated_columns"] == []


def test_translation_mock_engine():
    """Tests mock / simulation engine for rapid synthetic labeling."""
    recipe = TranslationRecipe()
    df = pd.DataFrame({"text": ["Sample pipeline text"]})

    res = recipe.execute(
        inputs={"dataframe": df},
        config={
            "target_language": "Spanish (es)",
            "engine": "Mock / Simulation",
            "append_columns": False
        }
    )
    assert res["dataframe"].loc[0, "text"] == "[ES] Sample pipeline text"


def test_translation_google_batched_dedup_and_marker_handling(monkeypatch):
    """Google Translate batches unique strings, deduplicates repeats, and handles @@ safely."""
    import backend.app.recipes.nlp.translation as tr_mod

    recorded_calls = []

    def fake_request(text, target_code, source_code, timeout=8.0):
        recorded_calls.append((text, target_code, source_code))
        lines = text.splitlines()
        if len(lines) > 1 or text.startswith("@@0@@ "):
            out_lines = []
            for line in lines:
                prefix, rest = line.split(" ", 1)
                out_lines.append(f"{prefix} [{target_code}] {rest}")
            return "\n".join(out_lines), False, None
        return f"[{target_code}] {text}", False, None

    monkeypatch.setattr(tr_mod, "_request_google_translate", fake_request)

    df = pd.DataFrame({
        "subject": [
            "Incident",
            "Request",
            "Incident",          # duplicate
            "Request",           # duplicate
            "Bug @@ urgent",     # contains batch delimiter
            "Billing error",
            None,
            "   ",
            "Incident",          # duplicate again
            "Account access",
        ]
    })

    recipe = TranslationRecipe()
    res = recipe.execute(
        inputs={"dataframe": df},
        config={
            "columns": ["subject"],
            "destination_language": "Hindi (hi)",
            "source_language": "Auto-Detect (auto)",
            "engine": "Google Translate (Public Web API with Offline Fallback)",
            "append_columns": True,
            "output_suffix": "_hi",
        },
    )

    out_df = res["dataframe"]
    assert out_df.loc[0, "subject_hi"] == "[hi] Incident"
    assert out_df.loc[1, "subject_hi"] == "[hi] Request"
    assert out_df.loc[2, "subject_hi"] == "[hi] Incident"
    assert out_df.loc[4, "subject_hi"] == "[hi] Bug @@ urgent"
    assert pd.isna(out_df.loc[6, "subject_hi"])
    assert out_df.loc[7, "subject_hi"] == "   "
    assert out_df.loc[9, "subject_hi"] == "[hi] Account access"

    # 1 batch for the 4 normal unique values + 1 solo call for "Bug @@ urgent" = 2 calls total (not 8)
    assert len(recorded_calls) == 2
    assert res["metrics"]["online_translated_values"] == 5
    assert res["metrics"]["offline_fallback_values"] == 0
    assert res["metrics"]["batches_total"] == 2
    assert res["metrics"]["circuit_breaker_tripped"] is False


def test_translation_google_batch_bisect_on_marker_mismatch(monkeypatch):
    """If Google drops/mangles batch delimiters, batch splits recursively without misaligning rows."""
    import backend.app.recipes.nlp.translation as tr_mod

    def flaky_request(text, target_code, source_code, timeout=8.0):
        # Corrupt any batch with >= 2 items; succeed on single items
        if "@@1@@" in text:
            return "corrupted unindexed output", False, None
        if text.startswith("@@0@@ "):
            _, rest = text.split(" ", 1)
            return f"@@0@@ tr:{rest}", False, None
        return f"tr:{text}", False, None

    monkeypatch.setattr(tr_mod, "_request_google_translate", flaky_request)

    recipe = TranslationRecipe()
    df = pd.DataFrame({"subject": ["alpha", "beta", "gamma", "delta"]})
    res = recipe.execute(
        inputs={"dataframe": df},
        config={
            "columns": ["subject"],
            "destination_language": "Spanish (es)",
            "engine": "Google Translate (Online Only - No Offline Fallback)",
            "append_columns": False,
        },
    )
    assert res["dataframe"]["subject"].tolist() == ["tr:alpha", "tr:beta", "tr:gamma", "tr:delta"]


def test_translation_google_circuit_breaker_falls_back_fast(monkeypatch):
    """Repeated rate-limits/timeouts trip circuit breaker and fall back cleanly instead of hanging."""
    import backend.app.recipes.nlp.translation as tr_mod

    monkeypatch.setattr(tr_mod.time, "sleep", lambda _: None)
    call_count = 0

    def failing_request(text, target_code, source_code, timeout=8.0):
        nonlocal call_count
        call_count += 1
        return None, True, "HTTP 429: Too Many Requests"

    monkeypatch.setattr(tr_mod, "_request_google_translate", failing_request)

    # 450 unique values (~18 batches at 25/batch); breaker must trip before running all batches
    df = pd.DataFrame({"subject": [f"thank you {i}" for i in range(450)]})
    recipe = TranslationRecipe()
    res = recipe.execute(
        inputs={"dataframe": df},
        config={
            "columns": ["subject"],
            "destination_language": "Spanish (es)",
            "engine": "Google Translate (Public Web API with Offline Fallback)",
            "append_columns": True,
        },
    )

    assert res["metrics"]["circuit_breaker_tripped"] is True
    assert res["metrics"]["offline_fallback_values"] == 450
    assert res["metrics"]["last_error"] == "HTTP 429: Too Many Requests"
    assert call_count < 20  # Stopped early instead of hammering 450+ times
    assert "gracias" in res["dataframe"].loc[0, "subject_translated"].lower()


def test_translation_google_strict_online_fails_instead_of_partial_dictionary(monkeypatch):
    """Strict online mode raises cleanly with HTTP/error details instead of partial dictionary words."""
    import backend.app.recipes.nlp.translation as tr_mod

    monkeypatch.setattr(tr_mod.time, "sleep", lambda _: None)
    monkeypatch.setattr(
        tr_mod,
        "_request_google_translate",
        lambda *a, **kw: (None, True, "HTTP 429: Too Many Requests"),
    )

    recipe = TranslationRecipe()
    df = pd.DataFrame({"subject": ["Thank you for your inquiry"]})

    with pytest.raises(RuntimeError, match="HTTP 429: Too Many Requests"):
        recipe.execute(
            inputs={"dataframe": df},
            config={
                "columns": ["subject"],
                "destination_language": "Hindi (hi)",
                "engine": "Google Translate (Online Only - No Offline Fallback)",
            },
        )
