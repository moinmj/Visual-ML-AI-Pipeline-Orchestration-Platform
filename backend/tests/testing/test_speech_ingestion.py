"""Tests for the Speech Ingestion node and its hand-over to the Speech-to-Text recipe.
Storage (HEAD / ranged GET) and Whisper are mocked; the tenant/path rules are the real ones."""
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from backend.app.core.config import settings
from backend.app.recipes.base.registry import recipe_registry
from backend.app.recipes.ingestion import speech_ingestion as si
from backend.app.recipes.ingestion.speech_ingestion import SpeechIngestionRecipe
from backend.app.recipes.vision.speech_to_text import SpeechToTextRecipe

WAV_HEAD = b"RIFF\x00\x00\x00\x00WAVEfmt "
MP3_HEAD = b"ID3\x03\x00\x00\x00\x00\x00\x00"


@pytest.fixture(autouse=True)
def _bucket(monkeypatch):
    monkeypatch.setattr(settings, "OZONE_BUCKET", "bkt")


def _storage(sizes=None, heads=None):
    """Patches the two storage calls the node makes. sizes/heads: key suffix -> value."""
    sizes, heads = sizes or {}, heads or {}

    def size(key):
        for suffix, v in sizes.items():
            if key.endswith(suffix):
                return v
        return 1024

    def head(key):
        for suffix, v in heads.items():
            if key.endswith(suffix):
                return v
        return WAV_HEAD

    return patch.object(si, "_object_size", side_effect=size), patch.object(si, "_read_head", side_effect=head)


def _run(config, **storage):
    p_size, p_head = _storage(**storage)
    with p_size, p_head:
        return SpeechIngestionRecipe().execute({}, {"tenant_id": 1, **config})


# ------------------------------------------------------------------ registration / schema / validation
def test_registered_as_an_ingestion_node_with_one_output_and_no_input():
    metas = [m for m in recipe_registry.list_all() if m.recipe_id == "speech_ingestion"]
    assert len(metas) == 1 and metas[0].enabled is True
    m = metas[0]
    assert (m.group, m.subgroup, m.category, m.media_type) == ("Ingestion & Orchestration", "File & Web Ingestion", "ingestion", "audio")
    assert m.inputs == [] and [p.id for p in m.outputs] == ["output"]
    assert set(m.parameters_schema["properties"]) == {"mode", "audio_files", "description"}   # description: every recipe


def test_validation():
    n = SpeechIngestionRecipe()
    assert n.validate_config({"audio_files": ["unstructured/a.wav"]}) == []
    assert n.validate_config({"mode": "upload", "audio_files": ["unstructured/a.wav"]}) == []
    assert n.validate_config({})                                          # no files picked
    assert n.validate_config({"audio_files": ["a.wav"] * 11})             # over the 10-file limit
    assert n.validate_config({"mode": "microphone", "audio_files": ["a.wav"]})   # not available yet
    assert n.validate_config({"audio_files": "unstructured/a.wav"})        # must be a list


# ------------------------------------------------------------------ upload mode
def test_upload_outputs_one_row_per_file_with_the_agreed_columns():
    out = _run({"audio_files": ["unstructured/a.wav", "unstructured/b.mp3"]}, sizes={"a.wav": 2048, "b.mp3": 4096},
               heads={"b.mp3": MP3_HEAD})
    df = out["dataframe"]
    assert list(df.columns) == ["audio_path", "source_type", "file_name", "extension", "size_bytes", "ingestion_error"]
    assert list(df["audio_path"]) == ["unstructured/a.wav", "unstructured/b.mp3"]
    assert list(df["source_type"]) == ["upload", "upload"] and list(df["extension"]) == ["wav", "mp3"]
    assert list(df["file_name"]) == ["a.wav", "b.mp3"] and list(df["size_bytes"]) == [2048, 4096]
    assert df["ingestion_error"].isna().all()
    m = out["metrics"]
    assert (m["items_ingested"], m["items_failed"], m["total_size_bytes"]) == (2, 0, 6144)
    assert m["mode"] == "upload" and m["task_type"] == "speech_ingestion" and out["output_summary"] is m
    assert m["preview_items"][0]["original_preview_url"].endswith("key=unstructured/a.wav")
    assert m["preview_items"][0]["source_type"] == "upload"


def test_upload_never_downloads_the_audio():
    with patch("backend.app.infrastructure.storage.ozone_client.get_file_bytes_from_ozone",
               side_effect=AssertionError("the node must only HEAD / read the first bytes")):
        _run({"audio_files": ["unstructured/a.wav"]})


def test_duplicates_are_dropped_and_picked_order_is_kept():
    out = _run({"audio_files": ["unstructured/b.wav", "unstructured/a.wav", "unstructured/b.wav"]})
    assert list(out["dataframe"]["audio_path"]) == ["unstructured/b.wav", "unstructured/a.wav"]


@pytest.mark.parametrize("bad, reason", [
    ("unstructured/x.exe", "Unsupported audio type: exe"),
    ("unstructured/noext", "Unsupported audio type: none"),
    ("a.wav", "Files must be picked from unstructured/"),
    ("unstructured/sub/a.wav", "Files must be picked from unstructured/"),
    ("unstructured/../t2/a.wav", "must not contain"),
    ("https://evil.example/a.wav", "URLs are not supported"),
    ("s3://bkt/ml-workflow/t2/unstructured/a.wav", "File is not accessible"),   # another tenant: no detail leaks
])
def test_a_refused_file_becomes_an_error_row_and_the_run_continues(bad, reason):
    out = _run({"audio_files": ["unstructured/good.wav", bad]})
    df = out["dataframe"]
    assert df["ingestion_error"].iloc[0] is None and reason in df["ingestion_error"].iloc[1]
    assert out["metrics"]["items_ingested"] == 1 and out["metrics"]["items_failed"] == 1
    assert "tenant" not in str(df["ingestion_error"].iloc[1]).lower() or reason == "must not contain"


def test_oversized_and_renamed_files_are_refused():
    max_mb = 200
    out = _run({"audio_files": ["unstructured/ok.wav", "unstructured/huge.wav", "unstructured/fake.mp3"]},
               sizes={"huge.wav": max_mb * 1024 * 1024 + 1}, heads={"fake.mp3": b"MZ\x90\x00 this is an exe"})
    errs = list(out["dataframe"]["ingestion_error"])
    assert errs[0] is None and "larger than 200 MB" in errs[1] and "does not look like a .mp3" in errs[2]


def test_missing_file_is_an_error_row():
    with patch.object(si, "_object_size", side_effect=ValueError("Audio not found or not readable")):
        with pytest.raises(ValueError, match="No usable audio file. Audio not found"):
            SpeechIngestionRecipe().execute({}, {"tenant_id": 1, "audio_files": ["unstructured/gone.wav"]})


def test_the_run_fails_when_no_file_is_usable():
    with pytest.raises(ValueError, match="No usable audio file. Unsupported audio type: exe"):
        _run({"audio_files": ["unstructured/a.exe", "unstructured/b.exe"]})


def test_needs_tenant_and_valid_config():
    with pytest.raises(PermissionError):
        SpeechIngestionRecipe().execute({}, {"audio_files": ["unstructured/a.wav"]})
    with pytest.raises(ValueError, match="Choose audio files"):
        SpeechIngestionRecipe().execute({}, {"tenant_id": 1})


def test_to_code_shows_the_table_the_next_node_receives():
    code = SpeechIngestionRecipe().to_code({"audio_files": ["unstructured/a.wav"]})
    assert "audio_path" in code and "unstructured/a.wav" in code and "'upload'" in code


# ------------------------------------------------------------------ node -> Speech-to-Text
def _fake_whisper():
    segs = [SimpleNamespace(start=0.0, end=2.0, text=" Hello world. ", avg_logprob=-0.1)]
    info = SimpleNamespace(language="en", language_probability=0.98, duration=2.0)
    model = MagicMock()
    model.transcribe.side_effect = lambda *a, **k: (iter(segs), info)
    return model


def test_node_output_feeds_the_recipe_end_to_end():
    node_out = _run({"audio_files": ["unstructured/a.wav", "unstructured/x.exe"]})
    model = _fake_whisper()
    with patch("backend.app.recipes.vision._common.read_media_bytes", return_value=(b"RIFFxxxxWAVE", "wav")) as read, \
         patch("backend.app.recipes.vision.speech_to_text._load_model", return_value=(model, threading.Lock())):
        out = SpeechToTextRecipe().execute({"dataframe": node_out["dataframe"]}, {"tenant_id": 1})
    df = out["dataframe"]
    assert df["transcript"].iloc[0] == "Hello world." and df["source_type"].iloc[0] == "upload"
    assert pd.isna(df["transcript"].iloc[1]) and "Unsupported audio type: exe" in df["transcription_error"].iloc[1]
    assert read.call_count == 1                                            # the refused file was never read
    assert out["metrics"]["items_processed"] == 1 and out["metrics"]["items_failed"] == 1
    assert out["metrics"]["input_source"] == "speech_ingestion"