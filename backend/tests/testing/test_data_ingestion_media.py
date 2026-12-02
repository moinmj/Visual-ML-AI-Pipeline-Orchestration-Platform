"""Data Ingestion node (csv_loader): tables still load as before, and audio / image / video files no longer fail -
they become a one-row file-reference table. Storage and Whisper are mocked; tenant/path rules are the real ones."""
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from backend.app.core.config import settings
from backend.app.recipes.ingestion import media_reference as mr
from backend.app.recipes.ingestion.csv_loader import CSVLoaderRecipe
from backend.app.recipes.vision.speech_to_text import SpeechToTextRecipe

WAV_HEAD = b"RIFF\x00\x00\x00\x00WAVEfmt "
PNG_HEAD = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
MP4_HEAD = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00"
BAD_HEAD = b"MZ\x90\x00 this is an exe"


@pytest.fixture(autouse=True)
def _bucket(monkeypatch):
    monkeypatch.setattr(settings, "OZONE_BUCKET", "bkt")


def _storage(size=2048, head=WAV_HEAD):
    return (patch.object(mr, "_object_size", return_value=size), patch.object(mr, "_read_head", return_value=head))


def _load(path, tenant=4, **storage):
    p_size, p_head = _storage(**storage)
    with p_size, p_head:
        return CSVLoaderRecipe().execute({}, {"storage_path": path, "tenant_id": tenant})


def test_is_media_path():
    assert mr.is_media_path("s3://bkt/ml-workflow/t4/unstructured/a.WAV") and mr.is_media_path("x/a.mp4")
    assert not mr.is_media_path("s3://bkt/ml-workflow/t4/datasets/a.csv") and not mr.is_media_path("")
    assert not mr.is_media_path(None) and not mr.is_media_path("a.svg")      # svg is never allowed


def test_the_failing_case_from_the_run_log_now_loads():
    out = _load("s3://bkt/ml-workflow/t4/unstructured/good_morning_team.wav")
    row = out["dataframe"].iloc[0]
    assert len(out["dataframe"]) == 1
    assert row["file_path"] == "unstructured/good_morning_team.wav" == row["audio_path"]
    assert (row["media_type"], row["source_type"], row["extension"], row["size_bytes"]) == ("audio", "upload", "wav", 2048)
    assert row["file_name"] == "good_morning_team.wav" and row["ingestion_error"] is None


@pytest.mark.parametrize("name, head, kind", [("pic.png", PNG_HEAD, "image"), ("clip.mp4", MP4_HEAD, "video")])
def test_image_and_video_get_their_own_path_column(name, head, kind):
    df = _load(f"s3://bkt/ml-workflow/t4/unstructured/{name}", head=head)["dataframe"]
    assert df[f"{kind}_path"].iloc[0] == f"unstructured/{name}" and df["media_type"].iloc[0] == kind
    assert [c for c in df.columns if c.endswith("_path")] == ["file_path", f"{kind}_path"]


def test_tables_still_load_through_the_normal_reader():
    table = pd.DataFrame({"a": [1, 2]})
    with patch("backend.app.infrastructure.storage.storage_manager.storage_manager.read_dataframe", return_value=table) as read, \
         patch.object(mr, "load_media_reference", side_effect=AssertionError("tables must not take the media path")):
        out = CSVLoaderRecipe().execute({}, {"storage_path": "s3://bkt/ml-workflow/t4/datasets/a.csv", "tenant_id": 4})
    assert out["dataframe"] is table and read.call_count == 1


def test_the_media_file_is_never_downloaded():
    with patch("backend.app.infrastructure.storage.ozone_client.get_file_bytes_from_ozone",
               side_effect=AssertionError("only HEAD / first bytes may be read")):
        _load("s3://bkt/ml-workflow/t4/unstructured/a.wav")


@pytest.mark.parametrize("path, reason", [
    ("s3://bkt/ml-workflow/t5/unstructured/a.wav", "outside this tenant"),        # another tenant's file
    ("s3://bkt/ml-workflow/t4/datasets/a.wav", "picked from unstructured/"),      # media outside unstructured/
    ("s3://bkt/ml-workflow/t4/unstructured/sub/a.wav", "picked from unstructured/"),
    ("s3://other/ml-workflow/t4/unstructured/a.wav", "not in this platform"),
])
def test_paths_that_are_not_allowed_fail_with_the_reason(path, reason):
    with pytest.raises(RuntimeError, match=reason):
        _load(path)


def test_oversized_and_renamed_files_fail():
    with pytest.raises(RuntimeError, match="Audio is larger than 200 MB"):
        _load("s3://bkt/ml-workflow/t4/unstructured/a.wav", size=200 * 1024 * 1024 + 1)
    with pytest.raises(RuntimeError, match="does not look like a .wav"):
        _load("s3://bkt/ml-workflow/t4/unstructured/a.wav", head=BAD_HEAD)


def test_a_media_file_needs_a_tenant():
    with pytest.raises(RuntimeError, match="tenant is required"):
        _load("s3://bkt/ml-workflow/t4/unstructured/a.wav", tenant=None)


def test_missing_file_fails_clearly():
    with patch.object(mr, "_object_size", side_effect=ValueError("Audio not found or not readable")):
        with pytest.raises(RuntimeError, match="Audio not found"):
            CSVLoaderRecipe().execute({}, {"storage_path": "s3://bkt/ml-workflow/t4/unstructured/gone.wav", "tenant_id": 4})


def test_data_ingestion_feeds_speech_to_text_end_to_end():
    ref = _load("s3://bkt/ml-workflow/t4/unstructured/good_morning_team.wav")["dataframe"]
    segs = [SimpleNamespace(start=0.0, end=2.0, text=" Good morning team. ", avg_logprob=-0.1)]
    model = MagicMock()
    model.transcribe.side_effect = lambda *a, **k: (iter(segs), SimpleNamespace(language="en", language_probability=0.99, duration=2.0))
    with patch("backend.app.recipes.vision._common.read_media_bytes", return_value=(b"RIFFxxxxWAVE", "wav")) as read, \
         patch("backend.app.recipes.vision.speech_to_text._load_model", return_value=(model, threading.Lock())):
        out = SpeechToTextRecipe().execute({"dataframe": ref}, {"tenant_id": 4})
    assert out["dataframe"]["transcript"].iloc[0] == "Good morning team."
    assert read.call_args[0] == ("unstructured/good_morning_team.wav", 4, True, "audio")