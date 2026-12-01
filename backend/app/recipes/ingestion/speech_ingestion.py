"""
Speech Ingestion node (Ingestion & Orchestration -> File & Web Ingestion).

The ONE place where audio enters the pipeline for the Speech-to-Text recipe. The recipe does no
ingestion at all: it only transcribes what this node hands it.

What this node does (all of it ingestion, none of it transcription):
  * picks the audio      - 'audio_files' chosen from the caller's unstructured/ folder
  * checks the audio     - tenant folder, extension, size and file signature, WITHOUT downloading the file
  * tags the audio       - 'source_type' says what kind of audio each row is
  * hands it over        - a table, one row per audio file, for the Speech-to-Text node

Modes (the 'mode' setting):
  upload   audio files picked from unstructured/                         <- implemented
  (live microphone and meeting audio are added later, as further modes of this same node)

Output table (the contract with the Speech-to-Text recipe; names live in recipes/vision/speech_to_text.py):
  audio_path       the picked unstructured/ key
  source_type      "upload"
  file_name        last part of the path
  extension        wav / mp3 / m4a / flac / ogg
  size_bytes       size of the object in storage
  ingestion_error  None when the file passed every check, otherwise the reason it was refused

One bad file does not fail the run (it becomes a row with ingestion_error, like the other media
recipes), but a run where NO file is usable fails here, so the transcription node never starts empty.
Only a path travels in the table, never the audio bytes: audio files can be 200 MB each.

Place this file at:  backend/app/recipes/ingestion/speech_ingestion.py
Also register it (see the three small edits in the hand-over notes):
  recipes/ingestion/__init__.py, recipes/__init__.py, recipes/base/registry.py (_RECIPE_GROUPS)
"""
from typing import Any, Dict, List, Optional

import pandas as pd

from backend.app.core import media_types as mt
from backend.app.recipes.base.recipe import BaseRecipe, RecipePort
from backend.app.recipes.vision import _common as c
from backend.app.recipes.vision import object_detection as od
from backend.app.recipes.vision.speech_to_text import (
    AUDIO_PATH_COLUMN,
    INGESTION_ERROR_COLUMN,
    SOURCE_TYPE_COLUMN,
    SOURCE_UPLOAD,
)

MODES = (SOURCE_UPLOAD,)
DEFAULT_MODE = SOURCE_UPLOAD
_HEAD_BYTES = 64  # enough for every signature check in media_types.looks_like


def _object_size(key: str) -> int:
    """Size of the stored audio file in bytes (one HEAD request), so oversized files are never downloaded."""
    from backend.app.core.config import settings
    from backend.app.infrastructure.storage.ozone_client import get_s3_client

    try:
        return int(get_s3_client().head_object(Bucket=settings.OZONE_BUCKET, Key=key)["ContentLength"])
    except Exception:
        raise ValueError("Audio not found or not readable")


def _read_head(key: str) -> bytes:
    """Only the first bytes of the file (ranged GET), to check that the content matches the extension."""
    from backend.app.core.config import settings
    from backend.app.infrastructure.storage.ozone_client import get_s3_client

    try:
        resp = get_s3_client().get_object(Bucket=settings.OZONE_BUCKET, Key=key, Range=f"bytes=0-{_HEAD_BYTES - 1}")
        return resp["Body"].read()
    except Exception:
        raise ValueError("Audio not found or not readable")


def inspect_upload(value: Any, tenant_id: int) -> Dict[str, Any]:
    """
    Runs every check on one picked file without downloading it.
    Returns {"extension", "size_bytes"}; raises ValueError (short reason) or PermissionError if a check fails.
    """
    if c.is_empty(value):
        raise ValueError("Empty audio path")
    key = od._unstructured_key(str(value), tenant_id)  # must sit directly inside THIS tenant's unstructured/ folder
    ext = mt.extension_of(key)
    if mt.kind_for_extension(ext) != "audio":
        raise ValueError(f"Unsupported audio type: {ext or 'none'}")
    max_bytes = mt.MEDIA_KINDS["audio"]["max_bytes"]
    size = _object_size(key)
    if size > max_bytes:
        raise ValueError(f"Audio is larger than {max_bytes // mt.MB} MB")
    if not mt.looks_like(ext, _read_head(key)):
        raise ValueError(f"File content does not look like a .{ext} file")
    return {"extension": ext, "size_bytes": size}


class SpeechIngestionRecipe(BaseRecipe):
    recipe_id = "speech_ingestion"
    name = "Speech Ingestion"
    version = "1.0.0"
    category = "ingestion"
    group = "Ingestion & Orchestration"
    subgroup = "File & Web Ingestion"
    media_type = "audio"  # the frontend filters the file picker by this
    description = "Brings audio into the pipeline and hands it to Speech-to-Text."
    input_types: List[str] = []
    output_types = ["dataframe"]

    inputs: List[RecipePort] = []
    outputs = [
        RecipePort(
            id="output",
            label="Audio",
            type="dataframe",
            description="One row per audio file: audio_path, source_type, file_name, extension, size_bytes, ingestion_error",
        )
    ]

    def get_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "select", "title": "Input Mode", "input_type": "dropdown",
                    "enum": list(MODES), "default": DEFAULT_MODE,
                    "description": "Where the audio comes from. upload = audio files picked from your uploaded files.",
                },
                **c.source_schema("audio"),
            },
            "required": [],
        }

    def validate_config(self, config: Dict[str, Any]) -> List[str]:
        errors: List[str] = []
        mode = config.get("mode", DEFAULT_MODE)
        if mode not in MODES:
            errors.append(f"Unknown mode '{mode}'. Choose one of: {', '.join(MODES)}.")
        elif mode == SOURCE_UPLOAD:
            errors.extend(c.validate_source(config, "audio"))
        return errors

    def execute(self, inputs: Dict[str, Any], config: Dict[str, Any], context: Optional[Any] = None) -> Dict[str, Any]:
        errors = self.validate_config(config)
        if errors:
            raise ValueError("; ".join(errors))
        tenant_id = c.require_tenant(config, self.name, "audio files")
        mode = config.get("mode", DEFAULT_MODE)
        # only "upload" exists today; each later mode gets its own _ingest_<mode> method
        return self._ingest_upload(config, tenant_id, mode)

    # ------------------------------------------------------------------ upload mode
    def _ingest_upload(self, config: Dict[str, Any], tenant_id: int, mode: str) -> Dict[str, Any]:
        files = list(dict.fromkeys(c.image_files(config, "audio")))  # picked order, duplicates dropped
        limit = c.max_per_run("audio")
        if len(files) > limit:
            raise ValueError(f"Too many audio files ({len(files)}). The limit is {limit} per run.")

        rows: List[Dict[str, Any]] = []
        for f in files:
            row: Dict[str, Any] = {
                AUDIO_PATH_COLUMN: f, SOURCE_TYPE_COLUMN: SOURCE_UPLOAD, "file_name": f.rsplit("/", 1)[-1],
                "extension": None, "size_bytes": None, INGESTION_ERROR_COLUMN: None,
            }
            try:
                row.update(inspect_upload(f, tenant_id))
            except Exception as e:  # one bad file must not fail the whole run
                row[INGESTION_ERROR_COLUMN] = c.safe_error(e)
            rows.append(row)

        failed = [r for r in rows if r[INGESTION_ERROR_COLUMN]]
        if len(failed) == len(rows):
            raise ValueError(f"No usable audio file. {failed[0][INGESTION_ERROR_COLUMN]}")

        out_df = pd.DataFrame(rows, columns=[
            AUDIO_PATH_COLUMN, SOURCE_TYPE_COLUMN, "file_name", "extension", "size_bytes", INGESTION_ERROR_COLUMN,
        ])
        metrics = {
            "task_type": "speech_ingestion",
            "mode": mode,
            "source_type": SOURCE_UPLOAD,
            "items_ingested": len(rows) - len(failed),
            "items_failed": len(failed),
            "total_size_bytes": int(sum(r["size_bytes"] or 0 for r in rows)),
            "errors_sample": [r[INGESTION_ERROR_COLUMN] for r in failed[:5]],
            "preview_items": [
                c.preview_item(
                    original=r[AUDIO_PATH_COLUMN], error=r[INGESTION_ERROR_COLUMN],
                    source_type=r[SOURCE_TYPE_COLUMN], extension=r["extension"], size_bytes=r["size_bytes"],
                )
                for r in rows
            ],
        }
        return {"dataframe": out_df, "metrics": metrics, "output_summary": metrics, "task_type": "speech_ingestion"}

    def to_code(self, config: Dict[str, Any]) -> str:
        files = c.image_files(config, "audio")
        return (
            "import pandas as pd\n\n"
            "# Speech Ingestion (upload): the table the Speech-to-Text node receives\n"
            f"audio = pd.DataFrame({{'audio_path': {files!r}, 'source_type': 'upload'}})"
        )