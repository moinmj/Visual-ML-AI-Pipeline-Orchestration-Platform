"""
Media reference table: how the Data Ingestion node (csv_loader) hands unstructured files to the pipeline.

A table node can only pass tables, and audio / image / video files can be up to 500 MB each, so the file
itself never travels. What travels is one row that points at it (the same idea as the Speech Ingestion node).

Columns of the table:
  file_path        the picked file as 'unstructured/<name>'
  audio_path / image_path / video_path
                   the same value under the column name the downstream recipes look for
                   (Speech-to-Text reads audio_path)
  media_type       audio / image / video
  source_type      "upload"
  file_name, extension, size_bytes
  ingestion_error  None (a file that fails any check raises instead, so the node fails with the reason)

Every check runs WITHOUT downloading the file: tenant folder, unstructured/ folder, extension, size (HEAD)
and file signature (first bytes only).

Place this file at:  backend/app/recipes/ingestion/media_reference.py
"""
from typing import Any, Dict

import pandas as pd

from backend.app.core import media_types as mt

HEAD_BYTES = 64  # enough for every signature check in media_types.looks_like
SOURCE_UPLOAD = "upload"


def is_media_path(value: Any) -> bool:
    """True when the path ends in an audio / image / video extension that the platform accepts."""
    return mt.kind_for_extension(mt.extension_of(str(value or ""))) is not None


def _object_size(key: str, kind: str) -> int:
    from backend.app.core.config import settings
    from backend.app.infrastructure.storage.ozone_client import get_s3_client

    try:
        return int(get_s3_client().head_object(Bucket=settings.OZONE_BUCKET, Key=key)["ContentLength"])
    except Exception:
        raise ValueError(f"{kind.title()} not found or not readable")


def _read_head(key: str, kind: str) -> bytes:
    from backend.app.core.config import settings
    from backend.app.infrastructure.storage.ozone_client import get_s3_client

    try:
        resp = get_s3_client().get_object(Bucket=settings.OZONE_BUCKET, Key=key, Range=f"bytes=0-{HEAD_BYTES - 1}")
        return resp["Body"].read()
    except Exception:
        raise ValueError(f"{kind.title()} not found or not readable")


def load_media_reference(value: Any, tenant_id: int) -> pd.DataFrame:
    """
    One-row reference table for one media file. Raises ValueError / PermissionError (with the reason)
    if the file is not allowed; the caller decides how to report it.
    """
    if tenant_id is None:
        raise PermissionError("A tenant is required to load media files")
    from backend.app.recipes.vision import object_detection as od

    key = od._unstructured_key(str(value), tenant_id)  # inside THIS tenant's unstructured/ folder, or refused
    ext = mt.extension_of(key)
    kind = mt.kind_for_extension(ext)
    if kind is None:
        raise ValueError(f"Unsupported file type: {ext or 'none'}")
    max_bytes = mt.MEDIA_KINDS[kind]["max_bytes"]
    size = _object_size(key, kind)
    if size > max_bytes:
        raise ValueError(f"{kind.title()} is larger than {max_bytes // mt.MB} MB")
    if not mt.looks_like(ext, _read_head(key, kind)):
        raise ValueError(f"File content does not look like a .{ext} file")

    relative = "unstructured/" + key.split(f"/{mt.UNSTRUCTURED_FOLDER}/", 1)[1]
    row: Dict[str, Any] = {
        "file_path": relative,
        f"{kind}_path": relative,
        "media_type": kind,
        "source_type": SOURCE_UPLOAD,
        "file_name": relative.rsplit("/", 1)[-1],
        "extension": ext,
        "size_bytes": size,
        "ingestion_error": None,
    }
    return pd.DataFrame([row])