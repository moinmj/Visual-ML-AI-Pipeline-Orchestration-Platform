"""Append-only audit log of everything the pipeline recommendation agent does.

Every event is one JSON object per line in ``logs/agent_recommendation.log`` (override the
folder with the ``AGENT_LOG_DIR`` environment variable). The file rotates at 10 MB and keeps
5 old files. Each line carries the time, the event name, the caller's tenant and user, and,
for background runs, the job id, so one run can be followed with a simple search such as
``findstr agent_<job id> logs\\agent_recommendation.log``.

Logging must never break the agent: any failure here is swallowed.
"""

import json
import logging
import os
import threading
from contextvars import ContextVar, Token
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from typing import Any, Optional

from backend.app.core.logging import logger as app_logger
from backend.app.core.tenant_context import get_current_tenant_id, get_current_user_id

LOG_FILE_NAME = "agent_recommendation.log"
_MAX_BYTES = 10 * 1024 * 1024
_BACKUP_COUNT = 5

_job_id: ContextVar[Optional[str]] = ContextVar("agent_audit_job_id", default=None)
_init_lock = threading.Lock()
_audit_logger: Optional[logging.Logger] = None
_disabled = False


def log_path() -> str:
    return os.path.join(os.getenv("AGENT_LOG_DIR") or "logs", LOG_FILE_NAME)


def set_audit_job(job_id: Optional[str]) -> Token:
    """Tag every audit line written in this context with ``job_id``."""
    return _job_id.set(job_id)


def reset_audit_job(token: Token) -> None:
    _job_id.reset(token)


def _get_audit_logger() -> Optional[logging.Logger]:
    global _audit_logger, _disabled
    if _audit_logger is not None or _disabled:
        return _audit_logger
    with _init_lock:
        if _audit_logger is not None or _disabled:
            return _audit_logger
        try:
            path = log_path()
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            file_logger = logging.getLogger("platform.agent_audit")
            file_logger.setLevel(logging.INFO)
            file_logger.propagate = False  # keep these JSON lines out of the console
            if not file_logger.handlers:
                handler = RotatingFileHandler(
                    path, maxBytes=_MAX_BYTES, backupCount=_BACKUP_COUNT, encoding="utf-8"
                )
                handler.setFormatter(logging.Formatter("%(message)s"))
                file_logger.addHandler(handler)
            _audit_logger = file_logger
            app_logger.info(f"Agent audit log writing to {os.path.abspath(path)}")
        except Exception as exc:
            _disabled = True
            app_logger.warning(f"Agent audit log disabled, could not open the log file: {exc}")
    return _audit_logger


def audit(event: str, **fields: Any) -> None:
    """Write one audit line. Extra keyword arguments become JSON fields."""
    try:
        file_logger = _get_audit_logger()
        if file_logger is None:
            return
        record = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "event": event,
            "tenant_id": get_current_tenant_id(),
            "user_id": get_current_user_id(),
        }
        job_id = _job_id.get()
        if job_id is not None:
            record["job_id"] = job_id
        record.update(fields)
        file_logger.info(json.dumps(record, default=str, ensure_ascii=False))
    except Exception:
        pass