"""
Clarification sessions: when the builder asks questions, what it understood so far is kept under a
clarification_id, so the user's answers continue from there instead of starting over.

Kept: the understood request (before any answer was applied), the source summaries and row
samples (so sources are not read again), the hints and the mode. Not kept: anything secret (the
summaries are the same masked ones the LLM sees; samples stay on this server).

A session resumes only for the same tenant, the same mode and the same sources (by a fingerprint
of their ids, recipes and settings); otherwise the request simply starts fresh. Sessions live in
this process's memory for SESSION_TTL_S, at most MAX_SESSIONS of them (oldest dropped first). With
several server processes an answer can land on another process: it then starts fresh, exactly as
before sessions existed.
"""
import copy
import hashlib
import json
import threading
import time
import uuid
from collections import OrderedDict
from typing import Any, Dict, Optional

SESSION_TTL_S = 30 * 60
MAX_SESSIONS = 200

_lock = threading.Lock()
_store: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()


def fingerprint(*parts: Any) -> str:
    """Stable fingerprint of the sources / canvas a request is about."""
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:32]


def _tenant() -> Any:
    try:
        from backend.app.core.tenant_context import get_current_tenant_id
        return get_current_tenant_id()
    except Exception:
        return None


def _prune(now: float) -> None:
    for cid in [c for c, e in _store.items() if now - e["at"] > SESSION_TTL_S]:
        _store.pop(cid, None)
    while len(_store) > MAX_SESSIONS:
        _store.popitem(last=False)


def save(data: Dict[str, Any], mode: str, sig: str, clarification_id: Optional[str] = None) -> str:
    """Keeps data (copied) and returns the clarification_id (reused when continuing a session)."""
    tenant = _tenant()
    old = _store.get(str(clarification_id)) if clarification_id else None
    # Continue the same id only for the same tenant, mode and sources; never overwrite another's session.
    same = old is not None and (old["tenant"], old["mode"], old["sig"]) == (tenant, mode, sig)
    cid = str(clarification_id) if same else f"clar_{uuid.uuid4().hex[:16]}"
    entry = {"at": time.time(), "tenant": tenant, "mode": mode, "sig": sig,
             "data": {k: (v if k == "frames" else copy.deepcopy(v)) for k, v in data.items()}}
    with _lock:
        _store[cid] = entry
        _store.move_to_end(cid)
        _prune(entry["at"])
    return cid


def load(clarification_id: Optional[str], mode: str, sig: str) -> Optional[Dict[str, Any]]:
    """The saved data, or None when there is no usable session for this request."""
    if not clarification_id:
        return None
    with _lock:
        _prune(time.time())
        entry = _store.get(str(clarification_id))
    if not entry or entry["mode"] != mode or entry["sig"] != sig or entry["tenant"] != _tenant():
        return None
    return {k: (v if k == "frames" else copy.deepcopy(v)) for k, v in entry["data"].items()}


def clear() -> None:
    with _lock:
        _store.clear()
