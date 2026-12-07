"""
Signed callback URLs for Voice AI calls.

When the Voice AI Agent places a call it gives the provider a URL to call when the call ends:
    {BACKEND_PUBLIC_URL}/api/v1/voice/callback/{token}
The token carries who placed the call (tenant, workflow, run, node, provider) and is signed with
the server's SECRET_KEY, so the public endpoint can trust it without a login and nobody can
forge transcripts into another tenant's records.
"""
import base64
import hashlib
import hmac
import json
import time
from typing import Any, Dict, Optional

from backend.app.core.config import settings

TOKEN_TTL_SECONDS = 14 * 24 * 3600   # providers may retry, and calls can be scheduled for later


def _sign(body: str) -> str:
    return hmac.new(settings.SECRET_KEY.encode(), f"voice-callback:{body}".encode(), hashlib.sha256).hexdigest()[:40]


def make_callback_token(
    tenant_id: Optional[int],
    workflow_id: Optional[str],
    execution_id: Optional[str],
    node_id: Optional[str],
    provider: str,
) -> str:
    claims = {"t": tenant_id, "w": workflow_id, "e": execution_id, "n": node_id, "p": provider, "iat": int(time.time())}
    body = base64.urlsafe_b64encode(json.dumps(claims, separators=(",", ":")).encode()).decode().rstrip("=")
    return f"{body}.{_sign(body)}"


def read_callback_token(token: str) -> Optional[Dict[str, Any]]:
    """The token's claims, or None if it is malformed, forged or expired."""
    try:
        body, sig = token.rsplit(".", 1)
    except ValueError:
        return None
    if not hmac.compare_digest(sig, _sign(body)):
        return None
    try:
        claims = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
    except Exception:
        return None
    if not isinstance(claims, dict) or time.time() - int(claims.get("iat", 0)) > TOKEN_TTL_SECONDS:
        return None
    return claims


def callback_url(token: str) -> Optional[str]:
    """Public URL for the token, or None when the server has no public https address
    (both Bland and Vapi only call https URLs)."""
    base = str(settings.BACKEND_PUBLIC_URL or "").rstrip("/")
    if not base.startswith("https://"):
        return None
    return f"{base}{settings.API_V1_STR}/voice/callback/{token}"