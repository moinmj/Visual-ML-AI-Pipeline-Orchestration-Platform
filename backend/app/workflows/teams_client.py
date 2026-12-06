"""
Microsoft Teams plumbing for the Teams chatbot (workflows/teams_router.py).

  verify_outgoing_hmac   checks an Outgoing Webhook call: Authorization: HMAC <base64 HMAC-SHA256 of
                         the raw body, keyed with the base64-decoded security token>
  verify_bot_token       checks a Bot Framework call: an RS256 JWT signed with a key from the Bot
                         Framework's published key set, issued by api.botframework.com, for this
                         bot's App ID, not expired, and for the serviceUrl the activity names
  bot_access_token       the token this bot uses to send (client credentials, cached until expiry)
  send_typing / send_reply        Bot Framework Connector calls into the user's conversation
  post_to_channel        posts an answer through an Incoming Webhook / Workflows URL (Adaptive Card)

Only the standard library, httpx and cryptography (already used by core/crypto.py) are needed.
"""
import base64
import hashlib
import hmac
import json
import time
from typing import Any, Dict, Optional, Tuple

import httpx

from backend.app.core.logging import logger

BOT_OPENID_URL = "https://login.botframework.com/v1/.well-known/openidconfiguration"
BOT_ISSUER = "https://api.botframework.com"
BOT_SCOPE = "https://api.botframework.com/.default"
TOKEN_URL = "https://login.microsoftonline.com/{tenant}/oauth2/v2.0/token"
KEYS_TTL_S = 24 * 3600
CLOCK_SKEW_S = 300
MAX_TEAMS_TEXT = 25000       # Teams' message limit is ~28 KB

_keys_cache: Dict[str, Any] = {"at": 0.0, "keys": {}}
_token_cache: Dict[Tuple[str, str], Tuple[str, float]] = {}


class TeamsAuthError(Exception):
    pass


# ── Outgoing Webhook ────────────────────────────────────────────────────────────────────
def verify_outgoing_hmac(security_token: str, body: bytes, authorization: Optional[str]) -> bool:
    if not security_token or not authorization or not authorization.startswith("HMAC "):
        return False
    try:
        key = base64.b64decode(security_token)
    except Exception:
        return False
    expected = base64.b64encode(hmac.new(key, body, hashlib.sha256).digest()).decode()
    return hmac.compare_digest(expected, authorization[5:].strip())


# ── Bot Framework inbound token ─────────────────────────────────────────────────────────
def _b64url(data: str) -> bytes:
    return base64.urlsafe_b64decode(data + "=" * (-len(data) % 4))


async def _signing_keys(force: bool = False) -> Dict[str, Any]:
    if not force and _keys_cache["keys"] and time.time() - _keys_cache["at"] < KEYS_TTL_S:
        return _keys_cache["keys"]
    async with httpx.AsyncClient(timeout=10) as client:
        meta = (await client.get(BOT_OPENID_URL)).json()
        jwks = (await client.get(meta["jwks_uri"])).json()
    keys = {k["kid"]: k for k in jwks.get("keys") or [] if k.get("kid") and k.get("kty") == "RSA"}
    _keys_cache.update(at=time.time(), keys=keys)
    return keys


def _verify_rs256(signing_input: bytes, signature: bytes, jwk: Dict[str, Any]) -> bool:
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import padding, rsa
    n = int.from_bytes(_b64url(jwk["n"]), "big")
    e = int.from_bytes(_b64url(jwk["e"]), "big")
    try:
        rsa.RSAPublicNumbers(e, n).public_key().verify(signature, signing_input, padding.PKCS1v15(), hashes.SHA256())
        return True
    except InvalidSignature:
        return False


async def verify_bot_token(authorization: Optional[str], app_id: str, service_url: str,
                           now: Optional[float] = None) -> Dict[str, Any]:
    """The token's claims, or TeamsAuthError."""
    if not app_id:
        raise TeamsAuthError("The Teams Trigger has no Microsoft App ID.")
    if not authorization or not authorization.lower().startswith("bearer "):
        raise TeamsAuthError("Missing bearer token.")
    token = authorization.split(" ", 1)[1].strip()
    try:
        head_b64, body_b64, sig_b64 = token.split(".")
        header = json.loads(_b64url(head_b64))
        claims = json.loads(_b64url(body_b64))
        signature = _b64url(sig_b64)
    except Exception:
        raise TeamsAuthError("Malformed token.")
    if header.get("alg") != "RS256":
        raise TeamsAuthError("Unexpected token algorithm.")
    keys = await _signing_keys()
    jwk = keys.get(header.get("kid"))
    if jwk is None:                       # keys rotate: fetch once more before refusing
        jwk = (await _signing_keys(force=True)).get(header.get("kid"))
    if jwk is None or not _verify_rs256(f"{head_b64}.{body_b64}".encode(), signature, jwk):
        raise TeamsAuthError("Bad token signature.")
    t = time.time() if now is None else now
    if claims.get("iss") != BOT_ISSUER:
        raise TeamsAuthError("Token not issued by the Bot Framework.")
    if claims.get("aud") != app_id:
        raise TeamsAuthError("Token is for another bot.")
    if float(claims.get("exp", 0)) < t - CLOCK_SKEW_S or float(claims.get("nbf", 0)) > t + CLOCK_SKEW_S:
        raise TeamsAuthError("Token expired.")
    claim_url = str(claims.get("serviceurl") or claims.get("serviceUrl") or "")
    if claim_url and claim_url.rstrip("/") != str(service_url or "").rstrip("/"):
        raise TeamsAuthError("Token is for another service URL.")
    return claims


# ── Bot Framework outbound ──────────────────────────────────────────────────────────────
async def bot_access_token(app_id: str, app_password: str, tenant: str = "") -> str:
    key = (app_id, tenant or "botframework.com")
    cached = _token_cache.get(key)
    if cached and cached[1] > time.time() + 60:
        return cached[0]
    async with httpx.AsyncClient(timeout=10) as client:
        resp = await client.post(TOKEN_URL.format(tenant=key[1]), data={
            "grant_type": "client_credentials", "client_id": app_id, "client_secret": app_password, "scope": BOT_SCOPE})
    if resp.status_code != 200:
        raise TeamsAuthError(f"Could not get a bot token (HTTP {resp.status_code}): {resp.text[:200]}")
    data = resp.json()
    _token_cache[key] = (data["access_token"], time.time() + float(data.get("expires_in", 3600)))
    return data["access_token"]


async def _post_activity(service_url: str, conversation_id: str, activity: Dict[str, Any], token: str,
                         reply_to_id: str = "") -> Dict[str, Any]:
    base = f"{service_url.rstrip('/')}/v3/conversations/{conversation_id}/activities"
    url = f"{base}/{reply_to_id}" if reply_to_id else base
    async with httpx.AsyncClient(timeout=15) as client:
        resp = await client.post(url, json=activity, headers={"Authorization": f"Bearer {token}"})
    if resp.status_code >= 300:
        raise RuntimeError(f"Teams refused the reply (HTTP {resp.status_code}): {resp.text[:200]}")
    try:
        return resp.json()
    except Exception:
        return {}


async def send_typing(activity: Dict[str, Any], token: str) -> None:
    await _post_activity(activity["serviceUrl"], activity["conversation"]["id"],
                         {"type": "typing", "from": activity.get("recipient"), "recipient": activity.get("from")}, token)


async def send_reply(activity: Dict[str, Any], text: str, token: str) -> Dict[str, Any]:
    reply = {
        "type": "message", "text": text[:MAX_TEAMS_TEXT], "textFormat": "markdown",
        "from": activity.get("recipient"), "recipient": activity.get("from"),
        "conversation": activity.get("conversation"), "replyToId": activity.get("id"),
    }
    return await _post_activity(activity["serviceUrl"], activity["conversation"]["id"], reply, token,
                                reply_to_id=str(activity.get("id") or ""))


# ── Incoming Webhook / Workflows URL ────────────────────────────────────────────────────
def adaptive_card_message(text: str, title: str = "") -> Dict[str, Any]:
    body = ([{"type": "TextBlock", "text": title, "weight": "Bolder", "wrap": True}] if title else [])
    body.append({"type": "TextBlock", "text": text[:MAX_TEAMS_TEXT], "wrap": True})
    return {"type": "message", "attachments": [{
        "contentType": "application/vnd.microsoft.card.adaptive", "contentUrl": None,
        "content": {"$schema": "http://adaptivecards.io/schemas/adaptive-card.json", "type": "AdaptiveCard",
                    "version": "1.4", "body": body}}]}


async def post_to_channel(webhook_url: str, text: str, title: str = "") -> None:
    if not str(webhook_url or "").startswith("https://"):
        raise RuntimeError("Reply Webhook URL must be an https:// Incoming Webhook or Workflows URL.")
    async with httpx.AsyncClient(timeout=15) as client:
        resp = await client.post(webhook_url, json=adaptive_card_message(text, title))
    if resp.status_code >= 300:
        raise RuntimeError(f"Teams webhook refused the message (HTTP {resp.status_code}): {resp.text[:200]}")
    logger.debug("Teams: answer posted through the reply webhook.")
