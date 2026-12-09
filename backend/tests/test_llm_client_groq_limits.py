"""Groq limits are per organization: keys from one Groq account share one allowance. The client reports
which limit was hit (from Groq's own message), the organization and how many keys it tried; stops
rotating once a second key shows the same organization; and waits out a short per-minute limit once."""
import json
from unittest.mock import patch

import httpx
import pytest

from backend.app.recipes.agents import llm_client as lc

KEYS19 = [f"gsk_key_{i}" for i in range(1, 20)]


def resp(status, message=None, headers=None, content="ok"):
    if status == 200:
        body = {"choices": [{"message": {"content": content}, "finish_reason": "stop"}]}
    else:
        body = {"error": {"message": message or "error", "type": "tokens", "code": "rate_limit_exceeded"}} \
            if status in (413, 429) else {"error": {"message": message or "error", "type": "invalid_request_error"}}
    return httpx.Response(status, content=json.dumps(body).encode(), headers=headers or {},
                          request=httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions"))


def tpd(org="org_abc", used=199800):
    return (f"Rate limit reached for model `openai/gpt-oss-20b` in organization `{org}` service tier `on_demand` "
            f"on tokens per day (TPD): Limit 200000, Used {used}, Requested 6200. Please try again in 7m2.5s.")


def tpm(org="org_abc"):
    return (f"Rate limit reached for model `openai/gpt-oss-20b` in organization `{org}` service tier `on_demand` "
            f"on tokens per minute (TPM): Limit 8000, Used 7900, Requested 900. Please try again in 1.2s.")


def call(responses, keys=KEYS19, sleeps=None, env=None):
    posted = []

    def fake_post(url, headers=None, json=None, timeout=None):
        posted.append(headers["Authorization"].split()[-1])
        r = responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    with patch.object(lc.httpx, "post", side_effect=fake_post), \
            patch.object(lc, "_collect_groq_keys", return_value=list(keys)), \
            patch.object(lc.time, "sleep", side_effect=lambda s: (sleeps if sleeps is not None else []).append(s)), \
            patch.dict("os.environ", env or {}):
        out = lc._call_groq("sys", "user", None, 0.2, 100, 10)
    return out, posted


def test_keys_of_one_organization_stop_after_the_second_and_say_why():
    out, posted = call([resp(429, tpd()) for _ in range(19)])
    assert posted == ["gsk_key_1", "gsk_key_2"]                           # not 19 failing calls
    r = out["reason"]
    assert not out["ok"] and r.startswith("Groq: Token/rate limit exhausted (HTTP 429)")
    assert "tokens per day (TPD) limit 200000, used 199800, requested 6200 in organization org_abc" in r
    assert "tried 2 of 19 keys" in r and "same Groq organization org_abc" in r
    assert "retry in 422s" in r                                           # 7m2.5s, not waited (daily limit)


def test_keys_of_different_organizations_keep_rotating_until_one_answers():
    out, posted = call([resp(429, tpd("org_a")), resp(429, tpd("org_b")), resp(200, content="hello")])
    assert out["ok"] and out["content"] == "hello" and len(posted) == 3
    out, posted = call([resp(429, tpd(o)) for o in ("org_a", "org_b", "org_c")], keys=KEYS19[:3])
    assert "tried 3 of 3 keys across 3 organizations" in out["reason"] and "same Groq organization" not in out["reason"]


def test_short_per_minute_limit_is_waited_out_once():
    sleeps = []
    out, posted = call([resp(429, tpm(), {"retry-after": "2"}), resp(429, tpm(), {"retry-after": "2"}),
                        resp(200, content="after wait")], keys=KEYS19[:2], sleeps=sleeps)
    assert out["ok"] and out["content"] == "after wait"
    assert sleeps == [2.0] and posted == ["gsk_key_1", "gsk_key_2", "gsk_key_2"]   # retried with the last limited key


def test_no_wait_for_long_or_daily_limits_or_when_waiting_is_off():
    sleeps = []
    out, _ = call([resp(429, tpm(), {"retry-after": "30"})], keys=KEYS19[:1], sleeps=sleeps)
    assert sleeps == [] and "retry in 30s" in out["reason"]               # longer than the 8s default
    out, _ = call([resp(429, tpm(), {"retry-after": "30"}), resp(200)], keys=KEYS19[:1], sleeps=sleeps,
                  env={"GROQ_MAX_RETRY_WAIT_S": "60"})
    assert sleeps == [30.0] and out["ok"]                                  # the wait limit is configurable
    sleeps.clear()
    out, _ = call([resp(429, tpm(), {"retry-after": "1"})], keys=KEYS19[:1], sleeps=sleeps,
                  env={"GROQ_MAX_RETRY_WAIT_S": "0"})
    assert sleeps == [] and not out["ok"]
    out, _ = call([resp(429, tpd(), {"retry-after": "1"})], keys=KEYS19[:1], sleeps=sleeps)
    assert sleeps == [] and not out["ok"]                                  # a daily limit is never waited for


def test_wait_time_from_the_message_and_a_retry_that_is_limited_again():
    sleeps = []
    out, posted = call([resp(429, tpm()), resp(429, tpm().replace("1.2s", "40s"))], keys=KEYS19[:1], sleeps=sleeps)
    assert sleeps == [1.2] and len(posted) == 2                            # 'try again in 1.2s', no header
    assert "retry in 40s" in out["reason"]                                 # the second answer is reported


def test_request_too_large_is_not_rotated():
    msg = ("Request too large for model `openai/gpt-oss-20b` in organization `org_abc` service tier `on_demand` "
           "on tokens per minute (TPM): Limit 8000, Requested 33128, please reduce your message size and try again.")
    out, posted = call([resp(413, msg)])
    assert len(posted) == 1 and "Request too large" in out["reason"] and "HTTP 413" in out["reason"]
    assert "limit 8000, requested 33128" in out["reason"] and "shorten the prompt" in out["reason"]


def test_invalid_keys_rotate_and_are_counted():
    out, posted = call([resp(401, "Invalid API Key")] * 3, keys=KEYS19[:3])
    assert len(posted) == 3 and out["reason"] == "Groq: Invalid or unauthorized API key (HTTP 401) (all 3 keys)"
    out, _ = call([resp(401, "Invalid API Key"), resp(200, content="fine")], keys=KEYS19[:2])
    assert out["ok"] and out["content"] == "fine"
    out, _ = call([resp(401, "Invalid API Key"), resp(429, tpd())], keys=KEYS19[:2])
    assert "1 key(s) invalid" in out["reason"] and "tried 2 of 2 keys" in out["reason"]


def test_unparseable_limit_messages_still_rotate_and_report():
    out, posted = call([resp(429, "slow down")] * 3, keys=KEYS19[:3])
    assert len(posted) == 3 and "tried 3 of 3 keys" in out["reason"] and "slow down" in out["reason"]
    out, posted = call([resp(429, "slow down")], keys=KEYS19[:1])
    assert "tried 1 of 1 key;" not in out["reason"] and "tried 1 of 1 key" in out["reason"]


def test_other_errors_and_network_failures_stop_at_once():
    out, posted = call([resp(500, "boom")])
    assert len(posted) == 1 and "Provider server error (HTTP 500)" in out["reason"]
    # a body that mentions tokens is not a rate limit unless the status says so
    assert lc._classify_http_error(400, '{"error": {"message": "max_tokens must be at most 8192"}}') == "API error (HTTP 400)"
    assert lc._classify_http_error(400, "quota exceeded") == "Token/rate limit exhausted (HTTP 400)"
    assert lc._classify_http_error(429, "") == "Token/rate limit exhausted (HTTP 429)"     # status alone decides
    assert lc._classify_http_error(403, "rate limit") == "Invalid or unauthorized API key (HTTP 403)"
    assert lc._classify_http_error(400, "invalid_api_key") == "Invalid or unauthorized API key (HTTP 400)"
    assert lc._classify_http_error(400, "API key not valid. Please pass a valid API key.") == \
        "Invalid or unauthorized API key (HTTP 400)"                      # Gemini's wording
    out, posted = call([httpx.ConnectTimeout("timed out")])
    assert len(posted) == 1 and "timed out" in out["reason"].lower()
    out, posted = call([resp(200, content=""), resp(200, content="")], keys=KEYS19[:2])
    assert out["reason"] == "Groq (all 2 keys failed): Empty response content (model used all tokens in reasoning)"


@pytest.mark.parametrize("text,seconds", [("7m2.5s", 422.5), ("450ms", 0.45), ("2h", 7200.0), ("3", 3.0),
                                          ("1m5.5s", 65.5), ("", None), ("soon", None)])
def test_seconds(text, seconds):
    assert lc._seconds(text) == seconds


def test_call_live_llm_passes_the_detail_on():
    with patch.object(lc, "_call_groq", return_value={"ok": False, "reason": "Groq: ... tried 2 of 19 keys"}), \
            patch.object(lc, "_call_gemini", return_value={"ok": False, "reason": "Gemini: 429"}), \
            patch.object(lc, "_call_openai", return_value={"ok": False, "reason": "Missing OPENAI_API_KEY in .env"}):
        res = lc.call_live_llm("s", "u")
    assert "tried 2 of 19 keys" in res["fallback_reason"] and res["execution_mode"] == "OFFLINE_FALLBACK"
