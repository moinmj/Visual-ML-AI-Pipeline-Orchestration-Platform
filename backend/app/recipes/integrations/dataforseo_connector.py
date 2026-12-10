"""
DataForSEO Connector Recipe (Apps & Integrations -> Market & Reference Data).

Connects to DataForSEO API v3 using Basic Auth (login + password or Base64 token)
for:
  - Google Organic SERP Live (/v3/serp/google/organic/live/regular)
  - Backlinks Summary Live (/v3/backlinks/summary/live)
  - Keywords Search Volume Live (/v3/keywords_data/google_ads/search_volume/live)
"""

import base64
import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

import pandas as pd

from backend.app.core.logging import logger
from backend.app.recipes.base.recipe import BaseRecipe, RecipePort

DATAFORSEO_BASE = "https://api.dataforseo.com/v3"


def _get_credential(config_val: Any, env_name: str) -> str:
    val = str(config_val or "").strip()
    if val and not (set(val) <= {"•", "*"}):
        return val
    env_val = os.environ.get(env_name, "").strip()
    if env_val:
        return env_val
    try:
        from backend.app.core.config import settings
        return str(getattr(settings, env_name, "") or "").strip()
    except Exception:
        return ""


def _parse_domains(value: Any) -> List[str]:
    items = value if isinstance(value, list) else str(value or "").replace(";", ",").replace("\n", ",").split(",")
    out: List[str] = []
    for it in items:
        d = re.sub(r"^https?://", "", str(it).strip().lower()).split("/")[0].strip(".")
        if d and d not in out:
            out.append(d)
    return out


def _is_excluded_url(url: str, excluded_domains: List[str]) -> bool:
    if not excluded_domains:
        return False
    host = (urlparse(str(url)).hostname or "").lower().strip(".")
    if not host:
        return False
    return any(host == d or host.endswith("." + d) for d in excluded_domains)


def _is_google_host(host: str) -> bool:
    h = (host or "").lower().strip(".")
    return h == "google.com" or h.endswith(".google.com")


def _unwrap_google_redirect(url: str, domain: str = "") -> Tuple[str, str]:
    """Resolve Google SERP redirect wrappers (e.g. google.com/goto or /url) to the real publisher URL.

    Returns ("", "") if the URL is a Google redirect wrapper that could not be resolved,
    so callers can skip it instead of emitting a broken google.com redirect URL.
    """
    clean_url = str(url or "").strip()
    if not clean_url:
        return "", ""
    parsed = urlparse(clean_url)
    host = (parsed.hostname or "").lower().strip(".")
    path = (parsed.path or "").lower()
    if not (_is_google_host(host) and (path.startswith("/goto") or path.startswith("/url"))):
        return clean_url, str(domain or host).strip()

    # Fast path for /url?q=https://... or /url?url=https://...
    qs = parse_qs(parsed.query)
    for key in ("q", "url"):
        for candidate in qs.get(key, []):
            cand = str(candidate or "").strip()
            if cand.startswith(("http://", "https://")):
                cand_host = (urlparse(cand).hostname or "").lower().strip(".")
                if cand_host and not _is_google_host(cand_host):
                    return cand, cand_host

    # Follow HTTP redirects / meta-refresh for opaque tokens (e.g. google.com/goto?url=CAES...)
    try:
        import httpx
        resp = httpx.get(
            clean_url,
            follow_redirects=True,
            timeout=4.0,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
                )
            },
        )
        final_url = str(getattr(resp, "url", "") or "").strip()
        final_host = (urlparse(final_url).hostname or "").lower().strip(".")
        if final_url.startswith(("http://", "https://")) and final_host and not _is_google_host(final_host):
            return final_url, final_host
        body = getattr(resp, "text", "") or ""
        for pat in (
            r'<meta[^>]+http-equiv=["\']?refresh["\']?[^>]+content=["\'][^"\']*url=([^"\'\s>]+)',
            r'window\.location(?:\.href)?\s*=\s*["\'](https?://[^"\']+)["\']',
        ):
            m = re.search(pat, body, flags=re.IGNORECASE)
            if m:
                cand = m.group(1).strip()
                cand_host = (urlparse(cand).hostname or "").lower().strip(".")
                if cand.startswith(("http://", "https://")) and cand_host and not _is_google_host(cand_host):
                    return cand, cand_host
    except Exception:
        pass

    return "", ""


def _post_dataforseo(endpoint: str, payload: List[Dict[str, Any]], auth_header: str, timeout: float = 45.0) -> Dict[str, Any]:
    """POST to a DataForSEO v3 endpoint and return {"ok", "task_result", "cost", "error"}."""
    import httpx
    resp = None
    last_err = ""
    for attempt in range(2):
        try:
            resp = httpx.post(
                f"{DATAFORSEO_BASE}{endpoint}",
                headers={"Authorization": auth_header, "Content-Type": "application/json"},
                json=payload,
                timeout=timeout,
            )
            break
        except Exception as ex:
            last_err = f"{type(ex).__name__}: {ex}"[:300]
            if attempt == 0 and isinstance(ex, (httpx.ConnectError, httpx.ReadTimeout, httpx.ConnectTimeout)):
                continue
            return {"ok": False, "task_result": {}, "cost": 0.0, "error": last_err}
    if resp is None:
        return {"ok": False, "task_result": {}, "cost": 0.0, "error": last_err or "Request failed"}

    if resp.status_code != 200:
        return {"ok": False, "task_result": {}, "cost": 0.0, "error": f"DataForSEO HTTP {resp.status_code}: {resp.text[:200]}"}

    data = resp.json() if resp.content else {}
    if data.get("status_code") != 20000:
        return {"ok": False, "task_result": {}, "cost": float(data.get("cost") or 0.0),
                "error": f"DataForSEO error {data.get('status_code')}: {data.get('status_message', '')}"[:300]}

    tasks = data.get("tasks") or []
    task = tasks[0] if tasks and isinstance(tasks[0], dict) else {}
    if task.get("status_code") not in (20000, None):
        return {"ok": False, "task_result": {}, "cost": float(data.get("cost") or 0.0),
                "error": f"Task error {task.get('status_code')}: {task.get('status_message', '')}"[:300]}

    results = task.get("result") or []
    first_res = results[0] if results and isinstance(results[0], dict) else {}
    return {"ok": True, "task_result": first_res, "cost": float(data.get("cost") or task.get("cost") or 0.0), "error": ""}


class DataForSEOConnectorRecipe(BaseRecipe):
    recipe_id = "dataforseo_connector"
    name = "DataForSEO Connector"
    version = "1.0.0"
    category = "integrations"
    group = "Apps & Integrations"
    subgroup = "Market & Reference Data"
    description = (
        "Queries DataForSEO API v3 for live Google Organic SERP results, "
        "Backlinks & Domain Rank summaries, or Keyword search volumes."
    )
    input_types = ["dataframe"]
    output_types = ["dataframe"]

    inputs = [
        RecipePort(
            id="input",
            label="Input Dataset",
            type="dataframe",
            required=False,
            max_connections=1,
            description="Optional dataset containing queries, keywords, or target domains (one API call per row).",
        )
    ]

    outputs = [
        RecipePort(
            id="output",
            label="DataForSEO Results",
            type="dataframe",
            description="Enriched DataFrame with SERP results, backlink metrics, or keyword volumes.",
        )
    ]

    def get_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "operation": {
                    "type": "string",
                    "title": "Operation",
                    "input_type": "dropdown",
                    "enum": ["google_serp_organic", "backlinks_summary", "keywords_search_volume"],
                    "default": "google_serp_organic",
                    "description": "DataForSEO API v3 endpoint to call.",
                },
                "api_login": {
                    "type": "string",
                    "title": "API Login (optional if DATAFORSEO_LOGIN in .env)",
                    "input_type": "text",
                    "default": "",
                    "description": "Your DataForSEO API login (from app.dataforseo.com/api-access).",
                },
                "api_password": {
                    "type": "string",
                    "title": "API Password (optional if DATAFORSEO_PASSWORD in .env)",
                    "input_type": "password",
                    "default": "",
                    "description": "Your DataForSEO API password.",
                },
                "query_column": {
                    "type": "string",
                    "title": "Query / Target Column",
                    "input_type": "column_select",
                    "default": "",
                    "description": "Column with search query, keyword, or domain. Leave blank to auto-detect or use Manual Input below.",
                },
                "default_query": {
                    "type": "string",
                    "title": "Default Query / Target Domain",
                    "input_type": "text",
                    "default": "",
                    "description": "Used when no input dataset is connected or the selected column is empty.",
                },
                "output_mode": {
                    "type": "string",
                    "title": "SERP Output Mode",
                    "input_type": "dropdown",
                    "enum": ["aggregate_per_row", "expand_rows"],
                    "default": "aggregate_per_row",
                    "description": "aggregate_per_row keeps 1 row per query (best for LLM extraction); expand_rows creates 1 row per SERP URL.",
                },
                "max_results": {
                    "type": "integer",
                    "title": "Max SERP Results (depth)",
                    "default": 20,
                    "minimum": 1,
                    "maximum": 100,
                    "description": "Number of Google organic results to fetch per query (1-100).",
                },
                "excluded_domains": {
                    "type": "string",
                    "title": "Excluded Domains",
                    "input_type": "text",
                    "default": "",
                    "description": "Comma-separated domains to filter out of SERP results (e.g. youtube.com, reddit.com).",
                },
                "location_code": {
                    "type": "integer",
                    "title": "Location Code",
                    "default": 2840,
                    "description": "DataForSEO location code (2840 = United States, 2826 = United Kingdom).",
                },
                "language_code": {
                    "type": "string",
                    "title": "Language Code",
                    "input_type": "text",
                    "default": "en",
                    "description": "DataForSEO language code (e.g. en).",
                },
            },
        }

    def execute(
        self,
        inputs: Dict[str, Any],
        config: Dict[str, Any],
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        in_df = inputs.get("input") if isinstance(inputs, dict) else None
        if in_df is None and isinstance(inputs, dict):
            in_df = inputs.get("dataframe")
        if in_df is None or not isinstance(in_df, pd.DataFrame) or in_df.empty:
            in_df = pd.DataFrame([{"query": str(config.get("default_query") or "").strip()}])

        df = in_df.copy().reset_index(drop=True)
        operation = str(config.get("operation") or "google_serp_organic").strip()
        output_mode = str(config.get("output_mode") or "aggregate_per_row").strip()
        max_results = max(1, min(int(config.get("max_results") or 20), 100))
        location_code = int(config.get("location_code") or 2840)
        language_code = str(config.get("language_code") or "en").strip() or "en"
        excluded = _parse_domains(config.get("excluded_domains"))
        default_q = str(config.get("default_query") or "").strip()

        login = _get_credential(config.get("api_login"), "DATAFORSEO_LOGIN")
        password = _get_credential(config.get("api_password"), "DATAFORSEO_PASSWORD")
        auth_b64 = _get_credential(config.get("base64_auth"), "DATAFORSEO_AUTH")
        if login and password:
            token = base64.b64encode(f"{login}:{password}".encode("utf-8")).decode("ascii")
            auth_header = f"Basic {token}"
        elif auth_b64:
            auth_header = auth_b64 if auth_b64.startswith("Basic ") else f"Basic {auth_b64}"
        else:
            auth_header = ""

        q_col = str(config.get("query_column") or "").strip()
        if not q_col or q_col in ("-- Select Column --", "(None)") or q_col not in df.columns:
            candidates = (
                ["target", "domain", "url", "publisher_domains", "query", "keyword"]
                if operation == "backlinks_summary"
                else ["query", "keyword", "task", "prompt", "search", "angle"]
            )
            q_col = next((c for c in candidates if c in df.columns), df.columns[0])

        if not auth_header:
            logger.warning("[DataForSEO] Missing DATAFORSEO_LOGIN / DATAFORSEO_PASSWORD")
            df["fetch_status"] = "no_credentials"
            df["fetch_error"] = "Missing DataForSEO API login/password (set in node config or .env)."
            df["cost_usd"] = 0.0
            return {"output": df, "dataframe": df}

        if operation == "google_serp_organic" and output_mode == "expand_rows":
            return {"output": (out := self._run_serp_expanded(df, q_col, default_q, auth_header, max_results, location_code, language_code, excluded)), "dataframe": out}

        rows_extra: List[Dict[str, Any]] = []
        for idx in range(len(df)):
            raw_val = str(df.iloc[idx][q_col] if pd.notna(df.iloc[idx][q_col]) else "").strip() or default_q
            if not raw_val:
                rows_extra.append({"fetch_status": "no_query", "fetch_error": "Empty query/target.", "cost_usd": 0.0})
                continue

            if operation == "google_serp_organic":
                rows_extra.append(self._call_serp_row(raw_val, auth_header, max_results, location_code, language_code, excluded))
            elif operation == "backlinks_summary":
                rows_extra.append(self._call_backlinks_row(raw_val, auth_header))
            elif operation == "keywords_search_volume":
                rows_extra.append(self._call_keyword_row(raw_val, auth_header, location_code, language_code))
            else:
                rows_extra.append({"fetch_status": "invalid_operation", "fetch_error": f"Unknown operation: {operation}", "cost_usd": 0.0})

        extra_df = pd.DataFrame(rows_extra)
        for col in extra_df.columns:
            df[col] = extra_df[col].values
        return {"output": df, "dataframe": df}

    def _call_serp_row(
        self, query: str, auth_header: str, depth: int, location_code: int, language_code: str, excluded: List[str]
    ) -> Dict[str, Any]:
        res = _post_dataforseo(
            "/serp/google/organic/live/advanced",
            [{"keyword": query, "location_code": location_code, "language_code": language_code, "depth": depth}],
            auth_header,
        )
        if not res["ok"]:
            return {"serp_summary": "", "serp_results_json": "[]", "sources_visited": "[]", "result_count": 0,
                    "fetch_status": "api_error", "fetch_error": res["error"], "cost_usd": res["cost"]}

        items = res["task_result"].get("items") or []
        organic = []
        for it in items:
            if not isinstance(it, dict) or it.get("type") != "organic":
                continue
            raw_url = str(it.get("url") or "").strip()
            raw_domain = str(it.get("domain") or "").strip()
            url, domain = _unwrap_google_redirect(raw_url, raw_domain)
            if not url or _is_excluded_url(url, excluded):
                continue
            organic.append({
                "rank": it.get("rank_group") or it.get("rank_absolute"),
                "domain": domain,
                "url": url,
                "title": str(it.get("title") or ""),
                "description": str(it.get("description") or ""),
            })

        summary_lines = [f"[{o['rank']}] {o['title']} ({o['url']})\n{o['description']}" for o in organic]
        sources = [{"url": o["url"], "title": o["title"], "status": "200_OK"} for o in organic]
        return {
            "serp_summary": "\n\n".join(summary_lines),
            "serp_results_json": json.dumps(organic, ensure_ascii=False),
            "sources_visited": json.dumps(sources, ensure_ascii=False),
            "result_count": len(organic),
            "fetch_status": "200_OK" if organic else "no_results",
            "fetch_error": "" if organic else f"No organic results after filtering for '{query}'.",
            "cost_usd": res["cost"],
        }

    def _run_serp_expanded(
        self, df: pd.DataFrame, q_col: str, default_q: str, auth_header: str,
        depth: int, location_code: int, language_code: str, excluded: List[str]
    ) -> pd.DataFrame:
        out_rows: List[Dict[str, Any]] = []
        for idx in range(len(df)):
            base = df.iloc[idx].to_dict()
            query = str(base.get(q_col) or "").strip() or default_q
            if not query:
                out_rows.append({**base, "rank": None, "domain": "", "url": "", "title": "", "description": "",
                                 "fetch_status": "no_query", "fetch_error": "Empty query.", "cost_usd": 0.0})
                continue
            res = _post_dataforseo(
                "/serp/google/organic/live/advanced",
                [{"keyword": query, "location_code": location_code, "language_code": language_code, "depth": depth}],
                auth_header,
            )
            if not res["ok"]:
                out_rows.append({**base, "rank": None, "domain": "", "url": "", "title": "", "description": "",
                                 "fetch_status": "api_error", "fetch_error": res["error"], "cost_usd": res["cost"]})
                continue
            items = []
            for it in (res["task_result"].get("items") or []):
                if not isinstance(it, dict) or it.get("type") != "organic" or not it.get("url"):
                    continue
                resolved_url, resolved_domain = _unwrap_google_redirect(str(it.get("url") or ""), str(it.get("domain") or ""))
                if not resolved_url or _is_excluded_url(resolved_url, excluded):
                    continue
                items.append((it, resolved_url, resolved_domain))
            if not items:
                out_rows.append({**base, "rank": None, "domain": "", "url": "", "title": "", "description": "",
                                 "fetch_status": "no_results", "fetch_error": f"No organic results for '{query}'.", "cost_usd": res["cost"]})
                continue
            for it, resolved_url, resolved_domain in items:
                out_rows.append({
                    **base,
                    "rank": it.get("rank_group") or it.get("rank_absolute"),
                    "domain": resolved_domain,
                    "url": resolved_url,
                    "title": str(it.get("title") or ""),
                    "description": str(it.get("description") or ""),
                    "fetch_status": "200_OK",
                    "fetch_error": "",
                    "cost_usd": res["cost"],
                })
        return pd.DataFrame(out_rows)

    def _call_backlinks_row(self, target: str, auth_header: str) -> Dict[str, Any]:
        clean_target = re.sub(r"^https?://", "", target.strip()).split("/")[0]
        res = _post_dataforseo("/backlinks/summary/live", [{"target": clean_target, "include_subdomains": True}], auth_header)
        if not res["ok"]:
            return {"target": clean_target, "domain_rank": None, "backlinks": None, "referring_domains": None,
                    "referring_ips": None, "broken_backlinks": None, "spam_score": None,
                    "fetch_status": "api_error", "fetch_error": res["error"], "cost_usd": res["cost"]}
        tr = res["task_result"]
        return {
            "target": tr.get("target") or clean_target,
            "domain_rank": tr.get("rank"),
            "backlinks": tr.get("backlinks"),
            "referring_domains": tr.get("referring_domains"),
            "referring_ips": tr.get("referring_ips"),
            "broken_backlinks": tr.get("broken_backlinks"),
            "spam_score": tr.get("backlinks_spam_score"),
            "fetch_status": "200_OK",
            "fetch_error": "",
            "cost_usd": res["cost"],
        }

    def _call_keyword_row(self, keyword: str, auth_header: str, location_code: int, language_code: str) -> Dict[str, Any]:
        res = _post_dataforseo(
            "/keywords_data/google_ads/search_volume/live",
            [{"keywords": [keyword], "location_code": location_code, "language_code": language_code}],
            auth_header,
        )
        if not res["ok"]:
            return {"keyword": keyword, "search_volume": None, "competition": None, "cpc": None,
                    "fetch_status": "api_error", "fetch_error": res["error"], "cost_usd": res["cost"]}
        tr = res["task_result"]
        return {
            "keyword": tr.get("keyword") or keyword,
            "search_volume": tr.get("search_volume"),
            "competition": tr.get("competition"),
            "cpc": tr.get("cpc"),
            "fetch_status": "200_OK",
            "fetch_error": "",
            "cost_usd": res["cost"],
        }
