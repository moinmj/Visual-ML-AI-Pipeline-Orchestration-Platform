"""
Web-Browsing Agent Recipe.
(Agents & LLM Orchestration -> Core Agents)

Searches and scrapes web pages, strips HTML noise into clean readable markdown,
and synthesizes research summaries with verified source citations.
"""

import re
import json
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd

from backend.app.recipes.base.recipe import BaseRecipe


def _strip_html_tags(html_text: str) -> str:
    """Safely converts HTML content to clean, readable plain text."""
    # Remove script and style elements
    clean = re.sub(r"<(script|style).*?</\1>", "", html_text, flags=re.DOTALL | re.IGNORECASE)
    # Remove html tags
    clean = re.sub(r"<[^<]+?>", " ", clean)
    # Collapse whitespace
    clean = re.sub(r"\s+", " ", clean).strip()
    return clean


# How much cleaned page / search text is handed to the LLM (was 500 characters).
PAGE_TEXT_LIMIT = 6000
TAVILY_URL = "https://api.tavily.com/search"


def _fetch_page(url: str, timeout: float = 10.0) -> Dict[str, Any]:
    """GET one page. Returns {"ok", "text", "status", "error"}; never invents content."""
    try:
        import httpx
        resp = httpx.get(url, timeout=timeout, follow_redirects=True,
                         headers={"User-Agent": "Mozilla/5.0 (compatible; Enterprise-AI-Agent/1.0)"})
    except Exception as ex:
        return {"ok": False, "text": "", "status": "fetch_failed", "error": f"{type(ex).__name__}: {ex}"[:300]}
    if resp.status_code != 200:
        return {"ok": False, "text": "", "status": f"http_{resp.status_code}",
                "error": f"HTTP {resp.status_code} from {url}"}
    text = _strip_html_tags(resp.text)
    if not text:
        return {"ok": False, "text": "", "status": "empty_page", "error": f"No readable text at {url}"}
    return {"ok": True, "text": text, "status": "200_OK", "error": ""}


def _tavily_search(query: str, api_key: str, max_results: int = 5, depth: str = "basic",
                   timeout: float = 20.0, include_domains: Optional[List[str]] = None,
                   exclude_domains: Optional[List[str]] = None) -> Dict[str, Any]:
    """Real web search through Tavily (free plan: 1,000 credits/month; basic search = 1 credit).
    Returns {"ok", "results": [{"url","title","content"}], "answer", "error"}."""
    try:
        import httpx
        resp = httpx.post(
            TAVILY_URL,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={"query": query, "max_results": max(1, min(int(max_results or 5), 20)),
                  "search_depth": depth if depth in ("basic", "advanced") else "basic",
                  "include_answer": True,
                  **({"include_domains": include_domains} if include_domains else {}),
                  **({"exclude_domains": exclude_domains} if exclude_domains else {})},
            timeout=timeout,
        )
    except Exception as ex:
        return {"ok": False, "results": [], "answer": "", "error": f"{type(ex).__name__}: {ex}"[:300]}
    if resp.status_code != 200:
        detail = ""
        try:
            detail = str(resp.json().get("detail") or "")[:200]
        except Exception:
            pass
        return {"ok": False, "results": [], "answer": "",
                "error": f"Tavily HTTP {resp.status_code}{': ' + detail if detail else ''}"}
    data = resp.json() if resp.content else {}
    results = [
        {"url": str(r.get("url") or ""), "title": str(r.get("title") or ""), "content": str(r.get("content") or "")}
        for r in (data.get("results") or [])
        if isinstance(r, dict) and r.get("url") and not _is_excluded_url(str(r.get("url") or ""), exclude_domains)
    ]
    return {"ok": True, "results": results, "answer": str(data.get("answer") or ""), "error": ""}


def _is_excluded_url(url: str, excluded_domains: Optional[List[str]]) -> bool:
    """True if url's hostname matches or is a subdomain of any domain in excluded_domains."""
    if not excluded_domains:
        return False
    from urllib.parse import urlparse
    host = (urlparse(str(url)).hostname or "").lower().strip(".")
    if not host:
        return False
    for dom in excluded_domains:
        d = dom.lower().strip(".")
        if d and (host == d or host.endswith("." + d)):
            return True
    return False


def parse_domains(value: Any) -> List[str]:
    """'groq.com, https://console.groq.com/docs' -> ['groq.com', 'console.groq.com']"""
    items = value if isinstance(value, list) else str(value or "").replace(";", ",").replace("\n", ",").split(",")
    out: List[str] = []
    for it in items:
        d = re.sub(r"^https?://", "", str(it).strip().lower()).split("/")[0].strip()
        if d and d not in out:
            out.append(d)
    return out


def _research(query: str, url: Optional[str], api_key: str = "", max_results: int = 5,
              depth: str = "basic", preferred_domains: Optional[List[str]] = None,
              excluded_domains: Optional[List[str]] = None) -> Dict[str, Any]:
    """
    Gather real web content for one row. Returns
      content         text for the LLM (empty when nothing could be fetched)
      sources         list of {url, title, status} actually visited (never invented)
      content_source  "page" | "search" | "none"
      fetch_status    "200_OK" | "http_403" | "fetch_failed" | "no_search_key" | "search_failed" | ...
      fetch_error     human-readable reason when nothing was fetched
    """
    clean_q = str(query or "").strip()
    if url and str(url).startswith(("http://", "https://")):
        target = str(url).strip()
        page = _fetch_page(target)
        if page["ok"]:
            return {"content": page["text"][:PAGE_TEXT_LIMIT], "length": len(page["text"]),
                    "sources": [{"url": target, "title": "Direct Web Source", "status": page["status"]}],
                    "content_source": "page", "fetch_status": page["status"], "fetch_error": ""}
        return {"content": "", "length": 0,
                "sources": [{"url": target, "title": "Target Web Page", "status": page["status"]}],
                "content_source": "none", "fetch_status": page["status"], "fetch_error": page["error"]}

    if not clean_q:
        return {"content": "", "length": 0, "sources": [], "content_source": "none",
                "fetch_status": "no_query", "fetch_error": "No query or URL given."}
    if not api_key:
        return {"content": "", "length": 0, "sources": [], "content_source": "none",
                "fetch_status": "no_search_key",
                "fetch_error": "No web search API key: set TAVILY_API_KEY in .env or 'Search API Key' on the node."}
    found = None
    if preferred_domains:
        # Official sources first; the open web only when they have nothing for this query.
        found = _tavily_search(clean_q, api_key, max_results=max_results, depth=depth,
                               include_domains=preferred_domains, exclude_domains=excluded_domains)
        if found["ok"] and not found["results"]:
            found = None
    if found is None:
        found = _tavily_search(clean_q, api_key, max_results=max_results, depth=depth,
                               exclude_domains=excluded_domains)
    if not found["ok"]:
        return {"content": "", "length": 0, "sources": [], "content_source": "none",
                "fetch_status": "search_failed", "fetch_error": found["error"]}
    if not found["results"]:
        return {"content": "", "length": 0, "sources": [], "content_source": "none",
                "fetch_status": "no_results", "fetch_error": f"Search returned no results for '{clean_q}'."}
    parts = []
    if found["answer"]:
        parts.append(f"Search answer: {found['answer']}")
    for n, r in enumerate(found["results"], 1):
        parts.append(f"[{n}] {r['title']} ({r['url']})\n{r['content']}")
    text = "\n\n".join(parts)
    return {"content": text[:PAGE_TEXT_LIMIT], "length": len(text),
            "sources": [{"url": r["url"], "title": r["title"], "status": "search_result"} for r in found["results"]],
            "content_source": "search", "fetch_status": "200_OK", "fetch_error": ""}


_URL_RE = re.compile(r"https?://[^\s<>\"'\)\]]+")


def urls_in_text(text: Any) -> List[str]:
    """Links named in an instruction, in order, without duplicates or trailing punctuation."""
    out: List[str] = []
    for u in _URL_RE.findall(str(text or "")):
        u = u.rstrip(".,;:!?`*")
        if u not in out:
            out.append(u)
    return out


def _research_pages(query: str, urls: List[str]) -> Dict[str, Any]:
    """Fetch several pages and combine them, sharing the PAGE_TEXT_LIMIT budget. A page that
    fails is reported in fetch_error; the others are still used."""
    if len(urls) == 1:
        return _research(query, urls[0])
    share = max(1500, PAGE_TEXT_LIMIT // len(urls))
    parts, sources, errors, statuses, total = [], [], [], [], 0
    for u in urls:
        r = _research(query, u)
        sources.extend(r["sources"])
        statuses.append(r["fetch_status"])
        if r["content"]:
            parts.append(f"Source: {u}\n{r['content'][:share]}")
            total += r["length"]
        else:
            errors.append(f"{u}: {r['fetch_error']}")
    ok = len(parts)
    return {
        "content": "\n\n".join(parts),
        "length": total,
        "sources": sources,
        "content_source": "pages" if ok else "none",
        "fetch_status": "200_OK" if ok == len(urls) else ("partial" if ok else statuses[0]),
        "fetch_error": "; ".join(errors),
    }


def _synthesize_web_research(query: str, url: Optional[str] = None) -> Tuple[str, List[Dict[str, str]], int]:
    """Backward-compatible wrapper: (content_or_reason, sources, length). Uses TAVILY_API_KEY."""
    from backend.app.recipes.agents.llm_client import _get_env_or_setting
    r = _research(query, url, api_key=_get_env_or_setting("TAVILY_API_KEY"))
    return (r["content"] or r["fetch_error"]), r["sources"], r["length"]


class WebBrowsingAgentRecipe(BaseRecipe):
    recipe_id = "web_browsing_agent"
    name = "Web-Browsing Agent"
    version = "1.0.0"
    category = "Agents & LLM Orchestration"
    group = "Agents & LLM Orchestration"
    subgroup = "Core Agents"
    media_type = "agents"
    description = "Searches and reads web pages to answer research inquiries with structured findings and verified citation URLs."
    input_types = ["dataframe"]
    output_types = ["dataframe"]

    def get_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "query_column": {
                    "type": "string",
                    "title": "Search Query Column",
                    "description": "Column holding search queries or research tasks. Auto-detected if empty."
                },
                "url_column": {
                    "type": "string",
                    "title": "Direct URL Column (Optional)",
                    "description": "Column containing specific web page URLs to fetch and scrape."
                },
                "output_column": {
                    "type": "string",
                    "title": "Output Research Column",
                    "default": "research_summary",
                    "description": "Target column name storing the synthesized research summary."
                },
                "search_api_key": {
                    "type": "string",
                    "title": "Search API Key (Tavily, optional if set in .env)",
                    "input_type": "password",
                    "default": "",
                    "description": "Tavily API key for real web search (free plan at app.tavily.com). Falls back to TAVILY_API_KEY in .env. Without a key only direct URLs are read.",
                },
                "max_results": {
                    "type": "integer",
                    "title": "Max Search Results",
                    "default": 5,
                    "minimum": 1,
                    "maximum": 20,
                    "description": "How many search results to read per query (Tavily).",
                },
                "max_pages": {
                    "type": "integer",
                    "title": "Max Pages per Instruction",
                    "default": 3,
                    "minimum": 1,
                    "maximum": 6,
                    "description": "When a hub's instruction names links, fetch up to this many of them (instead of the row's URL column).",
                },
                "preferred_domains": {
                    "type": "string",
                    "title": "Preferred Domains",
                    "default": "",
                    "description": "Comma-separated sites to search first, e.g. groq.com, console.groq.com. If they return nothing, the open web is searched. Empty: open web only.",
                },
                "excluded_domains": {
                    "type": "string",
                    "title": "Excluded Domains",
                    "default": "",
                    "description": "Comma-separated sites never to use, e.g. community.groq.com (forum threads). Applies to every search, including the open-web fallback.",
                },
                "max_tokens": {
                    "type": "integer",
                    "title": "Max Reply Tokens",
                    "default": 2048,
                    "minimum": 256,
                    "maximum": 8192,
                    "description": "Longest research summary the LLM may write. A summary that is cut off is continued once; the truncated column says if it stayed incomplete.",
                },
                "search_depth": {
                    "type": "string",
                    "title": "Search Depth",
                    "enum": ["basic", "advanced"],
                    "default": "basic",
                    "description": "'basic' costs 1 Tavily credit per search, 'advanced' costs 2.",
                },
                **__import__("backend.app.recipes.agents.llm_client", fromlist=["worker_description_prop"]).worker_description_prop("Searches and summarizes web pages or research queries."),
                **__import__("backend.app.recipes.agents.llm_client", fromlist=["llm_provider_schema_props"]).llm_provider_schema_props(),
            },
            "required": ["output_column"]
        }

    def validate_config(self, config: Dict[str, Any]) -> List[str]:
        return []

    def execute(self, inputs: Dict[str, Any], config: Dict[str, Any], context: Optional[Any] = None) -> Dict[str, Any]:
        start_time = time.time()

        raw_input = None
        for k in ["dataframe", "input", "df", "data"]:
            if k in inputs and inputs[k] is not None:
                raw_input = inputs[k]
                break

        if raw_input is None and inputs:
            direct_q = inputs.get("query")
            direct_url = inputs.get("url")
            if direct_q is not None or direct_url is not None:
                df = pd.DataFrame([{
                    "query": str(direct_q or direct_url or ""),
                    "url": str(direct_url or "")
                }])
            else:
                df = pd.DataFrame([{"query": "", "url": ""}])
        elif isinstance(raw_input, pd.DataFrame):
            df = raw_input.copy()
        elif isinstance(raw_input, list):
            df = pd.DataFrame(raw_input)
        elif isinstance(raw_input, dict) and "records" in raw_input:
            df = pd.DataFrame(raw_input["records"])
        elif isinstance(raw_input, dict):
            df = pd.DataFrame([raw_input])
        else:
            df = pd.DataFrame([{"query": str(raw_input or ""), "url": ""}])

        query_col = config.get("query_column")
        url_col = config.get("url_column")
        output_col = str(config.get("output_column") or "research_summary").strip()

        # Edge case: Empty DataFrame
        if df.empty:
            out_df = pd.DataFrame(columns=[output_col, "sources_visited", "scraped_content_length"])
            return {
                "dataframe": out_df,
                "status": "success",
                "status_code": 200,
                "extracted_content": "",
                "key_findings": ["No target URLs or queries submitted."],
                "summary": {"total_researched": 0, "status": "empty"}
            }

        # Resolve query column
        if not query_col or str(query_col).strip() in ["", "-- Select Column --", "(None)"]:
            candidates = ["query", "task", "prompt", "url", "text", "search"]
            found = [c for c in candidates if c in df.columns]
            query_col = found[0] if found else df.columns[0]
        else:
            query_col = str(query_col).strip()

        if query_col not in df.columns:
            df[query_col] = ""

        from backend.app.recipes.agents.llm_client import call_llm_complete, _get_env_or_setting
        key_cfg = str(config.get("search_api_key") or "").strip()
        search_key = key_cfg if key_cfg and not (set(key_cfg) <= {"•", "*"}) else _get_env_or_setting("TAVILY_API_KEY")
        max_results = int(config.get("max_results") or 5)
        search_depth = str(config.get("search_depth") or "basic")
        max_pages = max(1, min(int(config.get("max_pages") or 3), 6))
        preferred = parse_domains(config.get("preferred_domains"))
        excluded = parse_domains(config.get("excluded_domains"))
        max_tokens = int(config.get("max_tokens") or 2048)
        truncated_flags: List[bool] = []
        llm_provider = str(config.get("llm_provider") or "auto").strip().lower()
        llm_model = config.get("llm_model")

        summaries: List[str] = []
        sources_list: List[str] = []
        char_counts: List[int] = []
        exec_modes: List[str] = []
        providers_used: List[str] = []
        fallback_reasons: List[str] = []
        content_sources: List[str] = []
        fetch_statuses: List[str] = []
        fetch_errors: List[str] = []

        from backend.app.recipes.agents import agent_routing as ar
        hub_instr = ar.hub_instruction(context) if isinstance(context, dict) else ""
        for i in range(len(df)):
            row = df.iloc[i]
            q_val = hub_instr if hub_instr else (str(row[query_col]) if pd.notna(row[query_col]) else "")
            # URL: the configured column, else a "url" column, else a query that is itself a link.
            u_src = url_col if (url_col and url_col in df.columns) else ("url" if "url" in df.columns else None)
            u_val = str(row[u_src]).strip() if (u_src and pd.notna(row[u_src]) and str(row[u_src]).strip()) else None
            if not u_val and q_val.strip().startswith(("http://", "https://")):
                u_val = q_val.strip()
            # Links the hub asked for win over the row's URL column, so a hub that asks for
            # other pages does not get the same page back every time.
            asked = urls_in_text(hub_instr)[:max_pages] if hub_instr else []

            if asked:
                u_val = ", ".join(asked)
                got = _research_pages(q_val, asked)
            else:
                got = _research(q_val, u_val, api_key=search_key, max_results=max_results, depth=search_depth,
                                preferred_domains=preferred, excluded_domains=excluded)
            sources, length = got["sources"], got["length"]
            if got["content"]:
                fb_summ = f"Web content for '{q_val}' ({got['content_source']}, {length} chars):\n\n{got['content'][:1500]}"
                llm_res = call_llm_complete(
                    system_prompt=(
                        "You are a Web Research Agent. Answer the query using ONLY the fetched web content below. "
                        "Cite source URLs inline. If the content does not answer the query, say so plainly. "
                        "Prefer short bullet points over wide tables."
                    ),
                    user_prompt=f"Query: {q_val}\nURL: {u_val or 'None'}\nFetched web content:\n{got['content']}",
                    provider=llm_provider,
                    model=llm_model,
                    temperature=0.2,
                    max_tokens=max_tokens,
                )
            else:
                # Nothing real was fetched: do not ask the LLM to "summarize" (it would invent
                # findings). Report the failure so the hub / user can act on it.
                fb_summ = f"No web content retrieved for '{q_val}': {got['fetch_error']}"
                llm_res = {"content": "", "execution_mode": "no_web_content", "provider_used": "none",
                           "fallback_reason": got["fetch_error"]}
            truncated_flags.append(bool(llm_res.get("truncated")))
            summ = llm_res["content"] if llm_res.get("content") else fb_summ
            summaries.append(summ)
            sources_list.append(json.dumps(sources))
            char_counts.append(length)
            content_sources.append(got["content_source"])
            fetch_statuses.append(got["fetch_status"])
            fetch_errors.append(got["fetch_error"])
            exec_modes.append(llm_res["execution_mode"])
            providers_used.append(llm_res["provider_used"])
            fallback_reasons.append(llm_res["fallback_reason"])

        out_df = df.copy().reset_index(drop=True)
        out_df[output_col] = summaries
        out_df["sources_visited"] = sources_list
        out_df["scraped_content_length"] = char_counts
        out_df["execution_mode"] = exec_modes
        out_df["provider_used"] = providers_used
        out_df["fallback_reason"] = fallback_reasons
        out_df["content_source"] = content_sources
        out_df["fetch_status"] = fetch_statuses
        out_df["fetch_error"] = fetch_errors
        out_df["truncated"] = truncated_flags

        duration_ms = round((time.time() - start_time) * 1000, 2)
        summary = {
            "total_researched": len(out_df),
            "total_characters_analyzed": sum(char_counts),
            "execution_mode": exec_modes[0] if exec_modes else "none",
            "provider_used": providers_used[0] if providers_used else "none",
            "fallback_reason": fallback_reasons[0] if fallback_reasons else "none",
            "rows_with_web_content": sum(1 for c in content_sources if c != "none"),
            "fetch_status": fetch_statuses[0] if fetch_statuses else "none",
            "duration_ms": duration_ms
        }

        first_content = summaries[0] if summaries else ""
        findings = [
            f"Parsed content from sources: {sources_list[0] if sources_list else '[]'}",
            f"Summary: {first_content[:100]}..."
        ]
        if fetch_errors and fetch_errors[0]:
            findings.append(f"Fetch problem: {fetch_errors[0]}")

        return {
            "dataframe": out_df,
            "status": "success",
            "status_code": 200,
            "extracted_content": first_content,
            "key_findings": findings,
            "summary": summary
        }
