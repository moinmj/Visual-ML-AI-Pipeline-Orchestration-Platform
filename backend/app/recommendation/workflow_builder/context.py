"""
Sources for the builder: is each one ready, what columns does it give, and what may the LLM see.

Rules (design doc, "Rules the builder follows"):
  * secrets never reach the LLM: settings are stripped before any prompt is built;
  * the LLM sees column summaries (type, nulls, distinct count, numeric min/max/mean) plus up to
    3 MASKED sample values per text column (letters -> x/X, digits -> 9, separators kept);
    columns that look like secrets send no samples; raw rows are never sent;
  * pipelines use all the data, so the summary is computed on the full table.
"""
import concurrent.futures
import contextvars
import re
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from backend.app.core.logging import logger
from backend.app.recipes.base.registry import recipe_registry

SOURCE_RUN_TIMEOUT_S = 45
MAX_SAMPLES = 3
MAX_COLUMNS_IN_PROMPT = 40

# Settings whose values are credentials. Matched against the key (any nesting level).
_SECRET_KEY_RE = re.compile(
    r"(pass(word|wd)?|secret|token|api[_-]?key|apikey|access[_-]?key|private[_-]?key|credential|"
    r"bearer|session[_-]?key|connection[_-]?string|conn[_-]?str|dsn|auth)", re.IGNORECASE)
_URL_WITH_CREDS_RE = re.compile(r"://[^/\s:@]+:[^/\s@]+@")
# Column names whose values must never be sampled.
_SECRET_COLUMN_RE = re.compile(r"(pass(word|wd)?|secret|token|api[_-]?key|card|cvv|ssn|iban|pin\b)", re.IGNORECASE)

# Sources the builder may run once to read real columns: plain reads with no side effects.
# Streaming consumers (would take messages off a queue), file watchers, mail and triggers are
# never run here; their declared columns are used instead.
_RUNNABLE_SUBGROUPS = {"load", "database & warehouse connectors", "data lake & object storage",
                       "cloud storage connectors"}
_RUNNABLE_IDS = {"web_scraper", "rss_atom_aggregator"}
# Paid or metered APIs: every call costs credits or quota, so a recommendation never calls them;
# their declared columns are used instead.
METERED_IDS = {"dataforseo_connector", "google_ads_connector", "meta_ads_connector",
               "twitter_connector", "linkedin_connector"}


# ── Secrets ─────────────────────────────────────────────────────────────────────────────
def strip_secrets(config: Any) -> Any:
    """A copy of a node config that is safe to show an LLM: credential values become "[set]"
    (or "[missing]" when empty), URLs lose embedded user:password, tenant_id is dropped."""
    if isinstance(config, dict):
        out: Dict[str, Any] = {}
        for k, v in config.items():
            if str(k) in ("tenant_id",):
                continue
            if _SECRET_KEY_RE.search(str(k)) and not isinstance(v, (dict, list)):
                out[k] = "[set]" if v not in (None, "", []) else "[missing]"
            else:
                out[k] = strip_secrets(v)
        return out
    if isinstance(config, list):
        return [strip_secrets(v) for v in config]
    if isinstance(config, str):
        text = _URL_WITH_CREDS_RE.sub("://[credentials]@", config)
        if _looks_like_secret_value(text):
            return "[set]"
        return text
    return config


def prompt_settings(config: Any) -> Any:
    """Settings as the LLM may see them: secrets stripped, and data inside settings replaced by a
    placeholder (Manual Data Entry rows, pasted CSV/JSON, policy text): '[60 rows]', '[text, 812 chars]'."""
    def walk(v: Any) -> Any:
        if isinstance(v, dict):
            return {k: walk(x) for k, x in v.items()}
        if isinstance(v, list):
            if v and all(isinstance(x, (dict, list)) for x in v):
                return f"[{len(v)} rows]"
            return [walk(x) for x in v[:20]]
        if isinstance(v, str) and (len(v) > 120 or "\n" in v):
            return f"[text, {len(v)} chars]"
        return v
    return walk(strip_secrets(config))


def _looks_like_secret_value(text: str) -> bool:
    try:
        from backend.app.recipes.agents.agent_guardrail import _PII_PATTERNS
        return bool(_PII_PATTERNS["api_key"].search(text))
    except Exception:
        return False


# ── Masked samples ──────────────────────────────────────────────────────────────────────
def mask_value(value: Any) -> str:
    """'jane.doe@acme.com' -> 'xxxx.xxx@xxxx.xxx'; '+91 98450 12345' -> '+99 99999 99999'."""
    out = []
    for ch in str(value)[:40]:
        if ch.isdigit():
            out.append("9")
        elif ch.isalpha():
            out.append("X" if ch.isupper() else "x")
        else:
            out.append(ch)
    return "".join(out)


def _secret_column(name: str, series: pd.Series) -> bool:
    if _SECRET_COLUMN_RE.search(str(name)):
        return True
    try:
        from backend.app.recipes.agents.agent_guardrail import _PII_PATTERNS
        sample = series.dropna().astype(str).head(20)
        for pat in ("api_key", "credit_card", "ssn"):
            if pat in _PII_PATTERNS and sample.str.contains(_PII_PATTERNS[pat]).any():
                return True
    except Exception:
        pass
    return False


_ID_NAME_RE = re.compile(r"(^id$|_id$|^id_|uuid|guid|email|e_mail|phone|mobile|^name$|_name$|^name_|full_?name|"
                         r"first_?name|last_?name|address|ssn|passport|account_?(no|num|number))", re.IGNORECASE)
FREE_TEXT_AVG_LEN = 40


def column_hint(name: str, dtype: Optional[str], distinct: Any, rows: int, avg_length: Optional[float]) -> Optional[str]:
    """'identifier' (names, ids, emails, phones, or a different text value in every row) or
    'free_text' (sentences); None for ordinary columns. Used to keep such columns out of ML
    targets and one-hot encoding."""
    if _ID_NAME_RE.search(str(name)):
        return "identifier"
    if dtype in ("numeric", "datetime", "boolean"):
        return None
    if avg_length is not None and avg_length >= FREE_TEXT_AVG_LEN:
        return "free_text"
    if isinstance(distinct, (int, float)) and rows >= 10 and distinct >= rows:
        return "identifier"
    return None


def summarize_dataframe(df: pd.DataFrame) -> Dict[str, Any]:
    """Column summaries for the LLM, computed on the full table. No raw values leave here."""
    from backend.app.profiling.profiler import DataProfiler
    try:
        profile = DataProfiler.profile_dataframe(df)
    except Exception as e:   # one odd table must not fail the whole recommendation
        logger.warning(f"Profiling failed ({e}); using basic column summaries.")
        profile = {"row_count": len(df), "columns": {
            str(c): {"inferred_type": "numeric" if pd.api.types.is_numeric_dtype(df[c]) else "categorical",
                     "null_percentage": round(float(df[c].isna().mean() * 100), 1) if len(df) else 0.0,
                     "unique_count": int(df[c].nunique())} for c in df.columns}}
    cols: List[Dict[str, Any]] = []
    for name, meta in list((profile.get("columns") or {}).items())[:MAX_COLUMNS_IN_PROMPT]:
        entry: Dict[str, Any] = {
            "name": name,
            "type": meta.get("inferred_type"),
            "nulls_pct": meta.get("null_percentage"),
            "distinct": meta.get("unique_count"),
        }
        stats = meta.get("stats") or {}
        if meta.get("inferred_type") == "numeric":
            for k in ("min", "max", "mean"):
                if k in stats:
                    entry[k] = stats[k]
        elif meta.get("inferred_type") in ("categorical", "text", "boolean", "datetime"):
            series = df[name]
            if meta.get("inferred_type") in ("categorical", "text"):
                lengths = series.dropna().astype(str).str.len()
                if len(lengths):
                    entry["avg_length"] = round(float(lengths.mean()), 1)
            if not _secret_column(name, series):
                vals = series.dropna().astype(str).drop_duplicates().head(MAX_SAMPLES).tolist()
                entry["samples_masked"] = [mask_value(v) for v in vals]
        hint = column_hint(name, entry["type"], entry["distinct"], len(df), entry.get("avg_length"))
        if hint:
            entry["hint"] = hint
        cols.append(entry)
    return {"row_count": profile.get("row_count", len(df)), "columns": cols,
            "more_columns": max(0, len(df.columns) - MAX_COLUMNS_IN_PROMPT)}


# ── Readiness ───────────────────────────────────────────────────────────────────────────
def _filled(value: Any) -> bool:
    return value not in (None, "", [], {})


def check_source(source: Dict[str, Any]) -> Tuple[Optional[Any], List[Dict[str, str]]]:
    """(recipe, problems). A source is ready when the recipe exists, can be a source, its
    required fields are filled, and its own validate_config passes."""
    node_id = str(source.get("node_id") or "")
    rid = str(source.get("recipe_id") or "")
    config = source.get("config") or {}
    if not recipe_registry.has(rid):
        return None, [{"node_id": node_id, "field": "recipe_id", "message": f"Unknown recipe '{rid}'."}]
    meta = recipe_registry.get_metadata(rid)
    if not meta.enabled:
        return None, [{"node_id": node_id, "field": "recipe_id", "message": f"'{meta.name}' is not available yet."}]
    if "source" not in (meta.roles or []):
        return None, [{"node_id": node_id, "field": "recipe_id",
                       "message": f"'{meta.name}' cannot start a pipeline (it is a {', '.join(meta.roles)})."}]
    recipe = recipe_registry.get(rid)
    problems: List[Dict[str, str]] = []
    schema = meta.parameters_schema or {}
    props = schema.get("properties") or {}
    for field in schema.get("required") or []:
        if rid == "csv_loader" and field == "dataset_id" and _model_source_ok(config.get("model_source")):
            continue  # a model reference replaces the dataset id
        if not _filled(config.get(field)) and not _filled((props.get(field) or {}).get("default")):
            title = (props.get(field) or {}).get("title") or field
            problems.append({"node_id": node_id, "field": field, "message": f"'{title}' is required."})
    try:
        for err in recipe.validate_config(config) or []:
            problems.append({"node_id": node_id, "field": "", "message": str(err)})
    except Exception as e:
        problems.append({"node_id": node_id, "field": "", "message": f"Settings check failed: {e}"})
    return recipe, problems


def _model_source_ok(ms: Any) -> bool:
    return isinstance(ms, dict) and _filled(ms.get("environment_id")) and _filled(ms.get("model_id"))


# ── Columns ─────────────────────────────────────────────────────────────────────────────
def _runnable(meta: Any) -> bool:
    if meta.recipe_id in METERED_IDS:
        return False
    if meta.recipe_id in _RUNNABLE_IDS:
        return True
    if str(meta.subgroup or "").lower() in _RUNNABLE_SUBGROUPS:
        return True
    # Apps that only read (CRM records, public APIs) are plain fetches.
    return meta.category == "integrations" and meta.roles == ["source"]


def _run_source(recipe: Any, config: Dict[str, Any]) -> pd.DataFrame:
    """Run the source once, in a worker thread with a time limit, keeping the request's tenant."""
    ctx = contextvars.copy_context()
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    try:
        fut = pool.submit(ctx.run, recipe.execute, {}, config, None)
        out = fut.result(timeout=SOURCE_RUN_TIMEOUT_S)
    finally:
        pool.shutdown(wait=False)
    df = out.get("dataframe") if isinstance(out, dict) else None
    if not isinstance(df, pd.DataFrame):
        raise RuntimeError("the source returned no table")
    return df


def _declared_columns(node_id: str, rid: str, config: Dict[str, Any]) -> List[str]:
    try:
        from backend.app.workflows.schema_inference import WorkflowSchemaInferencer
        schema = WorkflowSchemaInferencer._infer_generic_node(node_id, rid, config, [], {})
        return list(schema.columns or [])
    except Exception as e:
        logger.debug(f"No declared columns for {rid}: {e}")
        return []


def read_source(source: Dict[str, Any], recipe: Any, run_config: Dict[str, Any],
                frames: Optional[Dict[str, pd.DataFrame]] = None) -> Dict[str, Any]:
    """Columns and summary for one ready source. run_config is the config with the tenant and
    decrypted credentials, used only to run the source; it is never shown to the LLM.
    frames: when given, gets a sample of the rows read (for the dry run; never put in a prompt)."""
    node_id = str(source["node_id"])
    meta = recipe_registry.get_metadata(recipe.recipe_id)
    info: Dict[str, Any] = {
        "node_id": node_id, "recipe_id": recipe.recipe_id, "label": source.get("label") or meta.name,
        "settings": prompt_settings(source.get("config") or {}),
    }
    if _runnable(meta):
        try:
            df = _run_source(recipe, run_config)
            if frames is not None:
                from backend.app.recommendation.workflow_builder.dryrun import sample
                frames[node_id] = sample(df)
            info.update(summarize_dataframe(df))
            info["column_source"] = "data"
            return info
        except concurrent.futures.TimeoutError:
            info["note"] = f"Reading the source took over {SOURCE_RUN_TIMEOUT_S}s; using its declared columns."
        except Exception as e:
            info["note"] = f"Could not read the source ({str(e)[:200]}); using its declared columns."
    if recipe.recipe_id == "manual_data_entry":
        rows = (source.get("config") or {}).get("data")
        if isinstance(rows, list) and rows and isinstance(rows[0], dict):
            if frames is not None:
                from backend.app.recommendation.workflow_builder.dryrun import sample
                frames[node_id] = sample(pd.DataFrame(rows))
            info.update(summarize_dataframe(pd.DataFrame(rows)))
            info["column_source"] = "data"
            return info
    cols = _declared_columns(node_id, recipe.recipe_id, source.get("config") or {})
    info["columns"] = [{"name": c} for c in cols]
    info["column_source"] = "declared" if cols else "unknown"
    if not cols:
        info.setdefault("note", "Columns are known only when this source runs.")
    return info
