"""
Clarification gate and setup guide of the builder.

Gate: before planning, a request that is empty of meaning ("asdf", "do something"), unrelated
to the chosen sources, or missing something the data cannot answer (which column to predict,
which column holds the date) gets questions back instead of a guessed pipeline. Same contract
as AI Plan: {"status": "needs_clarification", "questions": [{"question", "reason", ...}]}, plus
"field" (a hint the answer fills, e.g. target_column) and "options" (choices to show as chips).
The user answers and resubmits with answers: [{"question", "answer", "field"}].

Setup guide: what the user must fill in before running, per node, with how to do it.
"""
import re
from typing import Any, Dict, List, Optional, Tuple

HINT_FIELDS = ("target_column", "task_type", "time_column")
MAX_OPTIONS = 12

# Requests that say nothing about what to build.
_VAGUE = {
    "do something", "something", "anything", "help", "help me", "test", "testing", "hi", "hello",
    "build", "build pipeline", "build a pipeline", "make a pipeline", "create a pipeline",
    "make a workflow", "create a workflow", "build a workflow", "pipeline", "workflow",
    "do it", "go", "start", "run", "ok", "yes", "no", "make something", "anything useful",
}
_WORD_RE = re.compile(r"[A-Za-z]{2,}")
# One-word requests that still name a job (e.g. "forecast" with a sales table).
_ACTION_RE = re.compile(r"^(forecast|predict|classif|cluster|segment|summar|clean|dedup|translat|sentiment|"
                        r"anomal|outlier|join|merge|aggregat|pivot|profil|research|churn)", re.IGNORECASE)
_DATE_NAME_RE = re.compile(r"(date|time|day|week|month|year|period|timestamp|_at$|^ds$)", re.IGNORECASE)


def _q(question: str, reason: str, field: Optional[str] = None, options: Optional[List[str]] = None) -> Dict[str, Any]:
    out: Dict[str, Any] = {"question": question, "reason": reason}
    if field:
        out["field"] = field
    if options:
        out["options"] = [str(o) for o in options][:MAX_OPTIONS]
    return out


# ── Answers ─────────────────────────────────────────────────────────────────────────────
def clean_answers(answers: Any) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    for a in answers or []:
        if not isinstance(a, dict):
            continue
        ans = str(a.get("answer") or "").strip()
        if not ans:
            continue
        out.append({"question": str(a.get("question") or "").strip()[:300], "answer": ans[:500],
                    "field": str(a.get("field") or "").strip()})
    return out[:10]


def apply_answers(query: str, answers: List[Dict[str, str]], hints: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """The query with the answers added, and hints filled from answers to field questions."""
    if not answers:
        return query, hints
    hints = dict(hints or {})
    lines = []
    for a in answers:
        if a["field"] in HINT_FIELDS:
            hints[a["field"]] = a["answer"]
        lines.append(f"- {a['question'] or 'Answer'}: {a['answer']}")
    return f"{query}\n\nClarifications from the user:\n" + "\n".join(lines), hints


def _answered(question: Dict[str, Any], answers: List[Dict[str, str]]) -> bool:
    for a in answers:
        if question.get("field") and a["field"] == question.get("field"):
            return True
        if a["question"] and a["question"].lower() == str(question.get("question", "")).lower():
            return True
    return False


# ── Gate ────────────────────────────────────────────────────────────────────────────────
def precheck(query: str) -> List[Dict[str, Any]]:
    """No LLM: a request with no real words, or one that only says 'do something'."""
    q = re.sub(r"\s+", " ", str(query or "")).strip()
    words = _WORD_RE.findall(q)
    norm = re.sub(r"[^a-z ]", "", q.lower()).strip()
    real = [w for w in words if re.search(r"[aeiouy]", w, re.IGNORECASE)
            and not re.search(r"[^aeiouy]{5,}", w, re.IGNORECASE)]
    if not real or norm in _VAGUE or (len(real) == 1 and len(q) < 12 and not _ACTION_RE.match(real[0])):
        return [_q("What should the pipeline do with your sources?",
                   "The request does not say what to build. For example: 'predict churn and email the "
                   "top 20 at-risk customers', or 'clean nulls and push to Google Sheets'.")]
    return []


def precheck_node(query: str) -> List[Dict[str, Any]]:
    """precheck() for a request about one node (configure_node)."""
    if not precheck(query):
        return []
    return [_q("What should this node do?",
               "The request does not say how to set this node up. For example: 'predict churned and favour "
               "recall', or 'keep only rows from 2026'.")]


def _known_columns(infos: List[Dict[str, Any]]) -> Optional[List[Dict[str, Any]]]:
    """All source columns, or None when any source's columns are unknown (then no data checks)."""
    cols: List[Dict[str, Any]] = []
    for i in infos:
        if i.get("column_source") == "unknown" or not i.get("columns") or i.get("more_columns"):
            return None
        cols.extend(c for c in i["columns"] if c.get("name"))
    return cols


def _target_options(cols: List[Dict[str, Any]]) -> List[str]:
    """Columns that could be a label: few distinct values or numeric, never id-like."""
    picks = []
    for c in cols:
        name = str(c["name"])
        if re.search(r"(^id$|_id$|^id_|uuid|email|phone|name$)", name, re.IGNORECASE):
            continue
        distinct = c.get("distinct")
        if (isinstance(distinct, (int, float)) and 2 <= distinct <= 20) or c.get("type") == "numeric":
            picks.append(name)
    return picks or [str(c["name"]) for c in cols]


def _mentioned_columns(query: str, names: List[str]) -> List[str]:
    q = str(query or "").lower()
    out = []
    for n in names:
        for form in {n.lower(), n.lower().replace("_", " ")}:
            if len(form) >= 3 and re.search(r"(?<![a-z0-9])" + re.escape(form) + r"(?![a-z0-9])", q):
                out.append(n)
                break
    return out


def data_questions(intent: Dict[str, Any], infos: List[Dict[str, Any]], query: str = "") -> List[Dict[str, Any]]:
    """What the request needs from the data and the data does not settle. A target the request
    names (exactly one column mentioned) is filled into the intent instead of asked."""
    cols = _known_columns(infos)
    if cols is None:
        return []
    names = {str(c["name"]) for c in cols}
    pattern = intent.get("pattern")
    out: List[Dict[str, Any]] = []
    if pattern == "ml_supervised":
        target = intent.get("target_column")
        if not target:
            named = _mentioned_columns(query, sorted(_target_options(cols)))
            if len(named) == 1:
                intent["target_column"] = target = named[0]
            elif named or intent.get("source") != "llm":
                return out   # several columns named, or no LLM verdict: the planner picks
        if not target or str(target) not in names:
            why = (f"'{target}' is not a column in your sources." if target
                   else "A prediction model needs one column to learn to predict.")
            out.append(_q("Which column should the model predict?", why, "target_column", _target_options(cols)))
    elif pattern == "ml_forecast":
        tcol = intent.get("time_column")
        dated = [str(c["name"]) for c in cols if c.get("type") == "datetime" or _DATE_NAME_RE.search(str(c["name"]))]
        if (not tcol or str(tcol) not in names) and not dated:
            out.append(_q("Which column holds the date or time of each row?",
                          "A forecast needs a date column, and none of your source columns looks like one.",
                          "time_column", [str(c["name"]) for c in cols]))
        target = intent.get("target_column")
        if target and str(target) not in names:
            out.append(_q("Which value should be forecast?", f"'{target}' is not a column in your sources.",
                          "target_column", [str(c["name"]) for c in cols if c.get("type") == "numeric"]))
    return out


def llm_questions(intent: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Questions the intent LLM asked because the request is unclear or unrelated to the sources."""
    if intent.get("source") != "llm" or intent.get("clear") is not False:
        return []
    out = []
    for item in intent.get("questions") or []:
        if isinstance(item, dict) and str(item.get("question") or "").strip():
            field = str(item.get("field") or "").strip()
            opts = item.get("options") if isinstance(item.get("options"), list) else None
            out.append(_q(str(item["question"]).strip()[:300], str(item.get("reason") or "").strip()[:300],
                          field if field in HINT_FIELDS else None, opts))
        elif isinstance(item, str) and item.strip():
            out.append(_q(item.strip()[:300], ""))
    if not out:
        out.append(_q("Could you describe the result you want from these sources?",
                      str(intent.get("unclear_reason") or "The request is not clear enough to build a pipeline.")[:300]))
    return out[:4]


def gate(intent: Dict[str, Any], infos: List[Dict[str, Any]], answers: List[Dict[str, str]],
         query: str = "") -> List[Dict[str, Any]]:
    """Questions to ask before planning ([] = go ahead). After the user has answered once, the
    LLM's 'unclear' verdict is not asked again (no question loop); only open data questions are."""
    qs = [] if answers else llm_questions(intent)
    qs += data_questions(intent, infos, query)
    return [q for q in qs if not _answered(q, answers)][:4]


# ── Setup guide ─────────────────────────────────────────────────────────────────────────
def _how(field: str, spec: Dict[str, Any]) -> str:
    from backend.app.recommendation.workflow_builder.context import _SECRET_KEY_RE
    from backend.app.recommendation.workflow_builder.checker import _CONTACT_KEY_RE
    itype = str(spec.get("input_type") or "")
    if _SECRET_KEY_RE.search(field) or itype == "password":
        return "Open the node and pick a saved credential, or enter it there (it is stored encrypted)."
    if _CONTACT_KEY_RE.search(field):
        return "Open the node and type it in."
    if itype == "column_select" or field.endswith(("_column", "_columns")) or field in ("columns", "target"):
        return "Open the node and choose a column from the list."
    if isinstance(spec.get("enum"), list) and spec["enum"]:
        return "Open the node and pick one of: " + ", ".join(map(str, spec["enum"][:6])) + "."
    return "Open the node and fill it in."


def _filled(v: Any) -> bool:
    return v is not None and v != "" and v != [] and v != {}


def setup_steps(nodes: List[Dict[str, Any]], needs_setup: List[Dict[str, Any]], source_ids: List[str]) -> List[Dict[str, Any]]:
    """Per node: every needs_setup item, plus required settings that are still empty. Start nodes
    (the user's sources, or the node extend_from_node continues from) are the user's and left out."""
    from backend.app.recipes.base.registry import recipe_registry
    by_node: Dict[str, Dict[str, Dict[str, str]]] = {}
    specs: Dict[str, Tuple[Dict[str, Any], List[str]]] = {}
    for n in nodes:
        try:
            schema = recipe_registry.get_metadata(n["recipe_id"]).parameters_schema or {}
        except Exception:
            schema = {}
        specs[n["id"]] = (schema.get("properties") or {}, list(schema.get("required") or []))
    for item in needs_setup:
        nid, field = str(item.get("node_id") or ""), str(item.get("field") or "")
        if nid in specs and nid not in source_ids:
            by_node.setdefault(nid, {})[field] = {"why": str(item.get("why") or "")}
    for n in nodes:
        if n["id"] in source_ids:
            continue
        props, required = specs.get(n["id"], ({}, []))
        for field in required:
            if not _filled((n.get("config") or {}).get(field)) and not _filled((props.get(field) or {}).get("default")):
                by_node.setdefault(n["id"], {}).setdefault(field, {"why": "Required and not set yet."})
    out = []
    for n in nodes:
        fields = by_node.get(n["id"])
        if not fields:
            continue
        props = specs.get(n["id"], ({}, []))[0]
        items = []
        for field, info in fields.items():
            spec = props.get(field) or {}
            items.append({"field": field, "title": str(spec.get("title") or field or "Settings"),
                          "why": info["why"], "how": _how(field, spec) if field else "Open the node and check its settings."})
        out.append({"node_id": n["id"], "label": n.get("label") or n["recipe_id"], "recipe_id": n["recipe_id"], "items": items})
    return out


def before_you_run(steps: List[Dict[str, Any]], unsupported: List[str], limit: int = 10) -> str:
    """Plain-text section appended to the explanation."""
    parts = []
    lines = [f"- {s['label']}: {it['title']} ({it['why'].rstrip('.')}). {it['how']}"
             for s in steps for it in s["items"]]
    if lines:
        more = f"\n- ...and {len(lines) - limit} more (see setup_steps)." if len(lines) > limit else ""
        parts.append("Before you run, configure these nodes:\n" + "\n".join(lines[:limit]) + more)
    if unsupported:
        parts.append("Not included (no recipe can do it yet):\n" + "\n".join(f"- {u}" for u in unsupported[:6]))
    return "\n\n".join(parts)
