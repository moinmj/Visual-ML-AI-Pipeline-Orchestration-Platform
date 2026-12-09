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
import functools
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

from backend.app.recommendation.workflow_builder.spec import MAX_QUESTIONS

HINT_FIELDS = ("target_column", "task_type", "time_column")
# Forecast with no numeric column: forecast a row count, or leave the forecast out.
FORECAST_FIELD = "forecast_measure"
FORECAST_COUNT = "Forecast the number of rows per period (a count)"
FORECAST_SKIP = "Skip the forecast"
COUNT_COLUMN = "row_count"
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
# Everyday words of data requests, on top of the words in the recipe catalog (see _vocabulary).
_COMMON_WORDS = set("""
a about above add after all also an and any are as at average avg be before below best between both bottom
build by calculate can change check clean column columns combine compare compute convert copy count create
customer customers daily data dataset date day days delete details do does drop each email every export
fill filter find first for from get give group has have how if in into is it its keep last latest less list
look make many mask match max mean median merge min missing month monthly months more most move my need new
next not number of on one only or order orders other our out over per percent predict product products put
rank read remove rename report row rows sales save score send set should show sort split sum summarise
summarize table take than that the their them then these this those to top total trend turn under unique
update use value values want week weekly what when where which who whose why will with without year yearly
years you your
accuracy auc balance balanced bigger class classes decrease deep depth error f1 fast faster favor favour higher
improve imbalanced increase large learning loss lower mae overfit overfitting precision prefer rate recall reduce
rmse shallow slow slower small smaller speed tree trees tune tuning weight weights
""".split())
# "do something with this" and the like: says nothing about what to build.
_VAGUE_RE = re.compile(r"^(please )?(just )?(do|make|build|create|try|show) (something|anything|stuff)( useful| cool| interesting)?"
                       r"( with| from| on| for)?( this| it| that| the data| these| my data| the sources?)?( please)?$")
_WORD3_RE = re.compile(r"[a-z]{3,}")


@functools.lru_cache(maxsize=1)
def _catalog_words() -> frozenset:
    """Words of every recipe id, name and description (built once per process)."""
    try:
        from backend.app.recommendation.workflow_builder.catalog import available_metas
        text = " ".join(f"{m.recipe_id.replace('_', ' ')} {m.name} {m.description}" for m in available_metas())
    except Exception:
        return frozenset()
    words = set(_WORD3_RE.findall(text.lower()))
    return frozenset(s for w in words for s in _stems(w))      # 'forecasting' also gives 'forecast'



def _stems(word: str) -> List[str]:
    out = [word]
    for suffix in ("ies", "es", "s", "ed", "ing", "ly"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            out.append(word[: -len(suffix)] + ("y" if suffix == "ies" else ""))
    return out


def no_known_words(query: str, names: Iterable[str] = ()) -> bool:
    """True when the request has words but none is a known word, a recipe term, a column or a source
    name ('asdf qwer zxcv'). A request with one recognisable word is never stopped here."""
    words = _WORD3_RE.findall(str(query or "").lower())
    if not words:
        return False
    vocab = _COMMON_WORDS | _catalog_words()
    if len(vocab) <= len(_COMMON_WORDS):
        return False                    # no catalog to judge by: do not guess
    own = set()
    for n in names or ():
        own |= set(_WORD3_RE.findall(str(n).lower().replace("_", " "))) | {str(n).lower()}
    return not any(s in vocab or s in own for w in words for s in _stems(w))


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
def precheck(query: str, names: Iterable[str] = ()) -> List[Dict[str, Any]]:
    """No LLM: a request with no real words, one that only says 'do something', or one in which no
    word is known (names: the sources' columns and labels, which count as known words)."""
    q = re.sub(r"\s+", " ", str(query or "")).strip()
    words = _WORD_RE.findall(q)
    norm = re.sub(r"[^a-z ]", "", q.lower()).strip()
    real = [w for w in words if re.search(r"[aeiouy]", w, re.IGNORECASE)
            and not re.search(r"[^aeiouy]{5,}", w, re.IGNORECASE)]
    if not real or norm in _VAGUE or _VAGUE_RE.match(norm) or (len(real) == 1 and len(q) < 12 and not _ACTION_RE.match(real[0])) \
            or no_known_words(q, names):
        return [_q("What should the pipeline do with your sources?",
                   "The request does not say what to build. For example: 'predict churn and email the "
                   "top 20 at-risk customers', or 'clean nulls and push to Google Sheets'.")]
    return []


def precheck_node(query: str, names: Iterable[str] = ()) -> List[Dict[str, Any]]:
    """precheck() for a request about one node (configure_node)."""
    if not precheck(query, names):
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


# Minimum rows before a model step is proposed, per pattern.
ML_MIN_ROWS = {"ml_supervised": 20, "ml_forecast": 12, "ml_unsupervised": 10}
ML_SKIP = "Skip the model for now"
ML_BUILD = "Build it anyway (I will add more data before running)"
_CUE_RES = [
    re.compile(r"\b([a-z][a-z0-9_]{1,30})\s+as\s+(?:the\s+|a\s+)?(?:target|label)\b"),
    re.compile(r"\b(?:predict|predicting|forecast|forecasting|classify|target(?:\s+(?:column|variable))?\s*(?:is|=|:))\s+"
               r"(?:the\s+|a\s+)?([a-z][a-z0-9_]{1,30})"),
]
_STOP = {"the", "a", "an", "it", "this", "that", "data", "model", "value", "values", "which", "what", "whether",
         "if", "next", "how", "who", "when", "future", "some", "all"}
# Choices the builder makes itself (merge type and keys, task type, encoders, dedupe keys, fill
# and outlier methods): never asked. One rule, shared with spec.py.
from backend.app.recommendation.workflow_builder.spec import _BUILDER_DECIDES_RE  # noqa: E402


def _bad_target(col: Dict[str, Any]) -> bool:
    return col.get("hint") in ("identifier", "free_text")


_ID_NAME_RE = re.compile(r"(^id$|_id$|^id_|uuid|email|phone|name$)", re.IGNORECASE)


def _numeric_measures(cols: List[Dict[str, Any]]) -> List[str]:
    """Numeric columns that are measures, not ids or codes: what a forecast can forecast."""
    return [str(c["name"]) for c in cols
            if c.get("type") == "numeric" and not _bad_target(c) and not _ID_NAME_RE.search(str(c["name"]))]


def _target_options(cols: List[Dict[str, Any]], exclude: Any = ()) -> List[str]:
    """Columns that could be a label: few distinct values or numeric; never ids, names, contacts
    or free text."""
    ok = [c for c in cols if str(c["name"]) not in exclude and not _bad_target(c)
          and not re.search(r"(^id$|_id$|^id_|uuid|email|phone|name$)", str(c["name"]), re.IGNORECASE)]
    picks = [str(c["name"]) for c in ok
             if (isinstance(c.get("distinct"), (int, float)) and 2 <= c["distinct"] <= 20) or c.get("type") == "numeric"]
    return picks or [str(c["name"]) for c in ok] or [str(c["name"]) for c in cols if str(c["name"]) not in exclude]


def _mentioned_columns(query: str, names: List[str]) -> List[str]:
    q = str(query or "").lower()
    out = []
    for n in names:
        for form in {n.lower(), n.lower().replace("_", " ")}:
            if len(form) >= 3 and re.search(r"(?<![a-z0-9])" + re.escape(form) + r"(?![a-z0-9])", q):
                out.append(n)
                break
    return out


def resolve_column(word: str, names: Any) -> Optional[str]:
    """The column a word most likely means: exact, then a close spelling ('query' -> 'inquiry'),
    then a unique containing name. None when nothing is close or it is ambiguous."""
    import difflib
    w = str(word or "").strip().lower()
    if len(w) < 3:
        return None
    lower = {str(n).lower(): str(n) for n in names}
    spaced = {k.replace("_", " "): v for k, v in lower.items()}
    if w in lower or w in spaced:
        return lower.get(w) or spaced[w]
    for s in _stems(w)[1:]:                   # 'emails' -> 'email'
        if s in lower or s in spaced:
            return lower.get(s) or spaced[s]
    close = difflib.get_close_matches(w, list(lower), n=2, cutoff=0.6)
    if len(close) == 1 or (len(close) == 2 and difflib.SequenceMatcher(None, w, close[0]).ratio()
                           > difflib.SequenceMatcher(None, w, close[1]).ratio() + 0.1):
        return lower[close[0]]
    contains = [v for k, v in lower.items() if len(w) >= 4 and (w in k or k in w)]
    return contains[0] if len(contains) == 1 else None


def target_question(query: str, cols: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """For a model node (configure_node): the column the request asks to predict, when it is an id,
    a name, a contact or free text, is asked about with real target options instead (no LLM).
    cols: the node's input columns as summaries (name, type, hint, distinct)."""
    names = [str(c.get("name")) for c in cols if c.get("name")]
    if not names:
        return []
    picked = next((c for c in (resolve_column(w, names) for w in _cue_words(query)) if c), None)
    if picked is None and re.search(r"\b(predict|predicting|target|label|classify)\b", str(query), re.IGNORECASE):
        mentioned = _mentioned_columns(query, names)
        picked = mentioned[0] if len(mentioned) == 1 else None
    col = next((c for c in cols if str(c.get("name")) == picked), None)
    if col is None:
        return []
    looks_id = re.search(r"(^id$|_id$|^id_|uuid|email|phone|name$)", str(picked), re.IGNORECASE)
    if not (_bad_target(col) or looks_id):
        return []
    what = {"free_text": "free text"}.get(col.get("hint"), "an identifier (a different value per row)")
    return [_q("Which column should the model predict?",
               f"'{picked}' is {what}, so a model cannot learn to predict it.",
               "target_column", _target_options(cols))]


def _cue_words(query: str) -> List[str]:
    q = str(query or "").lower()
    words = []
    for rx in _CUE_RES:
        for m in rx.finditer(q):
            if m.group(1) not in _STOP and m.group(1) not in words:
                words.append(m.group(1))
    return words


def _rows(infos: List[Dict[str, Any]]) -> Optional[int]:
    counts = [i.get("row_count") for i in infos]
    if not counts or not all(isinstance(c, int) for c in counts):
        return None
    return min(counts)


def data_questions(intent: Dict[str, Any], infos: List[Dict[str, Any]], query: str = "",
                   answers: Any = ()) -> List[Dict[str, Any]]:
    """What the request needs from the data and the data does not settle. Settled here instead of
    asked: a target the request names (also misspelt: 'query' -> 'inquiry'); a model on too few
    rows is asked about once (skip it, or build anyway). Assumptions made go to
    intent["assumptions"] and are shown as warnings."""
    cols = _known_columns(infos)
    if cols is None:
        return []
    by_name = {str(c["name"]): c for c in cols}
    names = set(by_name)
    pattern = intent.get("pattern")
    notes = intent.setdefault("assumptions", [])
    out: List[Dict[str, Any]] = []

    rows, min_rows = _rows(infos), ML_MIN_ROWS.get(pattern)
    if min_rows and rows is not None and rows < min_rows:
        choice = next((a["answer"] for a in answers or [] if a.get("field") == "ml_anyway"), "")
        if not choice:
            return [_q(f"Your data has {rows} row{'' if rows == 1 else 's'}, and a model needs at least {min_rows}. "
                       "What should I do?",
                       "With this few rows the model step would fail when the pipeline runs.",
                       "ml_anyway", [ML_SKIP, ML_BUILD])]
        if choice.lower().startswith("skip"):
            intent["pattern"] = "transform"
            notes.append(f"Left out the model steps: the data has {rows} row(s) and a model needs at least {min_rows}.")
            return out
        notes.append(f"Model steps built anyway: load at least {min_rows} rows before running (the data has {rows}).")

    def _fix(target: Any) -> Any:
        if target and str(target) not in names:
            fixed = resolve_column(str(target), names)
            if fixed:
                notes.append(f"Took '{target}' to mean the column '{fixed}'.")
                return fixed
        return target

    chosen = {a["answer"] for a in answers or [] if a.get("field") == "target_column"}
    if pattern == "ml_supervised":
        target = intent["target_column"] = _fix(intent.get("target_column"))
        if not target:
            for word in _cue_words(query):
                fixed = resolve_column(word, names)
                if fixed:
                    if fixed.lower() not in (word, word.replace(" ", "_")):
                        notes.append(f"Took '{word}' to mean the column '{fixed}'.")
                    intent["target_column"] = target = fixed
                    break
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
        elif _bad_target(by_name[str(target)]) and str(target) not in chosen:
            kind = ("a name or id, different for every person" if by_name[str(target)].get("hint") == "identifier"
                    else "free text (sentences that differ from row to row)")
            out.append(_q("Which column should the model predict?",
                          f"'{target}' is {kind}, so a model cannot learn to predict it.",
                          "target_column", _target_options(cols, exclude={str(target)})))
    elif pattern == "ml_forecast":
        tcol = intent["time_column"] = _fix(intent.get("time_column"))
        dated = [str(c["name"]) for c in cols if c.get("type") == "datetime" or _DATE_NAME_RE.search(str(c["name"]))]
        if (not tcol or str(tcol) not in names) and not dated:
            out.append(_q("Which column holds the date or time of each row?",
                          "A forecast needs a date column, and none of your source columns looks like one.",
                          "time_column", [str(c["name"]) for c in cols]))
        target = intent["target_column"] = _fix(intent.get("target_column"))
        measures = _numeric_measures(cols)
        if not measures:
            # Nothing numeric to forecast: offering text columns leads to a plan that cannot be built.
            choice = next((a["answer"] for a in answers or [] if a.get("field") == FORECAST_FIELD), "")
            if not choice:
                what = (f"'{target}' is text, and a forecast needs numbers. " if target and str(target) in names
                        else "")
                out.append(_q("Your data has no numeric column to forecast. What should I forecast?",
                              what + "I can count the rows in each period (e.g. orders per month) and forecast "
                              "that count, or leave the forecast out.", FORECAST_FIELD, [FORECAST_COUNT, FORECAST_SKIP]))
            elif choice.lower().startswith("skip"):
                intent["pattern"] = "transform"
                intent["target_column"] = None
                notes.append("Left out the forecast: the data has no numeric column to forecast.")
            else:
                intent["target_column"] = COUNT_COLUMN
                notes.append(f"Forecast the number of rows per period: first count the rows per period of the date "
                             f"column into a column named '{COUNT_COLUMN}' (e.g. a sql_step with "
                             f"COUNT(*) AS {COUNT_COLUMN} grouped by the date), then forecast '{COUNT_COLUMN}'.")
        elif target and (str(target) not in names or str(target) not in measures):
            why = (f"'{target}' is not a column in your sources." if str(target) not in names
                   else f"'{target}' is not a number, and a forecast needs numbers.")
            out.append(_q("Which value should be forecast?", why, "target_column", measures))
    return out


def llm_questions(intent: Dict[str, Any], infos: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
    """Questions the intent LLM asked because the request is unclear or unrelated to the sources.
    Questions about choices the builder makes itself (merge type and keys, task type, encoding)
    are dropped, and column options are kept to real columns."""
    if intent.get("source") != "llm" or intent.get("clear") is not False:
        return []
    cols = _known_columns(infos or [])
    names = {str(c["name"]) for c in cols} if cols else None
    raw = intent.get("questions") or []
    out = []
    for item in raw:
        if isinstance(item, str):
            item = {"question": item}
        if not isinstance(item, dict) or not str(item.get("question") or "").strip():
            continue
        question = str(item["question"]).strip()[:300]
        field = str(item.get("field") or "").strip()
        if field == "task_type" or (field not in ("target_column", "time_column") and _BUILDER_DECIDES_RE.search(question)):
            continue
        opts = [str(o) for o in item["options"]] if isinstance(item.get("options"), list) else None
        if field == "target_column" and intent.get("pattern") == "ml_forecast" and cols:
            if not _numeric_measures(cols):
                continue           # asked by the data checks instead (count the rows, or skip)
            opts = [o for o in (opts or []) if o in _numeric_measures(cols)] or _numeric_measures(cols)
            out.append(_q(question, str(item.get("reason") or "").strip()[:300], field, opts))
            continue
        if field in ("target_column", "time_column") and names is not None:
            real = [o for o in (opts or []) if o in names]
            opts = real or (_target_options(cols) if field == "target_column" else sorted(names))
        out.append(_q(question, str(item.get("reason") or "").strip()[:300],
                      field if field in HINT_FIELDS else None, opts))
    if not out and not raw:
        out.append(_q("Could you describe the result you want from these sources?",
                      str(intent.get("unclear_reason") or "The request is not clear enough to build a pipeline.")[:300]))
    return out[:MAX_QUESTIONS]


def gate(intent: Dict[str, Any], infos: List[Dict[str, Any]], answers: List[Dict[str, str]],
         query: str = "") -> List[Dict[str, Any]]:
    """Questions to ask before planning ([] = go ahead). Data questions come first; a too-few-rows
    question is asked alone. After the user has answered once, the LLM's 'unclear' verdict is not
    asked again (no question loop); only open data questions are."""
    qs = data_questions(intent, infos, query, answers)
    if not any(q.get("field") == "ml_anyway" for q in qs):
        qs += [] if answers else llm_questions(intent, infos)
    return [q for q in qs if not _answered(q, answers)][:MAX_QUESTIONS]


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
