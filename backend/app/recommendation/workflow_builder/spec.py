"""
The request spec: what the builder understood, written down so it can be checked.

  goal          one sentence
  steps         the ordered things the request asks for: [{"id": "s1", "does": "..."}]
  column_refs   every column-like word in the request matched to a real column, with confidence
  ambiguities   open choices: [{"question", "reason", "options", "field", "blocking", "default"}]

resolve_spec() settles what it can before anything is asked:
  - a column word that is a real column, or close to exactly one ('query' -> 'inquiry'), is mapped
    and the mapping is shown as an assumption; one that matches nothing is asked about
  - an ambiguity is asked only when it is blocking (a different answer gives a different pipeline
    or different numbers) and has not been answered; otherwise its default is taken and shown.
    After one round of answers nothing new is asked: defaults are taken and shown
  - choices the builder makes itself (join type, keys, task type, encoders) are never asked

coverage() checks that every step was built: each plan node names the step(s) it implements
("step": "s2"), and a step with no node and no "unsupported" entry goes back to the planner.
"""
import difflib
import re
from typing import Any, Dict, List, Optional, Set, Tuple

MAX_STEPS = 15
MAX_QUESTIONS = 3
COLUMN_FIELD = "column:"          # field of a "which column do you mean by X" question

SPEC_FORMAT = (
    '"goal": "one sentence: the result the user wants", '
    '"steps": [{"id": "s1", "does": "one thing the request asks for, in the user\'s words, in order"}], '
    '"column_refs": [{"said": "word(s) the user used for a column", "column": "the source column it means or null", '
    '"confidence": 0.0-1.0}], '
    '"ambiguities": [{"question": "...", "reason": "why it matters", "options": ["..."], '
    '"field": "target_column"|"time_column"|null, "blocking": true|false, "default": "the option you would pick"}]'
)
SPEC_RULES = (
    " Split the request into steps: every action the user names is its own step (union, deduplicate, join, "
    "filter, aggregate, sort, train, email ...). In column_refs list every word the user uses for a column, "
    "including misspelt or loose ones ('query' for a column named inquiry). In ambiguities list only real open "
    "choices; set blocking=true only when a different answer gives a different pipeline or different numbers "
    "and the data cannot settle it. Never list as ambiguities what the builder decides itself: join or append, "
    "join keys, classification or regression, encoders, splits. The sources are already loaded: never list "
    "loading or reading them as a step."
)

_BUILDER_DECIDES_RE = re.compile(r"\b(join|merge|append|union|keys?|classification|regression|task type|algorithm|"
                                 r"which model|model type|kind of model|type of (ml|model)|encod|scal|split|"
                                 r"duplicat|dedup|imput|fill(ing)? (in )?(the )?(missing|null|gap|blank)|outlier)",
                                 re.IGNORECASE)
_STEP_SPLIT_RE = re.compile(r"(?:\.\s+|;\s*|,?\s+(?:and\s+)?then\s+|,?\s+afterwards\s+|,?\s+after that\s+)",
                            re.IGNORECASE)


def _q(question: str, reason: str, field: Optional[str] = None, options: Optional[List[str]] = None) -> Dict[str, Any]:
    out: Dict[str, Any] = {"question": question, "reason": reason}
    if field:
        out["field"] = field
    if options:
        out["options"] = [str(o) for o in options][:12]
    return out


# ── Normalising what the LLM wrote ──────────────────────────────────────────────────────
def heuristic_steps(query: str) -> List[Dict[str, str]]:
    """Steps from the request's sentences and 'then's (no LLM)."""
    parts = [p.strip(" ,.") for p in _STEP_SPLIT_RE.split(str(query or "")) if p and len(p.strip(" ,.")) > 3]
    return [{"id": f"s{i}", "does": p[:200]} for i, p in enumerate(parts[:MAX_STEPS], 1)]


def normalize_spec(intent: Dict[str, Any]) -> Dict[str, Any]:
    """Cleans the spec parts of the intent in place; missing parts become empty lists."""
    steps = []
    for i, s in enumerate(intent.get("steps") or [], 1):
        does = s.get("does") if isinstance(s, dict) else s
        if str(does or "").strip():
            sid = str((s.get("id") if isinstance(s, dict) else "") or f"s{i}").strip()[:10]
            if sid not in {x["id"] for x in steps}:
                steps.append({"id": sid, "does": str(does).strip()[:200]})
    intent["steps"] = steps[:MAX_STEPS]
    refs = []
    for r in intent.get("column_refs") or []:
        if isinstance(r, dict) and str(r.get("said") or r.get("column") or "").strip():
            try:
                conf = max(0.0, min(1.0, float(r.get("confidence", 0.5))))
            except (TypeError, ValueError):
                conf = 0.5
            refs.append({"said": str(r.get("said") or r.get("column")).strip()[:60],
                         "column": str(r["column"]).strip() if r.get("column") else None, "confidence": conf})
    intent["column_refs"] = refs[:30]
    amb = []
    for a in intent.get("ambiguities") or []:
        if isinstance(a, dict) and str(a.get("question") or "").strip():
            amb.append({"question": str(a["question"]).strip()[:300], "reason": str(a.get("reason") or "").strip()[:300],
                        "options": [str(o) for o in a.get("options") or []][:12] if isinstance(a.get("options"), list) else [],
                        "field": str(a.get("field") or "").strip() or None,
                        "blocking": a.get("blocking") is True,
                        "default": str(a["default"]).strip() if a.get("default") not in (None, "") else None})
    intent["ambiguities"] = amb[:8]
    intent["goal"] = str(intent.get("goal") or "").strip()[:300]
    return intent


# ── Resolving before asking ─────────────────────────────────────────────────────────────
def _answer_for(question: Dict[str, Any], answers: List[Dict[str, str]]) -> Optional[str]:
    for a in answers:
        if question.get("field") and a.get("field") == question["field"]:
            return a["answer"]
        if a.get("question") and a["question"].strip().lower() == str(question.get("question", "")).strip().lower():
            return a["answer"]
    return None


def _is_source_name(said: str, labels: List[str]) -> bool:
    """'sales' when a source is called 'Sales 2021': the user named a table, not a column."""
    from backend.app.recommendation.workflow_builder.clarify import _stems
    words = {w for lab in labels for w in re.findall(r"[a-z0-9]+", str(lab).lower())} | \
            {str(lab).strip().lower() for lab in labels}
    said = said.strip().lower()
    return any(s in words for s in _stems(said)) or any(s.rstrip("s") in words for s in _stems(said))


# Words the LLM sometimes lists as column words that are never meant as a column: verbs of the
# request and time / function words ("what product will run for next 10 years").
_NOT_COLUMN_WORDS = set("""
a about after all an and any are be been before build building by can could create do does doing for
forecast forecasting from get give go going have how if in into is it its make making many me much my
next now of on or our over per predict predicting prediction run running runs see send should show
some than that the their them then there these this those to train training upcoming use want what
when where which who whose why will with would year years month months week weeks day days future
""".split())


def _said_in_query(said: str, query: str) -> bool:
    """True when every word of `said` (or a form of it) appears in the request."""
    from backend.app.recommendation.workflow_builder.clarify import _stems
    q_words = set()
    for w in re.findall(r"[a-z0-9]+", str(query or "").lower().replace("_", " ")):
        q_words.update(_stems(w))
    words = re.findall(r"[a-z0-9]+", str(said or "").lower().replace("_", " "))
    return bool(words) and all(any(s in q_words for s in _stems(w)) for w in words)


def resolve_spec(intent: Dict[str, Any], column_names: Optional[List[str]], answers: List[Dict[str, str]],
                 source_labels: Optional[List[str]] = None, query: Optional[str] = None) -> List[Dict[str, Any]]:
    """Fills intent["column_map"] and intent["assumptions"]; returns the questions still worth asking.
    source_labels: names of the sources; a word that names a source is not asked about as a column.
    query: the request; a column word that is not in it (the LLM added it) is dropped."""
    from backend.app.recommendation.workflow_builder.clarify import resolve_column
    notes = intent.setdefault("assumptions", [])
    cmap: Dict[str, str] = dict(intent.get("column_map") or {})
    if query is not None:
        cmap = {k: v for k, v in cmap.items() if _said_in_query(k, query)}
        intent["column_refs"] = [r for r in intent.get("column_refs") or [] if _said_in_query(r["said"], query)]
    questions: List[Dict[str, Any]] = []
    asked_before = bool(answers)

    # column words
    if column_names:
        names = list(column_names)
        for ref in intent.get("column_refs") or []:
            said = ref["said"]
            field = f"{COLUMN_FIELD}{said}"
            answered = _answer_for({"field": field}, answers)
            if answered:
                cmap[said] = answered
                continue
            col = ref.get("column") if ref.get("column") in names else None
            col = col or resolve_column(said, names) or (resolve_column(ref["column"], names) if ref.get("column") else None)
            if not col and _is_source_name(said, source_labels or []):
                continue           # a table name ('join sales with products'), not a column
            if not col and said.strip().lower() in _NOT_COLUMN_WORDS:
                continue           # a verb or function word ('run', 'next'), not a column
            if col:
                cmap[said] = col
                if col.lower() not in (said.lower(), said.lower().replace(" ", "_")):
                    note = f"Took '{said}' to mean the column '{col}'."
                    if note not in notes:
                        notes.append(note)
            elif not asked_before:
                # Near spellings first when there are any; otherwise every column.
                close = difflib.get_close_matches(said.lower(), [n.lower() for n in names], n=5, cutoff=0.5)
                opts = [n for n in names if n.lower() in close] or names
                questions.append(_q(f"Which column do you mean by '{said}'?",
                                    f"No column in your sources is called '{said}'.", field, opts))
    intent["column_map"] = cmap

    # open choices
    for amb in intent.get("ambiguities") or []:
        if amb.get("field") in ("target_column", "time_column"):
            continue               # asked by the data checks, with real columns
        answered = _answer_for(amb, answers)
        if answered:
            continue
        decide_self = bool(_BUILDER_DECIDES_RE.search(amb["question"]))
        if amb["blocking"] and not decide_self and not asked_before:
            questions.append(_q(amb["question"], amb["reason"], None, amb["options"]))
        elif amb.get("default") and not decide_self:
            notes.append(f"Assumed '{amb['default']}' for: {amb['question'].rstrip('?')}.")
    return questions[:MAX_QUESTIONS]


# ── Prompt text ─────────────────────────────────────────────────────────────────────────
def spec_for_prompt(intent: Dict[str, Any]) -> str:
    lines = []
    if intent.get("goal"):
        lines.append(f"Goal: {intent['goal']}")
    if intent.get("steps"):
        lines.append("Steps (implement EVERY one; tag each node with the step id(s) it implements):")
        lines += [f"  {s['id']}: {s['does']}" for s in intent["steps"]]
    if intent.get("column_map"):
        lines.append("Column words in the request mean: "
                     + ", ".join(f"'{k}' = column '{v}'" for k, v in intent["column_map"].items()))
    if intent.get("assumptions"):
        lines.append("Decided already: " + " ".join(intent["assumptions"]))
    return "\n".join(lines)


# ── Coverage ────────────────────────────────────────────────────────────────────────────
def _node_steps(raw: Dict[str, Any]) -> List[str]:
    v = raw.get("step") if "step" in raw else raw.get("steps")
    items = v if isinstance(v, list) else re.split(r"[,\s]+", str(v or ""))
    return [str(x).strip() for x in items if str(x).strip()]


# A step that only loads / reads the sources: done by the source nodes themselves.
_LOAD_VERBS = {"load", "loads", "loading", "read", "reads", "reading", "ingest", "ingesting", "import", "importing",
               "fetch", "fetching", "get", "pull", "open", "use", "take", "bring", "start", "connect"}
_LOAD_FILLER = {"the", "a", "an", "from", "of", "in", "into", "with", "and", "all", "data", "dataset", "datasets",
                "csv", "file", "files", "table", "tables", "source", "sources", "input", "inputs", "records", "rows",
                "sheet", "excel", "json", "parquet", "raw", "given", "provided", "uploaded", "existing", "this", "it",
                "loader", "node", "nodes", "frame", "dataframe"}


def is_source_step(does: str, source_words: Set[str]) -> bool:
    """'Load the CSV data from src_1' -> True; 'Load and clean the data' -> False."""
    words = re.findall(r"[a-z0-9_]+", str(does or "").lower())
    if not words or not any(w in _LOAD_VERBS for w in words):
        return False
    return all(w in _LOAD_VERBS or w in _LOAD_FILLER or w in source_words for w in words)


def coverage(steps: List[Dict[str, str]], plan: Dict[str, Any], kept_ids: Any,
             sources: Optional[List[Dict[str, Any]]] = None) -> Tuple[List[Dict[str, Any]], List[str]]:
    """(status per step, problems for the planner). A step is covered by a kept node tagged with
    it, or by an 'unsupported' entry that names it ('s3: ...'). A step that only loads the sources
    is covered by the source nodes (sources: [{"node_id", "label"}])."""
    source_ids = [str(s.get("node_id")) for s in sources or [] if s.get("node_id")]
    source_words: Set[str] = set()
    for s in sources or []:
        for part in (s.get("node_id"), s.get("label")):
            source_words |= set(re.findall(r"[a-z0-9_]+", str(part or "").lower()))
    by_step: Dict[str, List[str]] = {}
    for raw in plan.get("nodes") or []:
        if isinstance(raw, dict) and str(raw.get("id")) in kept_ids:
            for sid in _node_steps(raw):
                by_step.setdefault(sid, []).append(str(raw["id"]))
    unsupported = " ".join(str(u) for u in plan.get("unsupported") or [])
    status, problems = [], []
    for s in steps:
        nodes = by_step.get(s["id"], [])
        if not nodes and source_ids and is_source_step(s["does"], source_words):
            nodes = list(source_ids)
        declared = bool(re.search(r"(?<![a-z0-9])" + re.escape(s["id"]) + r"(?![0-9])", unsupported, re.IGNORECASE))
        state = "built" if nodes else ("not_supported" if declared else "missing")
        status.append({"id": s["id"], "does": s["does"], "node_ids": nodes, "status": state})
        if state == "missing":
            problems.append(f"Step {s['id']} ('{s['does']}') has no node. Add the node(s) that do it and set their "
                            f"\"step\" to \"{s['id']}\", or list it in unsupported as \"{s['id']}: <why>\".")
    return status, problems


def understanding(intent: Dict[str, Any], step_status: List[Dict[str, Any]]) -> Dict[str, Any]:
    """What the builder understood, for the 'Here is what I understood' panel."""
    return {"goal": intent.get("goal") or "", "steps": step_status,
            "column_map": intent.get("column_map") or {}, "assumptions": list(intent.get("assumptions") or [])}
