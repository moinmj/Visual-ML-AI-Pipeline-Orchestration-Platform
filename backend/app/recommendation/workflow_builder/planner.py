"""
The LLM stages of the builder: understand the request, plan the pipeline, repair it.

All calls go through the shared provider chain (Groq -> Gemini -> OpenAI, llm_client), with a
cut-off reply continued once. The prompts carry column summaries and stripped settings only
(context.py), never secrets or raw rows.
"""
import json
import re
from typing import Any, Dict, List, Optional, Tuple

from backend.app.recommendation.workflow_builder.catalog import PATTERNS
from backend.app.recommendation.workflow_builder.spec import SPEC_FORMAT, SPEC_RULES, spec_for_prompt

HUB_RECIPES = ("multi_agent_orchestrator", "llm_agent", "chatbot_endpoint")

SKELETONS: Dict[str, str] = {
    "ml_supervised": (
        "sources -> (dataset_join when there are 2+ sources) -> cleaning steps only where the columns need them "
        "(missing values, categorical encoding, type conversion) -> a split (stratified_split for classification, "
        "train_test_split otherwise) -> one trainer -> model_evaluator. Both the split node AND the trainer connect "
        "to model_evaluator. Trainers and splits need target_column; trainers need task_type."
    ),
    "ml_forecast": (
        "sources -> date parsing / aggregation if the time column or grain needs it -> a forecaster "
        "(prophet_forecaster or arima_forecaster) with date_column, target_column and horizon_periods; "
        "add a time_series_split + evaluator only if the user asks to evaluate."
    ),
    "ml_unsupervised": "sources -> cleaning where needed -> scaling -> the anomaly or clustering step the query asks for.",
    "transform": "sources -> the cleaning / reshaping / aggregation steps in the order the query implies -> destinations only if asked.",
    "agent_loop": (
        "sources -> a hub (multi_agent_orchestrator) -> workers (web_browsing_agent, llm_agent, document_qa_agent, ...). "
        "For EVERY worker add an edge hub->worker AND worker->hub. Add ONE exit edge from the hub to the next "
        "non-worker step (e.g. structured_output_enforcer), then destinations. Set the hub's required_agents to the "
        "worker node ids."
    ),
    "trigger_reply": (
        "trigger source -> agent_guardrail when the query mentions PII or safety -> a hub (chatbot_endpoint for chat, "
        "multi_agent_orchestrator otherwise) with workers (e.g. document_qa_agent), each with hub->worker and "
        "worker->hub edges -> ONE exit edge to the reply destination on the same channel as the trigger "
        "(telegram_trigger -> telegram, teams_trigger -> ms_teams_notifier, email trigger -> gmail)."
    ),
}

_HEURISTIC_INTENT: List[Tuple[str, str]] = [
    (r"forecast|next (week|month|quarter|year)|time.?series|predict .* (sales|demand|revenue) .* (next|future)", "ml_forecast"),
    (r"anomal|fraud|outlier detection|cluster|segment", "ml_unsupervised"),
    (r"classif|churn|predict|regress|train (a )?model|machine learning|\bml\b", "ml_supervised"),
    (r"research|competitor|orchestrat|multi.?agent|briefing|browse|web search", "agent_loop"),
    (r"reply|chatbot|answer (the )?(customer|user|question)|support bot|triage", "trigger_reply"),
]


def _llm(system_prompt: str, user_prompt: str, max_tokens: int) -> Dict[str, Any]:
    from backend.app.recipes.agents.llm_client import call_llm_complete
    return call_llm_complete(system_prompt=system_prompt, user_prompt=user_prompt, provider="auto",
                             temperature=0.1, max_tokens=max_tokens, timeout=60.0)


def _parse(content: Optional[str]) -> Optional[Dict[str, Any]]:
    from backend.app.recipes.agents.agent_routing import parse_json_object
    return parse_json_object(content) if content else None


def heuristic_intent(query: str, sources: List[Dict[str, Any]]) -> Dict[str, Any]:
    q = str(query or "").lower()
    trigger = any(str(s.get("recipe_id", "")).endswith("_trigger") or s.get("recipe_id") == "email_trigger_imap"
                  for s in sources)
    pattern = "transform"
    for rx, pat in _HEURISTIC_INTENT:
        if re.search(rx, q):
            pattern = pat
            break
    if trigger and pattern in ("transform", "agent_loop"):
        pattern = "trigger_reply"
    return {"pattern": pattern, "capabilities": [], "source": "heuristic"}


def understand_request(query: str, sources: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Stage 2: pattern, capabilities and ML hints. Falls back to keyword rules without an LLM."""
    brief = [{"node_id": s["node_id"], "recipe_id": s["recipe_id"],
              "columns": [c.get("name") for c in s.get("columns", [])][:40]} for s in sources]
    system = (
        "You classify a request to build a data / AI pipeline. Reply with ONE JSON object: "
        '{"pattern": one of ' + json.dumps(list(PATTERNS)) + ', '
        '"capabilities": [short words for what the pipeline must do, e.g. "impute", "email", "web search"], '
        '"task_type": "classification"|"regression"|null, "target_column": a column name from the sources or null, '
        '"time_column": a column name or null, "merge": {"type": "join"|"append", "keys": [column names]} or null, '
        '"clear": true|false, "unclear_reason": string|null, '
        '"questions": [{"question": "...", "reason": "...", "field": "target_column"|"time_column"|"task_type"|null, '
        '"options": [short choices, e.g. column names]}], '
        + SPEC_FORMAT + '}. '
        "Use only column names that appear in the sources for target_column / time_column / merge."
        + SPEC_RULES + " Set clear=false (with 1-3 questions) ONLY when the "
        "request is gibberish, says nothing concrete to build, asks for something these sources cannot be used "
        "for (e.g. a weather forecast from a sales table with no weather data), or leaves a choice open that "
        "decides the whole pipeline. Otherwise clear=true and questions=[]."
    )
    res = _llm(system, f"Request: {query}\nSources: {json.dumps(brief)}", 1500)
    parsed = _parse(res.get("content"))
    if not parsed or parsed.get("pattern") not in PATTERNS:
        out = heuristic_intent(query, sources)
        out["llm_available"] = bool(res.get("content"))
        return out
    parsed["source"] = "llm"
    parsed["llm_available"] = True
    parsed["capabilities"] = [str(c) for c in (parsed.get("capabilities") or []) if c][:12]
    return parsed


PLAN_FORMAT = (
    '{"explanation": "2-4 sentences: what the pipeline does and why", '
    '"task_type": "classification"|"regression"|null, "target_column": string|null, '
    '"nodes": [{"id": "node_<short_name>", "recipe_id": "<from the catalog>", "label": "<short>", '
    '"config": {<settings>}, "explanation": "<one sentence: what this step does here>", '
    '"step": "<id(s) of the request steps this node implements, e.g. s2>"}], '
    '"edges": [{"source": "<node id>", "target": "<node id>"}], '
    '"needs_setup": [{"node_id": "...", "field": "...", "why": "..."}], '
    '"unsupported": ["<step id>: <part of the request no recipe can do>"], '
    '"merges": [{"sources": ["<source node id>", "..."], "type": "join"|"append", "keys": ["..."], "basis": "..."}]}'
)


_RULE1_BUILD = (
    "1. The sources are given and already configured. Reference them by their node_id; never add, change or "
    "re-declare a source node. Sources have no incoming edges.\n")
_RULE1_EXTEND = (
    "1. The pipeline already exists up to the node given under Sources; you add the NEXT steps after it. Start "
    "from that node's node_id; never add, change or re-declare it, and never repeat steps the existing pipeline "
    "already has. It has no incoming edges. Do not connect to any other existing node.\n")


def plan_prompt(query: str, intent: Dict[str, Any], sources: List[Dict[str, Any]], catalog: str,
                canvas_note: str = "") -> Tuple[str, str]:
    """canvas_note (extend_from_node): the pipeline already on the canvas in front of the node."""
    pattern = intent.get("pattern", "transform")
    system = (
        "You are the pipeline architect of a visual workflow platform. Build ONE pipeline as JSON.\n"
        "RULES:\n"
        + (_RULE1_EXTEND if canvas_note else _RULE1_BUILD) +
        "2. Use only recipe_ids from the CATALOG, with settings from their listed params (* = required).\n"
        "3. Use only column names that appear in the sources' columns (or that an earlier step creates). Columns "
        "with hint 'identifier' (names, ids, emails, phones) or 'free_text' (sentences) are never a model target and "
        "never one-hot encoded; free text goes to text steps. Never encode or drop the target column before the "
        "split and the trainer: list the encoder's columns explicitly.\n"
        "4. Never invent credentials, email addresses, phone numbers, chat ids, channel names, URLs or file paths "
        "that are not in the request. Leave that setting empty and add it to needs_setup.\n"
        "5. If part of the request cannot be done with the catalog, leave it out and list it in unsupported.\n"
        "6. Every non-source node must be reachable from a source. No cycles, except hub<->worker loops.\n"
        f"7. Shape for this request ({pattern}): {SKELETONS.get(pattern, SKELETONS['transform'])}\n"
        "8. When the request is split into steps (s1, s2, ...), implement EVERY step: tag each node with the "
        "step id(s) it implements in \"step\". A step no recipe can do goes into unsupported as \"<id>: <why>\". "
        "Use the column meanings given (e.g. 'query' = column 'inquiry').\n"
        "9. Reply with ONE JSON object and nothing else, in this format:\n" + PLAN_FORMAT +
        "\n\nCATALOG (recipe_id | name | roles | what it does | params):\n" + catalog
    )
    user = (
        f"Request: {query}\n\nWhat the request needs: {json.dumps({k: intent.get(k) for k in ('pattern', 'capabilities', 'task_type', 'target_column', 'time_column', 'merge') if intent.get(k)})}\n\n"
        + (f"Understood request:\n{spec_for_prompt(intent)}\n\n" if spec_for_prompt(intent) else "")
        + (f"Existing pipeline in front of the node you continue from (do not repeat it):\n{canvas_note}\n\n"
           if canvas_note else "")
        + "Sources (column summaries; sample values are masked; settings have secrets removed):\n"
        + json.dumps(lean_sources(sources), default=str)
    )
    return system, user


LEAN_SOURCES = 5         # above this many sources, the plan prompt leaves out samples and stats
LEAN_KEYS = ("name", "type", "hint", "distinct")


def lean_sources(sources: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Many sources: keep each column's name, type, hint and distinct count only, so the prompt
    stays inside free-tier limits."""
    if len(sources) <= LEAN_SOURCES:
        return sources
    out = []
    for s in sources:
        s2 = {k: v for k, v in s.items() if k not in ("columns", "settings")}
        s2["columns"] = [{k: c[k] for k in LEAN_KEYS if k in c} for c in s.get("columns") or []]
        out.append(s2)
    return out


UNREADABLE_RETRY_NOTE = (
    "\n\nIMPORTANT: your previous reply could not be read (it was cut off or was not JSON). Reply with ONLY "
    "the JSON object, no text around it, and keep every explanation under 15 words."
)


def plan_tokens(n_sources: int) -> int:
    """Reply budget: bigger pipelines (more sources) need longer plans."""
    return min(6000, 2500 + 300 * max(0, n_sources - 2))


def plan_pipeline(system: str, user: str, max_tokens: int = 2500) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """Stage 4. (plan or None, llm result)."""
    res = _llm(system, user, max_tokens)
    return _parse(res.get("content")), res


def repair_pipeline(system: str, user: str, previous: Dict[str, Any], errors: List[str],
                    max_tokens: int = 2500) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """Stage 5 retry: the same prompt plus the previous plan and what is wrong with it."""
    fix = (
        user + "\n\nYour previous pipeline:\n" + json.dumps(previous, default=str)[:4 * max_tokens]
        + "\n\nIt has these problems; return the corrected pipeline in the same JSON format:\n- "
        + "\n- ".join(errors[:25])
    )
    res = _llm(system, fix, max_tokens)
    return _parse(res.get("content")), res
