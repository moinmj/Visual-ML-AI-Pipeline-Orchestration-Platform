"""
build_pipeline(): the six builder stages (design doc, "Builder stages").

  1 gather context   sources ready? columns + masked summaries, secrets stripped
  2 understand       pattern, capabilities, ML hints (LLM, keyword fallback); unclear requests
                     or ones the data cannot settle get questions back (needs_clarification)
  3 candidates       the recipes this request may use, within the token budget
  4 plan             the LLM fills the pattern's skeleton
  5 check / repair   deterministic checks; errors go back to the LLM, at most 2 retries
  6 draft            layout, per-node explanations, needs_setup, unsupported, merges

Runs synchronously (call it from a worker thread); the request's tenant context must be set.
configure_node / extend_from_node (phase 2, on the user's canvas) are in node_modes.py.
"""
from typing import Any, Dict, List, Optional

from backend.app.core.logging import logger
from backend.app.recommendation.workflow_builder import catalog as cat
from backend.app.recommendation.workflow_builder import clarify, dryrun, planner, spec
from backend.app.recommendation.workflow_builder.checker import check_plan
from backend.app.recommendation.workflow_builder.context import check_source, read_source
from backend.app.recommendation.workflow_builder.layout import finish_edges, layout

MAX_REPAIRS = 2
MODES = ("build", "configure_node", "extend_from_node")


def _status(status: str, **extra: Any) -> Dict[str, Any]:
    return {"status": status, "recommendation_source": "workflow_builder", **extra}


def _normalize_sources(sources: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out, used = [], set()
    for i, s in enumerate(sources or [], 1):
        s = dict(s or {})
        nid = str(s.get("node_id") or s.get("id") or "").strip() or f"src_{i}"
        while nid in used:
            nid = f"{nid}_{i}"
        used.add(nid)
        s["node_id"] = nid
        s["recipe_id"] = str(s.get("recipe_id") or "").strip()
        s["config"] = dict(s.get("config") or {})
        out.append(s)
    return out


def build_pipeline(query: str, sources: List[Dict[str, Any]], mode: str = "build",
                   hints: Optional[Dict[str, Any]] = None,
                   answers: Optional[List[Dict[str, Any]]] = None,
                   canvas: Optional[Dict[str, Any]] = None, target_node_id: Optional[str] = None,
                   session_id: Optional[str] = None, as_sub_workflow: bool = False,
                   sub_workflow_name: Optional[str] = None, clarification_id: Optional[str] = None) -> Dict[str, Any]:
    mode = (mode or "build").strip()
    if mode not in MODES:
        return _status("error", message=f"Unknown mode '{mode}'. Use one of {list(MODES)}.")
    if not str(query or "").strip():
        return _status("needs_query", mode=mode, message="Describe what the pipeline (or node) should do.")
    if mode != "build":
        from backend.app.recommendation.workflow_builder import node_modes
        run = node_modes.configure_node if mode == "configure_node" else node_modes.extend_from_node
        return run(query, canvas or {}, target_node_id, hints=hints, answers=answers, session_id=session_id,
                   clarification_id=clarification_id)
    sources = _normalize_sources(sources)
    if not sources:
        return _status("needs_source", message="Pick at least one source (Data Ingestion, a connector or a trigger).")

    # ── 1. gather context ──
    from backend.app.recommendation.workflow_builder import sessions
    sig = sessions.fingerprint("build", [(s["node_id"], s["recipe_id"], s.get("config")) for s in sources])
    resumed = sessions.load(clarification_id, "build", sig) if answers else None
    if resumed:     # answers to an earlier round: same sources, already read
        built = run_stages(query, sources, resumed["infos"], hints, answers, frames=resumed.get("frames") or {},
                           session_sig=sig, clarification_id=clarification_id, resumed=resumed)
        if as_sub_workflow and built.get("recommended_dag"):
            from backend.app.recommendation.workflow_builder.subflow import split_into_sub_workflow
            built = split_into_sub_workflow(built, sources, query, sub_workflow_name)
        return built
    from backend.app.core.crypto import decrypt_node_config_secrets
    from backend.app.core.tenant_context import with_tenant_config
    problems: List[Dict[str, str]] = []
    infos: List[Dict[str, Any]] = []
    frames: Dict[str, Any] = {}          # row samples for the dry run; never sent to the LLM
    for s in sources:
        recipe, found = check_source(s)
        problems.extend(found)
        if recipe is None or found:
            continue
        run_cfg = decrypt_node_config_secrets(with_tenant_config(s["config"]))
        infos.append(read_source(s, recipe, run_cfg, frames=frames))
    if problems:
        return _status("needs_source_config", missing_fields=problems,
                       message="Some sources are not fully configured.")
    built = run_stages(query, sources, infos, hints, answers, frames=frames, session_sig=sig,
                       clarification_id=clarification_id)
    if as_sub_workflow and built.get("recommended_dag"):
        from backend.app.recommendation.workflow_builder.subflow import split_into_sub_workflow
        built = split_into_sub_workflow(built, sources, query, sub_workflow_name)
    return built


def run_stages(query: str, sources: List[Dict[str, Any]], infos: List[Dict[str, Any]],
               hints: Optional[Dict[str, Any]] = None, answers: Optional[List[Dict[str, Any]]] = None,
               reserved_ids: Any = frozenset(), canvas_note: str = "",
               new_source_recipes: Any = frozenset(), prefill: Optional[Any] = None,
               frames: Optional[Dict[str, Any]] = None, session_sig: Optional[str] = None,
               session_mode: str = "build", clarification_id: Optional[str] = None,
               resumed: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Stages 2-6 onto ready sources (infos = their summaries), run as a graph (graph.py).
    extend_from_node passes the node it continues from as the one source, the other canvas ids as
    reserved_ids, a note on the pipeline already in front of it, the source recipes the request
    asks to add (new_source_recipes) and prefill(plan), which fills those new sources before each
    check. frames: row samples of the start nodes; a plan that passes the checks is dry-run on them.
    session_sig / session_mode: when questions are asked, the understanding is saved under a
    clarification_id; resumed: a saved session, whose understanding is used instead of a new one."""
    from backend.app.recommendation.workflow_builder import graph
    all_answers = list(answers or [])
    if resumed:
        asked = {(a.get("field"), str(a.get("question", "")).lower()) for a in all_answers}
        all_answers = [a for a in resumed.get("answers") or []
                       if (a.get("field"), str(a.get("question", "")).lower()) not in asked] + all_answers
    S = {"query": query, "original_query": (resumed or {}).get("query") or query, "sources": sources, "infos": infos,
         "hints": dict(hints or {}), "answers": all_answers, "reserved_ids": reserved_ids, "canvas_note": canvas_note,
         "new_source_recipes": new_source_recipes, "prefill": prefill, "frames": frames, "session_sig": session_sig,
         "session_mode": session_mode, "clarification_id": clarification_id,
         "resumed_intent": (resumed or {}).get("intent") if all_answers else None}
    return graph.run(S)


def _reachable(sources: List[Dict[str, Any]], edges: List[Dict[str, Any]]) -> set:
    adj: Dict[str, List[str]] = {}
    for e in edges:
        adj.setdefault(e["source"], []).append(e["target"])
    seen = {s["node_id"] for s in sources}
    stack = list(seen)
    while stack:
        for nxt in adj.get(stack.pop(), []):
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    return seen


def _source_explanation(info: Dict[str, Any]) -> str:
    if info.get("recipe_id") == "csv_loader" and isinstance((info.get("settings") or {}).get("model_source"), dict):
        return "Your model data, pulled fresh on every run."
    n = info.get("row_count")
    cols = len(info.get("columns") or [])
    if info.get("column_source") == "data" and n is not None:
        return f"Your source: {n} rows, {cols} columns."
    return "Your source, as you configured it."
