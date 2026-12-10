"""
The builder's stages 2-6 as a graph (the same loop AI Plan runs on LangGraph):

    understand -> resolve --(questions)--> END (needs_clarification, session saved)
                     |
                     v
                   plan --(no plan)--> END (llm_unavailable / error)
                     |
                     v
                   check  <-------------.
           (static checks, coverage,    |
            dry run on sample rows)     |
                     |  problems left   |
                     +-----> repair ----'   (at most MAX_REPAIRS)
                     |
                     v
                 finalize -> END

Compiled with LangGraph when it is installed; otherwise the same node functions run through the
same routing in a small loop, so results are identical either way.

All state is one dict, S. Values that are not plain data (the prefill callback, row samples)
travel in it too; there is no checkpointer, so nothing is serialised.
"""
from typing import Any, Callable, Dict, List, Optional, TypedDict

from backend.app.core.logging import logger
from backend.app.recommendation.workflow_builder import catalog as cat
from backend.app.recommendation.workflow_builder import clarify, dryrun, planner, sessions, spec
from backend.app.recommendation.workflow_builder.checker import check_plan
from backend.app.recommendation.workflow_builder.layout import finish_edges, layout

MAX_REPAIRS = 2


class GraphState(TypedDict, total=False):
    s: Dict[str, Any]


def _status(status: str, **extra: Any) -> Dict[str, Any]:
    from backend.app.recommendation.workflow_builder.builder import _status as st
    return st(status, **extra)


# ── nodes ───────────────────────────────────────────────────────────────────────────────
def understand(S: Dict[str, Any]) -> None:
    S["answers"] = clarify.clean_answers(S.get("answers"))
    if not S["answers"] and not S.get("resumed_intent"):
        names = [str(c.get("name")) for i in S.get("infos") or [] for c in i.get("columns") or [] if c.get("name")]
        names += [str(i.get("label")) for i in S.get("infos") or [] if i.get("label")]
        questions = clarify.precheck(S["query"], names)
        if questions:   # nothing to build from: ask before spending any LLM call
            S["result"] = _status("needs_clarification", questions=questions,
                                  message="Tell me a bit more about what the pipeline should do.")
            return
    S["query"], S["hints"] = clarify.apply_answers(str(S["query"]), S["answers"], dict(S.get("hints") or {}))
    if S.get("resumed_intent"):
        intent = S["resumed_intent"]          # the understanding from the round that asked: no new LLM call
        S["resumed"] = True
    else:
        intent = spec.normalize_spec(planner.understand_request(S["query"], S["infos"]))
    S["saved_intent"] = intent                # kept, before answers are applied, if questions follow
    import copy
    intent = copy.deepcopy(intent)
    for k in ("target_column", "task_type", "time_column"):
        if S["hints"].get(k):
            intent[k] = S["hints"][k]
    S["intent"] = intent


def resolve(S: Dict[str, Any]) -> None:
    intent, infos, answers = S["intent"], S["infos"], S["answers"]
    known = clarify._known_columns(infos)
    labels = [str(i.get("label")) for i in infos if i.get("label")] + [str(s.get("label")) for s in S["sources"] if s.get("label")]
    spec_questions = spec.resolve_spec(intent, [str(c["name"]) for c in known] if known else None, answers, labels,
                                       query=S["query"])
    questions = clarify.gate(intent, infos, answers, S["query"])
    if not any(q.get("field") == "ml_anyway" for q in questions):
        seen = {q["question"].lower() for q in questions}
        questions += [q for q in spec_questions if q["question"].lower() not in seen]
    questions = questions[:spec.MAX_QUESTIONS]
    if questions:
        extra: Dict[str, Any] = {}
        if S.get("session_sig"):
            extra["clarification_id"] = sessions.save(
                {"intent": S["saved_intent"], "infos": infos, "frames": S.get("frames") or {},
                 "query": S["original_query"], "answers": answers},
                S.get("session_mode", "build"), S["session_sig"], S.get("clarification_id"))
        S["result"] = _status("needs_clarification", questions=questions, pattern=intent.get("pattern"),
                              message="A few details decide how this pipeline is built.", **extra)


def plan(S: Dict[str, Any]) -> None:
    intent, sources, new_src = S["intent"], S["sources"], S["new_source_recipes"]
    metas = cat.select_recipes(intent.get("pattern", "transform"), S["query"], intent.get("capabilities") or [],
                               len(sources) + len(new_src), extra_ids=new_src)
    S["system"], S["user"] = planner.plan_prompt(S["query"], intent, S["infos"], cat.catalog_text(metas),
                                                 canvas_note=S["canvas_note"])
    S["max_tokens"] = planner.plan_tokens(len(sources) + len(new_src))
    p, res = planner.plan_pipeline(S["system"], S["user"], S["max_tokens"])
    if p is None and res.get("content"):
        # Cut off or not JSON: ask once more, shorter, before giving up.
        cut = bool(res.get("truncated"))
        p, res2 = planner.plan_pipeline(S["system"], S["user"] + planner.UNREADABLE_RETRY_NOTE,
                                        min(8000, S["max_tokens"] + (1000 if cut else 0)))
        res = res2 if (res2.get("content") or not res.get("content")) else res
        S["plan_retried"] = "cut off" if cut else "not valid JSON"
    S["res"] = res
    if p is None:
        if not res.get("content"):
            S["result"] = _status("llm_unavailable", message="No AI provider answered. Check the LLM API keys and try again.",
                                  fallback_reason=res.get("fallback_reason"))
        else:
            why = ("its reply was cut off (too long)" if res.get("truncated") or S.get("plan_retried") == "cut off"
                   else "its reply was not valid JSON")
            S["result"] = _status("error", message=f"The AI planner did not return a readable pipeline twice: {why}. "
                                                   "Try a shorter request, or split it into steps.",
                                  provider_used=res.get("provider_used"))
        return
    S["plan"] = p
    S["repairs"] = 0


def check(S: Dict[str, Any]) -> None:
    p, hints = S["plan"], S["hints"]
    if S.get("prefill") is not None:
        S["prefill"](p)
    targets_ok = {str(hints["target_column"])} if hints.get("target_column") else set()
    r = check_plan(p, S["sources"], S["infos"], S["query"], reserved_ids=set(S["reserved_ids"]),
                   new_source_recipes=set(S["new_source_recipes"]), targets_ok=targets_ok)
    # Every step of the understood request must be built (or declared unsupported).
    r.step_status, r.coverage_problems = spec.coverage(S["intent"]["steps"], p, {n["id"] for n in r.nodes},
                                                       _source_refs(S))
    S["checked"] = r
    # Stage 5b: a plan that passes the checks is run on the sample data.
    frames = S.get("frames")
    S["tried"] = (dryrun.dry_run(r.nodes, r.edges, frames, [s["node_id"] for s in S["sources"]])
                  if frames and r.ok and not r.coverage_problems else None)


def _source_refs(S: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The sources (and their labels) for step coverage: a 'load the data' step is done by them."""
    labels = {str(i.get("node_id")): i.get("label") for i in S.get("infos") or [] if isinstance(i, dict)}
    return [{"node_id": s["node_id"], "label": s.get("label") or labels.get(str(s["node_id"]))}
            for s in S.get("sources") or []]


def _problems(S: Dict[str, Any]) -> List[str]:
    r, tried = S["checked"], S.get("tried") or {}
    return r.all_errors() + r.coverage_problems + list(tried.get("problems") or [])


def repair(S: Dict[str, Any]) -> None:
    S["repairs"] += 1
    fixed, _ = planner.repair_pipeline(S["system"], S["user"], S["plan"], _problems(S), S["max_tokens"])
    if fixed is None:
        S["gave_up"] = True
    else:
        S["plan"] = fixed


def finalize(S: Dict[str, Any]) -> None:
    from backend.app.recommendation.workflow_builder.builder import _reachable, _source_explanation
    intent, sources, infos, frames = S["intent"], S["sources"], S["infos"], S.get("frames")
    checked, tried, p = S["checked"], S.get("tried"), S["plan"]
    status = "ok"
    warnings = list(intent.get("assumptions") or []) + list(checked.warnings)
    if tried and tried.get("problems"):
        status = "partial"           # still fails on the sample after the repairs: show it, flagged
        warnings.extend(tried["problems"])
    warnings.extend((tried or {}).get("warnings") or [])
    if not checked.ok:
        status = "partial"
        # Columns still unknown after repair: clear them and ask the user, instead of failing.
        for nid, field, col in checked.column_errors:
            node = next((n for n in checked.nodes if n["id"] == nid), None)
            if node is not None:
                node["config"].pop(field, None)
            checked.needs_setup.append({"node_id": nid, "field": field,
                                        "why": f"Column '{col}' was not found; choose one of the available columns."})
        warnings.extend(checked.errors)
        # Keep only what is reachable from the sources and has valid edges (the checker already did).
        reachable = _reachable(sources + [{"node_id": i} for i in checked.new_sources], checked.edges)
        checked.nodes = [n for n in checked.nodes if n["id"] in reachable]
        keep = {s["node_id"] for s in sources} | {n["id"] for n in checked.nodes}
        checked.edges = [e for e in checked.edges if e["source"] in keep and e["target"] in keep]
        if not checked.nodes:
            S["result"] = _status("error", message="The AI planner could not produce a valid pipeline for this request.",
                                  warnings=warnings)
            return

    unsupported = [str(u)[:200] for u in p.get("unsupported") or [] if str(u).strip()]
    step_status, _ = spec.coverage(intent["steps"], p, {n["id"] for n in checked.nodes}, _source_refs(S))
    for s in step_status:
        if s["status"] == "missing":    # still not built after the repairs: say so, never drop it silently
            unsupported.append(f"{s['id']}: {s['does']} (not built; add it on the canvas)"[:200])
    if unsupported:
        status = "partial"
    source_ids = [s["node_id"] for s in sources]
    merges = [m for m in p.get("merges") or []
              if isinstance(m, dict) and set(map(str, m.get("sources") or [])) <= set(source_ids)]

    # ── 6. draft ──
    nodes: List[Dict[str, Any]] = []
    for s, info in zip(sources, infos):
        n = {"id": s["node_id"], "recipe_id": s["recipe_id"], "label": info.get("label"),
             "config": s["config"], "explanation": _source_explanation(info)}
        if isinstance(s.get("position"), dict):
            n["position"] = s["position"]
        nodes.append(n)
    nodes.extend(checked.nodes)
    layout(nodes, checked.edges, source_ids)
    edges = finish_edges(nodes, checked.edges)
    steps = clarify.setup_steps(nodes, checked.needs_setup, source_ids)
    explanation = str(p.get("explanation") or "").strip()[:1200]
    extra = clarify.before_you_run(steps, unsupported)
    if extra:
        explanation = f"{explanation}\n\n{extra}" if explanation else extra
    node_configs = {n["id"]: {"recipe_id": n["recipe_id"], "label": n["label"], "config": n["config"],
                              "explanation": n.get("explanation", "")} for n in nodes}
    logger.info(f"Workflow builder: {status}, {len(nodes)} nodes, pattern={intent.get('pattern')}, "
                f"repairs={S['repairs']}, resumed={bool(S.get('resumed'))}")
    S["result"] = _status(
        status,
        mode="build",
        explanation=explanation,
        task_type=p.get("task_type") or intent.get("task_type"),
        target_column=p.get("target_column") or intent.get("target_column"),
        pattern=intent.get("pattern"),
        recommended_dag={"nodes": nodes, "edges": edges, "node_configs": node_configs},
        needs_setup=checked.needs_setup,
        setup_steps=steps,
        unsupported=unsupported,
        merges=merges,
        understanding=spec.understanding(intent, step_status),
        dry_run=dryrun.summary_for_user(tried) if tried else {
            "status": "skipped",
            "reason": "No sample data: the sources are triggers, outside services or could not be read." if not frames
            else "The draft did not pass the checks, so it was not tried."},
        warnings=warnings,
        repairs=S["repairs"],
        resumed_from_clarification=bool(S.get("resumed")),
        sources=[{"node_id": i["node_id"], "recipe_id": i["recipe_id"], "label": i.get("label"),
                  "column_source": i.get("column_source"), "row_count": i.get("row_count"),
                  "columns": [c.get("name") for c in i.get("columns") or []], "note": i.get("note")}
                 for i in infos],
        preprocessing_recommendations=[],
        model_rankings=[],
        llm_generated=True,
        provider_used=(S.get("res") or {}).get("provider_used"),
    )


# ── routing ─────────────────────────────────────────────────────────────────────────────
END_ = "__end__"
NODES: Dict[str, Callable[[Dict[str, Any]], None]] = {
    "understand": understand, "resolve": resolve, "plan": plan, "check": check, "repair": repair, "finalize": finalize}


def route(name: str, S: Dict[str, Any]) -> str:
    """Where to go after node `name` (shared by LangGraph and the plain loop)."""
    if S.get("result") is not None:
        return END_
    if name == "understand":
        return "resolve"
    if name == "resolve":
        return "plan"
    if name == "plan":
        return "check"
    if name == "check":
        return "repair" if _problems(S) and S["repairs"] < MAX_REPAIRS else "finalize"
    if name == "repair":
        return "finalize" if S.get("gave_up") else "check"
    return END_


_compiled: Any = None
_langgraph_failed = False


def _build_langgraph() -> Any:
    from langgraph.graph import END, START, StateGraph
    g = StateGraph(GraphState)
    for name, fn in NODES.items():
        def step(state: GraphState, _fn=fn) -> GraphState:
            _fn(state["s"])
            return {"s": state["s"]}
        g.add_node(name, step)
    g.add_edge(START, "understand")
    for name in NODES:
        targets = {t: (END if t == END_ else t) for t in
                   {"understand": ["resolve", END_], "resolve": ["plan", END_], "plan": ["check", END_],
                    "check": ["repair", "finalize", END_], "repair": ["check", "finalize", END_],
                    "finalize": [END_]}[name]}
        g.add_conditional_edges(name, lambda state, _n=name: route(_n, state["s"]), targets)
    return g.compile()


def engine() -> str:
    """'langgraph' or 'loop': which runner the next call uses."""
    global _compiled, _langgraph_failed
    if _compiled is None and not _langgraph_failed:
        try:
            _compiled = _build_langgraph()
        except Exception as e:     # not installed, or an incompatible version
            _langgraph_failed = True
            logger.info(f"Workflow builder: LangGraph unavailable ({type(e).__name__}); using the built-in loop.")
    return "langgraph" if _compiled is not None else "loop"


def run(S: Dict[str, Any], use_langgraph: Optional[bool] = None) -> Dict[str, Any]:
    """Runs the graph on state S and returns the response."""
    use = engine() == "langgraph" if use_langgraph is None else use_langgraph
    if use:
        out = _compiled.invoke({"s": S}, {"recursion_limit": 40})
        return out["s"]["result"]
    name = "understand"
    for _ in range(40):
        NODES[name](S)
        name = route(name, S)
        if name == END_:
            break
    return S["result"]
