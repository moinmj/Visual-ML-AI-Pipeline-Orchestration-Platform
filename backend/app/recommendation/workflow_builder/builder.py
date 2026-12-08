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
                   sub_workflow_name: Optional[str] = None) -> Dict[str, Any]:
    mode = (mode or "build").strip()
    if mode not in MODES:
        return _status("error", message=f"Unknown mode '{mode}'. Use one of {list(MODES)}.")
    if not str(query or "").strip():
        return _status("needs_query", mode=mode, message="Describe what the pipeline (or node) should do.")
    if mode != "build":
        from backend.app.recommendation.workflow_builder import node_modes
        run = node_modes.configure_node if mode == "configure_node" else node_modes.extend_from_node
        return run(query, canvas or {}, target_node_id, hints=hints, answers=answers, session_id=session_id)
    sources = _normalize_sources(sources)
    if not sources:
        return _status("needs_source", message="Pick at least one source (Data Ingestion, a connector or a trigger).")

    # ── 1. gather context ──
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
    built = run_stages(query, sources, infos, hints, answers, frames=frames)
    if as_sub_workflow and built.get("recommended_dag"):
        from backend.app.recommendation.workflow_builder.subflow import split_into_sub_workflow
        built = split_into_sub_workflow(built, sources, query, sub_workflow_name)
    return built


def run_stages(query: str, sources: List[Dict[str, Any]], infos: List[Dict[str, Any]],
               hints: Optional[Dict[str, Any]] = None, answers: Optional[List[Dict[str, Any]]] = None,
               reserved_ids: Any = frozenset(), canvas_note: str = "",
               new_source_recipes: Any = frozenset(), prefill: Optional[Any] = None,
               frames: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Stages 2-6 onto ready sources (infos = their summaries). extend_from_node passes the node
    it continues from as the one source, the other canvas ids as reserved_ids, a note on the
    pipeline already in front of it, the source recipes the request asks to add
    (new_source_recipes) and prefill(plan), which fills those new sources before each check.
    frames: row samples of the start nodes; a plan that passes the checks is dry-run on them."""
    answers = clarify.clean_answers(answers)
    if not answers:
        questions = clarify.precheck(query)
        if questions:   # nothing to build from: ask before spending any LLM call
            return _status("needs_clarification", questions=questions,
                           message="Tell me a bit more about what the pipeline should do.")
    query, hints = clarify.apply_answers(str(query), answers, dict(hints or {}))

    # ── 2. understand ──
    intent = spec.normalize_spec(planner.understand_request(query, infos))
    for k in ("target_column", "task_type", "time_column"):
        if (hints or {}).get(k):
            intent[k] = hints[k]
    known = clarify._known_columns(infos)
    spec_questions = spec.resolve_spec(intent, [str(c["name"]) for c in known] if known else None, answers)
    questions = clarify.gate(intent, infos, answers, query)
    if not any(q.get("field") == "ml_anyway" for q in questions):
        seen = {q["question"].lower() for q in questions}
        questions += [q for q in spec_questions if q["question"].lower() not in seen]
    questions = questions[:4]
    if questions:
        return _status("needs_clarification", questions=questions, pattern=intent.get("pattern"),
                       message="A few details decide how this pipeline is built.")

    # ── 3. candidates ──
    metas = cat.select_recipes(intent.get("pattern", "transform"), query, intent.get("capabilities") or [],
                               len(sources) + len(new_source_recipes), extra_ids=new_source_recipes)
    system, user = planner.plan_prompt(query, intent, infos, cat.catalog_text(metas), canvas_note=canvas_note)

    # ── 4. plan ──
    max_tokens = planner.plan_tokens(len(sources) + len(new_source_recipes))
    plan, res = planner.plan_pipeline(system, user, max_tokens)
    if plan is None:
        if not res.get("content"):
            return _status("llm_unavailable", message="No AI provider answered. Check the LLM API keys and try again.",
                           fallback_reason=res.get("fallback_reason"))
        return _status("error", message="The AI planner did not return a readable pipeline. Try rephrasing the request.")

    # ── 5. check / repair ──
    targets_ok = {str(hints["target_column"])} if (hints or {}).get("target_column") else set()

    def _check(p: Dict[str, Any]):
        if prefill is not None:
            prefill(p)
        r = check_plan(p, sources, infos, query, reserved_ids=set(reserved_ids),
                       new_source_recipes=set(new_source_recipes), targets_ok=targets_ok)
        # Every step of the understood request must be built (or declared unsupported).
        r.step_status, r.coverage_problems = spec.coverage(intent["steps"], p, {n["id"] for n in r.nodes})
        return r

    def _try(r) -> Optional[Dict[str, Any]]:
        """Stage 5b: a plan that passes the checks is run on the sample data."""
        if not frames or not r.ok or r.coverage_problems:
            return None
        return dryrun.dry_run(r.nodes, r.edges, frames, [s["node_id"] for s in sources])

    checked = _check(plan)
    tried = _try(checked)
    repairs = 0
    while (not checked.ok or checked.coverage_problems or (tried or {}).get("problems")) and repairs < MAX_REPAIRS:
        repairs += 1
        problems = checked.all_errors() + checked.coverage_problems + list((tried or {}).get("problems") or [])
        fixed, _ = planner.repair_pipeline(system, user, plan, problems, max_tokens)
        if fixed is None:
            break
        plan = fixed
        checked = _check(plan)
        tried = _try(checked)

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
            return _status("error", message="The AI planner could not produce a valid pipeline for this request.",
                           warnings=warnings)

    unsupported = [str(u)[:200] for u in plan.get("unsupported") or [] if str(u).strip()]
    step_status, _ = spec.coverage(intent["steps"], plan, {n["id"] for n in checked.nodes})
    for s in step_status:
        if s["status"] == "missing":    # still not built after the repairs: say so, never drop it silently
            unsupported.append(f"{s['id']}: {s['does']} (not built; add it on the canvas)"[:200])
    if unsupported:
        status = "partial"
    source_ids = [s["node_id"] for s in sources]
    merges = [m for m in plan.get("merges") or []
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
    explanation = str(plan.get("explanation") or "").strip()[:1200]
    extra = clarify.before_you_run(steps, unsupported)
    if extra:
        explanation = f"{explanation}\n\n{extra}" if explanation else extra
    node_configs = {n["id"]: {"recipe_id": n["recipe_id"], "label": n["label"], "config": n["config"],
                              "explanation": n.get("explanation", "")} for n in nodes}
    logger.info(f"Workflow builder: {status}, {len(nodes)} nodes, pattern={intent.get('pattern')}, repairs={repairs}")
    return _status(
        status,
        mode="build",
        explanation=explanation,
        task_type=plan.get("task_type") or intent.get("task_type"),
        target_column=plan.get("target_column") or intent.get("target_column"),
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
        repairs=repairs,
        sources=[{"node_id": i["node_id"], "recipe_id": i["recipe_id"], "label": i.get("label"),
                  "column_source": i.get("column_source"), "row_count": i.get("row_count"),
                  "columns": [c.get("name") for c in i.get("columns") or []], "note": i.get("note")}
                 for i in infos],
        preprocessing_recommendations=[],
        model_rankings=[],
        llm_generated=True,
        provider_used=res.get("provider_used"),
    )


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
