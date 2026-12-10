"""
Node-level modes of the builder (phase 2), on the canvas the user already has.

  configure_node    settings for ONE selected node, from the request and the columns that reach
                    it. Returns that node's new config and what changed; no other node is touched.
                    A request that asks for new steps ("then email it") is answered with
                    suggest_mode = extend_from_node; the mode is never switched silently.
  extend_from_node  new nodes and edges attached after the selected node (stages 2-6 of the
                    builder, with that node as the starting point). Existing nodes, the selected
                    one included, never change and are never wired to.

Columns flowing through the canvas come from the sources' real data where it can be read (the
same safe reads as build mode) and from the schema inferencer for the steps after them.
Secrets are stripped and samples masked exactly as in build mode.
"""
import json
import re
from collections import defaultdict, deque
from typing import Any, Dict, List, Optional, Set, Tuple

from backend.app.core.logging import logger
from backend.app.recipes.base.registry import recipe_registry
from backend.app.recommendation.workflow_builder import clarify, dryrun, planner, spec
from backend.app.recommendation.workflow_builder.checker import (_HINT_WORDS, CheckResult, _model_step,
                                                                 check_settings, column_errors, created_columns)
from backend.app.recommendation.workflow_builder.context import (MAX_COLUMNS_IN_PROMPT, _declared_columns,
                                                                 check_source, prompt_settings, read_source)
from backend.app.recommendation.workflow_builder.layout import DY, finish_edges, layout

MAX_REPAIRS = 2
MAX_CANVAS_NODES_IN_PROMPT = 25
MAX_PARAMS_IN_PROMPT = 40


def _status(status: str, mode: str, **extra: Any) -> Dict[str, Any]:
    return {"status": status, "mode": mode, "recommendation_source": "workflow_builder", **extra}


# ── Canvas ──────────────────────────────────────────────────────────────────────────────
def _normalize_canvas(canvas: Dict[str, Any]) -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, str]]]:
    """{id: node} with node_configs merged in, and edges between known nodes."""
    canvas = canvas if isinstance(canvas, dict) else {}
    extra = canvas.get("node_configs") if isinstance(canvas.get("node_configs"), dict) else {}
    nodes: Dict[str, Dict[str, Any]] = {}
    for raw in canvas.get("nodes") or []:
        if not isinstance(raw, dict) or not str(raw.get("id") or "").strip():
            continue
        nid = str(raw["id"]).strip()
        data = raw.get("data") if isinstance(raw.get("data"), dict) else {}
        rid = str(raw.get("recipe_id") or data.get("recipe_id") or data.get("recipeId") or "").strip()
        cfg = dict(raw.get("config") or data.get("config") or {})
        ext = extra.get(nid)
        if isinstance(ext, dict):
            rid = rid or str(ext.get("recipe_id") or "")
            cfg.update(ext.get("config") if isinstance(ext.get("config"), dict) else
                       {k: v for k, v in ext.items() if k not in ("recipe_id", "label", "explanation")})
        nodes[nid] = {"id": nid, "recipe_id": rid, "label": str(raw.get("label") or data.get("label") or "")[:60],
                      "config": cfg, "position": raw.get("position") if isinstance(raw.get("position"), dict) else None}
    edges = []
    for e in canvas.get("edges") or []:
        if isinstance(e, dict) and str(e.get("source")) in nodes and str(e.get("target")) in nodes:
            edges.append({"source": str(e["source"]), "target": str(e["target"]),
                          **({"sourceHandle": str(e.get("sourceHandle") or e.get("source_handle"))}
                             if (e.get("sourceHandle") or e.get("source_handle")) else {})})
    return nodes, edges


def _ancestors(target: str, edges: List[Dict[str, str]]) -> Set[str]:
    parents: Dict[str, List[str]] = defaultdict(list)
    for e in edges:
        parents[e["target"]].append(e["source"])
    seen: Set[str] = set()
    stack = list(parents[target])
    while stack:
        p = stack.pop()
        if p not in seen and p != target:
            seen.add(p)
            stack.extend(parents[p])
    return seen


def _topo(ids: Set[str], edges: List[Dict[str, str]]) -> List[str]:
    indeg = {i: 0 for i in ids}
    adj: Dict[str, List[str]] = defaultdict(list)
    for e in edges:
        if e["source"] in ids and e["target"] in ids:
            adj[e["source"]].append(e["target"])
            indeg[e["target"]] += 1
    q = deque(sorted(i for i in ids if indeg[i] == 0))
    out: List[str] = []
    while q:
        u = q.popleft()
        out.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    out += sorted(i for i in ids if i not in out)   # hub<->worker loops: keep them, order as given
    return out


def _source_info(node: Dict[str, Any], frames: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """A start node of the canvas: its real columns when the source is ready and safe to read,
    else its declared columns. frames gets a row sample when the source was read."""
    from backend.app.core.crypto import decrypt_node_config_secrets
    from backend.app.core.tenant_context import with_tenant_config
    src = {"node_id": node["id"], "recipe_id": node["recipe_id"], "label": node.get("label"), "config": node["config"]}
    recipe, problems = check_source(src)
    if recipe is not None and not problems:
        try:
            return read_source(src, recipe, decrypt_node_config_secrets(with_tenant_config(node["config"])), frames=frames)
        except Exception as e:
            logger.debug(f"Canvas source {node['id']} not read: {e}")
    cols = _declared_columns(node["id"], node["recipe_id"], node["config"])
    return {"node_id": node["id"], "recipe_id": node["recipe_id"], "columns": [{"name": c} for c in cols],
            "column_source": "declared" if cols else "unknown",
            "note": "Source is not fully configured; using its declared columns." if problems else None}


def canvas_columns(nodes: Dict[str, Dict[str, Any]], edges: List[Dict[str, str]], ids: Set[str],
                   session_id: Optional[str] = None, rows_out: Optional[Dict[str, int]] = None,
                   frames_out: Optional[Dict[str, Any]] = None
                   ) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]], Set[str]]:
    """Inferred output schema per node in ids (the selected node and everything in front of it).
    Returns (schemas, source summaries by column name, ids whose columns are unknown); rows_out
    gets the row count of each start node whose data was read."""
    from backend.app.workflows.schema_inference import WorkflowSchemaInferencer as Inf
    from backend.app.workflows.schemas import NodeColumnInfo, NodeInferredSchema, NodePortSchema
    incoming: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for e in edges:
        if e["source"] in ids and e["target"] in ids:
            incoming[e["target"]].append(e)
    schemas: Dict[str, Any] = {}
    summaries: Dict[str, Dict[str, Any]] = {}
    unknown: Set[str] = set()
    for nid in _topo(ids, edges):
        node = nodes[nid]
        if not incoming[nid]:
            info = _source_info(node, frames_out)
            if rows_out is not None and isinstance(info.get("row_count"), int):
                rows_out[nid] = info["row_count"]
            cols = [c for c in info.get("columns") or [] if c.get("name")]
            if info.get("column_source") == "unknown" or info.get("more_columns"):
                unknown.add(nid)
            for c in cols:
                summaries.setdefault(str(c["name"]), c)
            details = [NodeColumnInfo(name=str(c["name"]), type=str(c.get("type") or "string")) for c in cols]
            port = NodePortSchema(port_id="output", columns=[d.name for d in details], column_details=details)
            schemas[nid] = NodeInferredSchema(node_id=nid, recipe_id=node["recipe_id"], columns=port.columns,
                                              column_details=details, available_left_columns=[],
                                              available_right_columns=[], ports={"output": port, "dataframe": port})
            continue
        try:
            if node["recipe_id"] == "dataset_join":
                schemas[nid] = Inf._infer_dataset_join(nid, node["recipe_id"], node["config"], incoming[nid], schemas)
            else:
                schemas[nid] = Inf._infer_generic_node(nid, node["recipe_id"], node["config"], incoming[nid], schemas,
                                                       session_id=session_id)
        except Exception as e:
            logger.debug(f"Schema inference failed for {nid}: {e}")
            unknown.add(nid)
            schemas[nid] = None
        if any(p["source"] in unknown for p in incoming[nid]):
            unknown.add(nid)
    return schemas, summaries, unknown


def node_sample(ctx: Dict[str, Any], node_id: str) -> Any:
    """Sample rows a canvas node outputs, for the dry run: a start node's read sample, else the
    node's output from the canvas test session (when the user has run it). None when unknown."""
    if node_id in ctx.get("frames", {}):
        return ctx["frames"][node_id]
    if ctx.get("session_id"):
        try:
            from backend.app.engine.execution.step_executor import NodeStepExecutor
            return dryrun.sample(NodeStepExecutor.load_node_output(session_id=ctx["session_id"], node_id=node_id)
                                 .get("dataframe"))
        except Exception as e:
            logger.debug(f"No session output for {node_id}: {e}")
    return None


def _columns_into(target: str, edges: List[Dict[str, str]], schemas: Dict[str, Any]) -> List[str]:
    cols: List[str] = []
    for e in edges:
        if e["target"] == target and schemas.get(e["source"]) is not None:
            for c in schemas[e["source"]].columns:
                if c not in cols:
                    cols.append(c)
    return cols


def _column_summaries(names: List[str], schemas_cols: Dict[str, str], summaries: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Masked source summaries where a column comes straight from a source, else name + type."""
    out = []
    for n in names[:MAX_COLUMNS_IN_PROMPT]:
        out.append(summaries.get(n) or {"name": n, "type": schemas_cols.get(n, "string")})
    return out


def _canvas_note(order: List[str], nodes: Dict[str, Dict[str, Any]]) -> str:
    lines = []
    for nid in order[-MAX_CANVAS_NODES_IN_PROMPT:]:
        n = nodes[nid]
        lines.append(f"- {nid} ({n['recipe_id']}{', ' + n['label'] if n.get('label') else ''}): "
                     f"{json.dumps(prompt_settings(n['config']), default=str)[:300]}")
    return "\n".join(lines)


def _prepare(query: str, canvas: Dict[str, Any], target_node_id: Optional[str], mode: str,
             session_id: Optional[str]) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """(error response or None, context)."""
    nodes, edges = _normalize_canvas(canvas)
    if not nodes:
        return _status("needs_canvas", mode, message="Send the current canvas (nodes and edges) with this mode."), {}
    target = str(target_node_id or "").strip()
    if target not in nodes:
        return _status("error", mode, message=f"Node '{target}' is not on the canvas. Select a node and try again."), {}
    node = nodes[target]
    if not recipe_registry.has(node["recipe_id"]):
        return _status("error", mode, message=f"Node '{target}' uses an unknown recipe '{node['recipe_id']}'."), {}
    meta = recipe_registry.get_metadata(node["recipe_id"])
    if "canvas" in (meta.roles or []):
        return _status("error", mode, message=f"'{meta.name}' is a canvas note, not a pipeline step."), {}
    front = _ancestors(target, edges)
    rows: Dict[str, int] = {}
    frames: Dict[str, Any] = {}
    schemas, summaries, unknown = canvas_columns(nodes, edges, front | {target}, session_id, rows_out=rows,
                                                 frames_out=frames)
    starts = [i for i in front | {target} if not any(e["target"] == i for e in edges)]
    return None, {"nodes": nodes, "edges": edges, "target": target, "node": node, "meta": meta, "front": front,
                  "schemas": schemas, "summaries": summaries, "unknown": unknown,
                  "frames": frames, "session_id": session_id,
                  "row_count": min(rows[i] for i in starts) if starts and all(i in rows for i in starts) else None,
                  "order": [i for i in _topo(front, edges)]}


# ── configure_node ──────────────────────────────────────────────────────────────────────
CONFIGURE_FORMAT = (
    '{"clear": true|false, "questions": [{"question": "...", "reason": "...", "options": [...]}], '
    '"config": {<ONLY the settings to change, with their new values>}, '
    '"explanation": "1-3 sentences: what the new settings do and why", '
    '"needs_setup": [{"field": "...", "why": "..."}], '
    '"asks_for_new_steps": true|false, "new_steps": "what the request wants after this node, or null", '
    '"understood": [{"does": "one thing the request asks of this node", "fields": ["the settings you changed for it"]}], '
    '"ambiguities": [{"question": "...", "reason": "...", "options": ["..."], "blocking": true|false, "default": "..."}]}'
)


def configure_coverage(reply: Dict[str, Any], accepted: Dict[str, Any], setup_fields: Set[str]
                       ) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Every thing the request asks of the node ('understood') must be done by a changed setting,
    be waiting in needs_setup, or be a later step. (status per item, problems for the LLM)."""
    later = reply.get("asks_for_new_steps") is True
    status, problems = [], []
    for item in reply.get("understood") or []:
        if not isinstance(item, dict) or not str(item.get("does") or "").strip():
            continue
        does = str(item["does"]).strip()[:200]
        fields = [str(f) for f in item.get("fields") or [] if str(f).strip()]
        if any(f in accepted for f in fields):
            state = "changed"
        elif any(f in setup_fields for f in fields):
            state = "needs_setup"
        elif not fields and later:
            state = "later_step"
        else:
            state = "not_done"
            problems.append(f"'{does}' changed no setting"
                            + (f" ({', '.join(fields)} were not accepted)" if fields else "")
                            + ". Set the setting(s) that do it, or mark it as a later step (asks_for_new_steps).")
        status.append({"does": does, "fields": fields, "status": state})
    return status, problems


def _param_lines(props: Dict[str, Any], required: Set[str]) -> str:
    lines = []
    for k, spec in list(props.items())[:MAX_PARAMS_IN_PROMPT]:
        if k == "description" or not isinstance(spec, dict):
            continue
        bits = [str(spec.get("type") or "any")]
        if spec.get("enum"):
            bits.append("one of " + "|".join(map(str, spec["enum"][:12])))
        if "default" in spec and spec["default"] not in (None, "", [], {}):
            bits.append(f"default {json.dumps(spec['default'], default=str)[:40]}")
        desc = str(spec.get("description") or spec.get("title") or "")[:110]
        lines.append(f"- {k}{'*' if k in required else ''} ({', '.join(bits)}): {desc}")
    return "\n".join(lines)


def configure_prompt(query: str, ctx: Dict[str, Any], input_cols: List[Dict[str, Any]], columns_known: bool,
                     props: Dict[str, Any], required: Set[str]) -> Tuple[str, str]:
    node, meta = ctx["node"], ctx["meta"]
    system = (
        "You configure ONE node of a visual data / AI workflow from the user's request. Reply with ONE JSON "
        "object and nothing else, in this format:\n" + CONFIGURE_FORMAT + "\n"
        "RULES:\n"
        "1. Change only this node's settings, using only the parameters listed (* = required). Put in config "
        "only the settings that change.\n"
        "2. Use only column names from the node's input columns (or that this node creates).\n"
        "3. Never invent credentials, email addresses, phone numbers, chat ids, channel names, URLs or file paths "
        "that are not in the request: leave them out and list them in needs_setup. A value shown as [set] is a "
        "secret already set: never output it.\n"
        "4. If the request asks for things AFTER this node (sending, reporting, another model, explaining), set "
        "asks_for_new_steps=true and describe them in new_steps; do not try to do them with this node.\n"
        "5. Set clear=false with 1-3 questions only when the request is gibberish or cannot apply to this node.\n"
        "6. In understood, list every thing the request asks of this node, each with the settings you changed for it. "
        "In ambiguities list only open choices that change the result (blocking=true) with the default you would "
        "pick; never ask what you can decide from the parameters and the data."
    )
    user = (
        f"Request: {query}\n\n"
        f"Node: {node['id']} = {meta.recipe_id} ({meta.name}): {str(meta.description or '')[:200]}\n"
        f"Parameters:\n{_param_lines(props, required)}\n\n"
        f"Current settings (secrets removed): {json.dumps(prompt_settings(node['config']), default=str)[:2000]}\n\n"
        f"Input columns{'' if columns_known else ' (may be incomplete)'} (sample values masked):\n"
        f"{json.dumps(input_cols, default=str)}\n\n"
        f"Pipeline in front of this node:\n{_canvas_note(ctx['order'], ctx['nodes']) or '- (none: this node starts the pipeline)'}"
    )
    return system, user


def _check_config(ctx: Dict[str, Any], reply: Dict[str, Any], query: str, input_names: Optional[Set[str]],
                  props: Dict[str, Any], required: Set[str]) -> Tuple[Dict[str, Any], CheckResult, Dict[str, Any]]:
    """(new config, result, accepted changes)."""
    node = ctx["node"]
    r = CheckResult()
    changes_in = reply.get("config") if isinstance(reply.get("config"), dict) else {}
    haystack = (str(query) + " " + str(node["config"])).lower()
    new_cfg = check_settings(node["id"], node["recipe_id"], props, required, changes_in, haystack, r, base=node["config"])
    accepted = {k: v for k, v in new_cfg.items() if k in changes_in and node["config"].get(k) != v}
    if input_names is not None:
        allowed = input_names | created_columns(new_cfg, node["recipe_id"])
        r.column_errors.extend(column_errors(node["id"], new_cfg, allowed, keys=set(accepted), recipe_id=node["recipe_id"]))
    target = accepted.get("target_column")
    hint = (ctx["summaries"].get(str(target)) or {}).get("hint") if isinstance(target, str) else None
    if hint in _HINT_WORDS and _model_step(node["recipe_id"]):
        r.errors.append(f"'{target}' is {_HINT_WORDS[hint]}, so a model cannot learn to predict it. "
                        "Use another target column, one with a few repeating values or a number.")
        accepted.pop("target_column", None)        # never kept, even if the repairs do not fix it
        if "target_column" in node["config"]:
            new_cfg["target_column"] = node["config"]["target_column"]
        else:
            new_cfg.pop("target_column", None)
    for item in reply.get("needs_setup") or []:
        if isinstance(item, dict) and item.get("field") and not any(x["field"] == item["field"] for x in r.needs_setup):
            r.needs_setup.append({"node_id": node["id"], "field": str(item["field"]), "why": str(item.get("why") or "")[:200]})
    return new_cfg, r, accepted


def configure_node(query: str, canvas: Dict[str, Any], target_node_id: Optional[str],
                   hints: Optional[Dict[str, Any]] = None, answers: Optional[List[Dict[str, Any]]] = None,
                   session_id: Optional[str] = None, clarification_id: Optional[str] = None) -> Dict[str, Any]:
    """clarification_id is accepted for a uniform API; configure understands and sets the node in one
    LLM call, so there is no separate understanding to resume."""
    mode = "configure_node"
    err, ctx = _prepare(query, canvas, target_node_id, mode, session_id)
    if err:
        return err
    answers = clarify.clean_answers(answers)
    if not answers:
        known = list(ctx["summaries"]) + [str(n.get("label")) for n in ctx["nodes"].values() if n.get("label")]
        questions = clarify.precheck_node(query, known)
        if questions:
            return _status("needs_clarification", mode, node_id=ctx["target"], questions=questions,
                           message="Tell me what this node should do.")
    query, _ = clarify.apply_answers(str(query), answers, dict(hints or {}))

    node, meta = ctx["node"], ctx["meta"]
    schema = meta.parameters_schema or {}
    props = {k: v for k, v in (schema.get("properties") or {}).items() if isinstance(v, dict)}
    required = set(schema.get("required") or [])
    in_names = _columns_into(ctx["target"], ctx["edges"], ctx["schemas"])
    columns_known = not (ctx["front"] & ctx["unknown"]) and bool(in_names or not ctx["front"])
    types = {d.name: d.type for e in ctx["edges"] if e["target"] == ctx["target"] and ctx["schemas"].get(e["source"])
             for d in ctx["schemas"][e["source"]].column_details}
    input_cols = _column_summaries(in_names, types, ctx["summaries"])
    if not answers and _model_step(node["recipe_id"]) and "target_column" in props:
        questions = clarify.target_question(query, input_cols)
        if questions:              # asked to predict an id, a name or free text: ask before any LLM call
            return _status("needs_clarification", mode, node_id=ctx["target"], questions=questions,
                           message="Choose the column the model should predict.")
    system, user = configure_prompt(query, ctx, input_cols, columns_known, props, required)

    res = planner._llm(system, user, 1500)
    reply = planner._parse(res.get("content"))
    if reply is None:
        if not res.get("content"):
            return _status("llm_unavailable", mode, node_id=ctx["target"],
                           message="No AI provider answered. Check the LLM API keys and try again.",
                           fallback_reason=res.get("fallback_reason"))
        return _status("error", mode, node_id=ctx["target"], message="The AI did not return readable settings. Try rephrasing.")
    if reply.get("clear") is False and not answers:
        qs = clarify.llm_questions({"source": "llm", "clear": False, "questions": reply.get("questions")})
        if _model_step(node["recipe_id"]):
            for q in qs:           # "which column should it predict?" gets the field and real options
                if not q.get("field") and re.search(r"\b(predict|target|label)\b", q["question"], re.IGNORECASE):
                    q["field"] = "target_column"
                    q["options"] = clarify._target_options(input_cols) if input_cols else q.get("options")
        return _status("needs_clarification", mode, node_id=ctx["target"], questions=qs,
                       message="A detail decides how this node is set up.")
    understood = spec.normalize_spec({"ambiguities": reply.get("ambiguities")})
    qs = spec.resolve_spec(understood, None, answers)
    if qs:
        return _status("needs_clarification", mode, node_id=ctx["target"], questions=qs,
                       message="A detail decides how this node is set up.")

    in_set = set(in_names) if columns_known and in_names else None
    new_cfg, r, accepted = _check_config(ctx, reply, query, in_set, props, required)
    repairs = 0
    items, gaps = configure_coverage(reply, accepted, {x["field"] for x in r.needs_setup})
    in_edges = [e for e in ctx["edges"] if e["target"] == node["id"]]
    in_frames = {e["source"]: node_sample(ctx, e["source"]) for e in in_edges}
    in_frames = {k: v for k, v in in_frames.items() if v is not None}

    def _try() -> Optional[Dict[str, Any]]:
        """The node with its new settings, run on its inputs' sample rows."""
        if not in_edges or len(in_frames) < len({e["source"] for e in in_edges}) or not r.ok or gaps:
            return None
        return dryrun.dry_run([{"id": node["id"], "recipe_id": node["recipe_id"], "config": new_cfg}],
                              in_edges, in_frames, list(in_frames), refusal_is_problem=False)

    tried = _try()
    while (not r.ok or gaps or (tried or {}).get("problems")) and repairs < MAX_REPAIRS:
        repairs += 1
        problems = r.all_errors() + gaps + list((tried or {}).get("problems") or [])
        fix = (user + "\n\nYour previous reply:\n" + json.dumps(reply, default=str)[:3000]
               + "\n\nIt has these problems; return the corrected JSON in the same format:\n- "
               + "\n- ".join(problems[:15]))
        res2 = planner._llm(system, fix, 1500)
        again = planner._parse(res2.get("content"))
        if again is None:
            break
        reply, res = again, res2
        new_cfg, r, accepted = _check_config(ctx, reply, query, in_set, props, required)
        items, gaps = configure_coverage(reply, accepted, {x["field"] for x in r.needs_setup})
        tried = _try()

    status = "ok"
    warnings = list(understood.get("assumptions") or []) + list(r.warnings)
    if tried and tried.get("problems"):
        status = "partial"
        warnings.extend(tried["problems"])
    warnings.extend((tried or {}).get("warnings") or [])
    if not r.ok:
        status = "partial"
        for nid, field, col in r.column_errors:
            new_cfg[field] = node["config"].get(field)
            if new_cfg[field] is None:
                new_cfg.pop(field, None)
            accepted.pop(field, None)
            r.needs_setup.append({"node_id": nid, "field": field,
                                  "why": f"Column '{col}' does not reach this node; choose one of the input columns."})
        warnings.extend(r.errors)

    changes = [{"field": k, "old": None if _secret(k) else node["config"].get(k), "new": v} for k, v in accepted.items()]
    steps = clarify.setup_steps([{"id": node["id"], "recipe_id": node["recipe_id"], "label": node.get("label") or meta.name,
                                  "config": new_cfg}], r.needs_setup, [])
    explanation = str(reply.get("explanation") or "").strip()[:800]
    extra = clarify.before_you_run(steps, [])
    if extra:
        explanation = f"{explanation}\n\n{extra}" if explanation else extra
    items, gaps = configure_coverage(reply, accepted, {x["field"] for x in r.needs_setup})
    if gaps:
        status = "partial"
        warnings.extend(f"Not done: {i['does']}." for i in items if i["status"] == "not_done")
    out = _status(status, mode, node_id=node["id"], recipe_id=node["recipe_id"], config=new_cfg, changes=changes,
                  explanation=explanation, needs_setup=r.needs_setup, setup_steps=steps, warnings=warnings,
                  repairs=repairs, input_columns=in_names, columns_known=columns_known,
                  llm_generated=True, provider_used=res.get("provider_used"),
                  understanding={"goal": str(query).split("\n\nClarifications")[0][:300], "changes": items,
                                 "assumptions": list(understood.get("assumptions") or [])},
                  dry_run=dryrun.summary_for_user(tried) if tried else {
                      "status": "skipped",
                      "reason": "No sample data for this node's inputs: run the pipeline up to it on the canvas once."
                      if len(in_frames) < len({e["source"] for e in in_edges}) or not in_edges
                      else "The settings did not pass the checks, so they were not tried."})
    if reply.get("asks_for_new_steps") is True:
        out["suggest_mode"] = "extend_from_node"
        out["suggest_message"] = ("This request also asks for new steps after this node"
                                  + (f" ({str(reply.get('new_steps'))[:200]})" if reply.get("new_steps") else "")
                                  + ". Use 'Build the next steps instead' to add them.")
    logger.info(f"configure_node: {status}, node={node['id']}, {len(changes)} changes, repairs={repairs}")
    return out


def _secret(key: str) -> bool:
    from backend.app.recommendation.workflow_builder.context import _SECRET_KEY_RE
    return bool(_SECRET_KEY_RE.search(key))


# ── extend_from_node ────────────────────────────────────────────────────────────────────
def extend_from_node(query: str, canvas: Dict[str, Any], target_node_id: Optional[str],
                     hints: Optional[Dict[str, Any]] = None, answers: Optional[List[Dict[str, Any]]] = None,
                     session_id: Optional[str] = None, clarification_id: Optional[str] = None) -> Dict[str, Any]:
    from backend.app.recommendation.workflow_builder.builder import run_stages
    mode = "extend_from_node"
    err, ctx = _prepare(query, canvas, target_node_id, mode, session_id)
    if err:
        return err
    node, meta, target = ctx["node"], ctx["meta"], ctx["target"]
    schema = ctx["schemas"].get(target)
    out_names = list(schema.columns) if schema is not None else []
    types = {d.name: d.type for d in schema.column_details} if schema is not None else {}
    known = target not in ctx["unknown"] and bool(out_names)
    info = {"node_id": target, "recipe_id": node["recipe_id"], "label": node.get("label") or meta.name,
            "settings": prompt_settings(node["config"]),
            "columns": _column_summaries(out_names, types, ctx["summaries"]),
            "column_source": "canvas" if known else "unknown"}
    if len(out_names) > MAX_COLUMNS_IN_PROMPT:
        info["more_columns"] = len(out_names) - MAX_COLUMNS_IN_PROMPT
    if ctx.get("row_count") is not None:
        info["row_count"] = ctx["row_count"]
    start = {"node_id": target, "recipe_id": node["recipe_id"], "label": info["label"], "config": node["config"]}
    reserved = set(ctx["nodes"]) - {target}
    note = _canvas_note(ctx["order"] + [target], ctx["nodes"])
    new_sources = requested_sources(query, meta)
    copied: List[str] = []
    same_data = bool(_SAME_DATA_RE.search(str(query)))

    def prefill(plan: Dict[str, Any]) -> None:
        """A new source of the selected node's recipe, when the request says 'same data', gets
        the selected node's settings (on the server: they never pass through the LLM)."""
        if not (same_data and node["recipe_id"] in new_sources):
            return
        for raw in plan.get("nodes") or []:
            if isinstance(raw, dict) and raw.get("recipe_id") == node["recipe_id"] and raw.get("id") != target:
                raw["config"] = dict(node["config"])
                if known:
                    raw["_columns"] = list(out_names)
                if raw.get("id") not in copied:
                    copied.append(str(raw.get("id")))

    from backend.app.recommendation.workflow_builder import sessions
    sig = sessions.fingerprint("extend", target, sorted(ctx["nodes"]), [(e["source"], e["target"]) for e in ctx["edges"]],
                               node["config"])
    resumed = sessions.load(clarification_id, mode, sig) if answers else None
    start_rows = node_sample(ctx, target)
    built = run_stages(query, [start], [info], hints, answers, reserved_ids=reserved, canvas_note=note,
                       new_source_recipes=new_sources, prefill=prefill,
                       frames={target: start_rows} if start_rows is not None else {},
                       session_sig=sig, session_mode=mode, clarification_id=clarification_id, resumed=resumed)
    if start_rows is None and built.get("dry_run", {}).get("status") == "skipped":
        built["dry_run"]["reason"] = ("No sample data for the selected node: run the pipeline up to it on the canvas "
                                      "once, so the preview can use its output.")
    built["mode"] = mode
    dag_ids = {n["id"] for n in (built.get("recommended_dag") or {}).get("nodes") or []}
    for cid in copied:
        if cid in dag_ids:
            built.setdefault("warnings", []).insert(0, f"New node '{cid}' uses the same data as '{target}' (settings copied).")
    built["from_node_id"] = target
    built.pop("sources", None)
    dag = built.get("recommended_dag")
    if not dag:
        return built
    new_nodes = [n for n in dag["nodes"] if n["id"] != target]
    new_edges = list(dag["edges"])          # the checker already refuses edges into the start node
    _place(new_nodes, new_edges, node, ctx["nodes"], ctx["edges"])
    built["recommended_dag"] = {"nodes": new_nodes, "edges": finish_edges([node] + new_nodes, new_edges),
                                "node_configs": {k: v for k, v in dag.get("node_configs", {}).items() if k != target}}
    # Only new nodes: the selected node is the user's, as it is (setup_steps already skip it).
    built["needs_setup"] = [x for x in built.get("needs_setup") or [] if x.get("node_id") != target]
    logger.info(f"extend_from_node: {built.get('status')}, from={target}, {len(new_nodes)} new nodes")
    return built


_ADD_RE = re.compile(r"\b(add|another|new|second|extra|duplicate|copy|also load|bring in)\b", re.IGNORECASE)
_SAME_DATA_RE = re.compile(r"\b(same data|same rows|same records|same as (this|that|the)|duplicate|copy of (this|that|it)|"
                           r"identical)\b", re.IGNORECASE)


def requested_sources(query: str, start_meta: Any) -> Set[str]:
    """Source recipes the request asks to add ('add another Manual Data Entry node with the same
    data'): named sources, and the selected node's own recipe for 'same data'. Only these may
    appear as new start nodes in extend_from_node."""
    q = str(query or "").lower()
    if not _ADD_RE.search(q):
        return set()
    out: Set[str] = set()
    from backend.app.recommendation.workflow_builder.catalog import available_metas
    for meta in available_metas():          # skips a recipe whose metadata cannot be built
        if (meta.roles or []) != ["source"]:
            continue
        for name in {str(meta.name).lower(), meta.recipe_id.replace("_", " ")}:
            if len(name) >= 5 and re.search(r"(?<![a-z])" + re.escape(name) + r"(?![a-z])", q):
                out.add(meta.recipe_id)
    if _SAME_DATA_RE.search(q) and (start_meta.roles or []) == ["source"]:
        out.add(start_meta.recipe_id)
    return out


def _place(new_nodes: List[Dict[str, Any]], new_edges: List[Dict[str, Any]], start: Dict[str, Any],
           canvas_nodes: Dict[str, Dict[str, Any]], canvas_edges: List[Dict[str, str]]) -> None:
    """Lay the new branch out from the selected node's position; below the node's existing
    branches when it already has some, so nothing lands on top of them."""
    anchor = dict(start)
    anchor.pop("position", None)
    nodes = [anchor] + [dict(n) for n in new_nodes]
    layout(nodes, new_edges, [])
    base = start.get("position") or {"x": 40, "y": 100}
    dx = float(base.get("x", 40)) - nodes[0]["position"]["x"]
    dy = float(base.get("y", 100)) - nodes[0]["position"]["y"]
    if any(e["source"] == start["id"] for e in canvas_edges):
        right = [n["position"] for n in canvas_nodes.values()
                 if n["id"] != start["id"] and isinstance(n.get("position"), dict)
                 and float(n["position"].get("x", 0)) > float(base.get("x", 0))]
        if right:
            dy = max(float(p.get("y", 0)) for p in right) + DY - nodes[0]["position"]["y"]
    for placed, n in zip(nodes[1:], new_nodes):
        n["position"] = {"x": int(placed["position"]["x"] + dx), "y": int(placed["position"]["y"] + dy)}
