"""
Dry run: the drafted pipeline is run on a sample of the real source data before it is shown, so
errors that only show up at run time (a split on 1 row, a SQL error, a join that matches nothing,
a date column in the wrong format) go back to the planner instead of to the user.

What runs:      the plan's steps, on up to SAMPLE_ROWS rows per source (each source is replaced by a
                Manual Data Entry step holding its sample).
What never runs: anything that sends, writes, costs or runs generated code - destinations and
                apps, LLM agents, triggers, connectors, exports, model serving, sub-workflows,
                custom Python / code sandboxes - and slow searches (AutoML, tuners, neural nets).
                Such steps, and every step after them, are reported as not tried.
Limits:         DRY_RUN_TIMEOUT_S for the whole run; a run that takes longer is reported as
                skipped, never as a failure. The engine's resume state is deleted afterwards.

Problems for the planner: a step that failed on the sample, and a join that produced no rows from
non-empty inputs. A step that removed every row (e.g. a filter) is a warning only: a sample can
legitimately miss the rows a filter keeps.
"""
import concurrent.futures
import re
import contextvars
import shutil
import uuid
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd

from backend.app.core.logging import logger
from backend.app.recipes.base.registry import recipe_registry

SAMPLE_ROWS = 500
DRY_RUN_TIMEOUT_S = 25
JOIN_RECIPES = {"dataset_join", "merge", "combine"}
NEVER_RUN = {
    "custom_python_step", "code_execution_sandbox", "export_writer", "notifications", "api_response_endpoint",
    "add_workflow", "sub_pipeline_call", "delay", "batch_scheduler", "dead_letter_queue", "retry_error_handler",
    "loop", "mlflow_tracker", "model_serving_endpoint", "fine_tuning_trigger", "automl_search",
    "hyperparameter_tuner", "neural_network_trainer", "workflow_end", "workflow_start",
}
_NEVER_GROUPS = {"Agents & LLM Orchestration", "Apps & Integrations", "Reporting & Delivery", "Security & Access"}
_NEVER_SUBGROUPS = {"Deployment & Monitoring", "Triggers", "Output"}


def safe_to_try(recipe_id: str) -> Tuple[bool, str]:
    """(may run in a dry run, reason when not)."""
    if recipe_id in NEVER_RUN:
        return False, "not tried in the preview (side effects, generated code or slow search)"
    try:
        meta = recipe_registry.get_metadata(recipe_id)
    except Exception:
        return False, "unknown recipe"
    roles = meta.roles or []
    if "destination" in roles:
        return False, "not tried in the preview (sends or writes data)"
    if meta.group in _NEVER_GROUPS or meta.subgroup in _NEVER_SUBGROUPS:
        return False, "not tried in the preview (calls an AI model or an outside service)"
    if roles == ["source"] and recipe_id != "manual_data_entry":
        return False, "not tried in the preview (reads an outside source)"
    return True, ""


def sample(df: Any) -> Optional[pd.DataFrame]:
    return df.head(SAMPLE_ROWS).copy() if isinstance(df, pd.DataFrame) and len(df.columns) else None


def _rows(summary: Any) -> Optional[int]:
    if isinstance(summary, dict):
        for key in ("dataframe", "output"):
            shape = (summary.get(key) or {}).get("shape") if isinstance(summary.get(key), dict) else None
            if isinstance(shape, (list, tuple)) and shape:
                return int(shape[0])
    return None


def dry_run(nodes: List[Dict[str, Any]], edges: List[Dict[str, Any]], frames: Dict[str, pd.DataFrame],
            start_ids: List[str], refusal_is_problem: bool = True) -> Dict[str, Any]:
    """Runs what can safely run. nodes: the plan's steps (not the start nodes); frames: sample
    data for start nodes; start_ids: the sources (or the node extend mode continues from).
    Returns {"status": passed|failed|skipped, "sample_rows", "nodes": [...], "problems": [...],
    "warnings": [...], "reason"}."""
    from backend.app.engine.dag.graph import WorkflowEdge, WorkflowGraph, WorkflowNode

    report: Dict[str, Any] = {"status": "skipped", "sample_rows": 0, "nodes": [], "problems": [], "warnings": []}
    parents: Dict[str, List[str]] = {}
    for e in edges:
        parents.setdefault(e["target"], []).append(e["source"])
    by_id = {n["id"]: n for n in nodes}

    # what may run: safe recipe, every parent runnable or a start node with sample data
    runnable: Set[str] = set()
    why_not: Dict[str, str] = {}
    pending = [n["id"] for n in nodes]
    for _ in range(len(pending) + 1):
        progressed = False
        for nid in list(pending):
            ps = parents.get(nid, [])
            if any(p not in by_id and p not in start_ids for p in ps):
                why_not[nid] = "not tried (connected to a node outside the draft)"
            elif any(p in start_ids and p not in frames for p in ps):
                why_not[nid] = "not tried (no sample data for its source)"
            elif any(p in why_not for p in ps):
                why_not[nid] = "not tried (a step before it was not tried)"
            elif all(p in runnable or p in start_ids for p in ps):
                ok, reason = safe_to_try(by_id[nid]["recipe_id"])
                if ok:
                    runnable.add(nid)
                else:
                    why_not[nid] = reason
            else:
                continue
            pending.remove(nid)
            progressed = True
        if not progressed:
            break
    for nid in pending:
        why_not.setdefault(nid, "not tried (part of a loop)")

    if not runnable:
        report["reason"] = "Nothing in this draft can be tried safely on sample data." if frames else \
            "No sample data: the sources are triggers, outside services or could not be read."
        report["nodes"] = [{"node_id": n, "status": "not_tried", "reason": r} for n, r in why_not.items()]
        return report

    used_starts = sorted({p for n in runnable for p in parents.get(n, []) if p in start_ids})
    graph = WorkflowGraph(
        nodes=[WorkflowNode(id=s, recipe_id="manual_data_entry",
                            config={"data_format": "json_records", "data": frames[s].to_dict("records")})
               for s in used_starts]
        + [WorkflowNode(id=n["id"], recipe_id=n["recipe_id"], config=dict(n.get("config") or {}))
           for n in nodes if n["id"] in runnable],
        edges=[WorkflowEdge(source=e["source"], target=e["target"],
                            source_handle=e.get("source_handle") or e.get("sourceHandle"),
                            target_handle=e.get("target_handle") or e.get("targetHandle"))
               for e in edges if e["target"] in runnable and (e["source"] in runnable or e["source"] in used_starts)],
    )
    exec_id = f"dryrun_{uuid.uuid4().hex[:12]}"
    from backend.app.engine.execution.executor import DAGExecutor
    ctx = contextvars.copy_context()
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    future = pool.submit(ctx.run, DAGExecutor.execute_workflow, execution_id=exec_id, workflow=graph,
                         context={"dry_run": True})
    try:
        result = future.result(timeout=DRY_RUN_TIMEOUT_S)
    except concurrent.futures.TimeoutError:
        report["reason"] = f"The preview run took over {DRY_RUN_TIMEOUT_S}s and was not waited for."
        return report
    except Exception as e:
        report["reason"] = f"The preview run could not start: {str(e)[:200]}"
        return report
    finally:
        pool.shutdown(wait=False)
        _cleanup(exec_id)

    report["sample_rows"] = max((len(frames[s]) for s in used_starts), default=0)
    rows: Dict[str, Optional[int]] = {s: len(frames[s]) for s in used_starts}
    results = {r.node_id: r for r in result.node_results}
    refused = refused_before_start(result) if not any(r.status == "FAILED" for r in result.node_results) else None
    if refused is not None:
        # The engine refused the whole run (e.g. a node's settings fail its own check): no step ran.
        by_node, general = refused
        for n in nodes:
            nid = n["id"]
            if nid not in runnable:
                report["nodes"].append({"node_id": nid, "status": "not_tried", "reason": why_not.get(nid, "")})
            elif nid in by_node:
                report["nodes"].append({"node_id": nid, "status": "failed", "error": by_node[nid]})
                report["problems"].append(f"Node '{nid}' ({n['recipe_id']}): {by_node[nid]}")
            else:
                report["nodes"].append({"node_id": nid, "status": "not_reached", "reason": "the run did not start"})
        if not by_node and not refusal_is_problem:
            # configure mode: refused for something outside the node's settings (how the canvas is
            # wired) -- not this change's problem, so not tried rather than failed.
            report["status"] = "skipped"
            report["reason"] = f"The preview could not start: {general}"
            for n in report["nodes"]:
                if n["status"] == "not_reached":
                    n["reason"] = "the preview could not start"
            return report
        if not by_node:
            report["problems"].append(f"The pipeline could not start on the sample data: {general}")
        report["status"] = "failed"
        return report
    for n in nodes:
        nid = n["id"]
        if nid not in runnable:
            report["nodes"].append({"node_id": nid, "status": "not_tried", "reason": why_not.get(nid, "")})
            continue
        r = results.get(nid)
        if r is None or r.status not in ("SUCCESS", "FAILED"):
            report["nodes"].append({"node_id": nid, "status": "not_reached",
                                    "reason": "an earlier step failed" if r is None else str(r.status).lower()})
            continue
        if r.status == "FAILED":
            msg = str(r.error_message or r.error_title or "failed")[:300]
            report["nodes"].append({"node_id": nid, "status": "failed", "error": msg})
            report["problems"].append(
                f"Node '{nid}' ({n['recipe_id']}) failed on a {report['sample_rows']}-row sample of the real data: {msg}")
            continue
        out_rows = _rows(r.output_summary)
        rows[nid] = out_rows
        report["nodes"].append({"node_id": nid, "status": "ok", "rows_out": out_rows})
        in_rows = [rows.get(p) for p in parents.get(nid, [])]
        if out_rows == 0 and in_rows and all(isinstance(x, int) and x > 0 for x in in_rows):
            if n["recipe_id"] in JOIN_RECIPES:
                report["problems"].append(
                    f"Node '{nid}' ({n['recipe_id']}) produced 0 rows from inputs of {', '.join(map(str, in_rows))} rows: "
                    "its keys match nothing. Check the key columns, and that both sides use the same type and format "
                    "(e.g. dates written the same way).")
            else:
                report["warnings"].append(f"Step '{nid}' removed every row of the {report['sample_rows']}-row sample.")
    report["status"] = "failed" if report["problems"] else "passed"
    logger.info(f"Dry run {exec_id}: {report['status']}, {len(runnable)} step(s) tried, {len(report['problems'])} problem(s)")
    return report


_CONFIG_ERROR_RE = re.compile(r"Configuration Error for '([^']+)'[^:]*:\s*(.+?)(?=\s*❌|$)")


def refused_before_start(result: Any) -> Optional[Tuple[Dict[str, str], str]]:
    """When the engine refused the run before any step ran: ({node_id: error}, first error line).
    None when the run started (or succeeded)."""
    if str(getattr(result, "status", "")).upper() != "FAILED" or getattr(result, "node_results", None):
        return None
    lines = [str(l) for l in getattr(result, "logs", None) or [] if "❌" in str(l) or "Error" in str(l)]
    by_node: Dict[str, str] = {}
    for line in lines:
        for m in _CONFIG_ERROR_RE.finditer(line):
            by_node.setdefault(m.group(1), m.group(2).strip()[:300])
    general = re.sub(r"^\W+", "", lines[0]).strip()[:300] if lines else "the engine did not run it"
    return by_node, general


def _cleanup(exec_id: str) -> None:
    """Leave nothing behind: the engine keeps resume state for failed runs."""
    try:
        from backend.app.engine.execution.run_state import state_dir
        shutil.rmtree(state_dir(exec_id).parent, ignore_errors=True)
    except Exception:
        pass


def summary_for_user(report: Dict[str, Any]) -> Dict[str, Any]:
    """The dry run as returned to the frontend (no internal problem wording)."""
    return {k: report.get(k) for k in ("status", "sample_rows", "nodes", "warnings", "reason") if k in report}
