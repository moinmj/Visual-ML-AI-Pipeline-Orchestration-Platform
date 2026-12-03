"""
Sub-process ("Add Workflow") support shared by the API, the scheduler and the recipes.

Preparation, done in the API request before a run starts. For every Add Workflow node:
  1. load the selected child workflow (or the pinned version of it) with the async ORM session.
     Every query goes through the tenant guard (infrastructure/database/tenant_guard.py), so a
     workflow of another tenant behaves as if it did not exist;
  2. convert it with db_workflow_to_graph (handles flat and nested saved node configs);
  3. preload the child's datasets and saved credentials, exactly like the parent's;
  4. repeat for sub-processes nested inside the child (cycle- and depth-checked);
  5. attach the prepared graph and version info to the node's in-memory config under the
     reserved "__" keys below. Those keys are runtime-only: _storable_config() in the workflows
     router drops them, so they are never written to the workflow, its last execution or history.

Versions: whenever a workflow with Workflow Inputs and Workflow Output steps is saved with a changed graph, a row is
added to workflow_versions. An Add Workflow node runs "latest" (the workflow as saved now) unless
its workflow_version setting pins a version number.

Several inputs: a sub-process can have several Workflow Inputs steps, each with an 'Input Name'.
The parent's Add Workflow step maps each name to one of its connected steps (input_mapping);
see "Several Workflow Inputs" below.

Parameters (no longer shown in the step settings; workflows saved with them keep working),
declared on the child's Workflow Inputs step(s) and checked by Add Workflow:
  parameters: [{"name", "type", "required", "default", "description"}]   type: string|integer|number|boolean
Child steps use a parameter as {{params.<name>}} in any text setting.
"""

import hashlib
import json
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.core.logging import logger

SUB_WORKFLOW_DEFINITION_KEY = "__sub_workflow_definition"
SUB_WORKFLOW_ERROR_KEY = "__sub_workflow_error"
SUB_WORKFLOW_VERSION_INFO_KEY = "__sub_workflow_version_info"
MAX_SUB_WORKFLOW_DEPTH = 5

# recipe_id of the Add Workflow node and the aliases the registry maps to it
ADD_WORKFLOW_RECIPE_IDS = {"add_workflow", "sub_workflow", "sub_process", "insert_workflow", "call_sub_workflow"}
START_ANCHOR_IDS = {"workflow_start", "start_anchor", "sub_process_start", "workflow_input"}
END_ANCHOR_IDS = {"workflow_end", "end_anchor", "sub_process_end", "workflow_output"}


def is_runtime_config_key(key: Any) -> bool:
    """Config keys that only exist in memory during a run and must never be saved."""
    return isinstance(key, str) and key.startswith("__")


def is_add_workflow_node(node: Any) -> bool:
    return str(getattr(node, "recipe_id", "") or "").strip().lower() in ADD_WORKFLOW_RECIPE_IDS


def _recipe_of(node: Any) -> str:
    if isinstance(node, dict):
        return str(node.get("recipe_id") or node.get("type") or "").strip().lower()
    return str(getattr(node, "recipe_id", "") or "").strip().lower()


def has_both_anchors(nodes: Any) -> bool:
    """True when a saved node list contains a Workflow Inputs and a Workflow Output step."""
    if not isinstance(nodes, list):
        return False
    recipes = {_recipe_of(n) for n in nodes}
    return bool(recipes & START_ANCHOR_IDS) and bool(recipes & END_ANCHOR_IDS)


# ── Several Workflow Inputs ────────────────────────────────────────────────
# A sub-process can have several Workflow Inputs steps, each with its own 'Input Name' (for example
# 'sales' and 'customers'). The name is only a label. Each wire into the parent's Add Workflow step names
# the Workflow Inputs step it feeds in its target_handle (see mapping_from_wires); the older
# 'input_mapping' setting {input name: parent step id} still works for inputs no wire names.
# A step with no Input Name is called 'input', so sub-processes with one input work as before.

DEFAULT_INPUT_NAME = "input"
SUB_WORKFLOW_INPUTS_CONTEXT_KEY = "sub_workflow_inputs"     # {input name: table} handed to the child run
EXPECTED_COLUMNS_KEY = "__expected_columns"                 # runtime only: columns of the input's test dataset


def _config_of(node: Any) -> Dict[str, Any]:
    if isinstance(node, dict):
        cfg = node.get("config")
        data = node.get("data")
        if not isinstance(cfg, dict) and isinstance(data, dict):
            cfg = data.get("config")
        return cfg if isinstance(cfg, dict) else {}
    return getattr(node, "config", None) or {}


def input_name_of(config: Any) -> str:
    """The Input Name of a Workflow Inputs step ('input' when left empty)."""
    name = str((config or {}).get("input_name") or "").strip() if isinstance(config, dict) else ""
    return name or DEFAULT_INPUT_NAME


def workflow_inputs(graph: Any) -> List[Dict[str, Any]]:
    """One entry per Workflow Inputs step of a sub-process graph, in canvas order."""
    out = []
    for n in getattr(graph, "nodes", None) or []:
        if _recipe_of(n) not in START_ANCHOR_IDS:
            continue
        cfg = _config_of(n)
        out.append({
            "name": input_name_of(cfg),
            "node_id": str(getattr(n, "id", "") or ""),
            "label": getattr(n, "label", None) or "Workflow Inputs",
            "dataset_id": cfg.get("dataset_id") or None,
            "description": cfg.get("description") or "",
        })
    return out


def duplicate_input_names(names: Sequence[str]) -> List[str]:
    """Input Names used by more than one Workflow Inputs step (compared ignoring case)."""
    seen: Dict[str, int] = {}
    for n in names:
        seen[n.lower()] = seen.get(n.lower(), 0) + 1
    return sorted({n for n in names if seen[n.lower()] > 1})


def match_inputs(
    input_names: Sequence[str],
    connected: Dict[str, Any],
    mapping: Any,
    single_table: Any = None,
) -> Tuple[Dict[str, Any], Dict[str, str], List[str]]:
    """
    Decides which parent table goes into which Workflow Inputs step.
      input_names   the sub-process's Input Names
      connected     {parent step id: table} for every step connected into Add Workflow (in order)
      mapping       Add Workflow's 'input_mapping' setting: {input name: parent step id}
      single_table  the table the engine routed to Add Workflow's input (used with one connection)
    Returns ({input name: table}, {input name: parent step id used}, problems). Never guesses by
    order: with several tables, every input must be mapped.
    """
    mapping = {str(k).strip(): str(v).strip() for k, v in (mapping or {}).items()
               if str(k).strip() and v is not None and str(v).strip()} if isinstance(mapping, dict) else {}
    tables: Dict[str, Any] = {}
    used: Dict[str, str] = {}
    problems: List[str] = []

    for name in input_names:
        src = mapping.get(name)
        if src:
            if src in connected:
                tables[name], used[name] = connected[src], src
            else:
                problems.append(
                    f"input '{name}' is mapped to step '{src}', which is not connected to this Add Workflow step")
        elif len(input_names) == 1 and len(connected) <= 1:
            # One input and at most one table: no choice to make (same as before several inputs existed)
            tables[name] = single_table
            if connected:
                used[name] = next(iter(connected))
        elif len(input_names) == 1:
            problems.append(
                f"{len(connected)} tables are connected but the sub-process has one input ('{name}'); "
                "choose which table it gets in 'Input Mapping'")
        else:
            problems.append(f"input '{name}' has no table; choose one in 'Input Mapping'")
    return tables, used, problems


LEGACY_INPUT_HANDLES = {"", "input", "in", "dataframe", "target", "default"}


def _y_of(node: Any) -> float:
    pos = node.get("position") if isinstance(node, dict) else getattr(node, "position", None)
    y = pos.get("y") if isinstance(pos, dict) else getattr(pos, "y", None)
    try:
        return float(y)
    except (TypeError, ValueError):
        return 0.0


def input_specs(start_nodes: Sequence[Any]) -> List[Dict[str, Any]]:
    """The Workflow Inputs steps of a sub-process: [{node_id, name, y}] in the order given."""
    return [{"node_id": str((n.get("id") if isinstance(n, dict) else getattr(n, "id", "")) or ""),
             "name": input_name_of(_config_of(n)), "y": _y_of(n)} for n in start_nodes]


def mapping_from_wires(
    specs: Sequence[Dict[str, Any]],
    wires: Any,
    input_mapping: Any = None,
) -> Tuple[Dict[str, str], List[str]]:
    """
    Which parent step feeds each Workflow Inputs, from the wires into Add Workflow:
      1. a wire whose target_handle is a Workflow Inputs step id (or its Input Name) feeds that input;
      2. 'input_mapping' {input name: parent step id} fills the inputs no wire names;
      3. a wire with the old single handle ('input') feeds the top-most input still empty.
    Returns ({input name: parent step id}, problems). Two wires into one input is a problem.
    """
    by_id = {s["node_id"]: s["name"] for s in specs}
    by_name = {s["name"].lower(): s["name"] for s in specs}
    mapping: Dict[str, str] = {}
    problems: List[str] = []
    legacy: List[str] = []
    for w in wires or []:
        src = str((w.get("source") if isinstance(w, dict) else getattr(w, "source", "")) or "").strip()
        th = (w.get("target_handle") or w.get("targetHandle")) if isinstance(w, dict) else \
            (getattr(w, "target_handle", None) or getattr(w, "targetHandle", None))
        th = str(th or "").strip()
        if not src:
            continue
        name = by_id.get(th) or by_name.get(th.lower())
        if name is None:
            legacy.append(src)
        elif name in mapping and mapping[name] != src:
            problems.append(f"input '{name}' has two steps connected to it ('{mapping[name]}' and '{src}'); "
                            "connect only one")
        else:
            mapping[name] = src
    if isinstance(input_mapping, dict):
        for k, v in input_mapping.items():
            name = by_name.get(str(k).strip().lower())
            if name and name not in mapping and v is not None and str(v).strip():
                mapping[name] = str(v).strip()
    if len(specs) > 1:
        taken = set(mapping.values())
        for src in legacy:
            if src in taken:
                continue
            free = sorted((s for s in specs if s["name"] not in mapping), key=lambda s: s["y"])
            if free:
                mapping[free[0]["name"]] = src
                taken.add(src)
    return mapping, problems


def missing_columns(expected: Any, table: Any) -> List[str]:
    """Columns of an input's test dataset that the table from the parent doesn't have."""
    cols = getattr(table, "columns", None)
    if not isinstance(expected, (list, tuple)) or cols is None:
        return []
    have = {str(c) for c in cols}
    return [str(c) for c in expected if str(c) not in have]


# ── Did the last run use the saved workflow? ───────────────────────────────
# A run can use the canvas with unsaved changes. The workflow list only offers a sub-process in
# Add Workflow when its last successful run used the steps as saved now, so each run stores a
# fingerprint of what it ran, compared with the saved workflow on every run and every save.
RUN_FINGERPRINT_KEY = "definition_fingerprint"
RAN_SAVED_KEY = "ran_saved_definition"
_IGNORED_SETTINGS = {"description"}          # notes only; never change what a step does


def _node_field(node: Any, key: str) -> Any:
    if isinstance(node, dict):
        data = node.get("data") if isinstance(node.get("data"), dict) else {}
        return node.get(key) if node.get(key) is not None else data.get(key)
    return getattr(node, key, None)


def _effective_config(node: Any, saved: Any) -> Dict[str, Any]:
    """The settings a step runs with, read like db_workflow_to_graph does: the node's own config, else
    node_configs[id]["config"], else the flat node_configs[id] (runs store the nested form, saves either)."""
    own = _config_of(node)
    if own:
        return dict(own)
    if isinstance(saved, dict):
        if isinstance(saved.get("config"), dict) and saved["config"]:
            return dict(saved["config"])
        return {k: v for k, v in saved.items() if k not in ("recipe_id", "label", "category", "position", "config")}
    return {}


def logic_fingerprint(nodes: Any, edges: Any, node_configs: Any) -> str:
    """
    What a workflow does: its steps, connections and settings. Leaves out what doesn't change a run:
    canvas positions, labels, run status, notes ('description'), runtime '__' keys and secrets
    (stored encrypted or sent masked, so the same secret can look different).
    """
    from backend.app.core.crypto import is_secret_config_key

    node_configs = node_configs if isinstance(node_configs, dict) else {}
    steps = []
    for n in nodes or []:
        nid = str(_node_field(n, "id") or "")
        cfg = _effective_config(n, node_configs.get(nid))
        settings = {
            str(k): v for k, v in cfg.items()
            if not str(k).startswith("__") and str(k) not in _IGNORED_SETTINGS
            and not is_secret_config_key(k) and v not in (None, "", [], {})
        }
        saved = node_configs.get(nid) if isinstance(node_configs.get(nid), dict) else {}
        recipe = _node_field(n, "recipe_id") or saved.get("recipe_id") or ""
        steps.append([nid, str(recipe).strip().lower(), settings])
    links = []
    for e in edges or []:
        get = (lambda k, e=e: e.get(k)) if isinstance(e, dict) else (lambda k, e=e: getattr(e, k, None))
        links.append([str(get("source") or ""), str(get("target") or ""),
                      str(get("sourceHandle") or get("source_handle") or ""),
                      str(get("targetHandle") or get("target_handle") or "")])
    payload = json.dumps({"steps": sorted(steps, key=lambda s: s[0]), "links": sorted(links)},
                         sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def run_definition_fields(run_fingerprint: str, saved_wf: Any) -> Dict[str, Any]:
    """
    Fields stored in last_execution: the fingerprint of what the run used and whether it equals the
    saved workflow. Take the run's fingerprint before preloading: preloading copies a saved
    credential's fields (host, user, ...) into the step settings.
    """
    saved = logic_fingerprint(getattr(saved_wf, "nodes", None), getattr(saved_wf, "edges", None),
                              getattr(saved_wf, "node_configs", None))
    return {RUN_FINGERPRINT_KEY: run_fingerprint, RAN_SAVED_KEY: run_fingerprint == saved}


def refresh_ran_saved_definition(wf: Any) -> None:
    """After a save: does the last run still match the saved workflow? (Runs from before this existed: unchanged.)"""
    last = getattr(wf, "last_execution", None)
    if not isinstance(last, dict) or not last.get(RUN_FINGERPRINT_KEY):
        return
    matches = last[RUN_FINGERPRINT_KEY] == logic_fingerprint(wf.nodes, wf.edges, wf.node_configs)
    if last.get(RAN_SAVED_KEY) is not matches:
        wf.last_execution = {**last, RAN_SAVED_KEY: matches}


def keep_updated_at(wf: Any) -> None:
    """Storing a run result is not an edit: keeps 'updated_at' as it is in this UPDATE (SET updated_at = updated_at)."""
    wf.updated_at = type(wf).__table__.c.updated_at


def definition_hash(nodes: Any, edges: Any, node_configs: Any) -> str:
    payload = json.dumps({"nodes": nodes or [], "edges": edges or [], "node_configs": node_configs or {}},
                         sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# ── Versions ───────────────────────────────────────────────────────────────

async def latest_version_number(db: AsyncSession, workflow_id: str) -> Optional[int]:
    from backend.app.workflows.models import WorkflowVersion
    res = await db.execute(
        select(func.max(WorkflowVersion.version_number)).where(WorkflowVersion.workflow_id == str(workflow_id))
    )
    return res.scalar()


async def record_sub_workflow_version(db: AsyncSession, wf: Any) -> Optional[int]:
    """
    After a workflow was saved: updates its is_sub_workflow flag and, when it has both anchors
    and its graph differs from the latest saved version, stores a new version. Commits.
    Returns the latest version number (None when the workflow isn't a sub-process).
    """
    from backend.app.workflows.models import WorkflowVersion

    is_sub = has_both_anchors(wf.nodes)
    wf.is_sub_workflow = is_sub
    refresh_ran_saved_definition(wf)
    latest: Optional[int] = None
    if is_sub:
        digest = definition_hash(wf.nodes, wf.edges, wf.node_configs)
        res = await db.execute(
            select(WorkflowVersion)
            .where(WorkflowVersion.workflow_id == str(wf.id))
            .order_by(WorkflowVersion.version_number.desc())
            .limit(1)
        )
        last = res.scalar_one_or_none()
        latest = last.version_number if last else None
        if last is None or last.definition_hash != digest:
            latest = (latest or 0) + 1
            db.add(WorkflowVersion(
                workflow_id=str(wf.id), version_number=latest, name=wf.name, definition_hash=digest,
                nodes=wf.nodes or [], edges=wf.edges or [], node_configs=wf.node_configs or {},
            ))
    await db.commit()
    return latest


async def list_sub_workflow_versions(db: AsyncSession, wf: Any) -> List[Dict[str, Any]]:
    """Versions of a sub-process, newest first. Creates version 1 for a workflow saved before versions existed."""
    from backend.app.workflows.models import WorkflowVersion

    res = await db.execute(
        select(WorkflowVersion)
        .where(WorkflowVersion.workflow_id == str(wf.id))
        .order_by(WorkflowVersion.version_number.desc())
    )
    rows = list(res.scalars().all())
    if not rows and has_both_anchors(wf.nodes):
        await record_sub_workflow_version(db, wf)
        return await list_sub_workflow_versions(db, wf)
    current = definition_hash(wf.nodes, wf.edges, wf.node_configs)
    return [
        {
            "version": r.version_number,
            "name": r.name,
            "created_at": r.created_at,
            "is_latest": i == 0,
            "matches_current_definition": r.definition_hash == current,
        }
        for i, r in enumerate(rows)
    ]


# ── Loading ────────────────────────────────────────────────────────────────

def parse_version(value: Any) -> Optional[int]:
    """'latest' / empty -> None (latest), otherwise a positive version number. Raises ValueError."""
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in ("", "latest", "none", "null"):
        return None
    if not text.isdigit() or int(text) < 1:
        raise ValueError(f"Sub-workflow version '{value}' is not valid. Use 'latest' or a version number.")
    return int(text)


async def load_sub_workflow_graph(
    workflow_id: str,
    db: AsyncSession,
    tenant_id: Optional[int],
    call_stack: Sequence[str] = (),
    version: Any = None,
) -> Tuple[Any, Dict[str, Any]]:
    """
    Loads one child workflow, ready to run: (graph, version_info). Raises ValueError with a
    message for the user when it can't be used (not found in this tenant, unknown version,
    calls itself, nested too deep).
    """
    from backend.app.workflows.models import Workflow, WorkflowVersion
    from backend.app.workflows.router import (
        db_workflow_to_graph,
        preload_workflow_credentials,
        preload_workflow_datasets,
    )

    workflow_id = str(workflow_id).strip()
    pinned = parse_version(version)
    if workflow_id in call_stack:
        chain = " -> ".join(list(call_stack) + [workflow_id])
        raise ValueError(f"Circular sub-workflow recursion detected: {chain}.")
    if len(call_stack) >= MAX_SUB_WORKFLOW_DEPTH:
        raise ValueError(
            f"Sub-workflows are nested more than {MAX_SUB_WORKFLOW_DEPTH} levels deep "
            f"({' -> '.join(list(call_stack) + [workflow_id])})."
        )

    # Tenant filter is added by the tenant guard; no skip_tenant_filter here on purpose.
    res = await db.execute(
        select(Workflow).where(
            Workflow.id == workflow_id,
            Workflow.is_active.is_(True),
            Workflow.deleted_at.is_(None),
        )
    )
    wf = res.scalar_one_or_none()
    if wf is None:
        raise ValueError(
            f"Sub-workflow '{workflow_id}' could not be found. It may have been deleted, "
            "or it belongs to another workspace."
        )

    latest = await latest_version_number(db, workflow_id)
    source: Any = wf
    if pinned is not None:
        v_res = await db.execute(
            select(WorkflowVersion).where(
                WorkflowVersion.workflow_id == workflow_id,
                WorkflowVersion.version_number == pinned,
            )
        )
        source = v_res.scalar_one_or_none()
        if source is None:
            raise ValueError(
                f"Version {pinned} of sub-workflow '{wf.name}' does not exist"
                + (f" (latest is {latest})." if latest else ".")
            )

    graph = db_workflow_to_graph(source)
    graph.id = str(wf.id)
    graph.workflow_id = str(wf.id)
    graph.name = wf.name
    # The parent's table feeds this sub-process's Workflow Inputs, so its own dataset isn't loaded
    await preload_workflow_datasets(workflow=graph, db=db, tenant_id=tenant_id, load_workflow_inputs_data=False)
    await attach_expected_columns(graph, db, tenant_id)
    await preload_workflow_credentials(workflow=graph, db=db, tenant_id=tenant_id)
    await preload_sub_workflows(graph, db, tenant_id, call_stack=list(call_stack) + [workflow_id])
    info = {
        "version": pinned if pinned is not None else "latest",
        "latest_version": latest,
        "update_available": bool(pinned is not None and latest is not None and pinned < latest),
    }
    return graph, info


async def dataset_columns(db: AsyncSession, dataset_id: Any, tenant_id: Optional[int] = None) -> Optional[List[str]]:
    """Column names of a saved dataset from its profile (None when unknown). Reads no data file."""
    if not dataset_id or db is None:
        return None
    from backend.app.datasets.models import Dataset
    try:
        q = select(Dataset).where(Dataset.id == str(dataset_id))
        if tenant_id is not None:
            q = q.where(Dataset.tenant_id == tenant_id)
        ds = (await db.execute(q)).scalar_one_or_none()
        cols = (ds.profile or {}).get("columns") if ds is not None and isinstance(ds.profile, dict) else None
        if isinstance(cols, dict):
            return [str(c) for c in cols]
        if isinstance(cols, list):
            return [str(c.get("name") if isinstance(c, dict) else c) for c in cols]
    except Exception as e:
        logger.debug(f"Could not read the columns of dataset '{dataset_id}': {e}")
    return None


async def attach_expected_columns(graph: Any, db: AsyncSession, tenant_id: Optional[int]) -> None:
    """
    Stores on each Workflow Inputs step (runtime-only key) the columns of the dataset it was built
    and tested with, so Add Workflow can say which columns the parent's table is missing.
    """
    for n in getattr(graph, "nodes", None) or []:
        if _recipe_of(n) not in START_ANCHOR_IDS:
            continue
        cfg = dict(n.config or {})
        cols = await dataset_columns(db, cfg.get("dataset_id") or getattr(graph, "dataset_id", None), tenant_id)
        if cols:
            cfg[EXPECTED_COLUMNS_KEY] = cols
            n.config = cfg


async def preload_sub_workflows(
    workflow: Any,
    db: AsyncSession,
    tenant_id: Optional[int],
    call_stack: Sequence[str] = (),
) -> None:
    """
    Prepares every Add Workflow node in `workflow` (see module docstring). A child that
    can't be used doesn't stop the request: the reason is stored on the node and the
    Add Workflow recipe reports it when the node runs, so the parent's other nodes and
    the propagate_errors setting behave as usual.
    """
    own_id = str(getattr(workflow, "id", None) or getattr(workflow, "workflow_id", None) or "").strip()
    stack = list(call_stack) or ([own_id] if own_id else [])

    for node in getattr(workflow, "nodes", None) or []:
        if not is_add_workflow_node(node):
            continue
        cfg: Dict[str, Any] = dict(node.config or {})
        for key in (SUB_WORKFLOW_DEFINITION_KEY, SUB_WORKFLOW_ERROR_KEY, SUB_WORKFLOW_VERSION_INFO_KEY):
            cfg.pop(key, None)
        child_id = str(cfg.get("workflow_id") or "").strip()
        if child_id:
            try:
                graph, info = await load_sub_workflow_graph(
                    child_id, db, tenant_id, stack, version=cfg.get("workflow_version"))
                cfg[SUB_WORKFLOW_DEFINITION_KEY] = graph
                cfg[SUB_WORKFLOW_VERSION_INFO_KEY] = info
            except ValueError as e:
                cfg[SUB_WORKFLOW_ERROR_KEY] = str(e)
            except Exception as e:
                logger.warning(f"Could not prepare sub-workflow '{child_id}' for node '{node.id}': {e}")
                cfg[SUB_WORKFLOW_ERROR_KEY] = f"Sub-workflow '{child_id}' could not be loaded: {e}"
        node.config = cfg


# ── Parameters ─────────────────────────────────────────────────────────────

def _as_list(value: Any) -> List[Dict[str, Any]]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except Exception:
            return []
    return [v for v in (value or []) if isinstance(v, dict)] if isinstance(value, list) else []


_PARAM_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_PARAM_REF = re.compile(r"\{\{\s*params\.([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")


def _coerce(value: Any, ptype: str) -> Any:
    if ptype == "integer":
        if isinstance(value, bool):
            raise ValueError
        if isinstance(value, float) and not value.is_integer():
            raise ValueError
        return int(str(value).strip()) if not isinstance(value, (int, float)) else int(value)
    if ptype == "number":
        if isinstance(value, bool):
            raise ValueError
        return float(value)
    if ptype == "boolean":
        if isinstance(value, bool):
            return value
        text = str(value).strip().lower()
        if text in ("true", "1", "yes", "on"):
            return True
        if text in ("false", "0", "no", "off"):
            return False
        raise ValueError
    return "" if value is None else str(value)


def resolve_parameters(declared: Any, provided: Any, ignore_unknown: bool = False) -> Tuple[Dict[str, Any], List[str]]:
    """
    Values for the child's parameters: the caller's values (Add Workflow 'parameters'),
    falling back to each declaration's default, converted to the declared type.
    ignore_unknown=True skips values for parameters that aren't declared instead of reporting them.
    Returns (values, problems).
    """
    if isinstance(provided, str):
        try:
            provided = json.loads(provided) if provided.strip() else {}
        except Exception:
            return {}, ["'parameters' must be a JSON object of name/value pairs"]
    provided = provided if isinstance(provided, dict) else {}
    values: Dict[str, Any] = {}
    problems: List[str] = []
    names = set()
    for decl in _as_list(declared):
        name = str(decl.get("name") or "").strip()
        if not name:
            continue
        if not _PARAM_NAME.match(name):
            problems.append(f"parameter name '{name}' is not valid (use letters, digits and _)")
            continue
        names.add(name)
        ptype = str(decl.get("type") or "string").strip().lower()
        required = decl.get("required", False) in (True, "true", "True", 1)
        if name in provided and provided[name] not in (None, ""):
            raw = provided[name]
        elif decl.get("default") not in (None, ""):
            raw = decl.get("default")
        elif required:
            problems.append(f"parameter '{name}' is required")
            continue
        else:
            values[name] = None
            continue
        try:
            values[name] = _coerce(raw, ptype)
        except (ValueError, TypeError):
            problems.append(f"parameter '{name}' should be {ptype}, got {raw!r}")
    for extra in ([] if ignore_unknown else sorted(set(provided) - names)):
        problems.append(
            f"unknown parameter '{extra}'"
            + (f" (declared: {', '.join(sorted(names))})" if names else " (the sub-workflow declares none)")
        )
    return values, problems


def substitute_params(value: Any, params: Dict[str, Any]) -> Any:
    """Replaces {{params.name}} in text settings. A setting that is only a reference keeps the value's type."""
    if isinstance(value, str):
        whole = _PARAM_REF.fullmatch(value.strip())
        if whole and whole.group(1) in params:
            return params[whole.group(1)]
        def _replace(m: "re.Match") -> str:
            name = m.group(1)
            if name not in params:
                return m.group(0)          # not a declared parameter: leave the text as written
            return "" if params[name] is None else str(params[name])
        return _PARAM_REF.sub(_replace, value)
    if isinstance(value, dict):
        return {k: substitute_params(v, params) for k, v in value.items()}
    if isinstance(value, list):
        return [substitute_params(v, params) for v in value]
    return value


def apply_parameter_defaults(graph: Any) -> Dict[str, Any]:
    """
    For a sub-process run on its own (not called by a parent): fills {{params.name}} in every step
    with the default values declared on its Workflow Inputs step, so the run behaves like a call
    that passes no parameters. Without this the references stay as text (a Filter Rows compares
    against '{{params.x}}' and silently keeps 0 rows). Returns the values used.
    """
    nodes = list(getattr(graph, "nodes", None) or [])
    starts = [n for n in nodes if _recipe_of(n) in START_ANCHOR_IDS]
    if not starts:
        return {}
    values, _problems = resolve_parameters(declared_parameters(starts), {})
    values = {k: v for k, v in values.items() if v is not None}   # no default: leave the reference as written
    if values:
        for n in nodes:
            if not any(n is s for s in starts) and n.config:
                n.config = substitute_params(n.config, values)
    return values


def declared_parameters(start_nodes: Sequence[Any]) -> List[Dict[str, Any]]:
    """Parameters declared on all Workflow Inputs steps together (first declaration of a name wins)."""
    out: List[Dict[str, Any]] = []
    names = set()
    for s in start_nodes:
        for p in _as_list(_config_of(s).get("parameters")):
            name = str(p.get("name") or "").strip()
            if name and name not in names:
                names.add(name)
                out.append(p)
    return out
