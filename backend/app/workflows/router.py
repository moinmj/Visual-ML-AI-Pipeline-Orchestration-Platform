from fastapi import APIRouter, Depends, HTTPException, status, Body, Query, Response, Request, WebSocket, WebSocketDisconnect, UploadFile, File, Form
from fastapi.encoders import jsonable_encoder
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.concurrency import run_in_threadpool
import asyncio
import time
import json as _json
from typing import Annotated, Dict, Any, List, Optional, Union, Tuple
from backend.app.workflows.sub_workflows import (
    list_sub_workflow_versions,
    preload_sub_workflows,
    record_sub_workflow_version,
    keep_updated_at,
    run_definition_fields,
    logic_fingerprint,
    RAN_SAVED_KEY,
    RUN_FINGERPRINT_KEY,
)
from backend.app.core.crypto import (
    encrypt_node_config_secrets,
    decrypt_node_config_secrets,
    is_encrypted_token,
    is_masked_value,
    is_secret_config_key,
    mask_node_config_secrets,
    merge_masked_secrets,
)
import math
import uuid
import re
import logging
import pandas as pd
from datetime import datetime, timezone, timedelta
from sqlalchemy import func, or_
from sqlalchemy.orm import load_only
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.future import select

logger = logging.getLogger(__name__)

from backend.app.infrastructure.database.session import get_db, AsyncSessionLocal
from backend.app.engine.dag.graph import WorkflowGraph
from backend.app.engine.execution.executor import DAGExecutor, WorkflowExecutionResult
from backend.app.engine.execution.job_manager import job_manager, DuplicateRunError
from backend.app.workflows.models import Workflow, WorkflowExecution, WorkflowVersion
from backend.app.workflows.schemas import (
    WorkflowCreate,
    WorkflowUpdate,
    WorkflowResponse,
    WorkflowListItemResponse,
    WorkflowListPaginatedResponse,
    WorkflowStatusFilter,
    WorkflowExecutionSummaryResponse,
    WorkflowExecutionDetailResponse,
    WorkflowCompareResponse,
    AssociatedDatasetItem,
    WorkflowInferSchemaRequest,
    WorkflowInferSchemaResponse,
    SubWorkflowSchemaRequest,
    SubWorkflowSchemaResponse,
    SubWorkflowInputColumns,
    NodeColumnInfo,
    NodeTestStepRequest,
    NodeTestStepResponse,
    SessionClearResponse,
    WorkflowExportPayload,
    WorkflowImportRequest,
    WorkflowExportMetadata,
    WorkflowPipelinePayload,
    WorkflowDatasetRequirement
)
from backend.app.engine.inference import (
    PipelineInferencer,
    PredictionRequest,
    PredictionResponse,
    InferenceSchemaResponse,
    FeatureSchemaItem,
    NativeCadenceDatasetRequest,
    NativeCadenceDatasetResponse,
    CombinedDatasetRequest,
    CombinedDatasetResponse
)
from backend.app.core.security import get_current_user, require_role, require_permission, require_export_access, resolve_session, TokenData
from backend.app.core.tenant_context import (
    get_current_tenant_id,
    tenant_cache_dir,
    set_current_tenant_id,
    set_current_user_id,
    set_current_workflow_id,
    set_current_execution_id,
    get_current_session_id,
)

from backend.app.datasets.models import Dataset
from backend.app.workflows.endpoint_router import endpoint_router  # noqa: F401

# Tenant isolation: every route needs a valid Bearer token (router-level dependency),
# and the caller's tenant (from the token) is applied automatically to every
# Workflow / WorkflowExecution / Dataset query by the DB tenant guard
# (infrastructure/database/tenant_guard.py). Another tenant's workflow therefore
# behaves exactly like a non-existent one (404). Jobs, live models and temp
# caches are separated per tenant as well.
async def _bind_tenant_context(user: TokenData = Depends(get_current_user)) -> TokenData:
    """Keep ContextVar tenant/user aligned with the resolved caller (including test overrides)."""
    set_current_tenant_id(getattr(user, "tenant_id", None))
    set_current_user_id(getattr(user, "sub", None))
    return user


router = APIRouter(
    prefix="/workflows",
    tags=["Workflows & DAG Execution"],
    dependencies=[Depends(_bind_tenant_context)],
)

# WebSocket routes live on their own router: the HTTP login dependency above (HTTPBearer) cannot run
# on a WebSocket, so the socket endpoint authenticates itself from its first message instead.
ws_router = APIRouter(prefix="/workflows", tags=["Workflows & DAG Execution"])


def _require_resumable(resume_from: Optional[str]) -> None:
    """404 unless the caller's tenant has saved state for that earlier execution."""
    if not resume_from:
        return
    from backend.app.engine.execution.run_state import resume_info
    if resume_info(resume_from) is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                f"Nothing to resume for execution '{resume_from}': it succeeded, its saved state "
                "expired (72h), or it doesn't exist. Run the workflow normally instead."
            ),
        )


_RESUME_QUERY_DESC = (
    "ID of an earlier FAILED execution (or async job). Nodes that succeeded there and were not "
    "changed are not run again - their saved results are reused - and execution continues from "
    "the failed node. Changing a node re-runs it and everything after it."
)


async def _unused_id(db: AsyncSession, model, wanted_id: Optional[str]) -> str:
    """
    Returns wanted_id if no row of `model` (in ANY tenant) uses it, otherwise a
    fresh UUID. IDs can come from the client, so a new workflow/execution must
    never collide with - or reveal - another tenant's record.
    """
    if wanted_id:
        taken = await db.execute(
            select(model.id).where(model.id == str(wanted_id)).execution_options(skip_tenant_filter=True)
        )
        if taken.first() is None:
            return str(wanted_id)
    return str(uuid.uuid4())


async def resolve_workflow_dataset(
    db: AsyncSession,
    dataset_id: Optional[str] = None,
    dataset_name: Optional[str] = None,
    nodes: Optional[List[Dict[str, Any]]] = None,
    node_configs: Optional[Dict[str, Any]] = None
) -> tuple[Optional[str], Optional[str]]:
    """
    Intelligently discovers and links the active dataset ID and dataset name
    for a workflow by checking the payload, CSV loader nodes, and saved configs.
    """
    resolved_id = dataset_id
    resolved_name = dataset_name

    if not resolved_id and nodes:
        for n in nodes:
            cfg = n.get("config", {})
            if n.get("recipe_id") == "csv_loader" or "dataset_id" in cfg:
                if cfg.get("dataset_id"):
                    resolved_id = str(cfg["dataset_id"])
                    break

    if not resolved_id and node_configs:
        for nid, n_cfg in node_configs.items():
            cfg = n_cfg.get("config", {}) if isinstance(n_cfg, dict) else {}
            if cfg.get("dataset_id"):
                resolved_id = str(cfg["dataset_id"])
                break

    if resolved_id and not resolved_name:
        try:
            ds_res = await db.execute(select(Dataset).where(Dataset.id == resolved_id))
            ds = ds_res.scalar_one_or_none()
            if ds:
                resolved_name = ds.name
        except Exception:
            pass

    return resolved_id, resolved_name



SENSITIVE_KEY_SUBSTRINGS = (
    "password", "secret", "api_key", "apikey", "access_token",
    "refresh_token", "private_key", "credential_id", "auth_token",
    "bearer_token", "service_account_key"
)

VAULTED_SENSITIVE_KEYS = (
    "password", "smtp_password", "sasl_password", "secret", "client_secret",
    "secret_key", "api_key", "apikey", "access_token", "refresh_token",
    "private_key", "auth_token", "bearer_token", "service_account_key"
)


def _stored_config_maps(wf: Optional[Any]) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """A saved workflow's configs by node id: (node_configs, configs kept on the nodes, recipe ids)."""
    configs = (getattr(wf, "node_configs", None) or {}) if wf is not None else {}
    if not isinstance(configs, dict):
        configs = {}
    node_cfgs: Dict[str, Any] = {}
    recipes: Dict[str, Any] = {}
    for en in ((getattr(wf, "nodes", None) or []) if wf is not None else []):
        if not isinstance(en, dict):
            continue
        nid = en.get("id")
        recipes[nid] = en.get("recipe_id") or (en.get("data") or {}).get("recipe_id")
        if isinstance(en.get("data"), dict) and isinstance(en["data"].get("config"), dict):
            node_cfgs[nid] = en["data"]["config"]
        elif isinstance(en.get("config"), dict):
            node_cfgs[nid] = en["config"]
    return configs, node_cfgs, recipes


def restore_stored_secrets(cfg: Dict[str, Any], old_cfg: Any) -> Dict[str, Any]:
    """
    Puts the stored (encrypted) secret back wherever the incoming config shows it masked
    ('••••••••'), empty, or leaves it out. The browser only ever sees masks, so whatever it
    sends back for a secret is never the real value. Uses the same rule as encryption and
    masking (is_secret_config_key), so every secret that was encrypted can come back.
    """
    if not isinstance(old_cfg, dict) or not old_cfg:
        return dict(cfg or {})
    merged = merge_masked_secrets(dict(cfg or {}), old_cfg)    # nested masks
    for k, old_v in old_cfg.items():
        if not is_secret_config_key(k) or not isinstance(old_v, str) or not old_v.strip() or is_masked_value(old_v):
            continue
        cur = merged.get(k)
        if cur is None or is_masked_value(cur) or (isinstance(cur, str) and not cur.strip()):
            merged[k] = old_v
    return merged


def restore_run_secrets(workflow: Any, saved_wf: Optional[Any]) -> int:
    """
    Before a run: fills masked or missing secrets in the graph from the saved workflow, so a
    workflow opened in the browser (secrets shown as '••••••••') runs with its real credentials.
    Nodes linked to a vaulted credential (credential_id) are left to preload_workflow_credentials.
    Returns how many nodes were changed.
    """
    if saved_wf is None or workflow is None:
        return 0
    configs, node_cfgs, recipes = _stored_config_maps(saved_wf)
    changed = 0
    for node in getattr(workflow, "nodes", None) or []:
        cfg = node.config or {}
        if cfg.get("credential_id"):
            continue
        saved_recipe = recipes.get(node.id)
        if saved_recipe and node.recipe_id and saved_recipe != node.recipe_id:
            continue    # a different step now uses this id; its secrets don't belong here
        old = {**(configs.get(node.id) or {}), **(node_cfgs.get(node.id) or {})}
        restored = restore_stored_secrets(cfg, old)
        if restored != cfg:
            node.config = restored
            changed += 1
    return changed


async def _load_saved_workflow(db: AsyncSession, workflow_id: Optional[Any]) -> Optional[Workflow]:
    """The saved workflow with this id for the current tenant (tenant guard), or None."""
    if not workflow_id:
        return None
    try:
        res = await db.execute(select(Workflow).where(Workflow.id == str(workflow_id)))
        return res.scalar_one_or_none()
    except Exception as e:
        logger.warning(f"Could not load workflow {workflow_id} to restore its secrets: {e}")
        return None


async def _find_workflow_id_by_name(db: AsyncSession, name: Optional[str]) -> Optional[str]:
    """
    The saved workflow a run belongs to, by its name. Runs are often named '<name> (Run #3)',
    so the name without that label is tried too.
    """
    if not name or name in ("Untitled Pipeline", "Workflow Pipeline"):
        return None
    candidates = [name]
    cleaned = clean_workbook_name(name)
    if cleaned and cleaned != name:
        candidates.append(cleaned)
    for candidate in candidates:
        try:
            res = await db.execute(
                select(Workflow.id).where(Workflow.name == candidate, Workflow.is_active == True)
                .order_by(Workflow.updated_at.desc())
            )
            found = res.scalars().first()
        except Exception:
            found = None
        if found:
            return found
    return None


def sanitize_vaulted_node_configs(
    nodes: Optional[List[Dict[str, Any]]],
    node_configs: Optional[Dict[str, Any]],
    existing_wf: Optional[Any] = None
) -> Tuple[Optional[List[Dict[str, Any]]], Optional[Dict[str, Any]]]:
    """
    Secures node configurations for database storage:
    1. If a node is linked to a vaulted credential (has credential_id): strips raw secrets so they aren't duplicated.
    2. If a node has inline credentials (e.g. smtp_password, password): automatically encrypts them with MultiFernet so
       no plaintext credentials are ever stored in the workflows or executions database tables.
    3. If incoming value is masked ('********' or '••••••••'), preserves the existing encrypted secret from existing_wf.
    """
    clean_configs = dict(node_configs) if isinstance(node_configs, dict) else None
    clean_nodes = list(nodes) if isinstance(nodes, list) else None

    existing_configs, existing_node_cfgs, _ = _stored_config_maps(existing_wf)

    def _restore_masked(nid: Any, cfg: Dict[str, Any], prefer_node: bool = False) -> Dict[str, Any]:
        """Swap masked or missing secrets for the stored ciphertext."""
        if prefer_node:
            old_cfg = existing_node_cfgs.get(nid) or existing_configs.get(nid) or {}
        else:
            old_cfg = existing_configs.get(nid) or existing_node_cfgs.get(nid) or {}
        return restore_stored_secrets(cfg, old_cfg)

    # Check each node_config
    if clean_configs:
        for nid, cfg in list(clean_configs.items()):
            if isinstance(cfg, dict):
                if cfg.get("credential_id"):
                    scrubbed = {}
                    for k, v in cfg.items():
                        k_lower = str(k).lower().strip()
                        if any(s in k_lower for s in VAULTED_SENSITIVE_KEYS):
                            continue
                        scrubbed[k] = v
                    clean_configs[nid] = scrubbed
                else:
                    clean_configs[nid] = encrypt_node_config_secrets(_restore_masked(nid, cfg))

    # Check each node in nodes list
    if clean_nodes:
        sanitized_nodes = []
        for n in clean_nodes:
            if isinstance(n, dict):
                n_copy = dict(n)
                nid = n_copy.get("id")
                data = n_copy.get("data")
                if isinstance(data, dict):
                    data_copy = dict(data)
                    cfg = data_copy.get("config")
                    if isinstance(cfg, dict):
                        if cfg.get("credential_id"):
                            scrubbed_cfg = {}
                            for k, v in cfg.items():
                                k_lower = str(k).lower().strip()
                                if any(s in k_lower for s in VAULTED_SENSITIVE_KEYS):
                                    continue
                                scrubbed_cfg[k] = v
                            data_copy["config"] = scrubbed_cfg
                        else:
                            if clean_configs and nid in clean_configs:
                                data_copy["config"] = dict(clean_configs[nid])
                            else:
                                data_copy["config"] = encrypt_node_config_secrets(_restore_masked(nid, cfg))
                        n_copy["data"] = data_copy
                flat_cfg = n_copy.get("config")      # nodes saved as {"id", "recipe_id", "config"}
                if isinstance(flat_cfg, dict):
                    if flat_cfg.get("credential_id"):
                        n_copy["config"] = {k: v for k, v in flat_cfg.items()
                                            if not any(s in str(k).lower() for s in VAULTED_SENSITIVE_KEYS)}
                    else:
                        n_copy["config"] = encrypt_node_config_secrets(
                            _restore_masked(nid, flat_cfg, prefer_node=True))
                sanitized_nodes.append(n_copy)
            else:
                sanitized_nodes.append(n)
        clean_nodes = sanitized_nodes

    return clean_nodes, clean_configs


def mask_workflow_configs_for_frontend(
    nodes: Optional[List[Dict[str, Any]]],
    node_configs: Optional[Dict[str, Any]]
) -> Tuple[Optional[List[Dict[str, Any]]], Optional[Dict[str, Any]]]:
    """
    Replaces encrypted credentials in node configurations with '••••••••' before returning
    them to the frontend: nested settings too, and node configs at node["data"]["config"]
    and node["config"]. On save, sanitize_vaulted_node_configs puts the stored values back.
    """
    masked_configs = None
    if isinstance(node_configs, dict):
        masked_configs = {nid: mask_node_config_secrets(cfg) if isinstance(cfg, dict) else cfg
                          for nid, cfg in node_configs.items()}

    masked_nodes = None
    if isinstance(nodes, list):
        masked_nodes = []
        for n in nodes:
            if isinstance(n, dict):
                n = dict(n)
                if isinstance(n.get("config"), dict):
                    n["config"] = mask_node_config_secrets(n["config"])
                data = n.get("data")
                if isinstance(data, dict) and isinstance(data.get("config"), dict):
                    n["data"] = {**data, "config": mask_node_config_secrets(data["config"])}
            masked_nodes.append(n)

    return masked_nodes, masked_configs


_LAYOUT_X0, _LAYOUT_Y0, _LAYOUT_DX, _LAYOUT_DY = 100, 150, 300, 160


def _default_positions(node_ids: List[Any], edges: Optional[List[Any]]) -> Dict[Any, Dict[str, float]]:
    """
    Left-to-right layout for nodes saved without a position: each step one column right of the
    steps feeding it, steps in the same column stacked. Loops (agent hubs) can't push a step
    further right than the number of steps.
    """
    ids = [i for i in node_ids if i is not None]
    known = set(ids)
    parents: Dict[Any, List[Any]] = {i: [] for i in ids}
    for e in edges or []:
        src = e.get("source") if isinstance(e, dict) else getattr(e, "source", None)
        tgt = e.get("target") if isinstance(e, dict) else getattr(e, "target", None)
        if src in known and tgt in known and src != tgt:
            parents[tgt].append(src)
    depth = {i: 0 for i in ids}
    for _ in range(len(ids)):                 # bounded relaxation: terminates even with cycles
        changed = False
        for i in ids:
            d = max((depth[p] + 1 for p in parents[i]), default=0)
            d = min(d, len(ids) - 1)
            if d > depth[i]:
                depth[i], changed = d, True
        if not changed:
            break
    rows: Dict[int, int] = {}
    out: Dict[Any, Dict[str, float]] = {}
    for i in ids:
        col = depth[i]
        row = rows.get(col, 0)
        rows[col] = row + 1
        out[i] = {"x": _LAYOUT_X0 + col * _LAYOUT_DX, "y": _LAYOUT_Y0 + row * _LAYOUT_DY}
    return out


def _recipe_category(recipe_id: Optional[str]) -> Optional[str]:
    if not recipe_id:
        return None
    try:
        from backend.app.recipes.base.registry import recipe_registry
        return recipe_registry.get_metadata(str(recipe_id)).category
    except Exception:
        return None


def shape_nodes_for_frontend(
    nodes: Optional[List[Dict[str, Any]]],
    node_configs: Optional[Dict[str, Any]],
    edges: Optional[List[Any]] = None,
    saved_nodes: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Nodes as the canvas expects them in GET /workflows/{id}:
    - every node has 'category' and 'position' ({x, y}). Runs saved by the Telegram trigger or the
      scheduler store neither: they come from the node itself, else the saved workflow's node with
      the same id, else the recipe catalog (category) / a left-to-right layout (position);
    - settings live only in node_configs: a node's own 'config' (and data.config) is moved there
      (node_configs wins on a clash) and removed from the node.
    Call after masking, so only masked settings are moved.
    """
    configs: Dict[str, Any] = dict(node_configs) if isinstance(node_configs, dict) else {}
    saved_by_id = {n.get("id"): n for n in (saved_nodes or []) if isinstance(n, dict)}
    node_list = [n for n in (nodes or []) if isinstance(n, dict)]
    missing_pos = [n.get("id") for n in node_list
                   if not isinstance(n.get("position"), dict)
                   and not isinstance((saved_by_id.get(n.get("id")) or {}).get("position"), dict)]
    layout = _default_positions(missing_pos, edges) if missing_pos else {}

    shaped: List[Dict[str, Any]] = []
    for n in node_list:
        nid = n.get("id")
        saved = saved_by_id.get(nid) or {}
        out = dict(n)
        own_cfg: Dict[str, Any] = {}
        if isinstance(out.get("config"), dict):
            own_cfg.update(out["config"])
        out.pop("config", None)
        if isinstance(out.get("data"), dict) and "config" in out["data"]:
            data = dict(out["data"])
            if isinstance(data.get("config"), dict):
                own_cfg = {**data["config"], **own_cfg}
            data.pop("config", None)
            out["data"] = data
        if nid is not None and (own_cfg or nid not in configs):
            listed = configs.get(nid) if isinstance(configs.get(nid), dict) else {}
            configs[nid] = {**own_cfg, **listed}

        recipe_id = out.get("recipe_id") or saved.get("recipe_id")
        out["category"] = out.get("category") or saved.get("category") or _recipe_category(recipe_id)
        pos = out.get("position") if isinstance(out.get("position"), dict) else saved.get("position")
        out["position"] = dict(pos) if isinstance(pos, dict) else layout.get(nid, {"x": _LAYOUT_X0, "y": _LAYOUT_Y0})
        shaped.append(out)
    return shaped, configs


def sanitize_node_configs_credentials(obj: Any) -> Any:
    """
    Recursively redacts passwords, tokens, API keys and credentials in node configurations
    so exported workflows can be safely shared across environments without secret leakage.
    """
    if isinstance(obj, dict):
        sanitized = {}
        for k, v in obj.items():
            k_lower = str(k).lower().strip()
            if k_lower == "token" or any(s in k_lower for s in SENSITIVE_KEY_SUBSTRINGS):
                sanitized[k] = ""
            elif isinstance(v, (dict, list)):
                sanitized[k] = sanitize_node_configs_credentials(v)
            else:
                sanitized[k] = v
        return sanitized
    elif isinstance(obj, list):
        return [sanitize_node_configs_credentials(item) for item in obj]
    return obj


async def resolve_all_workflow_datasets(
    db: AsyncSession,
    primary_dataset_id: Optional[str] = None,
    primary_dataset_name: Optional[str] = None,
    nodes: Optional[List[Dict[str, Any]]] = None,
    node_configs: Optional[Dict[str, Any]] = None,
    edges: Optional[List[Dict[str, Any]]] = None,
    dataset_name_cache: Optional[Dict[str, str]] = None,
) -> List[Dict[str, Any]]:
    """
    Intelligently inspects the visual workflow DAG to discover all loaded datasets,
    mapping their identities, names, canvas loader nodes, and roles (e.g. 'Primary (Left)', 'Secondary (Right)').
    """
    nodes = nodes or []
    node_configs = node_configs or {}
    edges = edges or []

    # 1. Identify dataset_join nodes
    join_node_ids = set()
    for n in nodes:
        nid = n.get("id")
        rec = n.get("recipe_id")
        if not rec and nid in node_configs and isinstance(node_configs[nid], dict):
            rec = node_configs[nid].get("recipe_id")
        if rec == "dataset_join":
            join_node_ids.add(nid)
    for nid, n_dict in node_configs.items():
        if isinstance(n_dict, dict) and n_dict.get("recipe_id") == "dataset_join":
            join_node_ids.add(nid)

    has_join_node = len(join_node_ids) > 0

    # 2. Build graph connectivity for handle inspection
    incoming_to_node: Dict[str, List[Dict[str, Any]]] = {}
    outgoing_from_node: Dict[str, List[Dict[str, Any]]] = {}
    for e in edges:
        s = e.get("source")
        t = e.get("target")
        if s and t:
            outgoing_from_node.setdefault(s, []).append(e)
            incoming_to_node.setdefault(t, []).append(e)

    def find_join_handle_for_source(start_node_id: str) -> Optional[str]:
        visited = set()
        queue = [start_node_id]
        while queue:
            curr = queue.pop(0)
            if curr in visited:
                continue
            visited.add(curr)
            for out_edge in outgoing_from_node.get(curr, []):
                tgt = out_edge.get("target")
                if tgt in join_node_ids:
                    h = out_edge.get("target_handle") or out_edge.get("targetHandle")
                    if h:
                        return str(h).lower()
                    inc = incoming_to_node.get(tgt, [])
                    if inc and inc[0].get("source") == curr:
                        return "left"
                    elif len(inc) > 1 and inc[1].get("source") == curr:
                        return "right"
                    return "left"
                elif tgt and tgt not in visited:
                    queue.append(tgt)
        return None

    # 3. Discover loader candidates
    all_loader_candidates = []
    for n in nodes:
        nid = n.get("id")
        cfg = n.get("config", {}) if isinstance(n.get("config"), dict) else {}
        if not cfg and nid in node_configs and isinstance(node_configs[nid], dict):
            cfg = node_configs[nid].get("config", {})
        rec = n.get("recipe_id") or (node_configs.get(nid, {}).get("recipe_id") if isinstance(node_configs.get(nid), dict) else None)
        ds_id = cfg.get("dataset_id")
        if ds_id or rec in ("csv_loader", "data_ingestion", "dataset_loader"):
            all_loader_candidates.append({
                "node_id": nid,
                "dataset_id": str(ds_id) if ds_id else None,
                "dataset_name": cfg.get("dataset_name") or cfg.get("filename") or cfg.get("name"),
            })

    for nid, n_dict in node_configs.items():
        if not any(c["node_id"] == nid for c in all_loader_candidates) and isinstance(n_dict, dict):
            cfg = n_dict.get("config", {}) if isinstance(n_dict.get("config"), dict) else {}
            ds_id = cfg.get("dataset_id")
            rec = n_dict.get("recipe_id")
            if ds_id or rec in ("csv_loader", "data_ingestion", "dataset_loader"):
                all_loader_candidates.append({
                    "node_id": nid,
                    "dataset_id": str(ds_id) if ds_id else None,
                    "dataset_name": cfg.get("dataset_name") or cfg.get("filename") or cfg.get("name"),
                })

    discovered_datasets: List[Dict[str, Any]] = []
    seen_ds_ids = set()
    missing_name_ids = set()

    for cand in all_loader_candidates:
        ds_id = cand["dataset_id"]
        if not ds_id:
            if primary_dataset_id and primary_dataset_id not in seen_ds_ids:
                ds_id = primary_dataset_id
            else:
                continue

        if ds_id in seen_ds_ids:
            continue
        seen_ds_ids.add(ds_id)

        handle = find_join_handle_for_source(cand["node_id"]) if cand["node_id"] else None
        is_first = (len(discovered_datasets) == 0)
        is_primary = (ds_id == primary_dataset_id) or is_first

        if has_join_node:
            if handle == "right":
                role = "Secondary (Right)"
            elif handle == "left":
                role = "Primary (Left)"
            elif is_primary:
                role = "Primary (Left)"
            else:
                role = "Secondary (Right)"
        else:
            role = "Primary" if is_primary else "Secondary"

        ds_name = cand["dataset_name"]
        if not ds_name and ds_id == primary_dataset_id:
            ds_name = primary_dataset_name
        if not ds_name or ds_name == ds_id:
            missing_name_ids.add(ds_id)

        discovered_datasets.append({
            "id": ds_id,
            "name": ds_name or ds_id,
            "role": role,
            "node_id": cand["node_id"]
        })

    # If primary_dataset_id not found among loaders, insert it as primary
    if primary_dataset_id and primary_dataset_id not in seen_ds_ids:
        role = "Primary (Left)" if has_join_node else "Primary"
        if not primary_dataset_name:
            missing_name_ids.add(primary_dataset_id)
        discovered_datasets.insert(0, {
            "id": primary_dataset_id,
            "name": primary_dataset_name or primary_dataset_id,
            "role": role,
            "node_id": None
        })
        seen_ds_ids.add(primary_dataset_id)

    # Batch resolve any missing names from cache or DB
    if missing_name_ids:
        name_map = dict(dataset_name_cache or {})
        need_query = [i for i in missing_name_ids if i not in name_map]
        if need_query:
            try:
                ds_stmt = select(Dataset).where(Dataset.id.in_(list(need_query)))
                ds_rows = await db.execute(ds_stmt)
                for d in ds_rows.scalars().all():
                    name_map[d.id] = d.name
            except Exception:
                pass
        for item in discovered_datasets:
            if item["id"] in name_map and (item["name"] == item["id"] or not item["name"]):
                item["name"] = name_map[item["id"]]

    # Order Primary first
    discovered_datasets.sort(key=lambda d: 0 if "Primary" in d.get("role", "") else 1)
    return discovered_datasets


async def resolve_or_normalize_last_execution(
    db: AsyncSession,
    last_execution: Optional[Dict[str, Any]] = None,
    execution_id: Optional[str] = None,
    existing_wf: Optional[Workflow] = None,
    dataset_id: Optional[str] = None,
    workflow_id: Optional[str] = None
) -> Optional[Dict[str, Any]]:
    """
    Ensures that last_execution is correctly populated and normalized.
    Prioritizes fresh execution runs from job_manager, validates incoming payload,
    or preserves existing execution data across saves.
    """
    wf_target_id = workflow_id or (existing_wf.id if existing_wf else None)

    # 1. Check if a newer in-memory execution exists for this workflow in job_manager
    if wf_target_id:
        recent_job = job_manager.get_latest_execution_for_workflow(wf_target_id)
        if recent_job and (recent_job.get("results") or recent_job.get("result")):
            existing_exec_id = None
            if existing_wf and isinstance(existing_wf.last_execution, dict):
                existing_exec_id = existing_wf.last_execution.get("execution_id")

            payload_exec_id = None
            if last_execution and isinstance(last_execution, dict):
                payload_exec_id = last_execution.get("execution_id")

            # If recent_job is newer than what was stored, or matches payload, use recent_job
            if (
                recent_job.get("job_id") != existing_exec_id
                and (not payload_exec_id or payload_exec_id == existing_exec_id or payload_exec_id == recent_job.get("job_id"))
            ):
                res = recent_job.get("results") or recent_job.get("result")
                norm_job = {
                    "execution_id": recent_job.get("job_id"),
                    "status": recent_job.get("status", "SUCCESS"),
                    "total_duration_ms": recent_job.get("duration_ms", 0.0),
                    "final_metrics": res.get("final_metrics") if isinstance(res, dict) else getattr(res, "final_metrics", None),
                    "node_results": res.get("node_results") if isinstance(res, dict) else getattr(res, "node_results", []),
                    "execution_logs": recent_job.get("logs", []),
                    "logs": recent_job.get("logs", []),
                    "step_snapshots": res.get("step_snapshots", {}) if isinstance(res, dict) else getattr(res, "step_snapshots", {}),
                    "anomaly_summary": res.get("anomaly_summary") if isinstance(res, dict) else getattr(res, "anomaly_summary", None),
                    "forecasting_summary": res.get("forecasting_summary") if isinstance(res, dict) else getattr(res, "forecasting_summary", None),
                    "governance_summary": res.get("governance_summary") if isinstance(res, dict) else getattr(res, "governance_summary", None),
                    "inference_schema": res.get("inference_schema") if isinstance(res, dict) else getattr(res, "inference_schema", None),
                }
                return jsonable_encoder(norm_job)

    # 2. Normalize provided dictionary if it contains execution content
    if last_execution and isinstance(last_execution, dict):
        has_content = any(k in last_execution for k in [
            "execution_id", "status", "final_metrics", "node_results", "reports", "metrics", "logs", "execution_logs"
        ])
        if has_content:
            norm_exec = dict(last_execution)
            if "logs" in norm_exec and "execution_logs" not in norm_exec:
                norm_exec["execution_logs"] = norm_exec["logs"]
            if "execution_logs" in norm_exec and "logs" not in norm_exec:
                norm_exec["logs"] = norm_exec["execution_logs"]
            return jsonable_encoder(norm_exec)

    target_exec_id = execution_id
    if not target_exec_id and isinstance(last_execution, dict):
        target_exec_id = last_execution.get("execution_id") or last_execution.get("id")

    # If target_exec_id was not passed by client, check if job_manager has a fresh execution for this workflow!
    if not target_exec_id and workflow_id:
        latest_job = job_manager.get_latest_execution_for_workflow(str(workflow_id))
        if latest_job and latest_job.get("job_id"):
            target_exec_id = latest_job.get("job_id")

    # Check recent in-memory jobs if still not found
    if not target_exec_id and workflow_id:
        for job in job_manager.list_jobs(limit=10):
            j_wfid = job.get("workflow_id")
            if j_wfid and str(j_wfid) == str(workflow_id):
                target_exec_id = job.get("job_id")
                break

    # 3. Look up by execution_id if provided or auto-adopted from job_manager
    if target_exec_id:
        # Check running/recent jobs
        job = job_manager.get_job(target_exec_id)
        if job and (job.get("results") or job.get("result")):
            res = job.get("results") or job.get("result")
            norm_job = {
                "execution_id": target_exec_id,
                "status": job.get("status", "SUCCESS"),
                "total_duration_ms": job.get("duration_ms", 0.0),
                "final_metrics": res.get("final_metrics") if isinstance(res, dict) else getattr(res, "final_metrics", None),
                "node_results": res.get("node_results") if isinstance(res, dict) else getattr(res, "node_results", []),
                "execution_logs": job.get("logs", []),
                "logs": job.get("logs", []),
                "step_snapshots": res.get("step_snapshots", {}) if isinstance(res, dict) else getattr(res, "step_snapshots", {}),
                "anomaly_summary": res.get("anomaly_summary") if isinstance(res, dict) else getattr(res, "anomaly_summary", None),
                "forecasting_summary": res.get("forecasting_summary") if isinstance(res, dict) else getattr(res, "forecasting_summary", None),
                "governance_summary": res.get("governance_summary") if isinstance(res, dict) else getattr(res, "governance_summary", None),
                "inference_schema": res.get("inference_schema") if isinstance(res, dict) else getattr(res, "inference_schema", None),
            }
            return jsonable_encoder(norm_job)

        # Check existing workflows in DB
        wf_q = select(Workflow).where(Workflow.last_execution.is_not(None)).order_by(Workflow.updated_at.desc()).limit(20)
        wf_res = await db.execute(wf_q)
        for cand in wf_res.scalars().all():
            cand_exec = cand.last_execution
            if isinstance(cand_exec, dict) and cand_exec.get("execution_id") == target_exec_id:
                return jsonable_encoder(cand_exec)

    # 4. If updating an existing workflow, preserve existing last_execution
    if existing_wf and existing_wf.last_execution:
        return existing_wf.last_execution

    # 5. Auto-adoption: Find recent auto-saved execution run (within last 30 minutes)
    try:
        cutoff = datetime.now(timezone.utc) - timedelta(minutes=30)
        auto_q = select(Workflow).where(
            Workflow.last_execution.is_not(None),
            Workflow.name.ilike("Auto-Saved Pipeline%"),
            Workflow.updated_at >= cutoff
        ).order_by(Workflow.updated_at.desc()).limit(5)
        auto_res = await db.execute(auto_q)
        candidates = auto_res.scalars().all()
        for cand in candidates:
            # Match by dataset_id if present, or take the latest auto-saved run
            if dataset_id and cand.dataset_id and cand.dataset_id == dataset_id:
                adopted = cand.last_execution
                cand.is_active = False
                cand.deleted_at = datetime.now(timezone.utc)
                return jsonable_encoder(adopted)
            elif not dataset_id:
                adopted = cand.last_execution
                cand.is_active = False
                cand.deleted_at = datetime.now(timezone.utc)
                return jsonable_encoder(adopted)
    except Exception:
        pass

    return None


BULKY_METRIC_KEYS = {
    "trajectory",
    "actual_vs_predicted_time_series",
    "confusion_matrix",
    "classification_report",
    "predictions",
    "predictions_sample",
    "probabilities",
    "residuals",
    "raw_residuals",
    "data_drift_report",
    "step_snapshots",
    "node_results",
    "reports",
    "logs",
    "execution_logs",
    "sample_payload",
    "forecast_df",
    "dataframe",
}


GENERIC_WORKBOOK_NAMES = {
    "untitled pipeline",
    "untitled workbook",
    "my ml pipeline workbook",
    "auto-saved pipeline",
    "ai recommended pipeline",
    "ai auto-architect pipeline",
    "saved workflow",
    "new pipeline",
}


def extract_workflow_id_from_context(
    request: Optional[Request] = None,
    explicit_id: Optional[str] = None
) -> Optional[str]:
    """
    Extracts workflow/workbook ID from explicit parameter, custom headers,
    query parameters, or browser Referer URL (e.g. /workflows/{uuid}).
    """
    if explicit_id and str(explicit_id).strip():
        return str(explicit_id).strip()
    if not request:
        return None
    header_id = request.headers.get("x-workflow-id") or request.headers.get("x-pipeline-id")
    if header_id and str(header_id).strip():
        return str(header_id).strip()
    query_id = request.query_params.get("workflow_id") or request.query_params.get("id")
    if query_id and str(query_id).strip():
        return str(query_id).strip()
    referer = request.headers.get("referer") or ""
    match = re.search(r'([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})', referer, re.IGNORECASE)
    if match:
        return match.group(1)
    return None


def is_generic_workbook_name(name: Optional[str]) -> bool:
    """Checks if a given pipeline name is a generic template/recommender placeholder."""
    if not name:
        return True
    s = str(name).strip().lower()
    if s in GENERIC_WORKBOOK_NAMES:
        return True
    if any(s.startswith(prefix) for prefix in ["ai recommended", "auto-saved pipeline", "untitled"]):
        return True
    return False


def clean_workbook_name(name: Optional[str]) -> str:
    """Strips repeated or trailing execution labels like '(Run #1)', '(Run #2)', or '(Version 1)' from pipeline names."""
    if not name:
        return ""
    cleaned = str(name).strip()
    while True:
        new_cleaned = re.sub(
            r"\s*\((?:Run\s*#\d+.*?|Version\s*\d+.*?)\)\s*$",
            "",
            cleaned,
            flags=re.IGNORECASE
        ).strip()
        if new_cleaned == cleaned:
            break
        cleaned = new_cleaned
    return cleaned


strip_run_label_from_name = clean_workbook_name


def normalize_history_status(status_str: Optional[str]) -> str:
    """Normalizes status strings to standard 'SUCCESS', 'FAILED', or 'UNRUN'."""
    if not status_str:
        return "UNRUN"
    s = str(status_str).strip().upper()
    if "FAIL" in s or "ERR" in s or "UNSUCCESS" in s:
        return "FAILED"
    if "SUCC" in s or "PASS" in s or "DONE" in s:
        return "SUCCESS"
    if "UNRUN" in s or "DRAFT" in s or "NEVER" in s:
        return "UNRUN"
    return s


def sanitize_summary_metrics(metrics: Any) -> Dict[str, Any]:
    """
    Sanitizes metrics dictionary for the lightweight history timeline summary.
    Excludes heavy reports/time-series/matrices and preserves compact scalar and list attributes.
    Keeps API responses shorter and prevents Swagger UI hanging.
    """
    if not isinstance(metrics, dict):
        return {}

    sanitized: Dict[str, Any] = {}
    for k, v in metrics.items():
        if k in BULKY_METRIC_KEYS:
            continue
        # Primitive scalars (int, float, bool, str)
        if isinstance(v, (int, float, bool, str)) or v is None:
            if isinstance(v, float):
                sanitized[k] = round(v, 4)
            else:
                sanitized[k] = v
        # Short primitive lists (e.g. encoded_columns: ["Date"], target_classes, feature names)
        elif isinstance(v, list):
            if len(v) <= 15 and all(isinstance(x, (int, float, bool, str)) for x in v):
                sanitized[k] = v
            elif len(v) > 15 and all(isinstance(x, (int, float, bool, str)) for x in v):
                # Keep first 15 items to prevent huge payload
                sanitized[k] = v[:15]
        # Small flat sub-dictionaries (e.g. { class_0: 0.9, class_1: 0.8 })
        elif isinstance(v, dict):
            if len(v) <= 6 and all(isinstance(sub_v, (int, float, bool, str)) for sub_v in v.values()):
                sanitized[k] = {
                    sub_k: (round(sub_v, 4) if isinstance(sub_v, float) else sub_v)
                    for sub_k, sub_v in v.items()
                }

    return sanitized


async def record_workflow_execution_history(
    db: AsyncSession,
    workflow_id: str,
    execution_id: str,
    status_str: str,
    total_duration_ms: float,
    nodes: List[Dict[str, Any]],
    edges: List[Dict[str, Any]],
    node_configs: Dict[str, Any],
    metrics: Optional[Dict[str, Any]] = None,
    reports: Optional[Dict[str, Any]] = None,
    step_snapshots: Optional[Dict[str, Any]] = None,
    logs: Optional[Any] = None,
    run_label: Optional[str] = None
) -> WorkflowExecution:
    """
    Persists an immutable historical execution snapshot linking the exact graph configuration
    (nodes, edges, node_configs) with its execution diagnostics (metrics, reports, step snapshots, logs).
    """
    # Check if this execution_id already exists to prevent duplicate entries
    existing = await db.execute(select(WorkflowExecution).where(WorkflowExecution.id == execution_id))
    ex_row = existing.scalar_one_or_none()
    if ex_row:
        return ex_row
    # Not ours: if another tenant already uses this ID, record under a fresh one.
    execution_id = await _unused_id(db, WorkflowExecution, execution_id)

    # Determine next auto-incrementing version number for this workflow
    max_ver_stmt = select(func.max(WorkflowExecution.version_number)).where(WorkflowExecution.workflow_id == workflow_id)
    max_ver_res = await db.execute(max_ver_stmt)
    current_max = max_ver_res.scalar() or 0

    # If no executions recorded yet, but workflow already had an earlier last_execution,
    # preserve that prior run as Version 1 so it isn't overwritten by the new run
    if current_max == 0:
        wf_chk = await db.execute(select(Workflow).where(Workflow.id == workflow_id))
        existing_wf_rec = wf_chk.scalar_one_or_none()
        if (
            existing_wf_rec
            and isinstance(existing_wf_rec.last_execution, dict)
            and existing_wf_rec.last_execution.get("execution_id")
            and existing_wf_rec.last_execution.get("execution_id") != execution_id
        ):
            prior_ex = existing_wf_rec.last_execution
            prior_nodes = prior_ex.get("snapshot_nodes") or prior_ex.get("nodes") or existing_wf_rec.nodes or []
            prior_edges = prior_ex.get("snapshot_edges") or prior_ex.get("edges") or existing_wf_rec.edges or []
            prior_configs = prior_ex.get("snapshot_node_configs") or prior_ex.get("node_configs") or existing_wf_rec.node_configs or {}
            prior_rec = WorkflowExecution(
                id=await _unused_id(db, WorkflowExecution, prior_ex.get("execution_id")),
                workflow_id=workflow_id,
                version_number=1,
                run_label="Run #1",
                status=normalize_history_status(prior_ex.get("status") or "SUCCESS"),
                total_duration_ms=round(float(prior_ex.get("total_duration_ms") or 0.0), 2),
                snapshot_nodes=jsonable_encoder(prior_nodes),
                snapshot_edges=jsonable_encoder(prior_edges),
                snapshot_node_configs=jsonable_encoder(prior_configs),
                metrics=jsonable_encoder(prior_ex.get("final_metrics") or prior_ex.get("metrics") or {}),
                reports=jsonable_encoder({
                    "anomaly_summary": prior_ex.get("anomaly_summary"),
                    "forecasting_summary": prior_ex.get("forecasting_summary"),
                    "governance_summary": prior_ex.get("governance_summary"),
                    "node_results": prior_ex.get("node_results"),
                    "inference_schema": prior_ex.get("inference_schema"),
                }),
                step_snapshots=jsonable_encoder(prior_ex.get("step_snapshots") or {}),
                logs=jsonable_encoder(prior_ex.get("execution_logs") or prior_ex.get("logs") or [])
            )
            db.add(prior_rec)
            await db.commit()
            current_max = 1

    next_ver = current_max + 1
    default_label = f"Run #{next_ver}"

    exec_record = WorkflowExecution(
        id=execution_id,
        workflow_id=workflow_id,
        version_number=next_ver,
        run_label=run_label or default_label,
        status=normalize_history_status(status_str or "SUCCESS"),
        total_duration_ms=round(float(total_duration_ms or 0.0), 2),
        snapshot_nodes=jsonable_encoder(nodes or []),
        snapshot_edges=jsonable_encoder(edges or []),
        snapshot_node_configs=jsonable_encoder(node_configs or {}),
        metrics=jsonable_encoder(metrics or {}),
        reports=jsonable_encoder(reports or {}),
        step_snapshots=jsonable_encoder(step_snapshots or {}),
        logs=jsonable_encoder(logs or [])
    )
    db.add(exec_record)
    await db.commit()
    await db.refresh(exec_record)

    # Auto-prune older versions if exceeding MAX_SAVED_VERSIONS (keep last 5 runs to prevent DB bloat)
    try:
        all_vers_stmt = (
            select(WorkflowExecution)
            .where(WorkflowExecution.workflow_id == workflow_id)
            .order_by(WorkflowExecution.version_number.desc())
        )
        all_vers_res = await db.execute(all_vers_stmt)
        all_vers = all_vers_res.scalars().all()
        MAX_SAVED_VERSIONS = 5
        if len(all_vers) > MAX_SAVED_VERSIONS:
            for old_ver in all_vers[MAX_SAVED_VERSIONS:]:
                await db.delete(old_ver)
            await db.commit()
    except Exception:
        pass

    return exec_record


# -------------------------------------------------------------
# WORKFLOW PERSISTENCE & WORKBOOK RETRIEVAL ENDPOINTS
# -------------------------------------------------------------

@router.post(
    "/",
    response_model=WorkflowResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_role("Tenant Admin", "Data Scientist", "ML Engineer"))]
)
async def save_workflow(
    payload: WorkflowCreate,
    request: Request,
    db: AsyncSession = Depends(get_db)
):
    """
    Save / create / upsert a pipeline workbook with exact node configs, parameters, layout, and edges.
    Seamlessly captures and persists execution reports (last_execution) across new and updated workbooks.
    """
    target_id = (
        payload.id
        or getattr(payload, "workflow_id", None)
        or getattr(payload, "pipeline_id", None)
    )
    exec_id_candidate = (
        payload.execution_id
        or getattr(payload, "executionId", None)
        or getattr(payload, "run_id", None)
        or getattr(payload, "job_id", None)
        or (
            payload.last_execution.get("execution_id")
            if isinstance(payload.last_execution, dict)
            else None
        )
    )
    if not target_id and exec_id_candidate:
        hist_q = select(WorkflowExecution).where(WorkflowExecution.id == exec_id_candidate)
        hist_res = await db.execute(hist_q)
        hist_row = hist_res.scalar_one_or_none()
        if hist_row and hist_row.workflow_id:
            target_id = hist_row.workflow_id

    # Fallback to referer / context header if target_id is omitted
    ctx_wf_id = extract_workflow_id_from_context(request)
    if not target_id and ctx_wf_id:
        target_id = ctx_wf_id

    wf = None
    if target_id:
        result = await db.execute(select(Workflow).where(Workflow.id == target_id))
        wf = result.scalar_one_or_none()
        # If payload.id was freshly generated on the frontend, but user was editing an existing workflow in browser
        if not wf and ctx_wf_id and ctx_wf_id != target_id:
            ctx_res = await db.execute(select(Workflow).where(Workflow.id == ctx_wf_id))
            ctx_wf = ctx_res.scalar_one_or_none()
            if ctx_wf:
                target_id = ctx_wf_id
                wf = ctx_wf
    else:
        target_id = str(uuid.uuid4())

    ds_id, ds_name = await resolve_workflow_dataset(
        db=db,
        dataset_id=payload.dataset_id,
        dataset_name=payload.dataset_name,
        nodes=payload.nodes,
        node_configs=payload.node_configs
    )

    resolved_last_exec = await resolve_or_normalize_last_execution(
        db=db,
        last_execution=payload.last_execution,
        execution_id=exec_id_candidate,
        existing_wf=wf,
        dataset_id=ds_id,
        workflow_id=target_id
    )

    clean_incoming_name = strip_run_label_from_name(payload.name) if payload.name else None
    clean_nodes, clean_node_configs = sanitize_vaulted_node_configs(payload.nodes, payload.node_configs, existing_wf=wf)

    if wf:
        # Update existing - protect custom name from being overwritten by generic recommender placeholders
        if clean_incoming_name and not (is_generic_workbook_name(clean_incoming_name) and not is_generic_workbook_name(wf.name)):
            wf.name = clean_incoming_name
        elif payload.name and not (is_generic_workbook_name(payload.name) and not is_generic_workbook_name(wf.name)):
            wf.name = payload.name
        if payload.description is not None:
            wf.description = payload.description
        if ds_id is not None:
            wf.dataset_id = ds_id
        if ds_name is not None:
            wf.dataset_name = ds_name
        if clean_nodes is not None:
            wf.nodes = clean_nodes
        if payload.edges is not None:
            wf.edges = payload.edges
        if clean_node_configs is not None:
            wf.node_configs = clean_node_configs
        if resolved_last_exec is not None:
            wf.last_execution = _keep_run_fingerprint(resolved_last_exec, wf.last_execution)
        wf.is_active = True
        wf.deleted_at = None
        wf.updated_at = datetime.now(timezone.utc)
    else:
        # Create new (never reuse an ID that exists in another tenant)
        target_id = await _unused_id(db, Workflow, target_id)
        wf = Workflow(
            id=target_id,
            name=clean_incoming_name or payload.name,
            description=payload.description,
            dataset_id=ds_id,
            dataset_name=ds_name,
            nodes=clean_nodes,
            edges=payload.edges,
            node_configs=clean_node_configs,
            last_execution=resolved_last_exec,
            is_active=True
        )
        db.add(wf)

    await db.commit()
    await db.refresh(wf)
    await _after_workflow_saved(db, wf)

    # Record immutable history version snapshot when workbook is explicitly saved with fresh unrecorded execution results
    if resolved_last_exec and isinstance(resolved_last_exec, dict):
        try:
            e_id = resolved_last_exec.get("execution_id")
            if e_id:
                existing_chk = await db.execute(
                    select(WorkflowExecution).where(WorkflowExecution.id == e_id)
                )
                if existing_chk.scalar_one_or_none():
                    e_id = None
            if e_id:
                await record_workflow_execution_history(
                    db=db,
                    workflow_id=wf.id,
                    execution_id=e_id,
                    status_str=resolved_last_exec.get("status", "SUCCESS"),
                    total_duration_ms=resolved_last_exec.get("total_duration_ms", 0.0),
                    nodes=wf.nodes or [],
                    edges=wf.edges or [],
                    node_configs=wf.node_configs or {},
                    metrics=resolved_last_exec.get("final_metrics") or resolved_last_exec.get("metrics"),
                    reports={
                        "anomaly_summary": resolved_last_exec.get("anomaly_summary"),
                        "forecasting_summary": resolved_last_exec.get("forecasting_summary"),
                        "governance_summary": resolved_last_exec.get("governance_summary"),
                        "node_results": resolved_last_exec.get("node_results"),
                        "inference_schema": resolved_last_exec.get("inference_schema"),
                    },
                    step_snapshots=resolved_last_exec.get("step_snapshots"),
                    logs=resolved_last_exec.get("execution_logs") or resolved_last_exec.get("logs"),
                    run_label=None
                )
        except Exception as e:
            logger.exception(f"Failed to record workflow execution history on save: {e}")

    await db.refresh(wf)
    wf.datasets = await resolve_all_workflow_datasets(
        db=db,
        primary_dataset_id=wf.dataset_id,
        primary_dataset_name=wf.dataset_name,
        nodes=wf.nodes or [],
        node_configs=wf.node_configs or {},
        edges=wf.edges or []
    )
    wf.workflow_id = wf.id
    wf.name = clean_workbook_name(wf.name) or wf.name
    db.expunge(wf)   # detach so the masked values below can never be flushed back to the DB
    wf.nodes, wf.node_configs = mask_workflow_configs_for_frontend(wf.nodes, wf.node_configs)
    return wf



async def _execute_workflow_import(
    db: AsyncSession,
    raw_payload: Dict[str, Any],
    name_override: Optional[str] = None,
    target_dataset_id: Optional[str] = None,
    generate_new_ids: bool = True,
    current_user: Optional[TokenData] = None
) -> Workflow:
    """
    Core validation and remapping engine to import a workflow from exported JSON.
    """
    # 1. Normalize payload structure (support raw export payload or wrapped import request)
    if "export_payload" in raw_payload and isinstance(raw_payload["export_payload"], dict):
        export_data = raw_payload["export_payload"]
        name_override = name_override or raw_payload.get("name")
        target_dataset_id = target_dataset_id or raw_payload.get("target_dataset_id")
        if "generate_new_ids" in raw_payload:
            generate_new_ids = bool(raw_payload["generate_new_ids"])
    else:
        export_data = raw_payload

    pipeline = export_data.get("pipeline")
    if not pipeline or not isinstance(pipeline, dict):
        if "nodes" in export_data:
            pipeline = {
                "nodes": export_data.get("nodes", []),
                "edges": export_data.get("edges", []),
                "node_configs": export_data.get("node_configs", {})
            }
        else:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid workflow export format: payload must contain 'pipeline' or 'nodes'."
            )

    metadata = export_data.get("metadata", {})
    raw_nodes = pipeline.get("nodes", []) or []
    raw_edges = pipeline.get("edges", []) or []
    raw_configs = pipeline.get("node_configs", {}) or {}

    nodes = [dict(n) for n in raw_nodes]
    edges = [dict(e) for e in raw_edges]
    node_configs = {str(k): dict(v) if isinstance(v, dict) else v for k, v in raw_configs.items()}

    # 2. Recipe verification against catalog
    from backend.app.recipes.base.registry import recipe_registry
    referenced_recipes = set()
    for n in nodes:
        r_id = n.get("recipe_id") or n.get("type")
        if r_id:
            referenced_recipes.add(r_id)
    for k, cfg in node_configs.items():
        if isinstance(cfg, dict):
            r_id = cfg.get("recipe_id")
            if r_id:
                referenced_recipes.add(r_id)

    unknown_recipes = [r for r in referenced_recipes if not recipe_registry.has(r)]
    if unknown_recipes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Cannot import workflow: references unknown or unsupported recipe(s): {', '.join(sorted(unknown_recipes))}"
        )

    # 3. Node and Edge ID Remapping to prevent collisions
    if generate_new_ids:
        id_map: Dict[str, str] = {}
        for n in nodes:
            old_id = str(n.get("id", ""))
            new_id = f"node_{uuid.uuid4().hex[:8]}"
            id_map[old_id] = new_id
            n["id"] = new_id

        for e in edges:
            e["id"] = f"edge_{uuid.uuid4().hex[:8]}"
            s = str(e.get("source", ""))
            t = str(e.get("target", ""))
            e["source"] = id_map.get(s, s)
            e["target"] = id_map.get(t, t)

        remapped_configs = {}
        for old_k, cfg in node_configs.items():
            mapped_k = id_map.get(str(old_k), str(old_k))
            remapped_configs[mapped_k] = cfg
        node_configs = remapped_configs

    # 4. Target dataset binding if specified
    mapped_ds_id = None
    mapped_ds_name = None
    if target_dataset_id:
        ds_res = await db.execute(select(Dataset).where(Dataset.id == target_dataset_id))
        target_ds = ds_res.scalar_one_or_none()
        if not target_ds:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Target dataset '{target_dataset_id}' not found in current tenant."
            )
        mapped_ds_id = target_ds.id
        mapped_ds_name = target_ds.name

        for n in nodes:
            rec = n.get("recipe_id") or (node_configs.get(n.get("id"), {}).get("recipe_id") if isinstance(node_configs.get(n.get("id")), dict) else None)
            if rec in ("csv_loader", "data_ingestion", "dataset_loader") or "config" in n:
                if "config" in n and isinstance(n["config"], dict):
                    n["config"]["dataset_id"] = mapped_ds_id
                    n["config"]["dataset_name"] = mapped_ds_name
        for nid, cfg in node_configs.items():
            if isinstance(cfg, dict):
                inner_cfg = cfg.get("config") if isinstance(cfg.get("config"), dict) else cfg
                if cfg.get("recipe_id") in ("csv_loader", "data_ingestion", "dataset_loader") or "dataset_id" in inner_cfg:
                    inner_cfg["dataset_id"] = mapped_ds_id
                    inner_cfg["dataset_name"] = mapped_ds_name

    # 5. Determine Name and Description
    if name_override and str(name_override).strip():
        final_name = str(name_override).strip()
    else:
        orig_name = metadata.get("name") or "Imported Pipeline"
        final_name = f"{orig_name} (Imported)"

    final_desc = metadata.get("description")

    # 6. Auto-resolve dataset if not mapped
    if not mapped_ds_id:
        mapped_ds_id, mapped_ds_name = await resolve_workflow_dataset(
            db=db,
            dataset_id=None,
            dataset_name=None,
            nodes=nodes,
            node_configs=node_configs
        )

    # 7. Persist as new Workflow
    new_wf_id = await _unused_id(db, Workflow, str(uuid.uuid4()))
    wf = Workflow(
        id=new_wf_id,
        name=final_name,
        description=final_desc,
        dataset_id=mapped_ds_id,
        dataset_name=mapped_ds_name,
        nodes=nodes,
        edges=edges,
        node_configs=node_configs,
        last_execution=None,
        is_active=True
    )
    db.add(wf)
    await db.commit()
    await db.refresh(wf)
    await _after_workflow_saved(db, wf)

    wf.datasets = await resolve_all_workflow_datasets(
        db=db,
        primary_dataset_id=wf.dataset_id,
        primary_dataset_name=wf.dataset_name,
        nodes=wf.nodes or [],
        node_configs=wf.node_configs or {},
        edges=wf.edges or []
    )
    wf.workflow_id = wf.id
    wf.name = clean_workbook_name(wf.name) or wf.name
    return wf


@router.post(
    "/import",
    response_model=WorkflowResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_role("Tenant Admin", "Data Scientist", "ML Engineer"))]
)
async def import_workflow(
    payload: Dict[str, Any] = Body(..., description="Workflow export payload or WorkflowImportRequest"),
    name: Optional[str] = Query(None, description="Optional override name for imported workflow"),
    target_dataset_id: Optional[str] = Query(None, description="Optional target dataset ID to map to in current tenant"),
    generate_new_ids: bool = Query(True, description="Generate new IDs for workflow and nodes to prevent collisions"),
    db: AsyncSession = Depends(get_db),
    current_user: TokenData = Depends(get_current_user)
):
    """
    Import a workflow from an exported JSON specification.
    Validates recipe components against the catalog, remaps node/edge IDs to prevent collisions,
    and saves the workflow in the current user's tenant.
    """
    return await _execute_workflow_import(
        db=db,
        raw_payload=payload,
        name_override=name,
        target_dataset_id=target_dataset_id,
        generate_new_ids=generate_new_ids,
        current_user=current_user
    )


@router.post(
    "/import/file",
    response_model=WorkflowResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_role("Tenant Admin", "Data Scientist", "ML Engineer"))]
)
async def import_workflow_file(
    file: UploadFile = File(..., description="Exported workflow .json file"),
    name: Optional[str] = Form(None, description="Optional override name for imported workflow"),
    target_dataset_id: Optional[str] = Form(None, description="Optional target dataset ID to map to in current tenant"),
    generate_new_ids: bool = Form(True, description="Generate new IDs for workflow and nodes to prevent collisions"),
    db: AsyncSession = Depends(get_db),
    current_user: TokenData = Depends(get_current_user)
):
    """
    Import a workflow by uploading an exported .json file (ideal for frontend drag-and-drop).
    """
    try:
        content_bytes = await file.read()
        payload = _json.loads(content_bytes.decode("utf-8"))
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid JSON file: {str(e)}"
        )

    return await _execute_workflow_import(
        db=db,
        raw_payload=payload,
        name_override=name,
        target_dataset_id=target_dataset_id,
        generate_new_ids=generate_new_ids,
        current_user=current_user
    )


def _workflow_uses_sub_workflow(wf: Any, target_sub_id: str) -> bool:
    """True when `wf` contains an Add Workflow step referencing `target_sub_id`."""
    target = str(target_sub_id or "").strip()
    if not target or str(getattr(wf, "id", "") or "") == target:
        return False
    from backend.app.workflows.sub_workflows import ADD_WORKFLOW_RECIPE_IDS, _effective_config, _recipe_of

    saved_configs = getattr(wf, "node_configs", None)
    saved_configs = saved_configs if isinstance(saved_configs, dict) else {}
    for node in getattr(wf, "nodes", None) or []:
        if not isinstance(node, dict):
            continue
        if _recipe_of(node) not in ADD_WORKFLOW_RECIPE_IDS:
            continue
        nid = str(node.get("id") or "")
        saved = saved_configs.get(nid)
        cfg = _effective_config(node, saved)
        ref_id = str(cfg.get("workflow_id") or "").strip()
        if not ref_id and isinstance(saved, dict):
            nested = saved.get("config") if isinstance(saved.get("config"), dict) else saved
            ref_id = str(nested.get("workflow_id") or "").strip()
        if ref_id == target:
            return True
    return False


@router.get("/", response_model=WorkflowListPaginatedResponse)
async def list_workflows(
    include_deleted: bool = False,
    sub_workflow_eligible: bool = Query(
        False,
        description="If True, only returns workflows that can be used through Add Workflow: they have both a Workflow Inputs and a Workflow Output step"
    ),
    limit: int = Query(10, ge=1, le=200, description="Max workbooks to retrieve per page"),
    skip: int = Query(0, ge=0, description="Number of records to skip (offset)"),
    offset: Optional[int] = Query(None, ge=0, description="Alias for skip"),
    page: Optional[int] = Query(None, ge=1, description="Optional 1-indexed page number (e.g. page=2 with limit=10 sets skip=10)"),
    filters: Optional[WorkflowStatusFilter] = Query(None, description="Filter workbooks by execution status: 'success', 'failed', 'unrun'"),
    search: Optional[str] = Query(None, description="Search keyword to filter workflows by title or description"),
    status: Optional[str] = Query(None, include_in_schema=False, description="Alias for filters"),
    filter: Optional[str] = Query(None, include_in_schema=False, description="Alias for filters"),
    category: Annotated[
        Optional[str],
        Query(description="Filter by workflow category: 'Workflows' (normal workflows), 'Subworkflows' (sub-workflows), or 'all'"),
    ] = None,
    is_sub_workflow: Annotated[
        Optional[bool],
        Query(description="Filter by sub-workflow flag: true = only sub-workflows, false = only normal workflows"),
    ] = None,
    sub_workflow_id: Annotated[
        Optional[str],
        Query(description="Filter to parent workflows that use this sub-workflow ID via an Add Workflow step"),
    ] = None,
    subworkflow_id: Annotated[Optional[str], Query(include_in_schema=False)] = None,
    used_sub_workflow_id: Annotated[Optional[str], Query(include_in_schema=False)] = None,
    db: AsyncSession = Depends(get_db)
):
    """
    List all saved pipeline workbooks with pagination, execution status filtering ('success', 'failed', 'unrun'),
    keyword search, category filtering ('Workflows' / 'Subworkflows' / 'all'), parent lookup by sub_workflow_id,
    and sub-workflow eligibility filtering (sub_workflow_eligible=true).
    Returns: total_records, skip, limit, current_page, total_pages, category_counts, and data array.
    """
    actual_skip = skip
    if page is not None and skip == 0:
        actual_skip = (page - 1) * limit
    elif offset is not None and skip == 0:
        actual_skip = offset

    # Build SQL filter conditions
    conditions = []
    if not include_deleted:
        conditions.append(Workflow.is_active == True)

    # 1. Search filter by title / description keyword
    if search and search.strip():
        term = f"%{search.strip()}%"
        conditions.append(or_(
            Workflow.name.ilike(term),
            Workflow.description.ilike(term)
        ))

    # 2. Execution status filter ('success', 'failed', 'unrun')
    # last_execution->>'status' on PostgreSQL, JSON_EXTRACT(...) on SQLite (json_extract() alone is SQLite-only)
    last_status = Workflow.last_execution["status"].as_string()
    status_raw = filters.value if isinstance(filters, WorkflowStatusFilter) else (filters or status or filter)
    if status_raw and str(status_raw).strip():
        s = str(status_raw).strip().lower()
        if s == "success":
            conditions.append(func.lower(last_status) == 'success')
        elif s == "failed":
            conditions.append(func.lower(last_status).in_(('failed', 'error')))
        elif s in ("unrun", "never_run", "draft", "not_run"):
            conditions.append(
                or_(
                    Workflow.last_execution.is_(None),
                    last_status.is_(None),
                    last_status == ""
                )
            )

    # 3. Resolve workflow category / sub-workflow filter
    category_filter: Optional[bool] = None
    if sub_workflow_eligible:
        # Every workflow with Workflow Inputs + Workflow Output steps (flag set on save) can be used through
        # Add Workflow, in any number of parents, whatever its last run ('last_execution_status' in each item lets the picker show
        # one whose last run failed or that never ran).
        category_filter = True
    elif is_sub_workflow is True:
        category_filter = True
    elif is_sub_workflow is False:
        category_filter = False
    elif category is not None:
        cat_norm = str(category).strip().lower()
        if cat_norm in ("subworkflows", "subworkflow", "sub_workflow", "sub_workflows", "sub-workflow", "sub-workflows"):
            category_filter = True
        elif cat_norm in ("workflows", "workflow", "normal", "main", "regular"):
            category_filter = False
        elif cat_norm not in ("", "all"):
            raise HTTPException(
                status_code=400,
                detail=f"Invalid workflow category '{category}'. Expected 'Workflows', 'Subworkflows', or 'all'."
            )

    target_sub_id = str(
        (sub_workflow_id if isinstance(sub_workflow_id, str) else None)
        or (subworkflow_id if isinstance(subworkflow_id, str) else None)
        or (used_sub_workflow_id if isinstance(used_sub_workflow_id, str) else None)
        or ""
    ).strip()

    if target_sub_id:
        base_query = select(Workflow)
        for cond in conditions:
            base_query = base_query.where(cond)
        base_query = base_query.order_by(Workflow.updated_at.desc())
        all_candidates = (await db.execute(base_query)).scalars().all()
        parent_matches = [wf for wf in all_candidates if _workflow_uses_sub_workflow(wf, target_sub_id)]

        sub_count = sum(1 for wf in parent_matches if getattr(wf, "is_sub_workflow", None))
        norm_count = len(parent_matches) - sub_count
        category_counts = {"Workflows": norm_count, "Subworkflows": sub_count}

        if category_filter is True:
            parent_matches = [wf for wf in parent_matches if bool(getattr(wf, "is_sub_workflow", None))]
        elif category_filter is False:
            parent_matches = [wf for wf in parent_matches if not getattr(wf, "is_sub_workflow", None)]

        total_records = len(parent_matches)
        current_page = (actual_skip // limit) + 1 if limit > 0 else 1
        total_pages = math.ceil(total_records / limit) if (limit > 0 and total_records > 0) else 1
        workflows = parent_matches[actual_skip : actual_skip + limit]
    else:
        # Category counts across matching active/search/status filters (before category/eligibility filter)
        sub_count_stmt = select(func.count(Workflow.id))
        norm_count_stmt = select(func.count(Workflow.id))
        for cond in conditions:
            sub_count_stmt = sub_count_stmt.where(cond)
            norm_count_stmt = norm_count_stmt.where(cond)
        sub_count_stmt = sub_count_stmt.where(Workflow.is_sub_workflow.is_(True))
        norm_count_stmt = norm_count_stmt.where(
            or_(Workflow.is_sub_workflow.is_(False), Workflow.is_sub_workflow.is_(None))
        )
        sub_count = (await db.execute(sub_count_stmt)).scalar() or 0
        norm_count = (await db.execute(norm_count_stmt)).scalar() or 0
        category_counts = {"Workflows": int(norm_count), "Subworkflows": int(sub_count)}

        if category_filter is True:
            conditions.append(Workflow.is_sub_workflow.is_(True))
        elif category_filter is False:
            conditions.append(or_(Workflow.is_sub_workflow.is_(False), Workflow.is_sub_workflow.is_(None)))

        # Count total records matching filter conditions
        count_stmt = select(func.count(Workflow.id))
        for cond in conditions:
            count_stmt = count_stmt.where(cond)
        total_res = await db.execute(count_stmt)
        total_records = total_res.scalar() or 0

        current_page = (actual_skip // limit) + 1 if limit > 0 else 1
        total_pages = math.ceil(total_records / limit) if (limit > 0 and total_records > 0) else (1 if total_records == 0 else 1)

        # Retrieve matching records
        query = select(Workflow)
        for cond in conditions:
            query = query.where(cond)
        query = query.order_by(Workflow.updated_at.desc()).offset(actual_skip).limit(limit)
        result = await db.execute(query)
        workflows = result.scalars().all()

    # Latest saved version of each sub-process on this page (for the Add Workflow version picker)
    latest_versions: Dict[str, int] = {}
    sub_ids = [wf.id for wf in workflows if getattr(wf, "is_sub_workflow", None)]
    if sub_ids:
        v_res = await db.execute(
            select(WorkflowVersion.workflow_id, func.max(WorkflowVersion.version_number))
            .where(WorkflowVersion.workflow_id.in_(sub_ids))
            .group_by(WorkflowVersion.workflow_id)
        )
        latest_versions = {wid: num for wid, num in v_res.all()}

    items = []
    all_needed_ds_ids = set()
    for wf in workflows:
        if wf.dataset_id:
            all_needed_ds_ids.add(wf.dataset_id)
        for n in (wf.nodes or []):
            cfg = n.get("config", {}) if isinstance(n.get("config"), dict) else {}
            if cfg.get("dataset_id"):
                all_needed_ds_ids.add(str(cfg["dataset_id"]))
        for nid, n_dict in (wf.node_configs or {}).items():
            if isinstance(n_dict, dict):
                cfg = n_dict.get("config", {}) if isinstance(n_dict.get("config"), dict) else {}
                if cfg.get("dataset_id"):
                    all_needed_ds_ids.add(str(cfg["dataset_id"]))

    dataset_name_cache: Dict[str, str] = {}
    if all_needed_ds_ids:
        try:
            ds_stmt = select(Dataset).where(Dataset.id.in_(list(all_needed_ds_ids)))
            ds_rows = await db.execute(ds_stmt)
            for d in ds_rows.scalars().all():
                dataset_name_cache[d.id] = d.name
        except Exception:
            pass

    for wf in workflows:
        last_exec = wf.last_execution if isinstance(wf.last_execution, dict) else {}
        wf_datasets = await resolve_all_workflow_datasets(
            db=db,
            primary_dataset_id=wf.dataset_id,
            primary_dataset_name=wf.dataset_name,
            nodes=wf.nodes or [],
            node_configs=wf.node_configs or {},
            edges=wf.edges or [],
            dataset_name_cache=dataset_name_cache
        )
        items.append(
            WorkflowListItemResponse(
                id=wf.id,
                workflow_id=wf.id,
                name=clean_workbook_name(wf.name) or wf.name,
                description=wf.description,
                dataset_id=wf.dataset_id,
                dataset_name=wf.dataset_name,
                datasets=wf_datasets,
                is_active=wf.is_active,
                deleted_at=wf.deleted_at,
                created_at=wf.created_at,
                updated_at=wf.updated_at,
                last_execution_status=last_exec.get("status"),
                last_execution_id=last_exec.get("execution_id"),
                nodes_count=len(wf.nodes or []),
                edges_count=len(wf.edges or []),
                category="Subworkflows" if getattr(wf, "is_sub_workflow", None) else "Workflows",
                is_sub_workflow=bool(getattr(wf, "is_sub_workflow", None)),
                latest_version=latest_versions.get(wf.id),
                workflow_inputs=_input_steps_of(wf),
            )
        )

    return WorkflowListPaginatedResponse(
        total_records=total_records,
        skip=actual_skip,
        limit=limit,
        current_page=current_page,
        total_pages=total_pages,
        category_counts=category_counts,
        data=items
    )


@router.get("/jobs")
async def list_jobs(limit: int = 50):
    """
    List recent workflow execution jobs and their runtime statuses.
    """
    return job_manager.list_jobs(limit=limit)


@router.get("/jobs/{job_id}")
async def get_job_status(job_id: str):
    """
    Poll the status, logs, step snapshots, and results for an async workflow job.
    """
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return job


@router.get("/jobs/{job_id}/logs")
async def get_job_live_logs(
    job_id: str,
    since: int = Query(0, ge=0, description="Return only log lines from this index on (use next_since from the previous call)"),
):
    """
    Live progress of a running (or finished) async job, for polling every ~1s:
    status, NEW log lines since `since`, per-node status (PENDING / RUNNING /
    SUCCESS / REUSED / FAILED), the node running now and completed/total.
    Stop polling when "done" is true.
    """
    progress = job_manager.get_job_progress(job_id, since=since)
    if progress is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return progress


@router.get("/jobs/{job_id}/stream")
async def stream_job_live_logs(job_id: str, request: Request):
    """
    Same live progress as /logs, pushed as Server-Sent Events (text/event-stream).
    Each 'progress' event carries only the new log lines; a final 'done' event is
    sent when the job finishes. Needs the Authorization header, so use a fetch-based
    SSE client (e.g. @microsoft/fetch-event-source), not the browser's EventSource.
    """
    if job_manager.get_job_progress(job_id) is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")

    async def events():
        since = 0
        last_state = None
        while True:
            if await request.is_disconnected():
                break
            progress = job_manager.get_job_progress(job_id, since=since)
            if progress is None:
                break
            state_key = (progress["status"], progress["done"], progress["current_node"], _json.dumps(progress["node_status"], sort_keys=True))
            if progress["logs"] or state_key != last_state:
                yield f"event: progress\ndata: {_json.dumps(progress, default=str)}\n\n"
                last_state = state_key
            since = progress["next_since"]
            if progress["done"]:
                yield f"event: done\ndata: {_json.dumps({'job_id': job_id, 'status': progress['status']})}\n\n"
                break
            await asyncio.sleep(0.5)

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/executions/{execution_id}/resume-info")
async def get_resume_info(execution_id: str):
    """
    Whether an execution can be resumed, and which nodes would be reused
    (succeeded), which failed and which never ran. 404 if there is nothing to resume.
    """
    from backend.app.engine.execution.run_state import resume_info
    info = resume_info(execution_id)
    if info is None:
        raise HTTPException(
            status_code=404,
            detail=f"Nothing to resume for execution '{execution_id}' (succeeded, expired or not found).",
        )
    return info


@router.get("/{workflow_id}/sub-workflow-versions")
async def list_workflow_sub_versions(workflow_id: str, db: AsyncSession = Depends(get_db)):
    """
    Saved versions of a sub-workflow (a workflow with Workflow Inputs and Workflow Output steps), newest first,
    for the version picker of an 'Add Workflow' node. 'latest' always runs the workflow as saved now.
    """
    res = await db.execute(select(Workflow).where(Workflow.id == workflow_id, Workflow.is_active.is_(True)))
    wf = res.scalar_one_or_none()
    if wf is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Workflow '{workflow_id}' not found.")
    versions = await list_sub_workflow_versions(db, wf)
    return {
        "workflow_id": wf.id,
        "name": clean_workbook_name(wf.name) or wf.name,
        "is_sub_workflow": bool(wf.is_sub_workflow),
        "latest_version": versions[0]["version"] if versions else None,
        "versions": jsonable_encoder(versions),
    }


def _input_steps_of(wf: Any) -> List[Dict[str, Any]]:
    """
    A sub-workflow's Workflow Inputs steps for the workflow list, in canvas order:
    [{"id", "recipe_id", "label", "category"}] (plus "name" when input_name is configured; [] for others).
    """
    if not getattr(wf, "is_sub_workflow", None):
        return []
    from backend.app.workflows.sub_workflows import START_ANCHOR_IDS, _effective_config
    out: List[Dict[str, Any]] = []
    saved_configs = getattr(wf, "node_configs", None)
    saved_configs = saved_configs if isinstance(saved_configs, dict) else {}
    generic_labels = {"", "workflow inputs", "workflow input", "start anchor"}
    try:
        for n in getattr(wf, "nodes", None) or []:
            if not isinstance(n, dict):
                continue
            data = n.get("data") if isinstance(n.get("data"), dict) else {}
            recipe_id = n.get("recipe_id") or data.get("recipe_id")
            if str(recipe_id or "").strip().lower() not in START_ANCHOR_IDS:
                continue
            nid = n.get("id")
            cfg = _effective_config(n, saved_configs.get(str(nid or "")))
            input_name = str(cfg.get("input_name") or "").strip()
            raw_label = n.get("label") or data.get("label") or n.get("content")
            if input_name and str(raw_label or "").strip().lower() in generic_labels:
                label = input_name
            else:
                label = raw_label or "Workflow Inputs"
            entry: Dict[str, Any] = {
                "id": nid,
                "recipe_id": recipe_id,
                "label": label,
                "category": n.get("category") or data.get("category") or _recipe_category(recipe_id),
            }
            if input_name:
                entry["name"] = input_name
            out.append(entry)
    except Exception as e:
        logger.debug(f"Could not read the inputs of workflow '{getattr(wf, 'id', '')}': {e}")
        return []
    return out


async def _sub_workflow_inputs_detail(db: AsyncSession, wf: Any, source: Any = None) -> List[Dict[str, Any]]:
    """
    The Workflow Inputs steps of a sub-workflow with their test dataset and its columns.
    `source` is the graph to read (a saved version or a run snapshot); default: the workflow as saved now.
    """
    from backend.app.workflows.sub_workflows import dataset_columns, workflow_inputs

    inputs = workflow_inputs(db_workflow_to_graph(source if source is not None else wf))
    for item in inputs:
        ds_id = item["dataset_id"] or wf.dataset_id
        item["dataset_id"] = ds_id
        item["dataset_name"] = None
        if ds_id:
            ds = (await db.execute(select(Dataset).where(Dataset.id == str(ds_id)))).scalar_one_or_none()
            item["dataset_name"] = ds.name if ds is not None else None
        item["columns"] = await dataset_columns(db, ds_id) or []
    return inputs


@router.get("/{workflow_id}/sub-workflow-inputs")
async def list_workflow_sub_inputs(
    workflow_id: str,
    version: Optional[str] = Query(None, description="'latest' (default) or a saved version number"),
    db: AsyncSession = Depends(get_db),
):
    """
    The Workflow Inputs steps of a sub-workflow, for the 'Input Mapping' of an 'Add Workflow' node:
    one row per input (its Input Name), with its test dataset and that dataset's columns.
    GET /workflows/{id} returns the same list as 'workflow_inputs'; this endpoint also serves pinned versions.
    """
    from backend.app.workflows.sub_workflows import parse_version

    res = await db.execute(select(Workflow).where(Workflow.id == workflow_id, Workflow.is_active.is_(True)))
    wf = res.scalar_one_or_none()
    if wf is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Workflow '{workflow_id}' not found.")
    try:
        pinned = parse_version(version)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    source: Any = wf
    if pinned is not None:
        v_res = await db.execute(select(WorkflowVersion).where(
            WorkflowVersion.workflow_id == workflow_id, WorkflowVersion.version_number == pinned))
        source = v_res.scalar_one_or_none()
        if source is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                                detail=f"Version {pinned} of workflow '{workflow_id}' not found.")

    inputs = await _sub_workflow_inputs_detail(db, wf, source)
    return {
        "workflow_id": wf.id,
        "name": clean_workbook_name(wf.name) or wf.name,
        "version": pinned if pinned is not None else "latest",
        "is_sub_workflow": bool(wf.is_sub_workflow),
        "inputs": inputs,
    }


def _is_unrun_placeholder(execution_id: Any) -> bool:
    """True for the placeholder run id of a workflow that has never run ("unrun", "unrun_<id>")."""
    text = str(execution_id or "").strip()
    return text == "unrun" or text.startswith("unrun_")


def _unrun_topology(wf: Any) -> tuple:
    """Nodes, edges and configs to show for a workflow that has never run: the saved workflow,
    falling back to the last-run record only for parts the saved workflow does not have."""
    last = wf.last_execution if isinstance(wf.last_execution, dict) else {}
    nodes = wf.nodes or last.get("snapshot_nodes") or last.get("nodes") or []
    edges = wf.edges or last.get("snapshot_edges") or last.get("edges") or []
    configs = wf.node_configs or last.get("snapshot_node_configs") or last.get("node_configs") or {}
    return nodes, edges, configs


@router.get("/{workflow_id}", response_model=WorkflowResponse)
async def get_workflow(
    workflow_id: str,
    execution_id: Optional[str] = Query(None, description="Optional execution/run ID to load frozen snapshot topology"),
    version: Optional[Any] = Query(None, description="Optional version number to load frozen snapshot topology"),
    request: Request = None,
    db: AsyncSession = Depends(get_db)
):
    """
    Retrieve a specific saved pipeline workbook by ID with full exact configuration, parameters, and saved execution report.
    Supports querying a specific historical run/version snapshot (via execution_id or version).
    """
    result = await db.execute(select(Workflow).where(Workflow.id == workflow_id))
    wf = result.scalar_one_or_none()
    if not wf:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Workflow workbook '{workflow_id}' not found."
        )

    # Auto-resolve dataset_id if not explicitly set on older records
    if not wf.dataset_id:
        ds_id, ds_name = await resolve_workflow_dataset(
            db=db,
            dataset_id=None,
            dataset_name=None,
            nodes=wf.nodes or [],
            node_configs=wf.node_configs or {}
        )
        if ds_id:
            wf.dataset_id = ds_id
            wf.dataset_name = ds_name
            await db.commit()
            await db.refresh(wf)

    # Resolve execution_id and version with query param aliases
    resolved_exec_id = execution_id
    resolved_version = version

    if request:
        qp = request.query_params
        if not resolved_exec_id:
            resolved_exec_id = (
                qp.get("execution_id")
                or qp.get("executionId")
                or qp.get("run_id")
                or qp.get("runId")
                or qp.get("exec_id")
                or qp.get("execId")
            )
        if resolved_version is None:
            resolved_version = (
                qp.get("version")
                or qp.get("version_number")
                or qp.get("versionNumber")
                or qp.get("v")
                or qp.get("run")
            )

    # "unrun" / "unrun_<id>" is the placeholder run id the history list gives a workflow that has
    # never run. There is no run snapshot to load, so return the saved workflow itself instead of
    # a 404 (which made the canvas open an empty pipeline).
    if resolved_exec_id and _is_unrun_placeholder(resolved_exec_id):
        resolved_exec_id = None

    parsed_version: Optional[int] = None
    if resolved_version is not None:
        try:
            if isinstance(resolved_version, int):
                parsed_version = resolved_version
            else:
                num_match = re.search(r"\d+", str(resolved_version))
                if num_match:
                    parsed_version = int(num_match.group())
        except Exception:
            pass

    # If caller specifically requested a historical run or version snapshot:
    exec_rec = None
    if resolved_exec_id:
        exec_stmt = select(WorkflowExecution).where(
            (WorkflowExecution.workflow_id == workflow_id) | (WorkflowExecution.workflow_id.is_(None)),
            WorkflowExecution.id == resolved_exec_id
        )
        exec_res = await db.execute(exec_stmt)
        exec_rec = exec_res.scalar_one_or_none()
        if not exec_rec:
            # Fallback lookup across executions
            alt_res = await db.execute(select(WorkflowExecution).where(WorkflowExecution.id == resolved_exec_id))
            exec_rec = alt_res.scalar_one_or_none()
        if not exec_rec:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Execution snapshot '{resolved_exec_id}' not found for workflow '{workflow_id}'."
            )
    elif parsed_version is not None:
        exec_stmt = select(WorkflowExecution).where(
            WorkflowExecution.workflow_id == workflow_id,
            WorkflowExecution.version_number == parsed_version
        )
        exec_res = await db.execute(exec_stmt)
        exec_rec = exec_res.scalar_one_or_none()
        if not exec_rec:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Version {parsed_version} not found in execution history for workflow '{workflow_id}'."
            )

    if exec_rec:
        hist_exec_dict = {
            "execution_id": exec_rec.id,
            "status": exec_rec.status,
            "total_duration_ms": exec_rec.total_duration_ms,
            "metrics": exec_rec.metrics,
            "final_metrics": exec_rec.metrics,
            "snapshot_nodes": exec_rec.snapshot_nodes,
            "snapshot_edges": exec_rec.snapshot_edges,
            "snapshot_node_configs": exec_rec.snapshot_node_configs,
            "step_snapshots": exec_rec.step_snapshots,
            "execution_logs": exec_rec.logs,
            "logs": exec_rec.logs,
        }
        if exec_rec.reports and isinstance(exec_rec.reports, dict):
            hist_exec_dict.update(exec_rec.reports)

        wf_datasets = await resolve_all_workflow_datasets(
            db=db,
            primary_dataset_id=wf.dataset_id,
            primary_dataset_name=wf.dataset_name,
            nodes=exec_rec.snapshot_nodes or [],
            node_configs=exec_rec.snapshot_node_configs or {},
            edges=exec_rec.snapshot_edges or []
        )

        snapshot_inputs: List[Dict[str, Any]] = []
        if wf.is_sub_workflow:
            from types import SimpleNamespace
            snapshot_inputs = await _sub_workflow_inputs_detail(db, wf, SimpleNamespace(
                nodes=exec_rec.snapshot_nodes or [], edges=exec_rec.snapshot_edges or [],
                node_configs=exec_rec.snapshot_node_configs or {}))
        clean_base_name = strip_run_label_from_name(wf.name) or wf.name
        safe_snapshot_nodes, safe_snapshot_configs = mask_workflow_configs_for_frontend(
            exec_rec.snapshot_nodes or [], exec_rec.snapshot_node_configs or {}
        )
        safe_snapshot_nodes, safe_snapshot_configs = shape_nodes_for_frontend(
            safe_snapshot_nodes, safe_snapshot_configs, exec_rec.snapshot_edges or [], wf.nodes or []
        )
        return WorkflowResponse(
            id=wf.id,
            workflow_id=wf.id,
            name=f"{clean_base_name} ({exec_rec.run_label or f'Version {exec_rec.version_number}'})",
            description=wf.description,
            dataset_id=wf.dataset_id,
            dataset_name=wf.dataset_name,
            datasets=wf_datasets,
            nodes=safe_snapshot_nodes,
            edges=exec_rec.snapshot_edges or [],
            node_configs=safe_snapshot_configs,
            last_execution=hist_exec_dict,
            created_at=exec_rec.created_at or wf.created_at,
            updated_at=exec_rec.created_at or wf.updated_at,
            is_active=wf.is_active,
            category="Subworkflows" if wf.is_sub_workflow else "Workflows",
            is_sub_workflow=bool(wf.is_sub_workflow),
            workflow_inputs=snapshot_inputs,
        )

    wf.datasets = await resolve_all_workflow_datasets(
        db=db,
        primary_dataset_id=wf.dataset_id,
        primary_dataset_name=wf.dataset_name,
        nodes=wf.nodes or [],
        node_configs=wf.node_configs or {},
        edges=wf.edges or []
    )
    wf.workflow_inputs = await _sub_workflow_inputs_detail(db, wf) if wf.is_sub_workflow else []
    wf.workflow_id = wf.id
    wf.name = clean_workbook_name(wf.name) or wf.name
    if wf in db:
        db.expunge(wf)   # detach so the masked values below can never be flushed back to the DB
    wf.nodes, wf.node_configs = mask_workflow_configs_for_frontend(wf.nodes, wf.node_configs)
    wf.nodes, wf.node_configs = shape_nodes_for_frontend(wf.nodes, wf.node_configs, wf.edges or [])
    return wf



@router.get(
    "/{workflow_id}/export",
    response_model=None,
    dependencies=[Depends(require_role("Tenant Admin", "Data Scientist", "ML Engineer"))]
)
async def export_workflow(
    workflow_id: str,
    download: bool = Query(False, description="If True, returns a downloadable JSON file attachment"),
    include_execution_summary: bool = Query(True, description="If True, includes latest execution status and metrics summary"),
    db: AsyncSession = Depends(get_db),
    current_user: TokenData = Depends(get_current_user)
):
    """
    Export a complete workflow DAG as a standardized, versioned JSON payload or downloadable file.
    Sanitizes credentials and secrets in node_configs to guarantee secure portability across tenants/environments.
    """
    result = await db.execute(select(Workflow).where(Workflow.id == workflow_id))
    wf = result.scalar_one_or_none()
    if not wf or not wf.is_active:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Workflow workbook '{workflow_id}' not found."
        )

    # 1. Sanitize sensitive credentials
    sanitized_configs = sanitize_node_configs_credentials(wf.node_configs or {})

    # 2. Extract discovered dataset requirements
    all_ds = await resolve_all_workflow_datasets(
        db=db,
        primary_dataset_id=wf.dataset_id,
        primary_dataset_name=wf.dataset_name,
        nodes=wf.nodes or [],
        node_configs=wf.node_configs or {},
        edges=wf.edges or []
    )
    dataset_reqs = []
    for d in all_ds:
        dataset_reqs.append({
            "node_id": d.get("node_id"),
            "original_dataset_id": d.get("id"),
            "original_dataset_name": d.get("name"),
            "role": d.get("role", "Primary")
        })

    # 3. Optional lightweight execution summary
    exec_summary = None
    if include_execution_summary and wf.last_execution and isinstance(wf.last_execution, dict):
        exec_summary = {
            "status": wf.last_execution.get("status", "SUCCESS"),
            "execution_id": wf.last_execution.get("execution_id"),
            "total_duration_ms": wf.last_execution.get("total_duration_ms", 0.0),
            "final_metrics": wf.last_execution.get("final_metrics") or wf.last_execution.get("metrics")
        }

    export_payload = {
        "schema_version": "1.0.0",
        "exported_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "metadata": {
            "name": wf.name,
            "description": wf.description,
            "platform_version": "2.0",
            "exported_by": (getattr(current_user, "email", None) or getattr(current_user, "sub", None)) if current_user else None
        },
        "dataset_requirements": dataset_reqs,
        "pipeline": {
            "nodes": wf.nodes or [],
            "edges": wf.edges or [],
            "node_configs": sanitized_configs
        },
        "last_execution_summary": exec_summary
    }

    if download:
        clean_slug = re.sub(r'[^a-zA-Z0-9_\-]+', '_', (wf.name or 'workflow').strip()).strip('_') or 'workflow'
        filename = f"{clean_slug}_export.json"
        return Response(
            content=_json.dumps(export_payload, indent=2),
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'}
        )

    return export_payload


@router.put(
    "/{workflow_id}",
    response_model=WorkflowResponse,
    dependencies=[Depends(require_role("Tenant Admin", "Data Scientist", "ML Engineer"))]
)
async def upsert_workflow(
    workflow_id: str,
    payload: WorkflowCreate,
    db: AsyncSession = Depends(get_db)
):
    """
    Upsert Endpoint (Create or Update).
    If workflow_id exists in DB -> Updates existing pipeline.
    If workflow_id does NOT exist (or is 'new'/'create') -> Creates new pipeline record.
    """
    target_id = workflow_id
    if workflow_id.lower() in ["new", "create", "0", "undefined", "null"]:
        target_id = payload.id or str(uuid.uuid4())

    result = await db.execute(select(Workflow).where(Workflow.id == target_id))
    wf = result.scalar_one_or_none()

    ds_id, ds_name = await resolve_workflow_dataset(
        db=db,
        dataset_id=payload.dataset_id,
        dataset_name=payload.dataset_name,
        nodes=payload.nodes,
        node_configs=payload.node_configs
    )

    resolved_last_exec = await resolve_or_normalize_last_execution(
        db=db,
        last_execution=payload.last_execution,
        execution_id=payload.execution_id,
        existing_wf=wf,
        dataset_id=ds_id,
        workflow_id=target_id
    )

    clean_incoming_name = strip_run_label_from_name(payload.name) if payload.name else None
    clean_nodes, clean_node_configs = sanitize_vaulted_node_configs(payload.nodes, payload.node_configs, existing_wf=wf)

    if wf:
        # Update existing - protect custom name from being overwritten by generic recommender placeholders
        if clean_incoming_name and not (is_generic_workbook_name(clean_incoming_name) and not is_generic_workbook_name(wf.name)):
            wf.name = clean_incoming_name
        elif payload.name and not (is_generic_workbook_name(payload.name) and not is_generic_workbook_name(wf.name)):
            wf.name = payload.name
        if payload.description is not None:
            wf.description = payload.description
        if ds_id is not None:
            wf.dataset_id = ds_id
        if ds_name is not None:
            wf.dataset_name = ds_name
        if clean_nodes is not None:
            wf.nodes = clean_nodes
        if payload.edges is not None:
            wf.edges = payload.edges
        if clean_node_configs is not None:
            wf.node_configs = clean_node_configs
        if resolved_last_exec is not None:
            wf.last_execution = _keep_run_fingerprint(resolved_last_exec, wf.last_execution)
        wf.is_active = True
        wf.deleted_at = None
        wf.updated_at = datetime.now(timezone.utc)
    else:
        # Create new (never reuse an ID that exists in another tenant)
        target_id = await _unused_id(db, Workflow, target_id)
        wf = Workflow(
            id=target_id,
            name=clean_incoming_name or payload.name or "Untitled Pipeline",
            description=payload.description,
            dataset_id=ds_id,
            dataset_name=ds_name,
            nodes=clean_nodes or [],
            edges=payload.edges or [],
            node_configs=clean_node_configs or {},
            last_execution=resolved_last_exec,
            is_active=True
        )
        db.add(wf)

    await db.commit()
    await db.refresh(wf)
    await _after_workflow_saved(db, wf)

    # Record immutable history version snapshot when workbook is saved with fresh unrecorded execution results
    if resolved_last_exec and isinstance(resolved_last_exec, dict):
        try:
            e_id = resolved_last_exec.get("execution_id")
            if e_id:
                existing_chk = await db.execute(
                    select(WorkflowExecution).where(WorkflowExecution.id == e_id)
                )
                if existing_chk.scalar_one_or_none():
                    e_id = None
            if e_id:
                await record_workflow_execution_history(
                    db=db,
                    workflow_id=wf.id,
                    execution_id=e_id,
                    status_str=resolved_last_exec.get("status", "SUCCESS"),
                    total_duration_ms=resolved_last_exec.get("total_duration_ms", 0.0),
                    nodes=resolved_last_exec.get("snapshot_nodes") or resolved_last_exec.get("nodes") or wf.nodes or [],
                    edges=resolved_last_exec.get("snapshot_edges") or resolved_last_exec.get("edges") or wf.edges or [],
                    node_configs=resolved_last_exec.get("snapshot_node_configs") or resolved_last_exec.get("node_configs") or wf.node_configs or {},
                    metrics=resolved_last_exec.get("final_metrics") or resolved_last_exec.get("metrics"),
                    reports={
                        "anomaly_summary": resolved_last_exec.get("anomaly_summary"),
                        "forecasting_summary": resolved_last_exec.get("forecasting_summary"),
                        "governance_summary": resolved_last_exec.get("governance_summary"),
                        "node_results": resolved_last_exec.get("node_results"),
                        "inference_schema": resolved_last_exec.get("inference_schema"),
                    },
                    step_snapshots=resolved_last_exec.get("step_snapshots"),
                    logs=resolved_last_exec.get("execution_logs") or resolved_last_exec.get("logs"),
                    run_label=None
                )
        except Exception as e:
            logger.exception(f"Failed to record workflow execution history on upsert: {e}")

    await db.refresh(wf)
    wf.datasets = await resolve_all_workflow_datasets(
        db=db,
        primary_dataset_id=wf.dataset_id,
        primary_dataset_name=wf.dataset_name,
        nodes=wf.nodes or [],
        node_configs=wf.node_configs or {},
        edges=wf.edges or []
    )
    wf.workflow_id = wf.id
    wf.name = clean_workbook_name(wf.name) or wf.name
    db.expunge(wf)   # detach so the masked values below can never be flushed back to the DB
    wf.nodes, wf.node_configs = mask_workflow_configs_for_frontend(wf.nodes, wf.node_configs)
    return wf


@router.post(
    "/{workflow_id}/save-execution",
    response_model=WorkflowResponse,
    dependencies=[Depends(require_role("Tenant Admin", "Data Scientist", "ML Engineer"))]
)
async def save_workflow_execution_report(
    workflow_id: str,
    execution_payload: Dict[str, Any] = Body(..., description="Execution report, metrics, and diagnostics to attach to the workflow"),
    db: AsyncSession = Depends(get_db)
):
    """
    Directly attach, update, or save execution reports (final_metrics, node_results, confusion matrix, logs)
    to a specific workflow workbook in the database.
    """
    result = await db.execute(select(Workflow).where(Workflow.id == workflow_id))
    wf = result.scalar_one_or_none()
    if not wf:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Workflow workbook '{workflow_id}' not found."
        )

    resolved_exec = await resolve_or_normalize_last_execution(
        db=db,
        last_execution=execution_payload,
        execution_id=execution_payload.get("execution_id"),
        existing_wf=wf,
        dataset_id=wf.dataset_id
    )
    exec_dict = resolved_exec or dict(execution_payload)
    wf.last_execution = jsonable_encoder(exec_dict)
    wf.updated_at = datetime.now(timezone.utc)
    await db.commit()
    await db.refresh(wf)

    # Record history snapshot
    try:
        e_id = exec_dict.get("execution_id") or str(uuid.uuid4())
        await record_workflow_execution_history(
            db=db,
            workflow_id=workflow_id,
            execution_id=e_id,
            status_str=exec_dict.get("status", "SUCCESS"),
            total_duration_ms=exec_dict.get("total_duration_ms", 0.0),
            nodes=exec_dict.get("snapshot_nodes") or exec_dict.get("nodes") or wf.nodes or [],
            edges=exec_dict.get("snapshot_edges") or exec_dict.get("edges") or wf.edges or [],
            node_configs=exec_dict.get("snapshot_node_configs") or exec_dict.get("node_configs") or wf.node_configs or {},
            metrics=exec_dict.get("final_metrics") or exec_dict.get("metrics"),
            reports={
                "anomaly_summary": exec_dict.get("anomaly_summary"),
                "forecasting_summary": exec_dict.get("forecasting_summary"),
                "governance_summary": exec_dict.get("governance_summary"),
                "node_results": exec_dict.get("node_results"),
                "inference_schema": exec_dict.get("inference_schema"),
            },
            step_snapshots=exec_dict.get("step_snapshots"),
            logs=exec_dict.get("execution_logs") or exec_dict.get("logs"),
            run_label=wf.name
        )
    except Exception:
        pass

    wf.datasets = await resolve_all_workflow_datasets(
        db=db,
        primary_dataset_id=wf.dataset_id,
        primary_dataset_name=wf.dataset_name,
        nodes=wf.nodes or [],
        node_configs=wf.node_configs or {},
        edges=wf.edges or []
    )
    wf.workflow_id = wf.id
    wf.name = clean_workbook_name(wf.name) or wf.name
    return wf


@router.delete(
    "/{workflow_id}",
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(require_role("Tenant Admin", "Data Scientist"))]
)
async def delete_workflow(
    workflow_id: str,
    db: AsyncSession = Depends(get_db)
):
    """
    Soft-delete a saved pipeline workbook by ID (sets is_active=False, deleted_at=now).
    """
    result = await db.execute(select(Workflow).where(Workflow.id == workflow_id))
    wf = result.scalar_one_or_none()
    if not wf:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Workflow workbook '{workflow_id}' not found."
        )

    wf.is_active = False
    wf.deleted_at = datetime.now(timezone.utc)
    await db.commit()
    return {
        "status": "SOFT_DELETED",
        "workflow_id": workflow_id,
        "message": f"Workflow workbook '{workflow_id}' archived/soft-deleted successfully."
    }


@router.post(
    "/{workflow_id}/restore",
    response_model=WorkflowResponse,
    dependencies=[Depends(require_role("Tenant Admin", "Data Scientist"))]
)
async def restore_workflow(
    workflow_id: str,
    db: AsyncSession = Depends(get_db)
):
    """
    Restore a soft-deleted pipeline workbook back to active state.
    """
    result = await db.execute(select(Workflow).where(Workflow.id == workflow_id))
    wf = result.scalar_one_or_none()
    if not wf:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Workflow workbook '{workflow_id}' not found."
        )

    wf.is_active = True
    wf.deleted_at = None
    wf.updated_at = datetime.now(timezone.utc)
    await db.commit()
    await db.refresh(wf)
    wf.datasets = await resolve_all_workflow_datasets(
        db=db,
        primary_dataset_id=wf.dataset_id,
        primary_dataset_name=wf.dataset_name,
        nodes=wf.nodes or [],
        node_configs=wf.node_configs or {},
        edges=wf.edges or []
    )
    wf.workflow_id = wf.id
    wf.name = clean_workbook_name(wf.name) or wf.name
    return wf


# -------------------------------------------------------------
# DAG VALIDATION & EXECUTION ENDPOINTS
# -------------------------------------------------------------

def _keep_run_fingerprint(incoming: Any, current: Any) -> Any:
    """
    The last execution a save stores, with the fingerprint of what that run used (only the server
    writes it, see sub_workflows.run_definition_fields): kept from the stored run when it is the same
    run, else taken from the run kept in memory. Whether it matches the saved steps is set right after
    the save (refresh_ran_saved_definition).
    """
    if not isinstance(incoming, dict) or RUN_FINGERPRINT_KEY in incoming:
        return incoming
    if isinstance(current, dict) and incoming.get("execution_id") == current.get("execution_id"):
        kept = {k: current[k] for k in (RUN_FINGERPRINT_KEY, RAN_SAVED_KEY) if k in current}
        return {**incoming, **kept} if kept else incoming
    fp = _RUN_FINGERPRINTS.get(str(incoming.get("execution_id") or ""))
    return {**incoming, RUN_FINGERPRINT_KEY: fp} if fp else incoming


async def _after_workflow_saved(db: AsyncSession, wf: Workflow) -> None:
    """
    Runs after a workflow's graph was saved: updates its is_sub_workflow flag and, for a
    sub-process with a changed graph, stores a new version (see workflows/sub_workflows.py).
    Never makes the save itself fail.
    """
    try:
        await record_sub_workflow_version(db, wf)
        await db.refresh(wf)
    except Exception as e:
        logger.warning(f"Could not record sub-workflow version for workflow {getattr(wf, 'id', '?')}: {e}")
        await db.rollback()
        try:
            await db.refresh(wf)   # rollback expires wf; reload it so the caller can keep using it
        except Exception:
            pass


def _storable_config(config: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Node config as it should be saved in the DB: runtime-only values such as the
    DataFrame injected by preload_workflow_datasets are left out (they are not
    JSON and would make saving the workflow / execution history fail).
    """
    from backend.app.workflows.sub_workflows import is_runtime_config_key
    out = {}
    for k, v in (config or {}).items():
        if isinstance(v, (pd.DataFrame, pd.Series)) or is_runtime_config_key(k):
            continue
        out[k] = v
    return out


def workflow_graph_to_db_payload(workflow: WorkflowGraph) -> tuple:
    """Helper to convert WorkflowGraph instance to DB nodes, edges, and node_configs."""
    nodes_payload = []
    node_configs = {}
    for n in workflow.nodes:
        cfg = _storable_config(n.config)
        nodes_payload.append({
            "id": n.id,
            "recipe_id": n.recipe_id,
            "label": n.label or n.id,
            "content": n.label or n.id,
            "config": cfg
        })
        node_configs[n.id] = {
            "recipe_id": n.recipe_id,
            "label": n.label or n.id,
            "config": cfg
        }
    # Keep the port handles (e.g. join 'left'/'right') so a saved workflow re-runs identically
    edges_payload = [
        {
            "id": f"e_{e.source}_{e.target}",
            "source": e.source,
            "target": e.target,
            "source_handle": getattr(e, "source_handle", None),
            "target_handle": getattr(e, "target_handle", None),
        }
        for e in workflow.edges
    ]
    return nodes_payload, edges_payload, node_configs


def db_workflow_to_graph(wf: Workflow) -> WorkflowGraph:
    """Helper to convert a stored DB Workflow model into an executable WorkflowGraph."""
    import json
    from backend.app.engine.dag.graph import WorkflowNode, WorkflowEdge
    nodes = []
    saved_configs = wf.node_configs or {}
    if isinstance(saved_configs, str):
        try:
            saved_configs = json.loads(saved_configs)
        except Exception:
            saved_configs = {}

    raw_nodes = wf.nodes or []
    if isinstance(raw_nodes, str):
        try:
            raw_nodes = json.loads(raw_nodes)
        except Exception:
            raw_nodes = []

    for nd in raw_nodes:
        if not isinstance(nd, dict):
            continue
        nid = nd.get("id", "")
        n_cfg = saved_configs.get(nid, {}) if isinstance(saved_configs, dict) else {}
        recipe_id = nd.get("recipe_id") or (n_cfg.get("recipe_id") if isinstance(n_cfg, dict) else None) or "csv_loader"

        # Robust config extraction: handle nested {"config": {...}}, node's own config, or flat {...}
        if isinstance(nd.get("config"), dict) and nd["config"]:
            config = dict(nd["config"])
        elif isinstance(n_cfg, dict) and isinstance(n_cfg.get("config"), dict) and n_cfg["config"]:
            config = dict(n_cfg["config"])
        elif isinstance(n_cfg, dict) and n_cfg:
            config = {k: v for k, v in n_cfg.items() if k not in ("recipe_id", "label", "category", "position")}
        else:
            config = {}

        label = nd.get("label") or nd.get("content") or (n_cfg.get("label", nid) if isinstance(n_cfg, dict) else nid)
        nodes.append(WorkflowNode(id=nid, recipe_id=recipe_id, config=config, label=label))
    edges = [
        WorkflowEdge(
            source=ed["source"],
            target=ed["target"],
            source_handle=ed.get("source_handle") or ed.get("sourceHandle") or ed.get("source_port"),
            target_handle=ed.get("target_handle") or ed.get("targetHandle") or ed.get("target_port")
        )
        for ed in wf.edges or []
    ]
    ds_id = getattr(wf, "dataset_id", None)
    return WorkflowGraph(nodes=nodes, edges=edges, dataset_id=str(ds_id) if ds_id else None)


async def preload_workflow_datasets(
    workflow: WorkflowGraph,
    db: AsyncSession,
    tenant_id: Optional[int] = None,
    load_workflow_inputs_data: bool = True,
) -> None:
    """
    Preloads datasets for root loader nodes (e.g. csv_loader) and stored credentials for
    credential nodes in a workflow graph, injecting them directly into the node's config
    so DAGExecutor has the necessary runtime parameters without mutating or duplicating vault credentials.

    A sub-process's Workflow Inputs step gets the workflow's chosen dataset (or its own
    'dataset_id'), so the sub-process can be run and tested on its own with real data.
    load_workflow_inputs_data=False when preparing a sub-process for a parent: there the
    parent's table is used and loading the dataset would be wasted work.

    Run on its own, a sub-process also gets its parameters' default values filled into
    {{params.name}} (called from a parent, Add Workflow fills in the parent's values instead).
    """
    from backend.app.infrastructure.storage.storage_manager import storage_manager
    from backend.app.workflows.sub_workflows import START_ANCHOR_IDS, apply_parameter_defaults
    if load_workflow_inputs_data:
        apply_parameter_defaults(workflow)
    for node in workflow.nodes:
        cfg = dict(node.config or {})
        recipe = str(node.recipe_id or "").strip().lower()
        is_inputs_step = recipe in START_ANCHOR_IDS
        # Preload dataset if loader node, or the Workflow Inputs step of a sub-process run on its own
        if recipe in ("csv_loader", "dataset_loader", "file_ingestion") or (is_inputs_step and load_workflow_inputs_data):
            if "dataframe" not in cfg or cfg["dataframe"] is None:
                dataset_id = cfg.get("dataset_id") or getattr(node, "dataset_id", None)
                if not dataset_id and "dataset" in cfg:
                    dataset_id = cfg["dataset"]
                if not dataset_id and is_inputs_step:
                    dataset_id = getattr(workflow, "dataset_id", None)
                if dataset_id and db:
                    try:
                        ds_query = select(Dataset).where(Dataset.id == str(dataset_id))
                        if tenant_id is not None:
                            ds_query = ds_query.where(Dataset.tenant_id == tenant_id)
                        res = await db.execute(ds_query)
                        ds_obj = res.scalar_one_or_none()
                        if ds_obj and ds_obj.storage_path:
                            df_loaded = storage_manager.read_dataframe(
                                ds_obj.storage_path,
                                tenant_id if tenant_id is not None else ds_obj.tenant_id
                            )
                            cfg["dataframe"] = df_loaded
                            node.config = cfg
                    except Exception as ex:
                        logger.warning(f"Could not preload dataset '{dataset_id}' for node '{node.id}': {ex}")

        # Preload stored credential if credential_id is supplied
        cred_id = str(cfg.get("credential_id", "")).strip()
        if cred_id and db:
            from backend.app.credentials.service import CredentialService
            try:
                stored_cred = await CredentialService.get_credential_data(db=db, credential_id=cred_id, tenant_id=tenant_id)
                if stored_cred and isinstance(stored_cred, dict):
                    for ck, cv in stored_cred.items():
                        if ck in ("save_credential", "credential_name", "credential_id"):
                            continue
                        if ck not in cfg or not cfg[ck]:
                            cfg[ck] = cv
                    cfg["save_credential"] = False
                    node.config = cfg
            except Exception as cred_err:
                logger.warning(f"Could not preload credential '{cred_id}' for node '{node.id}': {cred_err}")


async def preload_workflow_credentials(
    workflow: WorkflowGraph,
    db: AsyncSession,
    tenant_id: Optional[int] = None
) -> None:
    """
    Preloads and resolves any vaulted credentials (credential_id) for nodes in the workflow graph,
    injecting the decrypted secrets in-memory into node.config so DAGExecutor can authenticate
    connectors (Gmail, MySQL, PostgreSQL, Snowflake, RabbitMQ, etc.) at runtime without the
    frontend having to send plaintext passwords in requests.
    """
    from backend.app.credentials.service import CredentialService
    for node in workflow.nodes:
        cfg = dict(node.config or {})
        cred_id = str(cfg.get("credential_id", "")).strip()
        if cred_id:
            try:
                stored = await CredentialService.get_credential_data(db=db, credential_id=cred_id, tenant_id=tenant_id)
                if stored and isinstance(stored, dict):
                    for k, v in stored.items():
                        if k not in cfg or not cfg[k]:
                            cfg[k] = v
                    node.config = cfg
            except Exception as e:
                logger.warning(f"Failed to preload credential '{cred_id}' for node '{node.id}': {e}")


@router.post(
    "/validate",
    response_model=Dict[str, Any],
    dependencies=[Depends(get_current_user)]
)
async def validate_workflow(workflow: WorkflowGraph):
    """
    Validate a workflow graph for cycle detection, valid node connectivity, schema requirements, and best-practice recommendations.
    """
    diag = workflow.get_diagnostics()
    next_execution_id = str(uuid.uuid4())
    job_manager.reserve_job(next_execution_id)
    return {
        "execution_id": next_execution_id,
        "valid": diag["is_valid"],
        "errors": diag["errors"],
        "warnings": diag["warnings"],
        "recommendations": diag["recommendations"]
    }


@router.post(
    "/{workflow_id}/validate",
    response_model=Dict[str, Any],
    dependencies=[Depends(get_current_user)]
)
async def validate_workflow_by_id(
    workflow_id: str,
    db: AsyncSession = Depends(get_db)
):
    """
    Validate an existing saved pipeline workbook by ID directly from the database.
    """
    result = await db.execute(select(Workflow).where(Workflow.id == workflow_id))
    wf = result.scalar_one_or_none()
    if not wf:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Workflow workbook '{workflow_id}' not found."
        )

    graph = db_workflow_to_graph(wf)
    diag = graph.get_diagnostics()
    next_execution_id = str(uuid.uuid4())
    job_manager.reserve_job(next_execution_id)
    return {
        "execution_id": next_execution_id,
        "workflow_id": workflow_id,
        "name": wf.name,
        "valid": diag["is_valid"],
        "errors": diag["errors"],
        "warnings": diag["warnings"],
        "recommendations": diag["recommendations"]
    }


async def _autosave_workflow(
    db: AsyncSession,
    workflow: WorkflowGraph,
    target_id: Optional[str],
    workflow_name: Optional[str],
) -> str:
    """Saves (creates or updates) the workflow before a run; returns its ID. Shared by /execute and /async-execute."""
    target_id = target_id or str(uuid.uuid4())
    nodes_payload, edges_payload, node_configs = workflow_graph_to_db_payload(workflow)
    
    ds_id, ds_name = await resolve_workflow_dataset(
        db=db,
        dataset_id=workflow.dataset_id,
        dataset_name=workflow.dataset_name,
        nodes=nodes_payload,
        node_configs=node_configs
    )

    result = await db.execute(select(Workflow).where(Workflow.id == target_id))
    wf = result.scalar_one_or_none()

    clean_nodes, clean_node_configs = sanitize_vaulted_node_configs(nodes_payload, node_configs, existing_wf=wf)
    if wf:
        incoming_name = workflow_name or workflow.name
        clean_incoming_name = strip_run_label_from_name(incoming_name) if incoming_name else None
        if clean_incoming_name and not (is_generic_workbook_name(clean_incoming_name) and not is_generic_workbook_name(wf.name)):
            wf.name = clean_incoming_name
        elif incoming_name and not (is_generic_workbook_name(incoming_name) and not is_generic_workbook_name(wf.name)):
            wf.name = incoming_name
        if ds_id is not None:
            wf.dataset_id = ds_id
        if ds_name is not None:
            wf.dataset_name = ds_name
        wf.nodes = clean_nodes
        wf.edges = edges_payload
        wf.node_configs = clean_node_configs
        wf.is_active = True
        wf.deleted_at = None
        wf.updated_at = datetime.now(timezone.utc)
    else:
        # never reuse an ID that exists in another tenant
        target_id = await _unused_id(db, Workflow, target_id)
        raw_name = workflow.name or workflow_name
        clean_name = strip_run_label_from_name(raw_name) if raw_name else None
        wf = Workflow(
            id=target_id,
            name=clean_name or raw_name or "Auto-Saved Pipeline",
            description="Auto-saved during execution run",
            dataset_id=ds_id,
            dataset_name=ds_name,
            nodes=clean_nodes,
            edges=edges_payload,
            node_configs=clean_node_configs,
            is_active=True
        )
        db.add(wf)
    await db.commit()
    await _after_workflow_saved(db, wf)

    return target_id


# execution_id -> fingerprint of what that run used, so a later Save can tell whether the run it
# stores used the steps being saved (see _keep_run_fingerprint). Kept in memory like the run results.
_RUN_FINGERPRINTS: Dict[str, str] = {}
_MAX_RUN_FINGERPRINTS = 500


def _remember_run(execution_id: Any, fingerprint: Optional[str]) -> None:
    if not execution_id or not fingerprint:
        return
    _RUN_FINGERPRINTS[str(execution_id)] = fingerprint
    while len(_RUN_FINGERPRINTS) > _MAX_RUN_FINGERPRINTS:
        _RUN_FINGERPRINTS.pop(next(iter(_RUN_FINGERPRINTS)), None)


def _run_fingerprint(workflow: WorkflowGraph) -> str:
    """What a run uses (see sub_workflows.logic_fingerprint). Call it before the preload_* steps."""
    return logic_fingerprint(*workflow_graph_to_db_payload(workflow))


UNSAVED_RUN_NOTE = (
    "Not saved to the run history: the workflow has unsaved changes. Save it to keep its runs."
)
NOT_STORED_RUN_NOTE = "Not in the run history yet: save the workflow to keep this run."


def _note_not_stored(result: Any) -> Any:
    """The response with a note that the run isn't stored yet. A copy: the result kept in memory
    (stored by the next save) must not carry the note."""
    logs = getattr(result, "logs", None)
    if not isinstance(logs, list) or NOT_STORED_RUN_NOTE in logs or not hasattr(result, "model_copy"):
        return result
    return result.model_copy(update={"logs": logs + [NOT_STORED_RUN_NOTE]})


def _skip_unsaved_run(result: Any, fields: Dict[str, Any], workflow_id: Any) -> bool:
    """
    A run of a canvas with unsaved changes is shown but not stored: no history entry, and the
    workflow's last execution stays the last run of the saved workflow. Returns True to skip.
    """
    if fields.get(RAN_SAVED_KEY) is not False:
        return False
    logger.info(f"Run {getattr(result, 'execution_id', '?')} of workflow {workflow_id} not stored: unsaved changes")
    logs = getattr(result, "logs", None)
    if isinstance(logs, list) and UNSAVED_RUN_NOTE not in logs:
        logs.append(UNSAVED_RUN_NOTE)
    return True


async def _persist_execution(
    db: AsyncSession,
    workflow: WorkflowGraph,
    result: Any,
    target_id: Optional[str],
    run_fingerprint: Optional[str] = None,
) -> bool:
    """
    After a run of a saved workflow: stores it as the workflow's last execution and records
    an immutable history entry. Shared by /execute and /async-execute. Returns True if saved.
    run_fingerprint: _run_fingerprint(workflow) taken before preloading.
    """
    if not target_id:
        return False
    try:
        res_wf = await db.execute(select(Workflow).where(Workflow.id == target_id))
        wf_rec = res_wf.scalar_one_or_none()
        if wf_rec:
            run_fields = run_definition_fields(run_fingerprint or _run_fingerprint(workflow), wf_rec)
            if _skip_unsaved_run(result, run_fields, target_id):
                return False
            exec_nodes_payload, exec_edges_payload, exec_node_configs = (
                workflow_graph_to_db_payload(workflow)
            )
            exec_nodes_payload, exec_node_configs = sanitize_vaulted_node_configs(
                exec_nodes_payload, exec_node_configs, existing_wf=wf_rec
            )
            safe_node_results = [
                nr.model_dump() if hasattr(nr, "model_dump") else (nr.dict() if hasattr(nr, "dict") else nr)
                for nr in (result.node_results or [])
            ]
            wf_rec.last_execution = jsonable_encoder({
                "execution_id": result.execution_id,
                "status": result.status,
                "total_duration_ms": result.total_duration_ms,
                "final_metrics": result.final_metrics,
                "anomaly_summary": result.anomaly_summary,
                "forecasting_summary": result.forecasting_summary,
                "governance_summary": result.governance_summary,
                "node_results": safe_node_results,
                "execution_logs": result.logs,
                "step_snapshots": result.step_snapshots,
                "inference_schema": getattr(result, "inference_schema", None),
                "snapshot_nodes": exec_nodes_payload,
                "snapshot_edges": exec_edges_payload,
                "snapshot_node_configs": exec_node_configs,
                **run_fields,
            })
            keep_updated_at(wf_rec)            # a run is not an edit
            await db.commit()

            # Record immutable history snapshot
            try:
                await record_workflow_execution_history(
                    db=db,
                    workflow_id=target_id,
                    execution_id=result.execution_id,
                    status_str=result.status,
                    total_duration_ms=result.total_duration_ms or 0.0,
                    nodes=exec_nodes_payload,
                    edges=exec_edges_payload,
                    node_configs=exec_node_configs,
                    metrics=result.final_metrics,
                    reports={
                        "anomaly_summary": result.anomaly_summary,
                        "forecasting_summary": result.forecasting_summary,
                        "governance_summary": result.governance_summary,
                        "node_results": safe_node_results,
                        "inference_schema": getattr(result, "inference_schema", None),
                    },
                    step_snapshots=result.step_snapshots,
                    logs=result.logs,
                    run_label=None
                )
            except Exception as e:
                logger.exception(f"Failed to record execution history for workflow {target_id}: {e}")
    except Exception as e:
        logger.warning(f"Could not persist workflow execution state to DB for {target_id}: {e}")
        return False
    return True


# Background tasks that save async runs to the DB when they finish (kept referenced until done)
_PERSIST_TASKS: set = set()

_RECENT_EXECUTION_RESULTS: Dict[str, Any] = {}
_RECENT_EXECUTION_TENANTS: Dict[str, Optional[int]] = {}
_MAX_RECENT_RESULTS = 100
_TENANT_UNSET = object()


def _normalize_tenant_id(tid: Any) -> Optional[int]:
    if tid is None:
        return None
    try:
        return int(tid)
    except (ValueError, TypeError):
        return None


def _cache_recent_execution_result(execution_id: str, result: Any, tenant_id: Any = _TENANT_UNSET) -> None:
    try:
        if execution_id and result:
            owner_tid = _normalize_tenant_id(get_current_tenant_id() if tenant_id is _TENANT_UNSET else tenant_id)
            if execution_id in _RECENT_EXECUTION_TENANTS and _RECENT_EXECUTION_TENANTS[execution_id] != owner_tid:
                logger.warning(f"Refusing to overwrite recent execution cache '{execution_id}' of another tenant")
                return
            _RECENT_EXECUTION_RESULTS[execution_id] = result
            _RECENT_EXECUTION_TENANTS[execution_id] = owner_tid
            if len(_RECENT_EXECUTION_RESULTS) > _MAX_RECENT_RESULTS:
                oldest = next(iter(_RECENT_EXECUTION_RESULTS))
                _RECENT_EXECUTION_RESULTS.pop(oldest, None)
                _RECENT_EXECUTION_TENANTS.pop(oldest, None)
    except Exception:
        pass


def _get_recent_execution_result(execution_id: str) -> Any:
    """Return cached execution result only when it belongs to the current tenant."""
    if not execution_id:
        return None
    cur_tid = _normalize_tenant_id(get_current_tenant_id())
    if execution_id in _RECENT_EXECUTION_TENANTS:
        if _RECENT_EXECUTION_TENANTS[execution_id] != cur_tid:
            return None
        return _RECENT_EXECUTION_RESULTS.get(execution_id)
    res = _RECENT_EXECUTION_RESULTS.get(execution_id)
    if res is None:
        return None
    owner_tid = _normalize_tenant_id(
        getattr(res, "tenant_id", None) if not isinstance(res, dict) else res.get("tenant_id")
    )
    if owner_tid != cur_tid:
        return None
    return res


def _persist_when_finished(job_id: str, workflow: WorkflowGraph, target_id: str,
                           run_fingerprint: Optional[str] = None) -> None:
    """
    Runs on the server's event loop (inside the caller's tenant context): waits for the
    background job to finish, then saves it exactly like /execute does (last execution
    + history). The job only reports done=true to the frontend after this has run.
    """
    from backend.app.infrastructure.database.session import AsyncSessionLocal
    future = job_manager.job_futures.get(job_id)
    owner_tid = get_current_tenant_id()

    async def _finalize():
        saved = False
        try:
            if future is not None:
                await asyncio.wrap_future(future)
            job = job_manager.get_job(job_id)
            result = job.get("result") if job else None
            if result is not None:
                _cache_recent_execution_result(job_id, result, tenant_id=owner_tid)
                async with AsyncSessionLocal() as session:
                    saved = await _persist_execution(session, workflow, result, target_id, run_fingerprint)
        except Exception as e:
            logger.warning(f"Could not save async run {job_id} of workflow {target_id}: {e}")
        finally:
            job_manager.mark_persisted(job_id, saved)

    task = asyncio.create_task(_finalize())
    _PERSIST_TASKS.add(task)
    task.add_done_callback(_PERSIST_TASKS.discard)


_ALLOW_PARALLEL_DESC = ("Run even if this workflow already has a run in progress. Default false: a saved workflow "
                        "runs once at a time and a second start gets 409 with the running job's id to follow.")


def _already_running(e: DuplicateRunError) -> HTTPException:
    """409 for a workflow that already has a run in progress; detail carries that run (active_job_id)."""
    return HTTPException(status_code=status.HTTP_409_CONFLICT, detail=e.detail())


def _claim_sync_run(target_id: Optional[str], execution_id: str, allow_parallel: bool) -> bool:
    """Claims the workflow for a synchronous run (/execute); True when a claim was made."""
    if not target_id or allow_parallel:
        return False
    try:
        job_manager.claim_run(str(target_id), execution_id, trigger_type="sync_execute", sync=True)
    except DuplicateRunError as e:
        raise _already_running(e)
    return True


@router.post(
    "/execute",
    response_model=WorkflowExecutionResult,
    dependencies=[Depends(require_role("Tenant Admin", "Data Scientist", "ML Engineer"))]
)
async def execute_workflow(
    workflow: WorkflowGraph,
    include_node_outputs: bool = Query(False, description="Opt-in to include full raw data of every node (default: false for lean response)"),
    auto_save: bool = Query(False, description="Automatically upsert/save current workflow to DB before executing"),
    workflow_id: Optional[str] = Query(None, description="Optional workflow ID to link in execution result"),
    workflow_name: Optional[str] = Query(None, description="Optional workflow title if auto-saving to DB"),
    resume_from: Optional[str] = Query(None, description=_RESUME_QUERY_DESC),
    allow_parallel: bool = Query(False, description=_ALLOW_PARALLEL_DESC),
    request: Request = None,
    db: AsyncSession = Depends(get_db)
):
    """
    Execute a full workflow DAG end-to-end synchronously.
    Execution does NOT auto-save to DB by default; workflows and execution results are saved via the Save Workbook endpoint.
    """
    target_id = (
        workflow_id
        or getattr(workflow, "workflow_id", None)
        or getattr(workflow, "id", None)
        or getattr(workflow, "pipeline_id", None)
    )
    if not target_id:
        target_id = extract_workflow_id_from_context(request)
    if not target_id:
        target_id = await _find_workflow_id_by_name(db, workflow.name)
    if auto_save:
        target_id = await _autosave_workflow(db, workflow, target_id, workflow_name)

    _require_resumable(resume_from)
    execution_id = str(uuid.uuid4())
    claimed = _claim_sync_run(target_id, execution_id, allow_parallel)
    try:
        if target_id:
            set_current_workflow_id(str(target_id))
        set_current_execution_id(str(execution_id))
        tid = get_current_tenant_id()
        restore_run_secrets(workflow, await _load_saved_workflow(db, target_id))
        run_fp = _run_fingerprint(workflow)
        hydrate_errors = await hydrate_sub_workflow_inputs_from_parent(workflow=workflow, db=db)
        if hydrate_errors:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="; ".join(hydrate_errors),
            )
        await preload_workflow_datasets(workflow=workflow, db=db, tenant_id=tid)
        await preload_workflow_credentials(workflow=workflow, db=db, tenant_id=tid)
        await preload_sub_workflows(workflow, db=db, tenant_id=tid, call_stack=[str(target_id)] if target_id else ())

        result = DAGExecutor.execute_workflow(
            execution_id=execution_id,
            workflow=workflow,
            include_node_outputs=include_node_outputs,
            resume_from=resume_from,
            context={
                "workflow_id": str(target_id) if target_id else None,
                "execution_id": str(execution_id),
                "session_id": get_current_session_id(),
            }
        )
    finally:
        if claimed:
            job_manager.release_run(str(target_id), execution_id)
    if target_id:
        result.workflow_id = target_id

    # Cache execution result in memory for lookup if user subsequently saves the workbook or previews nodes
    _cache_recent_execution_result(result.execution_id, result)
    try:
        job_manager.register_job_result(result.execution_id, result, workflow_id=target_id)
    except Exception:
        pass

    _remember_run(result.execution_id, run_fp)
    # A run is not a save: the result is kept in memory and stored when the workflow is saved
    # (POST/PUT /workflows picks it up). auto_save=true saved the workflow first, so it is stored now.
    if auto_save:
        await _persist_execution(db, workflow, result, target_id, run_fp)
    elif target_id:
        result = _note_not_stored(result)
    return result


@router.post(
    "/{workflow_id}/execute",
    response_model=WorkflowExecutionResult,
    dependencies=[Depends(require_role("Tenant Admin", "Data Scientist", "ML Engineer"))]
)
async def execute_workflow_by_id(
    workflow_id: str,
    workflow: Optional[WorkflowGraph] = None,
    include_node_outputs: bool = Query(False, description="Opt-in to include full raw data of every node"),
    auto_save: bool = Query(False, description="Automatically save updated graph and execution to DB"),
    resume_from: Optional[str] = Query(None, description=_RESUME_QUERY_DESC),
    allow_parallel: bool = Query(False, description=_ALLOW_PARALLEL_DESC),
    db: AsyncSession = Depends(get_db)
):
    """
    Execute an existing workflow directly by ID.
    If an updated workflow graph body is provided and auto_save=True, it updates the saved record in the database first.
    If no body is passed, it executes the saved configuration from the database.
    """
    result = await db.execute(select(Workflow).where(Workflow.id == workflow_id))
    wf = result.scalar_one_or_none()
    if not wf:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Workflow workbook '{workflow_id}' not found."
        )

    if workflow is not None:
        restore_run_secrets(workflow, wf)     # the browser sends secrets masked or leaves them out
        if auto_save:
            nodes_payload, edges_payload, node_configs = workflow_graph_to_db_payload(workflow)
            nodes_payload, node_configs = sanitize_vaulted_node_configs(nodes_payload, node_configs, existing_wf=wf)
            ds_id, ds_name = await resolve_workflow_dataset(
                db=db,
                dataset_id=workflow.dataset_id,
                dataset_name=workflow.dataset_name,
                nodes=nodes_payload,
                node_configs=node_configs
            )
            if ds_id is not None:
                wf.dataset_id = ds_id
            if ds_name is not None:
                wf.dataset_name = ds_name
            wf.nodes = nodes_payload
            wf.edges = edges_payload
            wf.node_configs = node_configs
            wf.is_active = True
            wf.deleted_at = None
            wf.updated_at = datetime.now(timezone.utc)
            await db.commit()
            await _after_workflow_saved(db, wf)
        graph_to_execute = workflow
    else:
        graph_to_execute = db_workflow_to_graph(wf)

    _require_resumable(resume_from)
    execution_id = str(uuid.uuid4())
    claimed = _claim_sync_run(workflow_id, execution_id, allow_parallel)
    try:
        tid = get_current_tenant_id()
        run_fp = _run_fingerprint(graph_to_execute)
        await preload_workflow_datasets(workflow=graph_to_execute, db=db, tenant_id=tid)
        await preload_workflow_credentials(workflow=graph_to_execute, db=db, tenant_id=tid)
        await preload_sub_workflows(graph_to_execute, db=db, tenant_id=tid, call_stack=[str(workflow_id)])

        exec_result = DAGExecutor.execute_workflow(
            execution_id=execution_id,
            workflow=graph_to_execute,
            include_node_outputs=include_node_outputs,
            resume_from=resume_from
        )
    finally:
        if claimed:
            job_manager.release_run(str(workflow_id), execution_id)
    exec_result.workflow_id = workflow_id

    _cache_recent_execution_result(exec_result.execution_id, exec_result)
    try:
        job_manager.register_job_result(exec_result.execution_id, exec_result, workflow_id=workflow_id)
    except Exception:
        pass

    # A canvas sent without auto_save is a run, not a save: kept in memory and stored when the
    # workflow is saved. No body (the saved workflow, e.g. from an API caller) or auto_save: stored now.
    _remember_run(exec_result.execution_id, run_fp)
    if workflow is not None and not auto_save:
        return _note_not_stored(exec_result)
    run_fields = run_definition_fields(run_fp, wf)
    if _skip_unsaved_run(exec_result, run_fields, workflow_id):
        return exec_result
    try:
        exec_nodes_payload, exec_edges_payload, exec_node_configs = (
            workflow_graph_to_db_payload(graph_to_execute)
        )
        safe_node_results = [
            nr.model_dump() if hasattr(nr, "model_dump") else (nr.dict() if hasattr(nr, "dict") else nr)
            for nr in (exec_result.node_results or [])
        ]
        wf.last_execution = jsonable_encoder({
            "execution_id": exec_result.execution_id,
            "status": exec_result.status,
            "total_duration_ms": exec_result.total_duration_ms,
            "final_metrics": exec_result.final_metrics,
            "anomaly_summary": exec_result.anomaly_summary,
            "forecasting_summary": exec_result.forecasting_summary,
            "governance_summary": exec_result.governance_summary,
            "node_results": safe_node_results,
            "execution_logs": exec_result.logs,
            "step_snapshots": exec_result.step_snapshots,
            "inference_schema": getattr(exec_result, "inference_schema", None),
            "snapshot_nodes": exec_nodes_payload,
            "snapshot_edges": exec_edges_payload,
            "snapshot_node_configs": exec_node_configs,
            **run_fields,
        })
        keep_updated_at(wf)                    # a run is not an edit
        await db.commit()

        # Record immutable history snapshot
        try:
            await record_workflow_execution_history(
                db=db,
                workflow_id=workflow_id,
                execution_id=exec_result.execution_id,
                status_str=exec_result.status,
                total_duration_ms=exec_result.total_duration_ms or 0.0,
                nodes=exec_nodes_payload,
                edges=exec_edges_payload,
                node_configs=exec_node_configs,
                metrics=exec_result.final_metrics,
                reports={
                    "anomaly_summary": exec_result.anomaly_summary,
                    "forecasting_summary": exec_result.forecasting_summary,
                    "governance_summary": exec_result.governance_summary,
                    "node_results": safe_node_results,
                    "inference_schema": getattr(exec_result, "inference_schema", None),
                },
                step_snapshots=exec_result.step_snapshots,
                logs=exec_result.logs,
                run_label=None
            )
        except Exception as e:
            logger.exception(f"Failed to record execution history for workflow {workflow_id}: {e}")
    except Exception as e:
        logger.warning(f"Could not persist workflow execution state to DB for {workflow_id}: {e}")

    return exec_result


@router.post(
    "/async-execute",
    dependencies=[Depends(require_role("Tenant Admin", "Data Scientist", "ML Engineer"))]
)
async def submit_async_workflow(
    workflow: WorkflowGraph,
    include_node_outputs: bool = Query(False, description="Opt-in to include full raw data of every node"),
    auto_save: bool = Query(False, description="Save/update the workflow before running (same as /execute)"),
    workflow_id: Optional[str] = Query(None, description="Workflow ID to link the run to (same as /execute)"),
    workflow_name: Optional[str] = Query(None, description="Workflow title when auto-saving"),
    resume_from: Optional[str] = Query(None, description=_RESUME_QUERY_DESC),
    execution_id: Optional[str] = Query(None, description="Optional id chosen by the frontend (e.g. a UUID). Lets it call GET /jobs/{execution_id}/logs for live logs while this call is still running. Must be unused."),
    wait: bool = Query(True, description="True (default): run in the background worker pool and return the SAME response as /execute once finished (single call). False: return a job_id immediately and follow it via /jobs/{job_id}/logs or /stream."),
    allow_parallel: bool = Query(False, description=_ALLOW_PARALLEL_DESC),
    request: Request = None,
    db: AsyncSession = Depends(get_db),
):
    """
    Runs the workflow in the background worker pool (same engine as /execute).

    Live logs: pass your own execution_id and poll GET /jobs/{execution_id}/logs while this call runs.

    wait=true (default): the call returns when the run is finished, with exactly the
    same response body as /execute (final_metrics, forecasting_summary, node_results,
    step_snapshots, logs, ...). Like /execute, the run is only stored (last execution / history) when the
    workflow is saved afterwards, or right away with auto_save=true.

    wait=false: starts the run in the background and returns immediately with a job_id.
    Takes the same options as /execute (auto_save, workflow_id, workflow_name, resume_from).

    Follow the job with GET /jobs/{job_id}/logs (polling) or /jobs/{job_id}/stream (SSE):
    live logs and node status while it runs; when "done" is true the same response also
    contains "result" (exactly what /execute returns) and, if it failed, "resume_info".
    A run is stored when the workflow is saved (or with auto_save=true); the job reports saved_to_history.
    """
    # target_id = (
    #     workflow_id
    #     or getattr(workflow, "workflow_id", None)
    #     or getattr(workflow, "id", None)
    #     or getattr(workflow, "pipeline_id", None)
    # )
    # if not target_id:
    #     target_id = extract_workflow_id_from_context(request)
    # if auto_save:
    #     target_id = await _autosave_workflow(db, workflow, target_id, workflow_name)

    # _require_resumable(resume_from)
    # if execution_id is not None and not re.fullmatch(r"[A-Za-z0-9_-]{8,64}", execution_id):
    #     raise HTTPException(status_code=400, detail="execution_id must be 8-64 characters: letters, digits, '-' or '_'.")
    # # Same dataset preloading as the synchronous /execute (loads the caller's own datasets)
    # await preload_workflow_datasets(workflow=workflow, db=db, tenant_id=get_current_tenant_id())
    # try:
    #     job_id = job_manager.submit_job(
    #         workflow=workflow,
    #         trigger_type="api_async",
    #         include_node_outputs=include_node_outputs,
    #         resume_from=resume_from,
    #         workflow_id=target_id,
    #         job_id=execution_id,
    #     )
    # except ValueError as e:
    #     raise HTTPException(status_code=409, detail=str(e))

    if execution_id is not None and not re.fullmatch(r"[A-Za-z0-9_-]{8,64}", execution_id):
        raise HTTPException(status_code=400, detail="execution_id must be 8-64 characters: letters, digits, '-' or '_'.")
    reserved_here = False
    if execution_id is not None:
        try:
            job_manager.reserve_job(execution_id)
            reserved_here = True
        except ValueError as e:
            raise HTTPException(status_code=409, detail=str(e))
    try:
        target_id = (
            workflow_id
            or getattr(workflow, "workflow_id", None)
            or getattr(workflow, "id", None)
            or getattr(workflow, "pipeline_id", None)
        )
        if not target_id:
            target_id = extract_workflow_id_from_context(request)
        if not target_id:
            target_id = await _find_workflow_id_by_name(db, workflow.name)
        if auto_save:
            target_id = await _autosave_workflow(db, workflow, target_id, workflow_name)

        _require_resumable(resume_from)
        restore_run_secrets(workflow, await _load_saved_workflow(db, target_id))
        run_fp = _run_fingerprint(workflow)
        hydrate_errors = await hydrate_sub_workflow_inputs_from_parent(workflow=workflow, db=db)
        if hydrate_errors:
            if reserved_here:
                job_manager.release_reservation(execution_id)
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content={"detail": "; ".join(hydrate_errors), "errors": hydrate_errors},
            )
        await preload_workflow_datasets(workflow=workflow, db=db, tenant_id=get_current_tenant_id())
        await preload_workflow_credentials(workflow=workflow, db=db, tenant_id=get_current_tenant_id())
        await preload_sub_workflows(
            workflow, db=db, tenant_id=get_current_tenant_id(),
            call_stack=[str(target_id)] if target_id else (),
        )
        try:
            job_id = job_manager.submit_job(
                workflow=workflow,
                trigger_type="api_async",
                include_node_outputs=include_node_outputs,
                resume_from=resume_from,
                workflow_id=target_id,
                job_id=execution_id,
                allow_parallel=allow_parallel is True,
            )
        except DuplicateRunError as e:
            raise _already_running(e)
        except ValueError as e:
            raise HTTPException(status_code=409, detail=str(e))
    except Exception:
        if reserved_here:
            job_manager.release_reservation(execution_id)
        raise

    _remember_run(job_id, run_fp)
    if target_id and auto_save:
        _persist_when_finished(job_id, workflow, target_id, run_fp)
    elif target_id:
        job_manager.mark_persisted(job_id, False)   # not stored until the workflow is saved

    if wait:
        # Wait for the worker thread without blocking the server's event loop
        future = job_manager.job_futures.get(job_id)
        if future is not None:
            await asyncio.wrap_future(future)
        # A run of a saved workflow is only complete once it has been written to the DB
        for _ in range(1200):  # up to ~60s
            job = job_manager.get_job(job_id) or {}
            if not (job.get("needs_persist") and job.get("persisted") is None):
                break
            await asyncio.sleep(0.05)
        job = job_manager.get_job(job_id) or {}
        result = job.get("result")
        if result is None:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=job.get("error") or "Workflow execution failed before producing a result.",
            )
        if target_id and not auto_save:
            result = _note_not_stored(result)
        return result

    return {
        "job_id": job_id,
        "execution_id": job_id,
        "workflow_id": target_id,
        "status": "PENDING",
        "resumed_from": resume_from,
        "logs_url": f"/api/v1/workflows/jobs/{job_id}/logs",
        "stream_url": f"/api/v1/workflows/jobs/{job_id}/stream",
        "message": "Workflow execution dispatched to background worker pool."
    }




_WS_ALLOWED_ROLES = ("Tenant Admin", "Data Scientist", "ML Engineer")


@ws_router.websocket("/ws/execute")
async def execute_workflow_ws(websocket: WebSocket):
    """
    ONE WebSocket connection per run: live logs while it runs, then the full result.

    Client -> server, first message (JSON), within 30s:
        {"type": "start",
         "token": "<access token>",            # browsers cannot set headers on a WebSocket
         "workflow": { ...same body as /execute... },
         "options": {"execution_id": "<uuid>", "auto_save": false, "workflow_id": null,
                     "workflow_name": null, "include_node_outputs": false, "resume_from": null}}
    Server -> client, in order:
        {"type": "started",     "job_id": ..., "execution_id": ..., ...}
        {"type": "progress",    ...}   (repeats: new log lines, node_status, current_node, progress)
        {"type": "resume_info", ...}   (only when the run failed)
        {"type": "result",      "data": <exactly what /execute returns>}
        {"type": "done",        "job_id": ..., "status": ...}
    On a problem: {"type": "error", "status": <http-like code>, "detail": "..."} then the socket closes.
    If the client disconnects the run keeps going; it can still be followed with GET /jobs/{id}/logs.
    """
    await websocket.accept()

    async def _send(payload: Dict[str, Any]) -> None:
        await websocket.send_json(jsonable_encoder(payload))

    async def _fail(code: int, detail: Any, close_code: int) -> None:
        try:
            await _send({"type": "error", "status": code, "detail": detail})
            await websocket.close(code=close_code)
        except Exception:
            pass

    try:
        # 1) first message = start frame (auth + workflow + options)
        try:
            msg = await asyncio.wait_for(websocket.receive_json(), timeout=30)
        except asyncio.TimeoutError:
            return await _fail(408, "No start message received within 30 seconds.", 4408)
        except ValueError:
            return await _fail(400, "The first message must be JSON.", 4400)
        if not isinstance(msg, dict) or msg.get("type") != "start":
            return await _fail(400, "The first message must be {\"type\": \"start\", ...}.", 4400)

        # 2) same checks as the HTTP endpoint: live session, allowed role, caller's tenant.
        #    The browser sends the HttpOnly `sid` cookie on the WS handshake; fall back to
        #    an explicit sid in the start frame (service clients / non-browser callers).
        sid = websocket.cookies.get("sid") or str(msg.get("token") or "").removeprefix("Bearer ").strip()
        try:
            user = await resolve_session(sid)
        except HTTPException as e:
            return await _fail(e.status_code, str(e.detail), 4401)
        if not user.has_role(*_WS_ALLOWED_ROLES):
            return await _fail(403, "Your role is not allowed to execute workflows.", 4403)
        set_current_tenant_id(user.tenant_id)

        try:
            workflow = WorkflowGraph.model_validate(msg.get("workflow") or {})
        except Exception as e:
            return await _fail(422, f"Invalid workflow: {e}", 4422)

        # 3) start the run in the background worker pool (same path as /async-execute)
        opts = msg.get("options") or {}
        try:
            async with AsyncSessionLocal() as db:
                submitted = await submit_async_workflow(
                    workflow=workflow,
                    include_node_outputs=bool(opts.get("include_node_outputs", False)),
                    auto_save=bool(opts.get("auto_save", False)),
                    workflow_id=opts.get("workflow_id"),
                    workflow_name=opts.get("workflow_name"),
                    resume_from=opts.get("resume_from"),
                    execution_id=opts.get("execution_id"),
                    wait=False,
                    allow_parallel=bool(opts.get("allow_parallel", False)),
                    request=None,
                    db=db,
                )
        except HTTPException as e:
            # a dict detail (409 already_running carries the active job) is sent as it is
            detail = e.detail if isinstance(e.detail, dict) else str(e.detail)
            return await _fail(e.status_code, detail, 4000 + e.status_code % 1000)

        job_id = submitted["job_id"]
        await _send({"type": "started", **submitted})

        # 4) stream progress until the run is finished (and saved), then the result
        since, last_state, last_sent = 0, None, time.monotonic()
        while True:
            progress = job_manager.get_job_progress(job_id, since=since)
            if progress is None:
                return await _fail(404, f"Job '{job_id}' not found.", 4404)
            since = progress["next_since"]

            if progress["done"]:
                result = progress.pop("result", None)
                resume = progress.pop("resume_info", None)
                await _send({"type": "progress", **progress})
                if resume is not None:
                    await _send({"type": "resume_info", "data": resume})
                await _send({"type": "result", "data": result})
                await _send({"type": "done", "job_id": job_id, "status": progress["status"]})
                await websocket.close()
                return

            state = (progress["status"], progress["current_node"], _json.dumps(progress["node_status"], sort_keys=True))
            if progress["logs"] or state != last_state:
                await _send({"type": "progress", **progress})
                last_state, last_sent = state, time.monotonic()
            elif time.monotonic() - last_sent > 15:
                await _send({"type": "ping"})  # keeps proxies from closing an idle connection
                last_sent = time.monotonic()
            await asyncio.sleep(0.5)
    except (WebSocketDisconnect, RuntimeError):
        # client went away; the run itself keeps going in the worker pool
        return


@router.post("/trigger/{webhook_path}")
async def trigger_webhook(
    webhook_path: str,
    payload: Union[List[Dict[str, Any]], Dict[str, Any]] = Body(...)
):
    """
    Inbound Webhook Trigger Endpoint (n8n / Boomi pattern).
    Receives external HTTP JSON payloads, normalizes into a DataFrame, and returns trigger receipt.
    """
    if isinstance(payload, list):
        df = pd.json_normalize(payload)
    else:
        df = pd.json_normalize([payload])

    return {
        "status": "TRIGGERED",
        "webhook_path": webhook_path,
        "records_ingested": len(df),
        "columns_received": list(df.columns),
        "sample_preview": df.head(3).to_dict(orient="records")
    }


@router.post("/autowire")
async def autowire_workflow_nodes(payload: Dict[str, Any] = Body(...)):
    """
    Auto-Wire DAG Endpoint. Automatically links whiteboard nodes into an intelligent pipeline DAG.
    """
    from backend.app.recommendation.router import autowire_nodes, AutoWireRequest
    nodes = payload.get("nodes", [])
    return await autowire_nodes(AutoWireRequest(nodes=nodes))


async def _get_execution_node_dataframe(
    db: AsyncSession,
    execution_id: str,
    node_id: str
) -> Optional[pd.DataFrame]:
    """Helper to locate, load, or reconstruct any node's full DataFrame for an execution run."""
    from backend.app.infrastructure.storage.storage_manager import storage_manager
    from backend.app.core.tenant_context import tenant_cache_dir

    def _extract_df(node_output_map: Dict[str, Any]) -> Optional[pd.DataFrame]:
        if not isinstance(node_output_map, dict) or node_id not in node_output_map:
            return None
        target_out = node_output_map[node_id]
        if not isinstance(target_out, dict):
            return None
        d = target_out.get("dataframe")
        if isinstance(d, pd.DataFrame):
            return d
        for fk in ["dataframe_train", "dataframe_test", "matched_dataframe", "forecast_df"]:
            if isinstance(target_out.get(fk), pd.DataFrame):
                return target_out[fk]
        for v in target_out.values():
            if isinstance(v, pd.DataFrame):
                return v
        return None

    def _extract_from_snapshots(snapshots: Any) -> Optional[pd.DataFrame]:
        if not isinstance(snapshots, dict) or node_id not in snapshots:
            return None
        snap = snapshots[node_id]
        if not isinstance(snap, dict):
            return None
        rows = snap.get("preview_rows")
        if isinstance(rows, list) and len(rows) > 0:
            try:
                df = pd.DataFrame(rows)
                cols = snap.get("columns")
                if cols and isinstance(cols, list) and all(c in df.columns for c in cols):
                    df = df[cols]
                return df
            except Exception:
                pass
        cols = snap.get("columns")
        if rows == [] and snap.get("row_count") == 0 and isinstance(cols, list) and len(cols) > 0:
            return pd.DataFrame(columns=cols)
        return None

    # Snapshots only hold a short preview (a few rows). They are kept as a last resort and
    # only used if the full table cannot be found in memory or on disk (steps 1-3).
    snapshot_fallback: Optional[pd.DataFrame] = None

    # 0. Early failure check: if node failed in this execution, never return stale/fallback data
    recent_res = _get_recent_execution_result(execution_id)
    if recent_res:
        n_res = getattr(recent_res, "node_results", []) if not isinstance(recent_res, dict) else recent_res.get("node_results", [])
        for nr in n_res:
            nr_nid = getattr(nr, "node_id", None) or (isinstance(nr, dict) and nr.get("node_id"))
            nr_stat = getattr(nr, "status", None) or (isinstance(nr, dict) and nr.get("status"))
            if str(nr_nid) == str(node_id) and str(nr_stat).upper() == "FAILED":
                return None

    # 1. In-memory recent executions cache
    if recent_res:
        node_outs = getattr(recent_res, "node_outputs", {}) if not isinstance(recent_res, dict) else recent_res.get("node_outputs", {})
        df = _extract_df(node_outs)
        if df is not None:
            return df
        snaps = getattr(recent_res, "step_snapshots", {}) if not isinstance(recent_res, dict) else recent_res.get("step_snapshots", {})
        if snapshot_fallback is None:
            snapshot_fallback = _extract_from_snapshots(snaps)

    # 2. In-memory job manager
    job = job_manager.get_job(execution_id)
    if job:
        res = job.get("results") or job.get("result")
        if res:
            n_res = getattr(res, "node_results", []) if not isinstance(res, dict) else res.get("node_results", [])
            for nr in n_res:
                nr_nid = getattr(nr, "node_id", None) or (isinstance(nr, dict) and nr.get("node_id"))
                nr_stat = getattr(nr, "status", None) or (isinstance(nr, dict) and nr.get("status"))
                if str(nr_nid) == str(node_id) and str(nr_stat).upper() == "FAILED":
                    return None
            node_outs = getattr(res, "node_outputs", {}) if not isinstance(res, dict) else res.get("node_outputs", {})
            df = _extract_df(node_outs)
            if df is not None:
                return df
            snaps = getattr(res, "step_snapshots", {}) if not isinstance(res, dict) else res.get("step_snapshots", {})
            if snapshot_fallback is None:
                snapshot_fallback = _extract_from_snapshots(snaps)

    # 3. Parquet files on disk (active tenant folder; legacy root fallbacks only when un-tenanted)
    t_dir = tenant_cache_dir()
    candidates = [
        f"{t_dir}/executions/{execution_id}/{node_id}.parquet",
        f"{t_dir}/executions/{execution_id}/artifacts/{node_id}/dataframe.parquet",
        f"{t_dir}/test_sessions/{execution_id}/node_{node_id}_df.parquet",
    ]
    if get_current_tenant_id() is None:
        candidates.extend([
            f"executions/{execution_id}/{node_id}.parquet",
            f"executions/{execution_id}/artifacts/{node_id}/dataframe.parquet",
            f"test_sessions/{execution_id}/node_{node_id}_df.parquet",
        ])
    for p_rel in candidates:
        p_abs = storage_manager.get_absolute_path(p_rel)
        if p_abs.exists():
            try:
                return pd.read_parquet(p_abs)
            except Exception:
                pass

    if snapshot_fallback is not None:
        logger.warning(
            f"Full table for node '{node_id}' of execution '{execution_id}' was not found; "
            f"returning the {len(snapshot_fallback)}-row snapshot preview instead."
        )
        return snapshot_fallback

    # 4. Check NodeStepExecutor session metadata & outputs
    try:
        from backend.app.engine.execution.step_executor import NodeStepExecutor
        meta = NodeStepExecutor.load_node_meta(session_id=execution_id, node_id=node_id)
        if meta and meta.get("preview_rows"):
            rows = meta["preview_rows"]
            if isinstance(rows, list) and len(rows) > 0:
                try:
                    df = pd.DataFrame(rows)
                    cols = meta.get("columns")
                    if cols and isinstance(cols, list) and all(c in df.columns for c in cols):
                        df = df[cols]
                    return df
                except Exception:
                    pass
        sess_outs = NodeStepExecutor.load_node_output(session_id=execution_id, node_id=node_id)
        df_sess = _extract_df(sess_outs) or sess_outs.get("dataframe")
        if isinstance(df_sess, pd.DataFrame):
            return df_sess
    except Exception:
        pass

    # 5. Database WorkflowExecution records (check stored step_snapshots & replay if needed)
    if db is not None:
        try:
            ex_res = await db.execute(select(WorkflowExecution).where(WorkflowExecution.id == execution_id))
            ex_row = ex_res.scalar_one_or_none()
            if ex_row:
                if ex_row.step_snapshots and isinstance(ex_row.step_snapshots, dict):
                    df_snap = _extract_from_snapshots(ex_row.step_snapshots)
                    if df_snap is not None:
                        return df_snap
                if ex_row.reports and isinstance(ex_row.reports, dict):
                    df_snap = _extract_from_snapshots(ex_row.reports.get("step_snapshots", {}))
                    if df_snap is not None:
                        return df_snap

                from backend.app.engine.dag.graph import WorkflowGraph, WorkflowNode, WorkflowEdge
                nodes = []
                saved_configs = ex_row.snapshot_node_configs or {}
                for nd in ex_row.snapshot_nodes or []:
                    nid = nd["id"]
                    n_cfg = saved_configs.get(nid, {})
                    recipe_id = nd.get("recipe_id") or n_cfg.get("recipe_id", "csv_loader")
                    config = nd.get("config") or n_cfg.get("config", {})
                    label = nd.get("label") or nd.get("content") or n_cfg.get("label", nid)
                    nodes.append(WorkflowNode(id=nid, recipe_id=recipe_id, config=config, label=label))
                edges = [
                    WorkflowEdge(source=ed["source"], target=ed["target"], target_handle=ed.get("target_handle") or ed.get("targetHandle"))
                    for ed in ex_row.snapshot_edges or []
                ]
                graph = WorkflowGraph(nodes=nodes, edges=edges)
                exec_res = DAGExecutor.execute_workflow(
                    execution_id=str(uuid.uuid4()),
                    workflow=graph,
                    include_node_outputs=True
                )
                node_outs = exec_res.node_outputs or {}
                df = _extract_df(node_outs)
                if df is not None:
                    try:
                        p_primary = storage_manager.get_absolute_path(f"{tenant_cache_dir()}/executions/{execution_id}/{node_id}.parquet")
                        storage_manager.safe_to_parquet(df, p_primary)
                    except Exception:
                        pass
                    return df
        except Exception as e:
            logger.debug(f"Error checking DB for execution dataframe: {e}")

        # Also check Workflow.last_execution if workflow was saved
        try:
            wf_res = await db.execute(select(Workflow).where(Workflow.last_execution.is_not(None)))
            wfs = wf_res.scalars().all()
            for wf in wfs:
                le = wf.last_execution
                if isinstance(le, dict) and le.get("execution_id") == execution_id:
                    snaps = le.get("step_snapshots")
                    df_snap = _extract_from_snapshots(snaps)
                    if df_snap is not None:
                        return df_snap
        except Exception:
            pass

    return None


@router.post(
    "/export-dataset",
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_export_access)]
)
async def export_workflow_node_dataset(
    payload: Dict[str, Any] = Body(..., description="Export intermediate or joined node output as a permanent dataset in the library"),
    db: AsyncSession = Depends(get_db)
):
    """
    Exports the output DataFrame of any executed workflow node (e.g. dataset_join)
    directly into a permanent dataset in the Datasets library.
    """
    import time
    from backend.app.infrastructure.storage.storage_manager import storage_manager
    from backend.app.profiling.profiler import DataProfiler

    workflow_id = payload.get("workflow_id")
    execution_id = payload.get("execution_id")
    target_node_id = payload.get("node_id")
    custom_name = payload.get("dataset_name") or payload.get("name")
    description = payload.get("description")

    df_to_save: Optional[pd.DataFrame] = None

    # 1. Use cached Parquet / execution helper
    if execution_id and target_node_id:
        df_to_save = await _get_execution_node_dataframe(db=db, execution_id=execution_id, node_id=target_node_id)

    # 2. Try finding in-memory execution job result if target_node_id omitted
    if df_to_save is None and execution_id:
        job = job_manager.get_job(execution_id)
        if job:
            res = job.get("results") or job.get("result")
            node_outs = getattr(res, "node_outputs", {}) if not isinstance(res, dict) else res.get("node_outputs", {})
            if target_node_id and target_node_id in node_outs:
                cand = node_outs[target_node_id].get("dataframe")
                if isinstance(cand, pd.DataFrame):
                    df_to_save = cand
            elif not target_node_id and node_outs:
                for nid, n_out in reversed(list(node_outs.items())):
                    if isinstance(n_out.get("dataframe"), pd.DataFrame):
                        df_to_save = n_out["dataframe"]
                        target_node_id = nid
                        break

    # 3. If still not found, execute workflow from DB
    if df_to_save is None:
        wf = None
        if workflow_id:
            wf_res = await db.execute(select(Workflow).where(Workflow.id == workflow_id))
            wf = wf_res.scalar_one_or_none()
        elif execution_id:
            ex_res = await db.execute(select(WorkflowExecution).where(WorkflowExecution.id == execution_id))
            ex_row = ex_res.scalar_one_or_none()
            if ex_row and ex_row.workflow_id:
                wf_res = await db.execute(select(Workflow).where(Workflow.id == ex_row.workflow_id))
                wf = wf_res.scalar_one_or_none()

        if wf:
            graph = db_workflow_to_graph(wf)
            exec_res = DAGExecutor.execute_workflow(
                execution_id=str(uuid.uuid4()),
                workflow=graph,
                include_node_outputs=True
            )
            node_outs = exec_res.node_outputs or {}
            if target_node_id and target_node_id in node_outs:
                cand = node_outs[target_node_id].get("dataframe")
                if isinstance(cand, pd.DataFrame):
                    df_to_save = cand
            elif not target_node_id and node_outs:
                for nid, n_out in reversed(list(node_outs.items())):
                    if isinstance(n_out.get("dataframe"), pd.DataFrame):
                        df_to_save = n_out["dataframe"]
                        target_node_id = nid
                        break

    if df_to_save is None or len(df_to_save) == 0:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Could not find output tabular data for node '{target_node_id or 'unknown'}' in execution '{execution_id or 'unknown'}'."
        )

    df_clean = df_to_save

    new_ds_id = str(uuid.uuid4())
    ds_name = custom_name.strip() if custom_name and str(custom_name).strip() else f"Exported_{target_node_id or 'Dataset'}_{int(time.time())}"
    if not ds_name.lower().endswith(".csv"):
        file_name = f"{ds_name}.csv"
    else:
        file_name = ds_name
        ds_name = ds_name[:-4]

    rel_storage_path = f"datasets/{new_ds_id}_{file_name}"
    csv_bytes = df_clean.to_csv(index=False).encode("utf-8")
    # Stored in Ozone under ml-workflow/t<caller's tenant>/datasets/...
    tenant_id = get_current_tenant_id()
    storage_path = await storage_manager.save_file(csv_bytes, rel_storage_path, tenant_id)
    file_size_bytes = len(csv_bytes)

    profile_data = DataProfiler.profile_dataframe(df_clean)

    new_dataset = Dataset(
        id=new_ds_id,
        tenant_id=tenant_id,
        name=ds_name,
        description=description or f"Exported from workflow node '{target_node_id}'",
        file_name=file_name,
        file_format="csv",
        file_size_bytes=file_size_bytes,
        storage_path=storage_path,
        row_count=len(df_clean),
        column_count=len(df_clean.columns),
        quality_score=float(profile_data.get("quality_score", 100.0)),
        profile=profile_data
    )
    db.add(new_dataset)
    await db.commit()
    await db.refresh(new_dataset)

    return {
        "status": "SUCCESS",
        "message": f"Successfully exported node '{target_node_id}' to Datasets library as '{ds_name}'.",
        "dataset": {
            "id": new_dataset.id,
            "name": new_dataset.name,
            "file_name": new_dataset.file_name,
            "row_count": new_dataset.row_count,
            "column_count": new_dataset.column_count,
            "storage_path": new_dataset.storage_path
        }
    }


@router.post(
    "/infer-schema",
    response_model=WorkflowInferSchemaResponse,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(require_role("Tenant Admin", "Data Scientist", "ML Engineer", "Business User"))]
)
async def infer_workflow_schema(
    payload: WorkflowInferSchemaRequest,
    db: AsyncSession = Depends(get_db)
):
    """
    Calculates and returns expected output columns and data types for each node
    in a DAG workflow before execution. Provides available_left_columns and
    available_right_columns for multi-port join inspector dropdowns.
    """
    from backend.app.workflows.schema_inference import WorkflowSchemaInferencer

    nodes = payload.nodes
    edges = payload.edges
    node_configs = payload.node_configs or {}

    workflow_dataset_id = payload.dataset_id
    # If workflow_id provided but nodes/edges omitted, load from saved workflow
    if (not nodes or len(nodes) == 0) and payload.workflow_id:
        result = await db.execute(select(Workflow).where(Workflow.id == payload.workflow_id))
        wf = result.scalar_one_or_none()
        if wf:
            nodes = wf.nodes or []
            edges = wf.edges or []
            if not node_configs and wf.node_configs:
                node_configs = wf.node_configs
            workflow_dataset_id = workflow_dataset_id or wf.dataset_id

    nodes = nodes or []
    edges = edges or []

    return await WorkflowSchemaInferencer.infer_schema(
        nodes=nodes,
        edges=edges,
        node_configs=node_configs,
        session_id=payload.session_id,
        db=db,
        workflow_dataset_id=workflow_dataset_id,
    )


def _columns_of(schema: Any, port: Optional[str]) -> List[NodeColumnInfo]:
    """Columns leaving a step (from its output port 'port' when it has one with that name)."""
    if schema is None:
        return []
    src = (schema.ports or {}).get(str(port)) if port else None
    src = src or schema
    return list(src.column_details) or [NodeColumnInfo(name=c) for c in src.columns]


def _column_infos_from_dataframe(df: pd.DataFrame) -> List[NodeColumnInfo]:
    """Build NodeColumnInfo items with semantic types from a cached execution DataFrame."""
    out: List[NodeColumnInfo] = []
    for col in df.columns:
        dtype = df[col].dtype
        raw = str(dtype)
        if pd.api.types.is_bool_dtype(dtype):
            ctype = "boolean"
        elif pd.api.types.is_numeric_dtype(dtype):
            ctype = "numeric"
        elif pd.api.types.is_datetime64_any_dtype(dtype):
            ctype = "datetime"
        else:
            ctype = "string"
        out.append(NodeColumnInfo(name=str(col), type=ctype, raw_dtype=raw))
    return out


def _extract_port_df(outputs: Any, port: Optional[str]) -> Optional[pd.DataFrame]:
    if not isinstance(outputs, dict) or not port:
        return None
    val = outputs.get(str(port).strip())
    return val if isinstance(val, pd.DataFrame) else None


async def _resolve_parent_execution_node_df(
    db: Optional[AsyncSession],
    execution_id: Optional[str],
    node_id: Optional[str],
    source_handle: Optional[str] = None,
) -> Optional[pd.DataFrame]:
    """Look up a parent node's cached output DataFrame from the same store used by /{execution_id}/nodes/{node_id}/data."""
    exec_id = str(execution_id or "").strip()
    src_id = str(node_id or "").strip()
    if not exec_id or not src_id:
        return None
    port = str(source_handle or "").strip()
    if port and port.lower() not in ("output", "dataframe", "default"):
        recent = _get_recent_execution_result(exec_id)
        if recent:
            outs = getattr(recent, "node_outputs", {}) if not isinstance(recent, dict) else recent.get("node_outputs", {})
            df_port = _extract_port_df((outs or {}).get(src_id), port)
            if df_port is not None:
                return df_port
        job = job_manager.get_job(exec_id)
        if job:
            res = job.get("results") or job.get("result")
            if res:
                outs = getattr(res, "node_outputs", {}) if not isinstance(res, dict) else res.get("node_outputs", {})
                df_port = _extract_port_df((outs or {}).get(src_id), port)
                if df_port is not None:
                    return df_port
        try:
            from backend.app.engine.execution.step_executor import NodeStepExecutor
            sess_outs = NodeStepExecutor.load_node_output(session_id=exec_id, node_id=src_id)
            df_port = _extract_port_df(sess_outs, port)
            if df_port is not None:
                return df_port
        except Exception:
            pass
    return await _get_execution_node_dataframe(db=db, execution_id=exec_id, node_id=src_id)


async def _resolve_parent_connections_data(
    db: Optional[AsyncSession],
    start_nodes: List[Any],
    connections: Optional[List[Dict[str, Any]]],
    default_execution_id: Optional[str],
) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
    """
    Validate parent->sub-workflow connections and load each connected source node's persisted DataFrame.
    Returns (bound_by_start_node_id, errors).
    """
    start_ids = [
        str((n.get("id") if isinstance(n, dict) else getattr(n, "id", "")) or "").strip()
        for n in start_nodes
    ]
    start_set = {nid for nid in start_ids if nid}
    bound: Dict[str, Dict[str, Any]] = {}
    errors: List[str] = []

    for conn in connections or []:
        if not isinstance(conn, dict):
            continue
        src_id = str(conn.get("source_node_id") or conn.get("source") or "").strip()
        th = str(conn.get("target_handle") or conn.get("targetHandle") or "").strip()
        sh = str(conn.get("source_handle") or conn.get("sourceHandle") or "").strip() or None
        conn_exec_id = str(conn.get("execution_id") or default_execution_id or "").strip()

        target_id = th
        if not target_id:
            if len(start_ids) == 1:
                target_id = start_ids[0]
            else:
                errors.append(f"Target handle '{th}' does not match any workflow_start node in the sub-workflow.")
                continue
        elif target_id not in start_set:
            errors.append(f"Target handle '{th}' does not match any workflow_start node in the sub-workflow.")
            continue

        if not src_id:
            errors.append("Parent connection is missing 'source_node_id'.")
            continue

        df = await _resolve_parent_execution_node_df(db=db, execution_id=conn_exec_id, node_id=src_id, source_handle=sh)
        if df is None:
            errors.append(f"Source node '{src_id}' has not been executed yet.")
            continue

        if target_id in bound and bound[target_id]["source_node_id"] != src_id:
            errors.append(
                f"Target handle '{target_id}' has multiple connections ('{bound[target_id]['source_node_id']}' and '{src_id}')."
            )
            continue

        bound[target_id] = {"source_node_id": src_id, "df": df, "execution_id": conn_exec_id}

    return bound, errors


async def hydrate_sub_workflow_inputs_from_parent(
    workflow: WorkflowGraph,
    db: Optional[AsyncSession],
) -> List[str]:
    """Hydrate inner workflow_start nodes from persisted parent execution outputs before executing a sub-workflow."""
    conns = getattr(workflow, "parent_connections", None)
    if not conns:
        return []
    from backend.app.workflows.sub_workflows import START_ANCHOR_IDS, _recipe_of
    start_nodes = [n for n in workflow.nodes if _recipe_of(n) in START_ANCHOR_IDS]
    bound, errors = await _resolve_parent_connections_data(
        db=db,
        start_nodes=start_nodes,
        connections=conns,
        default_execution_id=getattr(workflow, "parent_execution_id", None),
    )
    if errors:
        return errors
    for node in workflow.nodes:
        nid = str(getattr(node, "id", "") or "")
        if nid in bound:
            cfg = dict(node.config or {})
            cfg["dataframe"] = bound[nid]["df"].copy()
            cfg["__hydrated_from_parent"] = True
            node.config = cfg
    return []


@router.post(
    "/sub-workflow-schema",
    response_model=SubWorkflowSchemaResponse,
    dependencies=[Depends(require_role("Tenant Admin", "Data Scientist", "ML Engineer", "Business User"))]
)
async def infer_sub_workflow_schema(payload: SubWorkflowSchemaRequest, db: AsyncSession = Depends(get_db)):
    """
    Columns of every step inside a sub-workflow opened from a parent's Add Workflow step.
    Supports both:
    - execution-backed parent connections: workflow_id (sub-workflow ID), execution_id, connections
      [{source_node_id, target_handle, execution_id?}], plus optional sub_workflow_graph;
    - legacy parent canvas payload: nodes, edges, node_configs, and add_workflow_node_id.
    Nothing is saved: the sub-workflow keeps its own settings.
    """
    from backend.app.workflows.schema_inference import WorkflowSchemaInferencer
    from backend.app.workflows.sub_workflows import (
        START_ANCHOR_IDS, _config_of, _effective_config, _recipe_of, input_specs, mapping_from_wires, parse_version,
    )

    nodes = payload.nodes or []
    edges = payload.edges or []
    node_configs = payload.node_configs or {}

    use_connections_mode = (
        payload.connections is not None
        or (not nodes and bool(payload.sub_workflow_id or payload.workflow_id or payload.sub_workflow_graph))
    )

    if use_connections_mode:
        sub_id = str(payload.sub_workflow_id or payload.workflow_id or "").strip()
        try:
            pinned = parse_version(payload.version)
        except ValueError as e:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))

        sub = None
        source: Any = None
        if sub_id:
            sub = (await db.execute(select(Workflow).where(
                Workflow.id == sub_id, Workflow.is_active.is_(True), Workflow.deleted_at.is_(None)))).scalar_one_or_none()
            source = sub
            if pinned is not None and sub is not None:
                source = (await db.execute(select(WorkflowVersion).where(
                    WorkflowVersion.workflow_id == sub_id, WorkflowVersion.version_number == pinned))).scalar_one_or_none()
                if source is None:
                    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                                        detail=f"Version {pinned} of sub-workflow '{sub_id}' not found.")

        raw_override = payload.sub_workflow_graph if isinstance(payload.sub_workflow_graph, dict) else None
        if raw_override is not None:
            raw_child_nodes = [n for n in (raw_override.get("nodes") or []) if isinstance(n, dict)]
            child_edges = [e for e in (raw_override.get("edges") or []) if isinstance(e, dict)]
            child_saved = raw_override.get("node_configs") if isinstance(raw_override.get("node_configs"), dict) else {}
            wf_ds_id = raw_override.get("dataset_id") or (sub.dataset_id if sub is not None else None)
        else:
            if not sub_id:
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
                                    detail="Sub-workflow ID ('workflow_id') or 'sub_workflow_graph' is required.")
            if sub is None:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Sub-workflow '{sub_id}' not found.")
            raw_child_nodes = [n for n in (source.nodes or []) if isinstance(n, dict)]
            child_edges = list(source.edges or [])
            child_saved = source.node_configs or {}
            wf_ds_id = sub.dataset_id

        child_nodes = [
            {**n, "recipe_id": n.get("recipe_id") or _recipe_of(n)}
            for n in raw_child_nodes
        ]
        child_cfgs = {str(n.get("id")): _effective_config(n, child_saved.get(str(n.get("id")))) for n in child_nodes}
        starts = [n for n in child_nodes if _recipe_of(n) in START_ANCHOR_IDS]
        specs = input_specs([{**n, "config": child_cfgs[str(n.get("id"))]} for n in starts])

        conn_dicts = [c.model_dump() for c in (payload.connections or [])]
        bound, problems = await _resolve_parent_connections_data(
            db=db,
            start_nodes=starts,
            connections=conn_dicts,
            default_execution_id=payload.execution_id,
        )

        inputs: List[SubWorkflowInputColumns] = []
        for s in specs:
            nid = s["node_id"]
            info = bound.get(nid)
            src = info["source_node_id"] if info else None
            cols = _column_infos_from_dataframe(info["df"]) if info else []
            inputs.append(SubWorkflowInputColumns(node_id=nid, name=s["name"], from_step=src, columns=cols))
            if cols:
                child_cfgs[nid] = {**child_cfgs[nid], "parent_columns": [c.model_dump() for c in cols]}

        child = await WorkflowSchemaInferencer.infer_schema(
            nodes=child_nodes, edges=child_edges, node_configs=child_cfgs,
            session_id=payload.session_id, db=db, workflow_dataset_id=wf_ds_id)
        all_errors = problems + list(child.errors)
        return SubWorkflowSchemaResponse(
            success=not all_errors, node_schemas=child.node_schemas,
            errors=all_errors, sub_workflow_id=sub_id or "unsaved",
            version=pinned if pinned is not None else "latest", inputs=inputs)

    if not payload.add_workflow_node_id:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
                            detail="'add_workflow_node_id' is required when sending a parent canvas.")
    add_id = str(payload.add_workflow_node_id)
    add_node = next((n for n in nodes if str(n.get("id")) == add_id), None)
    if add_node is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                            detail=f"Step '{add_id}' is not on the canvas that was sent.")
    saved_cfg = node_configs.get(add_id) if isinstance(node_configs.get(add_id), dict) else {}
    add_cfg = {**_config_of(add_node), **(saved_cfg.get("config") if isinstance(saved_cfg.get("config"), dict)
                                          else saved_cfg)}
    sub_id = str(payload.sub_workflow_id or add_cfg.get("workflow_id") or "").strip()
    if not sub_id:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
                            detail="No sub-workflow is selected in this Add Workflow step.")
    try:
        pinned = parse_version(payload.version if payload.version is not None else add_cfg.get("workflow_version"))
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))

    sub = (await db.execute(select(Workflow).where(
        Workflow.id == sub_id, Workflow.is_active.is_(True), Workflow.deleted_at.is_(None)))).scalar_one_or_none()
    if sub is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Sub-workflow '{sub_id}' not found.")
    source: Any = sub
    if pinned is not None:
        source = (await db.execute(select(WorkflowVersion).where(
            WorkflowVersion.workflow_id == sub_id, WorkflowVersion.version_number == pinned))).scalar_one_or_none()
        if source is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                                detail=f"Version {pinned} of sub-workflow '{sub_id}' not found.")

    # 1. Columns of the parent's steps
    parent = await WorkflowSchemaInferencer.infer_schema(
        nodes=nodes, edges=edges, node_configs=node_configs, session_id=payload.session_id, db=db,
        workflow_dataset_id=payload.dataset_id)

    # 2. Which parent step feeds which Workflow Inputs
    child_nodes = [n for n in (source.nodes or []) if isinstance(n, dict)]
    child_saved = source.node_configs or {}
    child_cfgs = {str(n.get("id")): _effective_config(n, child_saved.get(str(n.get("id")))) for n in child_nodes}
    starts = [n for n in child_nodes if _recipe_of(n) in START_ANCHOR_IDS]
    specs = input_specs([{**n, "config": child_cfgs[str(n.get("id"))]} for n in starts])
    wires = [e for e in edges if str(e.get("target")) == add_id]
    mapping, problems = mapping_from_wires(specs, wires, add_cfg.get("input_mapping"))
    if len(specs) == 1 and not mapping and len({str(w.get("source")) for w in wires}) == 1:
        mapping[specs[0]["name"]] = str(wires[0].get("source"))

    # 3. The sub-workflow's steps, with those columns in its Workflow Inputs (only for this answer)
    def _wire_for_input(spec: Dict[str, Any], src_id: str) -> Dict[str, Any]:
        target_id = str(spec["node_id"])
        target_name = str(spec["name"]).lower()
        for w in wires:
            if str(w.get("source")) != src_id:
                continue
            th = str(w.get("target_handle") or w.get("targetHandle") or "").strip()
            if th == target_id or th.lower() == target_name:
                return w
        return next((w for w in wires if str(w.get("source")) == src_id), {})

    inputs: List[SubWorkflowInputColumns] = []
    for s in specs:
        src = mapping.get(s["name"])
        wire = _wire_for_input(s, src) if src else {}
        cols = _columns_of(parent.node_schemas.get(src), wire.get("source_handle") or wire.get("sourceHandle")) \
            if src else []
        inputs.append(SubWorkflowInputColumns(node_id=s["node_id"], name=s["name"], from_step=src, columns=cols))
        if cols:
            child_cfgs[s["node_id"]] = {**child_cfgs[s["node_id"]],
                                        "parent_columns": [c.model_dump() for c in cols]}
    child = await WorkflowSchemaInferencer.infer_schema(
        nodes=child_nodes, edges=list(source.edges or []), node_configs=child_cfgs,
        session_id=payload.session_id, db=db, workflow_dataset_id=sub.dataset_id)

    return SubWorkflowSchemaResponse(
        success=not (problems or child.errors), node_schemas=child.node_schemas,
        errors=problems + list(child.errors), sub_workflow_id=sub_id,
        version=pinned if pinned is not None else "latest", inputs=inputs)


@router.post(
    "/nodes/{node_id}/test-step",
    response_model=NodeTestStepResponse,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(require_role("Tenant Admin", "Data Scientist", "ML Engineer", "Business User"))]
)
async def test_workflow_node_step(
    node_id: str,
    payload: NodeTestStepRequest,
    db: AsyncSession = Depends(get_db),
    current_user: TokenData = Depends(get_current_user)
):
    """
    Executes a single visual canvas node in isolation (n8n/Boomi-style 'Test Step').
    Caches intermediate DataFrames and ML artifacts per test session, auto-resolves
    unrun ancestors, and returns instant preview rows, columns, and execution diagnostics.
    """
    from backend.app.engine.execution.step_executor import NodeStepExecutor

    if getattr(current_user, "tenant_id", None) is not None:
        set_current_tenant_id(current_user.tenant_id)

    nodes = payload.nodes or []
    edges = payload.edges or []
    node_configs = payload.node_configs or {}

    wf_id = getattr(payload, "workflow_id", None)
    if (not nodes or len(nodes) == 0) and wf_id:
        q = select(Workflow).where(Workflow.id == wf_id)
        if getattr(current_user, "tenant_id", None) is not None:
            q = q.where(
                (Workflow.tenant_id == current_user.tenant_id) | (Workflow.tenant_id.is_(None))
            )
        result = await db.execute(q)
        wf = result.scalar_one_or_none()
        if wf:
            nodes = wf.nodes or []
            edges = wf.edges or []
            if not node_configs and wf.node_configs:
                node_configs = wf.node_configs
    elif wf_id:
        saved_wf = await _load_saved_workflow(db, wf_id)
        if saved_wf is not None:
            # Secrets come back from the browser masked or left out: use the stored ones
            nodes, node_configs = sanitize_vaulted_node_configs(nodes, node_configs, existing_wf=saved_wf)
            nodes, node_configs = nodes or [], node_configs or {}

    session_id = payload.session_id or wf_id or f"draft_{uuid.uuid4().hex[:12]}"
    if wf_id:
        set_current_workflow_id(str(wf_id))
    set_current_execution_id(str(session_id))

    return await NodeStepExecutor.execute_node_step(
        target_node_id=node_id,
        nodes=nodes,
        edges=edges,
        node_configs=node_configs,
        session_id=session_id,
        sample_size=payload.sample_size,
        auto_run_ancestors=payload.auto_run_ancestors,
        dry_run=payload.dry_run,
        db=db
    )


@router.get(
    "/sessions/{session_id}/nodes/{node_id}/preview",
    dependencies=[Depends(get_current_user)]
)
async def get_test_step_table_preview(
    session_id: str,
    node_id: str,
    page: int = Query(1, ge=1, description="1-indexed page number"),
    limit: int = Query(50, ge=1, le=500, description="Records per page"),
    db: AsyncSession = Depends(get_db),
    current_user: TokenData = Depends(get_current_user)
):
    """
    Renders server-side paginated tabular data from a previously executed test step in this session.
    """
    from backend.app.engine.execution.step_executor import NodeStepExecutor
    from backend.app.engine.execution.executor import make_json_safe

    if getattr(current_user, "tenant_id", None) is not None:
        set_current_tenant_id(current_user.tenant_id)

    outputs = NodeStepExecutor.load_node_output(session_id=session_id, node_id=node_id)
    df = outputs.get("dataframe")
    if df is None or not isinstance(df, pd.DataFrame):
        for v in outputs.values():
            if isinstance(v, pd.DataFrame):
                df = v
                break

    # 1. Early failure checks: If this node or execution recorded a failure, NEVER show fallback/stale data!
    meta = NodeStepExecutor.load_node_meta(session_id=session_id, node_id=node_id)
    if meta and meta.get("status") == "FAILED":
        err_msg = meta.get("error_message") or "Node execution failed"
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Node '{node_id}' execution failed: {err_msg}."
        )

    rec_res = _get_recent_execution_result(session_id)
    if rec_res:
        node_results = getattr(rec_res, "node_results", []) if not isinstance(rec_res, dict) else rec_res.get("node_results", [])
        for nr in node_results:
            nid = getattr(nr, "node_id", None) or (isinstance(nr, dict) and nr.get("node_id"))
            stat = getattr(nr, "status", None) or (isinstance(nr, dict) and nr.get("status"))
            if str(nid) == str(node_id) and str(stat).upper() == "FAILED":
                err_m = getattr(nr, "error_message", None) or (isinstance(nr, dict) and nr.get("error_message")) or "Node execution failed"
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Node '{node_id}' execution failed: {err_m}."
                )

    if db is not None:
        try:
            from backend.app.workflows.models import WorkflowExecution
            res_we = await db.execute(select(WorkflowExecution).where(WorkflowExecution.id == session_id))
            we = res_we.scalar_one_or_none()
            if we and we.reports and isinstance(we.reports, dict):
                for nr in we.reports.get("node_results", []):
                    if isinstance(nr, dict) and str(nr.get("node_id")) == str(node_id) and str(nr.get("status")).upper() == "FAILED":
                        err_m = nr.get("error_message") or "Node execution failed"
                        raise HTTPException(
                            status_code=status.HTTP_404_NOT_FOUND,
                            detail=f"Node '{node_id}' execution failed: {err_m}."
                        )
        except HTTPException:
            raise
        except Exception:
            pass

    # 2. Check current execution result in memory for session_id ONLY
    if (df is None or not isinstance(df, pd.DataFrame)) and rec_res:
        node_outs = getattr(rec_res, "node_outputs", {}) if not isinstance(rec_res, dict) else rec_res.get("node_outputs", {})
        target_out = node_outs.get(node_id) if isinstance(node_outs, dict) else None
        if isinstance(target_out, dict) and isinstance(target_out.get("dataframe"), pd.DataFrame):
            df = target_out["dataframe"]
        if df is None:
            snaps = getattr(rec_res, "step_snapshots", {}) if not isinstance(rec_res, dict) else rec_res.get("step_snapshots", {})
            snap = snaps.get(node_id) if isinstance(snaps, dict) else None
            if snap and isinstance(snap, dict) and snap.get("preview_rows"):
                df = pd.DataFrame(snap["preview_rows"])

    # 3. Graceful fallback for full workflow execution runs (parquet caches for session_id ONLY)
    if df is None or not isinstance(df, pd.DataFrame):
        try:
            from backend.app.core.tenant_context import tenant_cache_dir
            from backend.app.infrastructure.storage.storage_manager import storage_manager
            from backend.app.engine.execution.node_artifacts import artifacts_dir

            art_file = artifacts_dir(session_id, node_id) / "dataframe.parquet"
            if art_file.exists():
                df = pd.read_parquet(art_file)
            else:
                t_dir = tenant_cache_dir()
                subpaths = [
                    f"{t_dir}/executions/{session_id}/{node_id}.parquet",
                    f"{t_dir}/executions/{session_id}/node_{node_id}.parquet",
                ]
                if get_current_tenant_id() is None:
                    subpaths.extend([
                        f"executions/{session_id}/{node_id}.parquet",
                        f"executions/{session_id}/node_{node_id}.parquet",
                    ])
                for subpath in subpaths:
                    p_abs = storage_manager.get_absolute_path(subpath)
                    if p_abs.exists():
                        df = pd.read_parquet(p_abs)
                        break
        except Exception as ex:
            logger.debug(f"Could not load execution parquet for preview: {ex}")

    # 4. Graceful fallback for governance, tracker, and evaluator nodes
    if df is None or not isinstance(df, pd.DataFrame):
        if outputs.get("governance_record") and isinstance(outputs["governance_record"], dict):
            df = pd.DataFrame([outputs["governance_record"]])
        elif outputs.get("metrics") and isinstance(outputs["metrics"], dict) and len(outputs["metrics"]) > 0:
            scalar_m = {k: v for k, v in outputs["metrics"].items() if isinstance(v, (int, float, str, bool))}
            if scalar_m:
                df = pd.DataFrame([scalar_m])
        elif meta and meta.get("status") == "SUCCESS":
            if meta.get("preview_rows"):
                df = pd.DataFrame(meta["preview_rows"])
            elif meta.get("output_summary") and isinstance(meta["output_summary"], dict) and meta["output_summary"].get("governance_record"):
                df = pd.DataFrame([meta["output_summary"]["governance_record"]])
            elif meta.get("metrics") and isinstance(meta["metrics"], dict) and len(meta["metrics"]) > 0:
                scalar_m = {k: v for k, v in meta["metrics"].items() if isinstance(v, (int, float, str, bool))}
                if scalar_m:
                    df = pd.DataFrame([scalar_m])

    # 5. Check database WorkflowExecution snapshot as last resort (for session_id ONLY)
    if (df is None or not isinstance(df, pd.DataFrame)) and db is not None:
        try:
            from backend.app.workflows.models import WorkflowExecution
            res_we = await db.execute(select(WorkflowExecution).where(WorkflowExecution.id == session_id))
            we = res_we.scalar_one_or_none()
            if we and we.status != "FAILED" and we.step_snapshots and isinstance(we.step_snapshots, dict):
                node_snap = we.step_snapshots.get(node_id)
                if node_snap and isinstance(node_snap, dict) and node_snap.get("preview_rows"):
                    df = pd.DataFrame(node_snap["preview_rows"])
        except Exception as ex:
            logger.debug(f"Could not load DB execution snapshot for preview: {ex}")

    # 6. Final emergency fallback: if meta has preview_rows
    if (df is None or not isinstance(df, pd.DataFrame)) and meta and meta.get("preview_rows"):
        try:
            df = pd.DataFrame(meta["preview_rows"])
            cols = meta.get("columns")
            if cols and isinstance(cols, list) and all(c in df.columns for c in cols):
                df = df[cols]
        except Exception:
            pass

    if df is None or not isinstance(df, pd.DataFrame):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No tabular test output found for node '{node_id}' in session '{session_id}'. Database query did not return data."
        )

    total_rows = len(df)
    total_cols = len(df.columns)
    total_pages = math.ceil(total_rows / limit) if (limit > 0 and total_rows > 0) else 1
    skip = (page - 1) * limit
    page_df = df.iloc[skip:skip + limit].copy()
    for c in page_df.select_dtypes(include=["datetime", "datetimetz"]).columns:
        page_df[c] = page_df[c].dt.strftime("%Y-%m-%d %H:%M:%S")

    try:
        clean_page = page_df.replace({float("nan"): None, float("inf"): None, float("-inf"): None})
        clean_page = clean_page.where(pd.notnull(clean_page), None)
        raw_rows = clean_page.to_dict(orient="records")
    except Exception:
        raw_rows = page_df.to_dict(orient="records")

    return {
        "execution_id": session_id,
        "session_id": session_id,
        "node_id": node_id,
        "total_rows": total_rows,
        "total_columns": total_cols,
        "page": page,
        "limit": limit,
        "total_pages": total_pages,
        "columns": list(df.columns),
        "data": [make_json_safe(r) for r in raw_rows]
    }


@router.delete(
    "/sessions/{session_id}",
    response_model=SessionClearResponse,
    dependencies=[Depends(require_role("Tenant Admin", "Data Scientist", "ML Engineer", "Business User"))]
)
async def clear_test_session(session_id: str):
    """
    Cleans up all cached test session artifacts and parquet tables from disk.
    """
    from backend.app.engine.execution.step_executor import NodeStepExecutor
    return NodeStepExecutor.clear_session(session_id)



@router.get(
    "/{execution_id}/nodes/{node_id}/data",
    dependencies=[Depends(get_current_user)]
)
async def get_node_table_data(
    execution_id: str,
    node_id: str,
    page: int = Query(1, ge=1, description="1-indexed page number"),
    limit: int = Query(50, ge=1, le=500, description="Records per page"),
    db: AsyncSession = Depends(get_db)
):
    """
    Renders the full tabular output of any node (e.g. dataset_join) with server-side pagination.
    Returns: execution_id, node_id, total_rows, total_columns, page, limit, total_pages, columns, and data rows.
    """
    df = await _get_execution_node_dataframe(db=db, execution_id=execution_id, node_id=node_id)
    if df is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Tabular output for node '{node_id}' in execution '{execution_id}' not found."
        )

    total_rows = len(df)
    total_cols = len(df.columns)
    total_pages = math.ceil(total_rows / limit) if (limit > 0 and total_rows > 0) else 1
    skip = (page - 1) * limit
    page_df = df.iloc[skip:skip + limit].copy()
    for c in page_df.select_dtypes(include=["datetime", "datetimetz"]).columns:
        page_df[c] = page_df[c].dt.strftime("%Y-%m-%d %H:%M:%S")

    try:
        clean_page = page_df.replace({float("nan"): None, float("inf"): None, float("-inf"): None})
        clean_page = clean_page.where(pd.notnull(clean_page), None)
        raw_rows = clean_page.to_dict(orient="records")
    except Exception:
        raw_rows = page_df.to_dict(orient="records")

    from backend.app.engine.execution.executor import make_json_safe
    return {
        "execution_id": execution_id,
        "session_id": execution_id,
        "node_id": node_id,
        "total_rows": total_rows,
        "total_columns": total_cols,
        "page": page,
        "limit": limit,
        "total_pages": total_pages,
        "columns": list(df.columns),
        "data": [make_json_safe(r) for r in raw_rows]
    }


def _artifact_json_to_df(data: Any) -> pd.DataFrame:
    """Flattens a JSON artifact (metrics, feature importances, ...) into a table for CSV download."""
    if isinstance(data, list) and data and all(isinstance(r, dict) for r in data):
        return pd.json_normalize(data)
    if isinstance(data, dict):
        flat = pd.json_normalize(data, sep=".").iloc[0].to_dict() if data else {}
        return pd.DataFrame({"field": list(flat.keys()), "value": [str(v) if isinstance(v, (list, dict)) else v for v in flat.values()]})
    return pd.DataFrame({"value": data if isinstance(data, list) else [data]})


@router.get(
    "/{execution_id}/nodes/{node_id}/artifacts",
    dependencies=[Depends(get_current_user)]
)
async def list_node_artifacts(execution_id: str, node_id: str):
    """
    Lists everything downloadable for one node of a run: tables (e.g. dataframe, dataframe_train,
    dataframe_test, forecast_df), results (metrics, feature_importances, forecasting_summary, ...)
    and the fitted model file, with the formats each one can be downloaded in.
    """
    from backend.app.engine.execution import node_artifacts
    items = node_artifacts.list_artifacts(execution_id, node_id)
    if not items:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No downloadable output found for this node (the run may have expired, or the node produced no output).",
        )
    return {"execution_id": execution_id, "node_id": node_id, "artifacts": items}


@router.get("/{execution_id}/nodes/{node_id}/artifacts/{artifact_name}/download")
async def download_node_artifact(
    execution_id: str,
    node_id: str,
    artifact_name: str,
    format: Optional[str] = Query(None, description="table: csv (default) | json | parquet; result: json (default) | csv; model: joblib"),
    limit: Optional[int] = Query(None, ge=1, description="Optional max rows (tables only)"),
    user: TokenData = Depends(require_export_access),
):
    """Downloads one artifact of a node (see the list endpoint). Needs export permission."""
    from backend.app.engine.execution import node_artifacts
    path = node_artifacts.find_artifact(execution_id, node_id, artifact_name)
    if path is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Artifact '{artifact_name}' not found for node '{node_id}'.")

    base = f"{node_id}_{artifact_name}"
    fmt = (format or "").lower().strip()

    def _send(content: bytes, media_type: str, ext: str):
        return Response(
            content=content,
            media_type=media_type,
            headers={"Content-Disposition": f'attachment; filename="{base}.{ext}"'},
        )

    if path.suffix == ".parquet":
        fmt = fmt or "csv"
        if fmt == "parquet" and not limit:
            return _send(path.read_bytes(), "application/octet-stream", "parquet")
        df = pd.read_parquet(path)
        if limit:
            df = df.head(limit)
        if fmt == "csv":
            return _send(df.to_csv(index=False).encode("utf-8"), "text/csv", "csv")
        if fmt == "json":
            return _send(df.to_json(orient="records", date_format="iso").encode("utf-8"), "application/json", "json")
        if fmt == "parquet":
            import io
            buf = io.BytesIO()
            df.to_parquet(buf, index=False)
            return _send(buf.getvalue(), "application/octet-stream", "parquet")
        raise HTTPException(status_code=400, detail="format must be csv, json or parquet for a table.")

    if path.suffix == ".json":
        fmt = fmt or "json"
        if fmt == "json":
            return _send(path.read_bytes(), "application/json", "json")
        if fmt == "csv":
            df = _artifact_json_to_df(_json.loads(path.read_text(encoding="utf-8")))
            return _send(df.to_csv(index=False).encode("utf-8"), "text/csv", "csv")
        raise HTTPException(status_code=400, detail="format must be json or csv for a result.")

    if path.suffix == ".joblib":
        if fmt not in ("", "joblib"):
            raise HTTPException(status_code=400, detail="A model can only be downloaded as joblib.")
        return _send(path.read_bytes(), "application/octet-stream", "joblib")

    raise HTTPException(status_code=400, detail="Unsupported artifact type.")


@router.get(
    "/{execution_id}/nodes/{node_id}/export-csv",
    dependencies=[Depends(require_export_access)]
)
async def export_node_data_to_csv(
    execution_id: str,
    node_id: str,
    limit: Optional[int] = Query(None, ge=1, description="Optional max rows to export"),
    db: AsyncSession = Depends(get_db)
):
    """
    Directly streams the output DataFrame of any executed node as a downloadable CSV file.
    """
    df = await _get_execution_node_dataframe(db=db, execution_id=execution_id, node_id=node_id)
    if df is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Tabular output for node '{node_id}' in execution '{execution_id}' not found."
        )

    if limit is not None:
        df = df.head(limit)

    csv_str = df.to_csv(index=False)
    filename = f"{node_id}_{execution_id[:8]}.csv"

    return Response(
        content=csv_str,
        media_type="text/csv",
        headers={
            "Content-Disposition": f"attachment; filename={filename}"
        }
    )


@router.post("/{execution_id}/nodes/{node_id}/save-to-ozone")
async def save_node_data_to_ozone(
    execution_id: str,
    node_id: str,
    limit: Optional[int] = Query(None, ge=1, description="Optional max rows to save (same as export-csv)"),
    user: TokenData = Depends(require_export_access),
    db: AsyncSession = Depends(get_db),
):
    """
    Saves the output table of an executed node to Ozone as a CSV file - the same data the
    "Export CSV" button downloads, but stored in the datalake instead of the browser.

    Stored at `<OZONE_PREFIX>/t<tenant_id>/<OZONE_EXPORT_FOLDER>/<execution_id>/<node_id>.csv`
    (default: `ml-workflow/t<tenant_id>/outputs/workflow_exports/...`). Saving the same node of
    the same run again overwrites that file. Returns the Ozone path, row count and column names.
    If Ozone cannot be reached the call fails with 502; it never falls back to local disk.
    """
    from backend.app.workflows import node_export

    df = await _get_execution_node_dataframe(db=db, execution_id=execution_id, node_id=node_id)
    if df is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Tabular output for node '{node_id}' in execution '{execution_id}' not found."
        )
    if limit is not None:
        df = df.head(limit)

    # boto3 is blocking: run the upload in a worker thread so the event loop stays free.
    saved = await run_in_threadpool(node_export.save_node_csv, df, execution_id, node_id, user.tenant_id)
    logger.info(
        f"Saved node output to Ozone: user='{user.sub}' tenant={user.tenant_id} "
        f"execution={execution_id} node={node_id} rows={saved['row_count']} path={saved['ozone_path']}"
    )
    return {
        "status": "SUCCESS",
        "message": f"Saved the output of node '{node_id}' to Ozone.",
        "execution_id": execution_id,
        "node_id": node_id,
        **saved,
    }


@router.get("/{execution_id}/nodes/{node_id}/saved-output")
async def get_saved_node_output(
    execution_id: str,
    node_id: str,
    user: TokenData = Depends(require_export_access),
):
    """
    Returns where a node's output was saved in Ozone (`ozone_path`, `bucket`, `key`) and the
    column names of that file (read from its CSV header). 404 if this node of this run
    has not been saved with `save-to-ozone`.
    """
    from backend.app.workflows import node_export

    info = await run_in_threadpool(node_export.get_saved_node_export, execution_id, node_id, user.tenant_id)
    if info is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Node '{node_id}' of execution '{execution_id}' has not been saved to Ozone yet."
        )
    return {"execution_id": execution_id, "node_id": node_id, **info}


# -------------------------------------------------------------
# MODEL INFERENCE & LIVE PREDICTION ENDPOINTS
# -------------------------------------------------------------

@router.get("/{execution_id}/schema", response_model=InferenceSchemaResponse)
async def get_execution_inference_schema(execution_id: str):
    """
    Retrieve the dynamic input schema, feature boundaries, default values,
    and sample request payload for a trained pipeline execution.
    """
    bundle = job_manager.get_inference_bundle(execution_id)
    if not bundle:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No live model inference bundle found for execution ID '{execution_id}'. Please execute the pipeline first."
        )

    feat_items: List[FeatureSchemaItem] = []
    features_summary = bundle.get("training_feature_summary", {})
    feature_names = bundle.get("feature_names", [])

    for f_name in feature_names:
        f_info = features_summary.get(f_name, {})
        feat_items.append(FeatureSchemaItem(
            name=f_name,
            data_type=f_info.get("data_type", "numeric"),
            min_value=f_info.get("min_value"),
            max_value=f_info.get("max_value"),
            median_value=f_info.get("median_value"),
            mean_value=f_info.get("mean_value"),
            default_value=f_info.get("default_value", 0.0),
            allowed_categories=f_info.get("allowed_categories")
        ))

    return InferenceSchemaResponse(
        execution_id=execution_id,
        task_type=bundle.get("task_type", "classification"),
        target_column=bundle.get("target_column"),
        target_classes=bundle.get("target_classes", []),
        features=feat_items,
        sample_payload=bundle.get("sample_row", {}),
        time_series_meta=bundle.get("forecasting_summary"),
        has_temporal_feature=bool(bundle.get("has_temporal_feature", False)),
        temporal_column=bundle.get("temporal_column"),
        min_year=bundle.get("min_year"),
        max_year=bundle.get("max_year"),
        annual_trend_pct=bundle.get("annual_trend_pct"),
        feature_trends=bundle.get("feature_trends")
    )


# -------------------------------------------------------------
# WORKFLOW VERSION HISTORY & AUDIT TRAIL ENDPOINTS (Option B)
# -------------------------------------------------------------

@router.get(
    "/{workflow_id}/history/compare",
    response_model=WorkflowCompareResponse,
    dependencies=[Depends(get_current_user)]
)
async def compare_workflow_executions(
    workflow_id: str,
    run_a: str = Query(..., description="First execution ID to compare"),
    run_b: str = Query(..., description="Second execution ID to compare"),
    db: AsyncSession = Depends(get_db)
):
    """
    Endpoint 4: Side-by-Side Execution Diffing.
    Compares metrics, hyperparameter changes, and graph modifications between two runs.
    """
    res_a = await db.execute(select(WorkflowExecution).where(WorkflowExecution.workflow_id == workflow_id, WorkflowExecution.id == run_a))
    exec_a = res_a.scalar_one_or_none()
    if not exec_a:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Execution '{run_a}' not found for workflow '{workflow_id}'.")

    res_b = await db.execute(select(WorkflowExecution).where(WorkflowExecution.workflow_id == workflow_id, WorkflowExecution.id == run_b))
    exec_b = res_b.scalar_one_or_none()
    if not exec_b:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Execution '{run_b}' not found for workflow '{workflow_id}'.")

    # 1. Compare Metrics
    metrics_a = exec_a.metrics or {}
    metrics_b = exec_b.metrics or {}
    all_metric_keys = sorted(list(set(list(metrics_a.keys()) + list(metrics_b.keys()))))
    
    metrics_diff: Dict[str, Dict[str, Any]] = {}
    lower_is_better_keys = {"loss", "log_loss", "mae", "mse", "rmse", "mean_squared_error", "mean_absolute_error"}

    for k in all_metric_keys:
        val_a = metrics_a.get(k)
        val_b = metrics_b.get(k)
        if isinstance(val_a, (int, float)) and isinstance(val_b, (int, float)):
            delta = round(float(val_b) - float(val_a), 4)
            pct_change = round((delta / abs(val_a)) * 100, 2) if val_a != 0 else None
            higher_is_better = k.lower() not in lower_is_better_keys
            improved = (delta > 0) if higher_is_better else (delta < 0)
            metrics_diff[k] = {
                "val_a": val_a,
                "val_b": val_b,
                "delta": delta,
                "pct_change": pct_change,
                "improved": improved
            }

    # 2. Compare Graph Nodes & Configs
    nodes_a = {n.get("id"): n for n in (exec_a.snapshot_nodes or []) if isinstance(n, dict)}
    nodes_b = {n.get("id"): n for n in (exec_b.snapshot_nodes or []) if isinstance(n, dict)}

    nodes_added = [
        {"id": nid, "recipe_id": n.get("recipe_id") or n.get("data", {}).get("recipe_id"), "label": n.get("content") or n.get("label")}
        for nid, n in nodes_b.items() if nid not in nodes_a
    ]
    nodes_removed = [
        {"id": nid, "recipe_id": n.get("recipe_id") or n.get("data", {}).get("recipe_id"), "label": n.get("content") or n.get("label")}
        for nid, n in nodes_a.items() if nid not in nodes_b
    ]

    configs_a = exec_a.snapshot_node_configs or {}
    configs_b = exec_b.snapshot_node_configs or {}
    common_node_ids = set(nodes_a.keys()).intersection(set(nodes_b.keys()))

    parameter_changes = []
    for nid in common_node_ids:
        cfg_entry_a = configs_a.get(nid, {})
        cfg_entry_b = configs_b.get(nid, {})
        params_a = cfg_entry_a.get("config", {}) if isinstance(cfg_entry_a, dict) else {}
        params_b = cfg_entry_b.get("config", {}) if isinstance(cfg_entry_b, dict) else {}
        r_id = (cfg_entry_b.get("recipe_id") or cfg_entry_a.get("recipe_id") or 
                nodes_b[nid].get("recipe_id") or nodes_b[nid].get("data", {}).get("recipe_id"))

        all_param_keys = set(list(params_a.keys()) + list(params_b.keys()))
        for p in all_param_keys:
            v_a = params_a.get(p)
            v_b = params_b.get(p)
            if v_a != v_b:
                parameter_changes.append({
                    "node_id": nid,
                    "recipe_id": r_id,
                    "parameter": p,
                    "val_run_a": v_a,
                    "val_run_b": v_b
                })

    config_diff = {
        "nodes_added": nodes_added,
        "nodes_removed": nodes_removed,
        "parameter_changes": parameter_changes,
        "total_nodes_run_a": len(nodes_a),
        "total_nodes_run_b": len(nodes_b),
    }

    return WorkflowCompareResponse(
        workflow_id=workflow_id,
        run_a={
            "id": exec_a.id,
            "version_number": exec_a.version_number,
            "run_label": exec_a.run_label,
            "status": exec_a.status,
            "created_at": exec_a.created_at.replace(tzinfo=timezone.utc).isoformat().replace("+00:00", "Z") if exec_a.created_at else "",
            "metrics": exec_a.metrics
        },
        run_b={
            "id": exec_b.id,
            "version_number": exec_b.version_number,
            "run_label": exec_b.run_label,
            "status": exec_b.status,
            "created_at": exec_b.created_at.replace(tzinfo=timezone.utc).isoformat().replace("+00:00", "Z") if exec_b.created_at else "",
            "metrics": exec_b.metrics
        },
        metrics_diff=metrics_diff,
        config_diff=config_diff
    )


@router.get(
    "/{workflow_id}/history",
    response_model=List[WorkflowExecutionSummaryResponse],
    dependencies=[Depends(get_current_user)]
)
async def list_workflow_history(
    workflow_id: str,
    limit: int = Query(20, ge=1, le=100, description="Max history runs to retrieve"),
    offset: int = Query(0, ge=0, description="Offset for pagination"),
    db: AsyncSession = Depends(get_db)
):
    """
    Endpoint 1: Lightweight History Timeline List.
    Retrieves execution history sorted in descending version order.
    Defers heavy columns (step_snapshots, reports, logs) to keep Swagger and client responses blazing fast.
    """
    # Verify workflow exists
    wf_res = await db.execute(select(Workflow).where(Workflow.id == workflow_id))
    wf = wf_res.scalar_one_or_none()
    if not wf:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Workflow workbook '{workflow_id}' not found."
        )

    stmt = (
        select(WorkflowExecution)
        .options(
            load_only(
                WorkflowExecution.id,
                WorkflowExecution.workflow_id,
                WorkflowExecution.version_number,
                WorkflowExecution.run_label,
                WorkflowExecution.status,
                WorkflowExecution.total_duration_ms,
                WorkflowExecution.metrics,
                WorkflowExecution.snapshot_nodes,
                WorkflowExecution.snapshot_edges,
                WorkflowExecution.created_at,
            )
        )
        .where(WorkflowExecution.workflow_id == workflow_id)
        .order_by(WorkflowExecution.version_number.desc())
        .offset(offset)
        .limit(limit)
    )
    res = await db.execute(stmt)
    executions = res.scalars().all()

    # Backward-compatibility fallback: synthesize Run #1 if none exist but last_execution exists
    if not executions:
        if wf.last_execution and isinstance(wf.last_execution, dict) and wf.last_execution.get("status") not in ("UNRUN", "unrun", None):
            last_ex = wf.last_execution
            norm_status = normalize_history_status(last_ex.get("status"))
            synth_rec = WorkflowExecution(
                id=await _unused_id(db, WorkflowExecution, last_ex.get("execution_id")),
                workflow_id=workflow_id,
                version_number=1,
                run_label="Run #1",
                status=norm_status,
                total_duration_ms=round(float(last_ex.get("total_duration_ms", 0.0)), 2),
                snapshot_nodes=jsonable_encoder(last_ex.get("snapshot_nodes") or last_ex.get("nodes") or wf.nodes or []),
                snapshot_edges=jsonable_encoder(last_ex.get("snapshot_edges") or last_ex.get("edges") or wf.edges or []),
                snapshot_node_configs=jsonable_encoder(last_ex.get("snapshot_node_configs") or last_ex.get("node_configs") or wf.node_configs or {}),
                metrics=jsonable_encoder(last_ex.get("final_metrics") or last_ex.get("metrics") or {}),
                reports=jsonable_encoder({
                    "anomaly_summary": last_ex.get("anomaly_summary"),
                    "forecasting_summary": last_ex.get("forecasting_summary"),
                    "governance_summary": last_ex.get("governance_summary"),
                    "node_results": last_ex.get("node_results"),
                    "inference_schema": last_ex.get("inference_schema"),
                }),
                step_snapshots=jsonable_encoder(last_ex.get("step_snapshots") or {}),
                logs=jsonable_encoder(last_ex.get("execution_logs") or last_ex.get("logs") or []),
            )
            db.add(synth_rec)
            await db.commit()
            await db.refresh(synth_rec)
            executions = [synth_rec]
        else:
            # UNRUN workbook fallback: Always return standard lightweight UNRUN history summary
            return [
                WorkflowExecutionSummaryResponse(
                    id=f"unrun_{wf.id}",
                    workflow_id=wf.id,
                    version_number=1,
                    run_label="Run #1",
                    status="UNRUN",
                    total_duration_ms=0.0,
                    metrics={},
                    nodes_count=len(wf.nodes or []),
                    edges_count=len(wf.edges or []),
                    created_at=wf.created_at or datetime.now(timezone.utc)
                )
            ]

    response_items: List[WorkflowExecutionSummaryResponse] = []
    for ex in executions:
        label = ex.run_label or f"Run #{ex.version_number}"
        if " (Initial Execution)" in label:
            label = label.replace(" (Initial Execution)", "")

        response_items.append(
            WorkflowExecutionSummaryResponse(
                id=ex.id,
                workflow_id=ex.workflow_id,
                version_number=ex.version_number,
                run_label=label,
                status=normalize_history_status(ex.status),
                total_duration_ms=round(float(ex.total_duration_ms or 0.0), 2),
                metrics=sanitize_summary_metrics(ex.metrics),
                nodes_count=len(ex.snapshot_nodes or []),
                edges_count=len(ex.snapshot_edges or []),
                created_at=ex.created_at
            )
        )
    return response_items


@router.delete(
    "/{workflow_id}/history",
    dependencies=[Depends(require_role("Tenant Admin", "Data Scientist"))]
)
async def prune_workflow_history(
    workflow_id: str,
    keep_latest: bool = Query(True, description="If true, keeps the latest execution as version 1; if false, deletes all versions"),
    db: AsyncSession = Depends(get_db)
):
    """
    Prunes execution history for a workflow to keep Swagger and history API lightweight.
    When keep_latest=True, retains only the latest active execution as Version 1 and removes older bloated runs.
    """
    wf_res = await db.execute(select(Workflow).where(Workflow.id == workflow_id))
    wf = wf_res.scalar_one_or_none()
    if not wf:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Workflow workbook '{workflow_id}' not found."
        )

    stmt = (
        select(WorkflowExecution)
        .where(WorkflowExecution.workflow_id == workflow_id)
        .order_by(WorkflowExecution.version_number.desc(), WorkflowExecution.created_at.desc())
    )
    res = await db.execute(stmt)
    executions = res.scalars().all()

    if not executions:
        return {"workflow_id": workflow_id, "deleted_count": 0, "message": "No history versions found."}

    if keep_latest:
        latest = executions[0]
        latest.version_number = 1
        latest.run_label = "Run #1"
        deleted_count = 0
        for older in executions[1:]:
            await db.delete(older)
            deleted_count += 1
        await db.commit()
        await db.refresh(latest)
        return {
            "workflow_id": workflow_id,
            "deleted_count": deleted_count,
            "active_version": 1,
            "execution_id": latest.id,
            "message": f"Successfully deleted {deleted_count} older versions. Active version set to Version 1."
        }
    else:
        deleted_count = len(executions)
        for ex in executions:
            await db.delete(ex)
        await db.commit()
        return {
            "workflow_id": workflow_id,
            "deleted_count": deleted_count,
            "message": f"Successfully deleted all {deleted_count} versions."
        }


@router.get(
    "/{workflow_id}/history/{execution_id}",
    response_model=WorkflowExecutionDetailResponse,
    dependencies=[Depends(get_current_user)]
)
async def get_workflow_execution_detail(
    workflow_id: str,
    execution_id: str,
    db: AsyncSession = Depends(get_db)
):
    """
    Endpoint 2: Run Deep-Dive (Full Frozen Snapshot & Diagnostics).
    Returns complete frozen graph configurations, reports, confusion matrices, and step logs.
    """
    stmt = select(WorkflowExecution).where(
        WorkflowExecution.workflow_id == workflow_id,
        WorkflowExecution.id == execution_id
    )
    res = await db.execute(stmt)
    ex = res.scalar_one_or_none()
    if not ex:
        if _is_unrun_placeholder(execution_id):
            wf_res = await db.execute(select(Workflow).where(Workflow.id == workflow_id))
            wf = wf_res.scalar_one_or_none()
            if wf:
                # The saved workflow is the truth for a workflow that never ran; an old last-run
                # record (or one without a node list) must not hide or replace its nodes.
                unrun_nodes, unrun_edges, unrun_configs = _unrun_topology(wf)
                return WorkflowExecutionDetailResponse(
                    id=execution_id,
                    workflow_id=workflow_id,
                    version_number=1,
                    run_label="Run #1",
                    status="UNRUN",
                    total_duration_ms=0.0,
                    snapshot_nodes=unrun_nodes,
                    snapshot_edges=unrun_edges,
                    snapshot_node_configs=unrun_configs,
                    metrics={},
                    reports={},
                    step_snapshots={},
                    logs=[],
                    created_at=wf.created_at or datetime.now(timezone.utc)
                )
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Execution '{execution_id}' not found for workflow '{workflow_id}'."
        )

    return WorkflowExecutionDetailResponse(
        id=ex.id,
        workflow_id=ex.workflow_id,
        version_number=ex.version_number,
        run_label=ex.run_label,
        status=ex.status,
        total_duration_ms=ex.total_duration_ms,
        snapshot_nodes=ex.snapshot_nodes or [],
        snapshot_edges=ex.snapshot_edges or [],
        snapshot_node_configs=ex.snapshot_node_configs or {},
        metrics=ex.metrics,
        reports=ex.reports,
        step_snapshots=ex.step_snapshots,
        logs=ex.logs,
        created_at=ex.created_at
    )


@router.post("/predict", response_model=PredictionResponse)
async def predict_latest(
    execution_id: str = Query(..., description="The execution ID of the trained pipeline"),
    payload: PredictionRequest = Body(...)
):
    """
    Convenience endpoint for live predictions passing execution_id as a query parameter.
    """
    return await predict_with_execution(execution_id=execution_id, payload=payload)


@router.post("/{execution_id}/predict", response_model=PredictionResponse)
async def predict_with_execution(
    execution_id: str,
    payload: PredictionRequest = Body(...)
):
    """
    Execute live model inference using the trained pipeline artifacts from a specific execution run.
    Supports single feature dictionaries, batch CSV records, or time-series forecast horizon / date ranges.
    """
    bundle = job_manager.get_inference_bundle(execution_id)
    if not bundle:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No live model inference bundle found for execution ID '{execution_id}'. Please execute the pipeline first."
        )

    response = PipelineInferencer.predict(bundle=bundle, request=payload)
    if response.status == "FAILED":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Prediction failed: {response.error_message}"
        )
    return response


def _convert_prediction_to_csv(response: PredictionResponse) -> str:
    trajectory = response.trajectory or response.forecast_records or []
    if trajectory:
        df_csv = pd.DataFrame(trajectory)
        return df_csv.to_csv(index=False)
    elif response.probabilities:
        df_csv = pd.DataFrame([
            {"class_label": k, "probability_pct": round(v * 100, 2), "is_predicted": (k == str(response.prediction))}
            for k, v in response.probabilities.items()
        ])
        return df_csv.to_csv(index=False)
    else:
        record = response.inferred_inputs or {}
        record[response.target_column or "prediction"] = response.prediction
        if response.confidence is not None:
            record["confidence_pct"] = round(response.confidence * (100 if response.confidence <= 1 else 1), 1)
        if response.risk_level:
            record["risk_level"] = response.risk_level
        df_csv = pd.DataFrame([record])
        return df_csv.to_csv(index=False)


@router.post("/{execution_id}/predict/export-csv", dependencies=[Depends(require_export_access)])
async def export_prediction_csv(
    execution_id: str,
    payload: PredictionRequest = Body(...)
):
    """
    Executes model inference and returns the predicted output directly as a downloadable CSV file.
    """
    response = await predict_with_execution(execution_id=execution_id, payload=payload)
    csv_str = _convert_prediction_to_csv(response)
    return Response(
        content=csv_str,
        media_type="text/csv",
        headers={
            "Content-Disposition": f"attachment; filename=prediction_export_{execution_id}.csv"
        }
    )


@router.post("/{execution_id}/generate-future-dataset", response_model=NativeCadenceDatasetResponse)
async def generate_future_dataset(
    execution_id: str,
    payload: NativeCadenceDatasetRequest = Body(...)
):
    """
    Generates a full row-by-row synthetic future dataset at the original dataset's native
    temporal cadence (e.g. weekly per Store ID or daily per SKU), with predicted target
    and predicted feature values formatted in the exact schema of the original CSV.
    """
    bundle = job_manager.get_inference_bundle(execution_id)
    if not bundle:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No live model inference bundle found for execution ID '{execution_id}'. Please execute the pipeline first."
        )

    return PipelineInferencer.generate_native_cadence_dataset(bundle=bundle, request=payload)


def _convert_combined_dataset_to_csv(response: CombinedDatasetResponse) -> str:
    if response.records:
        df_csv = pd.DataFrame(response.records)
        if response.columns:
            ordered_cols = [c for c in response.columns if c in df_csv.columns]
            for c in df_csv.columns:
                if c not in ordered_cols:
                    ordered_cols.append(c)
            df_csv = df_csv[ordered_cols]
        return df_csv.to_csv(index=False)
    return ""


@router.post("/{execution_id}/generate-future-dataset/combined", response_model=CombinedDatasetResponse)
async def generate_combined_dataset(
    execution_id: str,
    payload: CombinedDatasetRequest = Body(...)
):
    """
    Combines historical ground truth dataset records with synthetic future predicted records
    in chronological sequence under original CSV headers + RECORD_TYPE column ('HISTORICAL' vs 'PREDICTED').
    """
    bundle = job_manager.get_inference_bundle(execution_id)
    if not bundle:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No live model inference bundle found for execution ID '{execution_id}'. Please execute the pipeline first."
        )

    return PipelineInferencer.generate_combined_dataset(bundle=bundle, request=payload)


@router.post("/{execution_id}/generate-future-dataset/export-combined-csv", dependencies=[Depends(require_export_access)])
async def export_combined_dataset_csv(
    execution_id: str,
    payload: CombinedDatasetRequest = Body(...)
):
    """
    Generates combined historical and synthetic future dataset, returning it as a downloadable CSV file.
    """
    combined_resp = await generate_combined_dataset(execution_id=execution_id, payload=payload)
    csv_str = _convert_combined_dataset_to_csv(combined_resp)
    return Response(
        content=csv_str,
        media_type="text/csv",
        headers={
            "Content-Disposition": f"attachment; filename=combined_dataset_{execution_id}.csv"
        }
    )


@router.get("/scheduler/status")
async def get_cron_scheduler_status():
    """Returns the live status of the background workflow cron scheduler."""
    from backend.app.workflows.scheduler import workflow_scheduler
    return {
        "running": workflow_scheduler._running,
        "check_interval_seconds": workflow_scheduler.check_interval_seconds,
        "recent_triggered_count": len(workflow_scheduler._last_triggered),
        "recent_triggered": workflow_scheduler._last_triggered
    }


@router.post("/scheduler/tick")
async def trigger_cron_scheduler_tick(
    force: bool = Query(False, description="Force execution immediately regardless of clock minute"),
    workflow_id: Optional[str] = Query(None, description="Optional target workflow ID to evaluate or trigger")
):
    """Manually triggers a schedule evaluation tick (for testing and manual triggering)."""
    from backend.app.workflows.scheduler import workflow_scheduler
    triggered = await workflow_scheduler.tick(force=force, target_workflow_id=workflow_id)
    return {
        "status": "COMPLETED",
        "force": force,
        "target_workflow_id": workflow_id,
        "triggered_count": len(triggered),
        "triggered_workflow_ids": triggered
    }


@router.post("/{workflow_id}/trigger-cron")
async def trigger_workflow_cron_immediately(
    workflow_id: str,
    db: AsyncSession = Depends(get_db)
):
    """
    Manually triggers the cron schedule node of a specific workflow workbook immediately,
    bypassing clock minute matching.
    """
    from backend.app.workflows.scheduler import workflow_scheduler
    res = await db.execute(select(Workflow).where(Workflow.id == workflow_id))
    wf = res.scalar_one_or_none()
    if not wf:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Workflow workbook '{workflow_id}' not found."
        )

    cron_cfg = workflow_scheduler._extract_cron_config(wf)
    if not cron_cfg:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Workflow '{workflow_id}' does not have an active 'cron_trigger' node configured."
        )

    triggered = await workflow_scheduler.tick(force=True, target_workflow_id=workflow_id)
    return {
        "status": "TRIGGERED",
        "workflow_id": workflow_id,
        "workflow_name": wf.name,
        "cron_expression": cron_cfg["cron_expression"],
        "interval_preset": cron_cfg.get("interval_preset"),
        "timezone": cron_cfg.get("timezone", "UTC"),
        "message": f"Pipeline '{wf.name}' ({workflow_id}) scheduled execution started successfully."
    }