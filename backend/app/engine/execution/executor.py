import time
import re
import traceback
from collections import defaultdict, deque
from typing import Dict, Any, List, Optional, Callable
from datetime import datetime, timezone, date, time as dt_time, timedelta
from decimal import Decimal
import uuid
import pandas as pd
import numpy as np
from pydantic import BaseModel, Field

from backend.app.engine.dag.graph import WorkflowGraph, WorkflowNode
from backend.app.recipes.base.registry import recipe_registry
from backend.app.core.exceptions import ExecutionException
from backend.app.core.logging import logger


class NodeExecutionResult(BaseModel):
    node_id: str
    recipe_id: str
    status: str  # "SUCCESS", "FAILED", "SKIPPED", "WARNING" (ended without a result; steps after it are skipped)
    duration_ms: float
    error_message: Optional[str] = None
    error_title: Optional[str] = None
    error_suggestion: Optional[str] = None
    output_summary: Dict[str, Any] = Field(default_factory=dict)

    model_config = {"arbitrary_types_allowed": True}


def diagnose_execution_error(
    recipe: Any,
    error: Exception,
    inputs: Dict[str, Any],
    config: Dict[str, Any],
    context: Dict[str, Any]
) -> Dict[str, str]:
    """
    Translates cryptic low-level Python/C++/ML library errors into plain-English root causes
    and concrete, actionable step-by-step UI suggestions for the visual pipeline canvas.
    """
    err_str = str(error)
    rec_name = getattr(recipe, "name", "Processor")

    # 0. Too few rows to split or train (our splitters' message, and scikit-learn's own)
    if any(k in err_str for k in ["Not enough rows to split", "resulting train set will be empty",
                                  "resulting test set will be empty", "least populated class in y has only 1 member",
                                  "should be greater or equal to the number of classes"]):
        return {
            "title": "Not Enough Data",
            "message": f"'{rec_name}' does not have enough rows: {err_str}",
            "suggestion": "Load more rows into the source (a split needs at least 2; a useful model 20 or more), "
                          "or remove the split and model steps until there is more data.",
        }

    # 1. Unencoded Categorical/String Columns in ML Trainers
    if any(k in err_str for k in ["enable_categorical", "DataFrame.dtypes for data must be int, float", "could not convert string to float", "cannot convert string"]):
        return {
            "title": "Unencoded Categorical Features",
            "message": f"Trainer '{rec_name}' received non-numeric text columns. Machine learning algorithms require categorical features to be encoded into numbers.",
            "suggestion": "Insert a 'Categorical Feature Encoder' processor before 'Train / Test Splitter' to choose an encoding strategy (One-Hot, Target, Label, or Binary)."
        }

    # 2. Missing Train/Test Split or Missing Partition Keys
    if any(k in err_str for k in ["expects 'X_train' and 'y_train'", "expects 'X_test' and 'y_test'"]):
        return {
            "title": "Missing Dataset Split",
            "message": f"'{rec_name}' requires train/test dataset partitions but did not find them in upstream inputs.",
            "suggestion": "Connect a 'Train / Test Splitter' processor before this component and ensure a target column is selected."
        }

    # 3. Missing Model in Model Evaluator
    if "expects a trained 'model'" in err_str:
        return {
            "title": "Missing Trained Model",
            "message": f"'{rec_name}' requires a trained machine learning model to evaluate.",
            "suggestion": "Connect a model trainer (e.g. XGBoost, Random Forest, LightGBM, CatBoost) to this Evaluator."
        }

    # 4. Time Series Forecaster Missing Date Column
    if any(k in err_str for k in ["'ds'", "time-series observations", "date_column"]):
        return {
            "title": "Time-Series Date Column Issue",
            "message": f"Forecaster '{rec_name}' could not identify a valid sequential date column.",
            "suggestion": "Open processor settings and configure 'date_column' to your date/timestamp column (e.g., 'OrderDate', 'Date')."
        }

    # 5. Target Column Missing or Not Found
    if any(k in err_str for k in ["Target column", "target_column", "not found in dataframe"]):
        return {
            "title": "Target Column Not Found",
            "message": f"The target variable specified does not exist in the incoming dataset.",
            "suggestion": "Open processor configuration and select a valid target column from your dataset."
        }

    # 6. Feature Dimension Mismatch
    if "not aligned" in err_str or "feature_names" in err_str:
        return {
            "title": "Feature Dimension Mismatch",
            "message": f"The feature columns in test data do not match what the model was trained on.",
            "suggestion": "Ensure the exact same preprocessing steps (Imputer, Scaler, Encoder) are applied before both training and testing."
        }

    # 7. Dataset Join / Merge Column Missing
    if any(k in err_str for k in ["Join key", "join_type", "KeyError: 'left_on'", "MergeError", "requires two incoming datasets"]):
        return {
            "title": "Dataset Join Error",
            "message": f"Dataset Join processor '{rec_name}' failed: {err_str}",
            "suggestion": "Verify that two datasets are connected and that the join keys (left_on / right_on) exist in both datasets."
        }

    # 8. MongoDB Connection & Driver Errors
    if any(k in err_str for k in ["ServerSelectionTimeoutError", "No replica set members found", "pymongo", "dnspython", "MongoDB connection", "OperationFailure"]):
        if "dnspython" in err_str:
            return {
                "title": "MongoDB Atlas SRV Resolver Missing",
                "message": "Connecting to MongoDB Atlas (mongodb+srv://) requires the 'dnspython' package.",
                "suggestion": "Install 'dnspython>=2.6.0' in requirements or configure standard host/port parameters."
            }
        if any(a in err_str for a in ["Authentication failed", "auth failed", "AuthenticationFailed"]):
            return {
                "title": "MongoDB Authentication Failed",
                "message": f"Authentication failed for user '{config.get('username') or 'specified in URI'}'. Invalid username or password.",
                "suggestion": "Verify MongoDB username, password, and authSource database (e.g. 'admin'). For Atlas, verify Database User permissions."
            }
        if any(t in err_str for t in ["ServerSelectionTimeoutError", "timed out", "No replica set members"]):
            return {
                "title": "MongoDB Connection Timed Out",
                "message": "Could not connect to MongoDB server within timeout period. The server may be unreachable, offline, or behind a firewall.",
                "suggestion": "1) If using MongoDB Atlas, check Network Access IP Access List to ensure the server IP is whitelisted (or 0.0.0.0/0). 2) Verify host IP/port and firewall settings."
            }
        return {
            "title": "MongoDB Connection Error",
            "message": err_str,
            "suggestion": "Verify MongoDB connection URI, database and collection names, and network access."
        }

    # 9. Relational & Warehouse Database Errors (MySQL, PostgreSQL, Snowflake, Redshift, BigQuery)
    if any(k in err_str for k in ["Access denied for user", "password authentication failed", "28000", "28P01", "Incorrect username or password"]):
        return {
            "title": "Database Authentication Failed",
            "message": f"Access denied: Invalid database credentials for '{rec_name}'.",
            "suggestion": "Verify your database username and password in the connector settings."
        }
    if any(k in err_str for k in ["Unknown database", "database does not exist", "3D000", "1049"]):
        return {
            "title": "Database Not Found",
            "message": f"The database specified does not exist on the database server.",
            "suggestion": "Check the database name in the connector configuration."
        }
    # Database Column Not Found (must precede general "does not exist" table check)
    if any(k in err_str for k in ["42703", "1054", "UndefinedColumn", "Unknown column"]) or (
        "column" in err_str.lower() and any(k in err_str.lower() for k in ["does not exist", "not found", "unknown column"])
    ):
        return {
            "title": "Database Column Not Found",
            "message": err_str,
            "suggestion": "Verify that the selected column(s) exist in the specified table. When selecting multiple tables or an entire schema, select all columns (*) to avoid cross-table column mismatches."
        }
    if any(k in err_str for k in ["doesn't exist", "relation", "does not exist", "42P01", "1146", "Object does not exist"]):
        return {
            "title": "Database Table Not Found",
            "message": err_str,
            "suggestion": "Verify that the table exists in the database and check for exact case-sensitivity."
        }
    # SQL Syntax Error (e.g. MySQL 1064, PostgreSQL 42601)
    if any(k in err_str for k in ["1064", "42601", "syntax error", "SyntaxError"]) or "check the manual that corresponds to your MySQL" in err_str:
        return {
            "title": "SQL Syntax Error",
            "message": err_str,
            "suggestion": "Check the custom SQL query for syntax issues. Ensure there are no dangling semicolons, unclosed quotes, or invalid clauses before pagination limits."
        }
    # 9b. Message Broker & Streaming Connectivity (RabbitMQ, Kafka, MQTT, WebSockets)
    is_streaming_or_broker = (
        getattr(recipe, "subgroup", "") == "Streaming & Change Data"
        or any(k in err_str.lower() for k in ["rabbitmq", "pika", "amqp", "kafka", "mqtt", "broker"])
        or any(k in rec_name.lower() for k in ["rabbitmq", "kafka", "mqtt", "websocket", "streaming"])
    )
    if is_streaming_or_broker and any(c in err_str.lower() for c in ["connection refused", "broker", "failed connecting", "unreachable", "amqpconnectionerror", "timed out", "nobrokersavailable", "accessrefused", "login was refused", "authentication", "credential"]):
        if any(a in err_str.lower() for a in ["accessrefused", "login was refused", "authentication", "credential", "permission denied", "auth failed"]):
            return {
                "title": "Message Broker Authentication Failed",
                "message": f"Authentication rejected by {rec_name} broker: {err_str}",
                "suggestion": "Verify your username, password, and virtual host settings in the processor configuration."
            }
        return {
            "title": f"{rec_name} Broker Unreachable",
            "message": f"Could not establish connection to the message broker: {err_str}",
            "suggestion": "Verify that the message broker host and port are active, accessible from this server, and not blocked by firewall rules. Alternatively, enable Simulation Mode for demo runs."
        }

    if any(k in err_str for k in ["Can't connect to MySQL server", "could not connect to server", "Connection refused", "OperationalError"]):
        return {
            "title": "Database Server Unreachable",
            "message": f"Could not establish connection to the database server: {err_str}",
            "suggestion": "Verify the server host IP and port (e.g. 3306 for MySQL, 5432 for PostgreSQL) and ensure server firewall allows inbound connections."
        }

    # Default fallback (aware of source vs transformation nodes)
    is_source = (
        getattr(recipe, "category", "") == "ingestion"
        or not getattr(recipe, "input_types", None)
        or len(getattr(recipe, "input_types", [])) == 0
    )
    fallback_suggestion = (
        "Verify processor configuration parameters, credentials, network accessibility, and file/resource paths."
        if is_source
        else "Check incoming connection handles and verify the processor configuration parameters."
    )
    return {
        "title": f"Execution Error in {rec_name}",
        "message": err_str,
        "suggestion": fallback_suggestion
    }


class WorkflowExecutionResult(BaseModel):
    execution_id: str
    workflow_id: Optional[str] = None
    status: str  # "SUCCESS", "FAILED"
    total_duration_ms: float
    node_results: List[Any] = Field(default_factory=list)
    final_metrics: Optional[Dict[str, Any]] = None
    anomaly_summary: Optional[Dict[str, Any]] = None
    forecasting_summary: Optional[Dict[str, Any]] = None
    governance_summary: Optional[Dict[str, Any]] = None
    logs: List[str] = Field(default_factory=list)
    node_outputs: Dict[str, Any] = Field(default_factory=dict)
    step_snapshots: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    execution_trace: List[Dict[str, Any]] = Field(default_factory=list)
    inference_schema: Optional[Dict[str, Any]] = None

    model_config = {"arbitrary_types_allowed": True}


def make_json_safe(obj: Any) -> Any:
    """
    Recursively converts arbitrary Python/ML objects (DataFrames, Timestamps, ndarrays, numpy scalars,
    models, Decimals, times) into standard, JSON-serializable primitives for FastAPI Pydantic responses.
    """
    if obj is None:
        return None
    if isinstance(obj, Decimal):
        try:
            if obj.is_nan() or obj.is_infinite():
                return None
            val_f = float(obj)
            return int(val_f) if val_f.is_integer() else val_f
        except Exception:
            return float(obj)
    if isinstance(obj, (pd.Timestamp, datetime, date, dt_time)):
        return obj.isoformat()
    if isinstance(obj, timedelta):
        return str(obj)
    if isinstance(obj, uuid.UUID):
        return str(obj)
    if isinstance(obj, (bytes, bytearray)):
        if obj == b"\x01":
            return True
        if obj == b"\x00":
            return False
        try:
            decoded = obj.decode("utf-8")
            if decoded.isprintable():
                return decoded
        except Exception:
            pass
        try:
            if len(obj) <= 8:
                return int.from_bytes(obj, byteorder="big")
        except Exception:
            pass
        return obj.hex()
    if isinstance(obj, pd.DataFrame):
        clean_df = obj.copy()
        for c in clean_df.select_dtypes(include=["datetime", "datetimetz"]).columns:
            clean_df[c] = clean_df[c].dt.strftime("%Y-%m-%d %H:%M:%S")
        try:
            clean_df = clean_df.replace({float("nan"): None, float("inf"): None, float("-inf"): None})
            clean_df = clean_df.where(pd.notnull(clean_df), None)
            raw_records = clean_df.to_dict(orient="records")
        except Exception:
            raw_records = clean_df.to_dict(orient="records")
        return {
            "type": "DataFrame",
            "shape": list(obj.shape),
            "columns": list(obj.columns),
            "records": [make_json_safe(r) for r in raw_records]
        }
    elif isinstance(obj, pd.Series):
        try:
            clean_s = obj.replace({float("nan"): None, float("inf"): None, float("-inf"): None})
            records = clean_s.to_dict()
        except Exception:
            records = obj.to_dict()
        return {str(k): make_json_safe(v) for k, v in records.items()}
    elif isinstance(obj, np.ndarray):
        return [make_json_safe(v) for v in obj.tolist()]
    elif isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    elif isinstance(obj, (np.integer, int)):
        return int(obj)
    elif isinstance(obj, (np.floating, float)):
        return None if (np.isnan(obj) or np.isinf(obj)) else float(obj)
    elif isinstance(obj, dict):
        return {str(k): make_json_safe(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple, set)):
        return [make_json_safe(v) for v in obj]
    elif hasattr(obj, "to_dict") and callable(getattr(obj, "to_dict")):
        try:
            return make_json_safe(obj.to_dict())
        except Exception:
            return str(obj)
    elif type(obj).__module__ != "builtins":
        return f"<{type(obj).__name__} Object>"
    else:
        return obj


def _emit(on_event: Optional[Callable[[Dict[str, Any]], None]], event: Dict[str, Any]) -> None:
    """Sends a live progress event (log line / node started / node finished). Never breaks a run."""
    if on_event is None:
        return
    try:
        on_event(event)
    except Exception as e:  # a broken listener must not fail the workflow
        logger.debug(f"progress listener error: {e}")


class _LiveLog(list):
    """A normal list of log lines that also publishes every new line as it is added."""

    def __init__(self, on_event: Optional[Callable[[Dict[str, Any]], None]] = None):
        super().__init__()
        self._on_event = on_event

    def append(self, message: Any) -> None:
        super().append(message)
        _emit(self._on_event, {"type": "log", "index": len(self) - 1, "message": message})


# Artifacts that flow from a node into the shared pipeline context.
_CONTEXT_KEYS = [
    "X_test", "y_test", "X_train", "y_train", "dataframe", "forecast_df",
    "model", "scaler", "encoder", "task_type", "feature_names", "feature_importances",
    "target_classes", "target_encoder", "target_column", "imputer_stats",
    "vectorizer", "text_column", "split_mode", "categorical_maps"
]


class DAGExecutor:
    """
    Unified In-Memory DAG Execution Engine.
    Executes nodes in topological order, manages context passing,
    and captures metrics, summaries, diagnostic artifacts, and step snapshots.
    """

    @staticmethod
    def _propagate_context(outputs: Dict[str, Any], node: Any, pipeline_context: Dict[str, Any]) -> None:
        """Copies a node's standard artifacts into the shared context (never overwrites with None)."""
        for key in _CONTEXT_KEYS:
            if key in outputs and outputs[key] is not None:
                pipeline_context[key] = outputs[key]
        if "target_column" in (node.config or {}) and node.config["target_column"]:
            pipeline_context["target_column"] = node.config["target_column"]

    @classmethod
    def _cache_dataframe(cls, execution_id: str, node_id: str, outputs: Dict[str, Any], recipe_id: str = "") -> None:
        """Caches a node's dataframe on disk for instant pagination, previews, and CSV download.
        Also saves everything else the node produced (train/test sets, metrics, model) as
        downloadable artifacts, and seeds the test-step cache for instant canvas previewing."""
        try:
            from backend.app.engine.execution.node_artifacts import save_node_artifacts
            save_node_artifacts(execution_id, node_id, outputs)
        except Exception:
            pass
        try:
            from backend.app.engine.execution.step_executor import NodeStepExecutor
            NodeStepExecutor.save_node_output(
                session_id=execution_id,
                node_id=node_id,
                recipe_id=recipe_id,
                outputs=outputs
            )
        except Exception:
            pass
        df_out = outputs.get("dataframe")
        if df_out is None or not isinstance(df_out, pd.DataFrame):
            for fallback_k in ["dataframe_train", "dataframe_test", "matched_dataframe", "forecast_df"]:
                if isinstance(outputs.get(fallback_k), pd.DataFrame):
                    df_out = outputs[fallback_k]
                    break
            if df_out is None:
                for v in outputs.values():
                    if isinstance(v, pd.DataFrame):
                        df_out = v
                        break
        if isinstance(df_out, pd.DataFrame) and len(df_out) > 0:
            try:
                from backend.app.infrastructure.storage.storage_manager import storage_manager
                from backend.app.core.tenant_context import tenant_cache_dir
                p_rel = f"{tenant_cache_dir()}/executions/{execution_id}/{node_id}.parquet"
                p_abs = storage_manager.get_absolute_path(p_rel)
                storage_manager.safe_to_parquet(df_out, p_abs)
            except Exception:
                pass

    @classmethod
    def execute_workflow(
        cls,
        execution_id: str,
        workflow: WorkflowGraph,
        initial_df: Optional[pd.DataFrame] = None,
        context: Optional[Dict[str, Any]] = None,
        include_node_outputs: bool = False,
        on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
        resume_from: Optional[str] = None,
    ) -> WorkflowExecutionResult:
        """
        on_event:    optional callback receiving live progress events while the run is
                     going (used by the job manager for live logs / node status).
        resume_from: ID of an earlier FAILED execution. Nodes that succeeded there and
                     haven't changed (same recipe, config, connections and upstream) are
                     not executed again; their saved outputs are reused.
        """
        from backend.app.engine.execution import run_state as _rs

        start_time = time.time()
        logs: List[str] = _LiveLog(on_event)
        node_results: List[NodeExecutionResult] = []
        state: Optional[Any] = None

        def _add_result(res: NodeExecutionResult) -> None:
            node_results.append(res)
            if res.status == "FAILED" and state is not None:
                state.node_failed(res.node_id)
            _emit(on_event, {
                "type": "node_finished",
                "node_id": res.node_id,
                "recipe_id": res.recipe_id,
                "status": res.status,
                "duration_ms": res.duration_ms,
                "error_message": res.error_message,
                "reused": bool((res.output_summary or {}).get("reused_from")),
                "iteration": current_iter,
                "step_index": current_step_idx,
            })
        node_outputs: Dict[str, Dict[str, Any]] = {}
        step_snapshots: Dict[str, Dict[str, Any]] = {}
        execution_trace: List[Dict[str, Any]] = []
        current_step_idx = 0
        current_iter = 1
        
        final_metrics = None
        anomaly_summary = None
        forecasting_summary = None
        governance_summary = None

        pipeline_context = dict(context or {})
        from backend.app.core.tenant_context import (
            get_current_workflow_id,
            get_current_execution_id,
            get_current_session_id,
        )
        if "workflow_id" not in pipeline_context or not pipeline_context["workflow_id"]:
            pipeline_context["workflow_id"] = getattr(workflow, "id", None) or getattr(workflow, "workflow_id", None) or get_current_workflow_id()
        if "execution_id" not in pipeline_context or not pipeline_context["execution_id"]:
            pipeline_context["execution_id"] = execution_id or get_current_execution_id()
        if "session_id" not in pipeline_context or not pipeline_context["session_id"]:
            pipeline_context["session_id"] = get_current_session_id()
        if initial_df is not None:
            pipeline_context["dataframe"] = initial_df.copy()

        logs.append(f"[{datetime.now(timezone.utc).strftime('%H:%M:%S')}] Starting execution '{execution_id}'")

        # 1. Topological Sorting
        try:
            ordered_nodes = workflow.get_topological_order()
        except Exception as e:
            if hasattr(e, "errors") and getattr(e, "errors"):
                for err in getattr(e, "errors"):
                    logs.append(f"❌ DAG Resolution Error: {err}")
            else:
                logs.append(f"❌ DAG Resolution Error: {str(e)}")
            return WorkflowExecutionResult(
                execution_id=execution_id,
                status="FAILED",
                total_duration_ms=0.0,
                node_results=[],
                logs=logs
            )

        # 2. Build In-Edge map to find parent nodes and incoming edge details
        parent_map: Dict[str, List[str]] = {n.id: [] for n in workflow.nodes}
        in_edges_map: Dict[str, List[Any]] = {n.id: [] for n in workflow.nodes}
        for edge in workflow.edges:
            parent_map[edge.target].append(edge.source)
            in_edges_map[edge.target].append(edge)

        overall_status = "SUCCESS"

        def _capture_summaries(outputs: Dict[str, Any]) -> None:
            nonlocal final_metrics, anomaly_summary, forecasting_summary, governance_summary
            if "metrics" in outputs:
                final_metrics = outputs["metrics"]
            if "anomaly_summary" in outputs:
                anomaly_summary = outputs["anomaly_summary"]
            if "forecasting_summary" in outputs:
                forecasting_summary = outputs["forecasting_summary"]
            if "governance_record" in outputs:
                governance_summary = outputs["governance_record"]

        # Resume support: fingerprint every node (recipe + config + connections + upstream)
        fingerprints: Dict[str, str] = {}
        for n in ordered_nodes:
            fingerprints[n.id] = _rs.node_fingerprint(
                n, in_edges_map.get(n.id, []), [fingerprints.get(p, "") for p in parent_map.get(n.id, [])]
            )
        prev_nodes: Dict[str, Any] = {}
        if resume_from:
            if initial_df is not None:
                logs.append("⚠️ Resume ignored: this run was started with an inline input table; running all nodes.")
            else:
                prev_manifest = _rs.load_manifest(resume_from)
                if prev_manifest:
                    prev_nodes = prev_manifest.get("nodes", {})
                    logs.append(f"🔁 Resuming from execution '{resume_from}': unchanged nodes that succeeded there are reused.")
                else:
                    logs.append(f"⚠️ No saved state found for execution '{resume_from}' (expired, succeeded or not yours); running all nodes.")
        _rs.purge_expired_states()
        try:
            from backend.app.engine.execution.node_artifacts import purge_expired_artifacts
            purge_expired_artifacts()
        except Exception:
            pass
        state = _rs.RunState(execution_id, resumed_from=resume_from if prev_nodes else None)
        state.register_nodes(fingerprints)
        _emit(on_event, {
            "type": "started",
            "execution_id": execution_id,
            "total_nodes": len(ordered_nodes),
            "node_ids": [n.id for n in ordered_nodes],
            "resumed_from": resume_from if prev_nodes else None,
        })

        # 3. Step-by-Step Node Execution (Acyclic Fast-Path OR Bounded Cyclic Queue)
        connected_node_ids = {e.source for e in workflow.edges} | {e.target for e in workflow.edges}
        has_pipeline = len(connected_node_ids) > 0
        blocked_by: Dict[str, str] = {}   # node id -> the WARNING step that caused it to be skipped

        is_cyclic = workflow.has_cycles()
        back_edges = workflow.get_back_edges() if is_cyclic else set()
        node_map: Dict[str, Any] = {n.id: n for n in workflow.nodes}
        out_edges_map: Dict[str, List[Any]] = defaultdict(list)
        for edge in workflow.edges:
            out_edges_map[edge.source].append(edge)

        def _reaches(start_id: str, target_id: str) -> bool:
            seen, stack = set(), [start_id]
            while stack:
                cur = stack.pop()
                if cur == target_id:
                    return True
                if cur in seen:
                    continue
                seen.add(cur)
                for edge in out_edges_map.get(cur, []):
                    stack.append(edge.target)
            return False

        available_agents_map: Dict[str, List[Dict[str, Any]]] = {}
        for nid_k, edges_list in out_edges_map.items():
            avail = []
            for e in edges_list:
                tgt = node_map.get(e.target)
                if tgt:
                    avail.append({
                        "node_id": tgt.id,
                        "recipe_id": tgt.recipe_id,
                        "label": tgt.label or tgt.recipe_id,
                        "description": (tgt.config or {}).get("agent_description") or tgt.label or tgt.recipe_id,
                        "source_handle": getattr(e, "source_handle", None),
                        "is_cycle_spoke": is_cyclic and _reaches(tgt.id, nid_k),
                        # The edge back to the hub that called this node: a place to RETURN to,
                        # not an agent this node may route work to.
                        "is_return": (nid_k, tgt.id) in back_edges,
                    })
            available_agents_map[nid_k] = avail

        # Strongly connected components: an edge whose target sits outside the source's
        # component leaves the loop ("exit edge"). Exit targets run once, after the loop settles.
        scc_of: Dict[str, int] = {}
        if is_cyclic:
            for idx, comp in enumerate(workflow.get_cycle_components()):
                for nid_c in comp:
                    scc_of[nid_c] = idx

        def _is_exit_edge(edge: Any) -> bool:
            src_c = scc_of.get(edge.source)
            return src_c is not None and scc_of.get(edge.target) != src_c

        deferred_exits: List[str] = []          # exit targets waiting for the loop to settle
        # Hubs (nodes that made a routing decision) get one final turn to write their answer when
        # their loop ends without FINISH (cap reached, or a refused repeat delegation), so the
        # steps after the loop never receive a "go fetch X" instruction as the result.
        hub_nodes: set = set()
        final_turn_done: set = set()
        final_turn_queue: set = set()
        pending_instructions: Dict[str, str] = {}  # target node id -> instruction from the hub that routed to it

        if is_cyclic:
            logs.append("🔄 Cyclic agentic workflow detected: enabling bounded queue execution with max_iterations guard.")
            pipeline_context.setdefault("agent_observations", [])
            pipeline_context.setdefault("delegation_history", [])
            exec_queue: deque = deque([n.id for n in workflow.get_entry_nodes()])
            visit_counts: Dict[str, int] = defaultdict(int)
            total_steps = 0
            max_total_steps = 100
        else:
            exec_queue = deque([n.id for n in ordered_nodes])
            visit_counts = defaultdict(int)
            total_steps = 0
            max_total_steps = len(ordered_nodes) + 1

        def _can_reach(start_id: str, goal_id: str) -> bool:
            """Returns True if start_id can reach goal_id along directed edges."""
            seen = {start_id}
            q = deque([start_id])
            while q:
                c = q.popleft()
                for edge_out in out_edges_map.get(c, []):
                    if edge_out.target == goal_id:
                        return True
                    if edge_out.target not in seen:
                        seen.add(edge_out.target)
                        q.append(edge_out.target)
            return False

        def _select_next_edges(src_node: Any, outputs: Dict[str, Any]) -> List[Any]:
            edges_out = out_edges_map.get(src_node.id, [])
            if not edges_out:
                return []

            # 1. LLM / Orchestrator dynamic target selection
            next_id = outputs.get("next_node_id") if isinstance(outputs, dict) else None
            selected_targets = outputs.get("selected_targets") if isinstance(outputs, dict) else None
            if selected_targets and isinstance(selected_targets, (list, tuple, set)):
                wanted = {str(x) for x in selected_targets}
                return [e for e in edges_out if e.target in wanted]
            if next_id is not None:
                next_str = str(next_id).strip()
                matched = [e for e in edges_out if e.target == next_str]
                if matched:
                    return matched
                if next_str.upper() not in ("FINISH", "DONE", "NONE", ""):
                    # A routing decision naming a node this step is not connected to (e.g. an LLM
                    # hallucinating an id) must not fan out to every spoke: treat it as FINISH.
                    logs.append(f"⚠️ Node `{src_node.id}` routed to unknown node '{next_str}'; treating it as FINISH.")
                # FINISH: return to the hub that called this node (its back edge), and leave the loop
                # through edges to nodes that haven't run and don't loop back here.
                return [
                    e for e in edges_out
                    if (e.source, e.target) in back_edges
                    or (visit_counts.get(e.target, 0) == 0 and not _can_reach(e.target, src_node.id))
                ]

            # 2. Branch-aware routing for IF / Switch (skip empty branches)
            if src_node.recipe_id in ("if_condition", "switch"):
                active_edges = []
                for e in edges_out:
                    sh = (getattr(e, "source_handle", None) or "").lower().strip()
                    branch_df = None
                    if sh in ("true", "tr", "yes", "pass"):
                        branch_df = outputs.get("true_dataframe", outputs.get("true"))
                    elif sh in ("false", "fa", "no", "fail"):
                        branch_df = outputs.get("false_dataframe", outputs.get("false"))
                    elif sh and sh in outputs and isinstance(outputs[sh], pd.DataFrame):
                        branch_df = outputs[sh]
                    if isinstance(branch_df, pd.DataFrame):
                        if len(branch_df) > 0:
                            active_edges.append(e)
                    else:
                        active_edges.append(e)
                return active_edges

            return edges_out

        while exec_queue or deferred_exits:
            if not exec_queue:
                # The loop has settled: release each exit target once.
                exec_queue.extend(deferred_exits)
                deferred_exits.clear()
            curr_nid = exec_queue.popleft()
            node = node_map.get(curr_nid)
            if node is None:
                continue

            force_final = False
            if is_cyclic:
                max_iter = min(25, max(1, int((node.config or {}).get("max_iterations", 5))))
                if node.id in final_turn_queue:
                    final_turn_queue.discard(node.id)
                    force_final = True
                elif visit_counts[node.id] >= max_iter and node.id in hub_nodes and node.id not in final_turn_done:
                    logs.append(
                        f"⚠️ Loop cap reached ({visit_counts[node.id]}/{max_iter}) on node `{node.id}`; "
                        "giving it one final turn to write its answer."
                    )
                    force_final = True
                elif visit_counts[node.id] >= max_iter:
                    logs.append(f"⚠️ Loop cap reached ({visit_counts[node.id]}/{max_iter}) on node `{node.id}`; stopping branch.")
                    # Leave the loop gracefully: the steps after it still run once, on the latest results.
                    for e_out in out_edges_map.get(node.id, []):
                        if _is_exit_edge(e_out) and visit_counts.get(e_out.target, 0) == 0 and e_out.target not in deferred_exits:
                            deferred_exits.append(e_out.target)
                    continue
                if total_steps >= max_total_steps:
                    logs.append(f"⚠️ Global step limit reached ({max_total_steps}); stopping cyclic execution.")
                    break
                visit_counts[node.id] += 1
                total_steps += 1

            # Cooperative stop (e.g. a sub-process that hit its timeout): checked between steps,
            # a step that is already running is not interrupted.
            cancel_event = pipeline_context.get("_cancel_event")
            if cancel_event is not None and cancel_event.is_set():
                logs.append(f"⏹️ Execution stopped before node `{node.id}`: {pipeline_context.get('_cancel_reason') or 'cancelled'}")
                overall_status = "FAILED"
                break

            # Downstream of a step that ended with a warning (e.g. a failed sub-process whose
            # 'Halt Pipeline on Sub-Workflow Error' is off): skip, other branches keep running.
            blocking_parent = next((p for p in parent_map[node.id] if p in blocked_by), None)
            if blocking_parent is not None:
                origin = blocked_by[blocking_parent]
                blocked_by[node.id] = origin
                skip_msg = f"Skipped because step '{origin}' before it ended with a warning."
                logs.append(f"⏭️ Node `{node.id}` ➔ Skipped (upstream step `{origin}` ended with a warning)")
                _add_result(NodeExecutionResult(
                    node_id=node.id,
                    recipe_id=node.recipe_id,
                    status="SKIPPED",
                    duration_ms=0.0,
                    output_summary={"status": "SKIPPED", "title": "Skipped", "message": skip_msg,
                                    "skipped_because_of": origin}
                ))
                continue

            node_start = time.time()
            current_step_idx += 1
            current_iter = visit_counts.get(node.id, 1) if is_cyclic else 1
            parents = parent_map[node.id]
            _emit(on_event, {
                "type": "node_started",
                "node_id": node.id,
                "recipe_id": node.recipe_id,
                "iteration": current_iter,
                "step_index": current_step_idx,
            })

            try:
                recipe = recipe_registry.get(node.recipe_id)
            except Exception as e:
                err_msg = f"Recipe '{node.recipe_id}' not found in registry: {str(e)}"
                logs.append(f"❌ Node '{node.id}' failed: {err_msg}")
                overall_status = "FAILED"
                _add_result(NodeExecutionResult(
                    node_id=node.id,
                    recipe_id=node.recipe_id,
                    status="FAILED",
                    duration_ms=0.0,
                    error_message=err_msg
                ))
                break

            # 3a. Gracefully Skip Unconnected Draft Nodes with Missing Configuration
            is_unconnected = (has_pipeline and node.id not in connected_node_ids) or (not has_pipeline and len(workflow.nodes) > 1 and node.id not in connected_node_ids)
            if is_unconnected:
                cfg_errors = recipe.validate_config(node.config or {})
                if cfg_errors:
                    logs.append(f"⏭️ Node '{node.id}' [{recipe.name}] ➔ Skipped (unconnected draft node with pending configuration)")
                    _add_result(NodeExecutionResult(
                        node_id=node.id,
                        recipe_id=node.recipe_id,
                        status="SKIPPED",
                        duration_ms=0.0,
                        output_summary={
                            "status": "SKIPPED",
                            "title": "Draft Node Skipped",
                            "message": f"Skipped unconnected draft node '{node.id}' [{recipe.name}]. Connect to pipeline or configure to execute."
                        }
                    ))
                    continue

            # Resume: reuse this node's saved result if it succeeded before and nothing changed
            prev = prev_nodes.get(node.id) if not is_cyclic else None
            if (
                prev and prev.get("status") == "SUCCESS" and prev.get("saved")
                and prev.get("fingerprint") == fingerprints.get(node.id)
            ):
                try:
                    reused_outputs = _rs.load_node_outputs(resume_from, node.id)
                except Exception as e:
                    logs.append(f"⚠️ Saved result of node `{node.id}` is unavailable ({e}); running it again.")
                    reused_outputs = None
                if reused_outputs is not None:
                    node_outputs[node.id] = reused_outputs
                    cls._propagate_context(reused_outputs, node, pipeline_context)
                    cls._cache_dataframe(execution_id, node.id, reused_outputs)
                    _capture_summaries(reused_outputs)
                    snapshot = dict(prev.get("snapshot") or {})
                    summary = dict(prev.get("summary") or {})
                    summary["reused_from"] = resume_from
                    if snapshot:
                        step_snapshots[node.id] = snapshot
                    state.node_reused(node.id, resume_from, snapshot, summary)
                    logs.append(f"⏭️ Node `{node.id}` [{recipe.name}] ➔ Reused result from execution '{resume_from}' (not re-run)")
                    _add_result(NodeExecutionResult(
                        node_id=node.id,
                        recipe_id=node.recipe_id,
                        status="SUCCESS",
                        duration_ms=0.0,
                        output_summary=summary
                    ))
                    continue

            # Collect inputs from parents
            node_inputs: Dict[str, Any] = {}
            if not parents:
                # If root node, supply initial dataframe only if recipe accepts dataframe
                if "dataframe" in recipe.input_types or "any" in recipe.input_types or not recipe.input_types:
                    if initial_df is not None:
                        node_inputs = {"dataframe": initial_df.copy()}
                else:
                    # Model Trainer or Evaluator dropped without parents!
                    err_msg = (
                        f"Node '{node.id}' [{recipe.name}] requires inputs {recipe.input_types}, "
                        f"but has 0 incoming connections. It cannot run as an unparented root node."
                    )
                    duration_ms = round((time.time() - node_start) * 1000.0, 2)
                    logs.append(f"❌ Node '{node.id}' failed: {err_msg}")
                    _add_result(NodeExecutionResult(
                        node_id=node.id,
                        recipe_id=node.recipe_id,
                        status="FAILED",
                        duration_ms=duration_ms,
                        error_message=err_msg
                    ))
                    overall_status = "FAILED"
                    break
            else:
                incoming_edges = in_edges_map.get(node.id, [])
                parent_outputs_map: Dict[str, Dict[str, Any]] = {}
                parent_dfs: List[pd.DataFrame] = []

                for parent_id in parents:
                    parent_out = node_outputs.get(parent_id, {})
                    parent_outputs_map[parent_id] = parent_out
                    if "dataframe" in parent_out and isinstance(parent_out["dataframe"], pd.DataFrame):
                        parent_dfs.append(parent_out["dataframe"])
                    node_inputs.update(parent_out)

                # Store multi-parent collections for multi-input nodes (e.g. joins, unions, ensembles)
                node_inputs["parent_outputs"] = parent_outputs_map
                node_inputs["parent_dataframes"] = parent_dfs
                # Every incoming wire with its ports (Add Workflow reads target_handle: which Workflow Inputs it feeds)
                node_inputs["parent_edges"] = [
                    {"source": str(e.source),
                     "source_handle": getattr(e, "source_handle", None) or getattr(e, "sourceHandle", None),
                     "target_handle": getattr(e, "target_handle", None) or getattr(e, "targetHandle", None)}
                    for e in incoming_edges if not isinstance(e, dict)
                ] + [
                    {"source": str(e.get("source")),
                     "source_handle": e.get("source_handle") or e.get("sourceHandle"),
                     "target_handle": e.get("target_handle") or e.get("targetHandle")}
                    for e in incoming_edges if isinstance(e, dict)
                ]

                # Handle handle-aware assignment (e.g. source_handle and target_handle)
                for edge in incoming_edges:
                    p_out = node_outputs.get(edge.source, {})
                    sh = (
                        getattr(edge, "sourceHandle", None)
                        or getattr(edge, "source_handle", None)
                        or getattr(edge, "source_port", None)
                        or (edge.get("sourceHandle") if isinstance(edge, dict) else None)
                        or (edge.get("source_handle") if isinstance(edge, dict) else None)
                        or (edge.get("source_port") if isinstance(edge, dict) else None)
                        or ""
                    ).lower().strip()

                    # Handle train/test partition routing based on source_handle
                    if sh in ["output_2", "test_data", "test", "te"]:
                        if "X_test" in p_out:
                            node_inputs["X_test"] = p_out["X_test"]
                        if "y_test" in p_out:
                            node_inputs["y_test"] = p_out["y_test"]
                        if "test_data" in p_out:
                            node_inputs["test_data"] = p_out["test_data"]
                    elif sh in ["output_1", "train_data", "train", "tr"]:
                        if "X_train" in p_out:
                            node_inputs["X_train"] = p_out["X_train"]
                        if "y_train" in p_out:
                            node_inputs["y_train"] = p_out["y_train"]
                        if "train_data" in p_out:
                            node_inputs["train_data"] = p_out["train_data"]

                    # Resolve output dataframe partition from upstream based on source_handle
                    p_df = None
                    if sh in ["unmatched_left", "left_unmatched"]:
                        p_df = p_out.get("left_unmatched_dataframe")
                        if p_df is None:
                            p_df = p_out.get("dataframe")
                    elif sh in ["unmatched_right", "right_unmatched"]:
                        p_df = p_out.get("right_unmatched_dataframe")
                        if p_df is None:
                            p_df = p_out.get("dataframe")
                    elif sh == "joined":
                        p_df = p_out.get("dataframe")
                        if p_df is None:
                            p_df = p_out.get("matched_dataframe")
                    elif sh in ["matched", "matched_dataframe"]:
                        p_df = p_out.get("matched_dataframe")
                        if p_df is None:
                            p_df = p_out.get("dataframe")
                    elif sh in ["output_2", "test_data", "test", "te"] and "dataframe_test" in p_out:
                        p_df = p_out["dataframe_test"]
                    elif sh in ["output_1", "train_data", "train", "tr"] and "dataframe_train" in p_out:
                        p_df = p_out["dataframe_train"]
                    elif sh and sh in p_out and isinstance(p_out[sh], pd.DataFrame):
                        p_df = p_out[sh]
                    else:
                        p_df = p_out.get("dataframe")

                    if isinstance(p_df, pd.DataFrame):
                        th = (
                            getattr(edge, "targetHandle", None)
                            or getattr(edge, "target_handle", None)
                            or getattr(edge, "target_port", None)
                            or (edge.get("targetHandle") if isinstance(edge, dict) else None)
                            or (edge.get("target_handle") if isinstance(edge, dict) else None)
                            or (edge.get("target_port") if isinstance(edge, dict) else None)
                            or ""
                        ).lower().strip()
                        if th in ["left", "left_dataset", "df_left", "upstream_left"]:
                            node_inputs["left_dataframe"] = p_df
                            node_inputs["left_parent_id"] = edge.source
                        elif th in ["right", "right_dataset", "df_right", "upstream_right"]:
                            node_inputs["right_dataframe"] = p_df
                            node_inputs["right_parent_id"] = edge.source
                        else:
                            # Single-port target or explicit default input port
                            if len(incoming_edges) == 1 or not th or th in ["input", "in", "dataframe"]:
                                node_inputs["dataframe"] = p_df

                # If left/right dataframes are not explicitly bound by handles, default from parent_dfs
                if "left_dataframe" not in node_inputs and len(parent_dfs) >= 1:
                    node_inputs["left_dataframe"] = parent_dfs[0]
                    if len(parents) >= 1:
                        node_inputs["left_parent_id"] = parents[0]
                if "right_dataframe" not in node_inputs and len(parent_dfs) >= 2:
                    node_inputs["right_dataframe"] = parent_dfs[1]
                    if len(parents) >= 2:
                        node_inputs["right_parent_id"] = parents[1]

                # Fallback to pipeline_context if node requires model/scaler/encoder but immediate parent didn't pass it
                for ctx_key in ["model", "scaler", "encoder", "target_classes", "target_encoder", "feature_names", "imputer_stats", "vectorizer"]:
                    if ctx_key not in node_inputs or node_inputs[ctx_key] is None:
                        if pipeline_context.get(ctx_key) is not None:
                            node_inputs[ctx_key] = pipeline_context[ctx_key]

            # Execution
            try:
                # tenant_id comes from the request's token, never from the client's node config
                from backend.app.core.tenant_context import with_tenant_config
                from backend.app.core.crypto import decrypt_node_config_secrets
                node_exec_cfg = decrypt_node_config_secrets(with_tenant_config(node.config))
                _all_links = available_agents_map.get(node.id, [])
                # Routable = forward links only. The edge back to the calling hub is listed
                # separately so a worker never "routes" to its own caller (or ends the loop
                # with FINISH when it only meant "I'm done, back to the hub").
                pipeline_context["available_agents"] = [a for a in _all_links if not a.get("is_return")]
                pipeline_context["return_agents"] = [a for a in _all_links if a.get("is_return")]
                pipeline_context["current_node_id"] = node.id
                if is_cyclic:
                    # Only the node the hub routed to receives the hub's instruction.
                    _instr = pending_instructions.pop(node.id, None)
                    if _instr:
                        pipeline_context["hub_instruction"] = _instr
                    else:
                        pipeline_context.pop("hub_instruction", None)
                pipeline_context["iteration"] = visit_counts.get(node.id, 1)
                if force_final:
                    final_turn_done.add(node.id)
                    pipeline_context["force_finish"] = True
                try:
                    outputs = recipe.execute(inputs=node_inputs, config=node_exec_cfg, context=pipeline_context)
                finally:
                    pipeline_context.pop("force_finish", None)
                if force_final and isinstance(outputs, dict):
                    # The final turn always ends the loop, whatever the recipe decided.
                    outputs["next_node_id"] = "FINISH"
                    outputs["route_source"] = "forced_final"
                    outputs.pop("needs_final_turn", None)
                    if isinstance(outputs.get("dataframe"), pd.DataFrame) and "next_node_id" in outputs["dataframe"].columns:
                        outputs["dataframe"]["next_node_id"] = "FINISH"
                if is_cyclic and isinstance(outputs, dict) and outputs.get("next_node_id"):
                    hub_nodes.add(node.id)
                node_outputs[node.id] = outputs

                # A recipe can end with a warning instead of a result (Add Workflow whose sub-process
                # failed while 'Halt Pipeline on Sub-Workflow Error' is off). Nothing it returned is
                # passed on: no context update, no cached output, not a resume point; the steps
                # after it are skipped (see blocked_by above).
                if isinstance(outputs, dict) and outputs.get("_node_status") == "WARNING":
                    duration_ms = round((time.time() - node_start) * 1000.0, 2)
                    warning_msg = str(outputs.get("_warning") or "Step ended with a warning.")
                    blocked_by[node.id] = node.id
                    logs.append(f"⚠️ Node `{node.id}` [{recipe.name}] ➔ Warning: {warning_msg} Steps after it are skipped.")
                    warn_summary = {
                        "output_summary": make_json_safe(outputs.get("output_summary") or {}),
                        "metrics": make_json_safe(outputs.get("metrics") or {}),
                    }
                    step_snapshots[node.id] = {
                        "node_id": node.id,
                        "recipe_id": node.recipe_id,
                        "recipe_name": recipe.name,
                        "duration_ms": duration_ms,
                        "status": "WARNING",
                        "row_count": None,
                        "columns": [],
                        "preview_rows": [],
                        "output_summary": warn_summary["output_summary"],
                    }
                    _add_result(NodeExecutionResult(
                        node_id=node.id,
                        recipe_id=node.recipe_id,
                        status="WARNING",
                        duration_ms=duration_ms,
                        error_message=warning_msg,
                        output_summary=warn_summary
                    ))
                    continue

                # Propagate standard artifacts to shared context (never overwrite existing valid object with None)
                cls._propagate_context(outputs, node, pipeline_context)

                # Cache dataframe output to disk for instant pagination and CSV download
                cls._cache_dataframe(execution_id, node.id, outputs, recipe_id=node.recipe_id)

                # Capture summaries & KPIs
                _capture_summaries(outputs)

                duration_ms = round((time.time() - node_start) * 1000.0, 2)
                logs.append(f"✅ Node `{node.id}` [{recipe.name}] ➔ Finished in {duration_ms}ms (SUCCESS)")

                # Create serializable summary & Step Snapshot (n8n/Boomi step inspection)
                summary: Dict[str, Any] = {}
                snapshot_info: Dict[str, Any] = {
                    "node_id": node.id,
                    "recipe_id": node.recipe_id,
                    "recipe_name": recipe.name,
                    "duration_ms": duration_ms,
                    "input_keys": list(node_inputs.keys()),
                    "output_keys": list(outputs.keys()),
                    "row_count": None,
                    "columns": [],
                    "preview_rows": []
                }

                # Prioritize primary "dataframe" for node snapshot inspection, or first DataFrame found
                primary_df = outputs.get("dataframe")
                if primary_df is None or not isinstance(primary_df, pd.DataFrame):
                    for v in outputs.values():
                        if isinstance(v, pd.DataFrame):
                            primary_df = v
                            break

                for k, v in outputs.items():
                    if isinstance(v, pd.DataFrame):
                        summary[k] = {"shape": list(v.shape), "type": "DataFrame"}
                    elif hasattr(v, "shape"):
                        summary[k] = {"shape": list(v.shape), "type": "Array"}
                    elif k in ["metrics", "anomaly_summary", "forecasting_summary", "feature_importances", "output_summary", "report", "figure_json", "echarts_option", "chart_option", "chart"]:
                        summary[k] = make_json_safe(v)
                    else:
                        summary[k] = {"type": type(v).__name__}

                is_chart_recipe = (
                    getattr(recipe, "recipe_id", "") == "chart_visualization"
                    or bool(outputs.get("suppress_preview_rows"))
                )

                if primary_df is not None and isinstance(primary_df, pd.DataFrame):
                    snapshot_info["row_count"] = int(primary_df.shape[0])
                    snapshot_info["columns"] = list(primary_df.columns)
                    if not is_chart_recipe:
                        try:
                            clean_v = primary_df.head(50).replace({float("nan"): None, float("inf"): None, float("-inf"): None})
                            snapshot_info["preview_rows"] = [make_json_safe(r) for r in clean_v.to_dict(orient="records")]
                        except Exception:
                            pass
                    else:
                        # For chart visualization recipes, suppress preview_rows so frontend doesn't force a table view
                        snapshot_info["preview_rows"] = []

                if "output_summary" in outputs:
                    snapshot_info["output_summary"] = make_json_safe(outputs["output_summary"])
                if "echarts_option" in outputs:
                    snapshot_info["echarts_option"] = make_json_safe(outputs["echarts_option"])
                if "figure_json" in outputs:
                    snapshot_info["figure_json"] = make_json_safe(outputs["figure_json"])
                if "report" in outputs:
                    snapshot_info["report"] = make_json_safe(outputs["report"])

                step_snapshots[node.id] = snapshot_info
                # Save this node's result so a later run can resume after it
                state.node_succeeded(node.id, outputs, make_json_safe(snapshot_info), make_json_safe(summary))
                cls._cache_dataframe(execution_id, node.id, outputs, recipe_id=node.recipe_id)

                _add_result(NodeExecutionResult(
                    node_id=node.id,
                    recipe_id=node.recipe_id,
                    status="SUCCESS",
                    duration_ms=duration_ms,
                    output_summary=summary
                ))

                routed_to = outputs.get("next_node_id") if isinstance(outputs, dict) else None
                execution_trace.append({
                    "step_index": current_step_idx,
                    "node_id": node.id,
                    "recipe_id": node.recipe_id,
                    "iteration": current_iter,
                    "status": "SUCCESS",
                    "duration_ms": duration_ms,
                    "routed_to": routed_to,
                })

                next_edges = _select_next_edges(node, outputs) if is_cyclic else out_edges_map.get(node.id, [])
                wants_final_turn = (
                    is_cyclic and isinstance(outputs, dict) and bool(outputs.get("needs_final_turn"))
                    and node.id not in final_turn_done
                )
                if wants_final_turn:
                    # The hub stopped delegating without an answer (e.g. a refused repeat): run it
                    # once more, straight away, to write the final answer from what it has.
                    next_edges = []
                if is_cyclic and isinstance(outputs, dict) and outputs.get("next_node_id"):
                    # One line per routing decision, saying whether the LLM or the offline fallback chose it.
                    logs.append(
                        f"🧭 `{node.id}` routed to {outputs.get('next_node_id')} "
                        f"(decided by: {outputs.get('route_source') or 'recipe'})"
                    )
                for ne in next_edges:
                    is_back = (ne.source, ne.target) in back_edges
                    _emit(on_event, {
                        "type": "edge_traversed",
                        "step_index": current_step_idx,
                        "source": ne.source,
                        "target": ne.target,
                        "source_handle": getattr(ne, "source_handle", None),
                        "is_back_edge": is_back,
                        "iteration": current_iter,
                        "reason": f"Routed to {ne.target}" if routed_to else ("Looped back" if is_back else "Forward flow"),
                    })

                if is_cyclic:
                    if isinstance(outputs, dict):
                        pipeline_context.pop("hub_instruction", None)
                        if outputs.get("hub_instruction") and str(outputs.get("next_node_id", "")).upper() not in ("FINISH", "DONE", "NONE", ""):
                            for ne in next_edges:
                                if (ne.source, ne.target) not in back_edges:
                                    pending_instructions[ne.target] = str(outputs["hub_instruction"])
                                    pipeline_context["delegation_history"].append({
                                        "hub": node.id, "target": ne.target,
                                        "instruction": str(outputs["hub_instruction"]),
                                    })
                        obs_text = (
                            outputs.get("final_answer")
                            or outputs.get("final_synthesis")
                            or outputs.get("answer")
                            or outputs.get("extracted_content")
                            or outputs.get("reply")
                            or ""
                        )
                        if not obs_text and isinstance(outputs.get("dataframe"), pd.DataFrame) and not outputs["dataframe"].empty:
                            obs_text = str(outputs["dataframe"].head(3).to_dict(orient="records"))[:500]
                        pipeline_context["agent_observations"].append({
                            "node_id": node.id,
                            "recipe_id": node.recipe_id,
                            "iteration": visit_counts.get(node.id, 1),
                            # Kept long enough for the hub to see a whole research summary;
                            # format_observations() decides how much goes into each prompt.
                            "observation": str(obs_text)[:6000],
                        })
                    if wants_final_turn:
                        final_turn_queue.add(node.id)
                        exec_queue.appendleft(node.id)
                    for ne in next_edges:
                        if _is_exit_edge(ne):
                            if ne.target not in deferred_exits and visit_counts.get(ne.target, 0) == 0:
                                deferred_exits.append(ne.target)
                        else:
                            exec_queue.append(ne.target)

            except Exception as e:
                duration_ms = round((time.time() - node_start) * 1000.0, 2)
                diag = diagnose_execution_error(recipe, e, node_inputs, node.config, pipeline_context)
                err_title = diag["title"]
                err_msg = diag["message"]
                err_sugg = diag["suggestion"]

                logs.append(f"❌ Node `{node.id}` [{recipe.name}] failed in {duration_ms}ms: {err_title} ➔ {err_msg}")
                logs.append(f"💡 Suggestion: {err_sugg}")
                logger.error(f"Execution failed on node {node.id} ({err_title}): {traceback.format_exc()}")

                _add_result(NodeExecutionResult(
                    node_id=node.id,
                    recipe_id=node.recipe_id,
                    status="FAILED",
                    duration_ms=duration_ms,
                    error_message=err_msg,
                    error_title=err_title,
                    error_suggestion=err_sugg
                ))
                overall_status = "FAILED"
                break

        total_duration = round((time.time() - start_time) * 1000.0, 2)
        logs.append(f"🏁 Execution finished with status '{overall_status}' in {total_duration}ms")
        state.finish(overall_status)

        # 4. Construct Inference Bundle & Dynamic Schema
        features_schema = []
        sample_payload = {}
        fn_list = list(pipeline_context.get("feature_names", []))
        
        # Combine train and test splits to compute feature bounds over the full dataset
        X_tr = pipeline_context.get("X_train")
        X_te = pipeline_context.get("X_test")
        if X_tr is not None and X_te is not None and isinstance(X_tr, pd.DataFrame) and isinstance(X_te, pd.DataFrame):
            X_eval = pd.concat([X_tr, X_te], ignore_index=True)
        elif X_te is not None and isinstance(X_te, pd.DataFrame):
            X_eval = X_te
        else:
            X_eval = X_tr

        y_tr = pipeline_context.get("y_train")
        y_te = pipeline_context.get("y_test")
        if y_tr is not None and y_te is not None:
            try:
                y_eval = pd.concat([pd.Series(y_tr), pd.Series(y_te)], ignore_index=True)
            except Exception:
                y_eval = pd.Series(y_tr)
        elif y_tr is not None:
            y_eval = pd.Series(y_tr)
        elif y_te is not None:
            y_eval = pd.Series(y_te)
        else:
            y_eval = None

        # General fallback so feature_trends / seasonal_profile / entity_value_sets /
        # last_historical_row work for EVERY model type, not only tabular
        # classifiers/regressors trained via a train_test_split node. Forecasting recipes
        # (Prophet, ARIMA) train directly on (ds, y) and never produce X_train/X_test, so
        # without this fallback that entire section of the bundle silently stays empty for
        # every forecasting pipeline. When no tabular split exists, fall back to computing
        # everything from the raw input dataset instead.
        if X_eval is None:
            # NOTE: pipeline_context["dataframe"] is NOT safe to use here — it gets
            # overwritten by whatever the last executed node returns in its own
            # "dataframe" output key (e.g. Prophet's own forecast table), so by this point
            # it may no longer be the original uploaded data at all. The initial_df
            # function parameter is never reassigned during execution, so it's the only
            # reliable reference to the true raw input dataset.
            raw_df = initial_df
            if isinstance(raw_df, pd.DataFrame) and not raw_df.empty:
                target_col_name = pipeline_context.get("target_column")
                exclude_cols = {c for c in (target_col_name, "y") if c}
                X_eval = raw_df.drop(columns=[c for c in exclude_cols if c in raw_df.columns], errors="ignore")
                if y_eval is None and target_col_name and target_col_name in raw_df.columns:
                    y_eval = raw_df[target_col_name]

                # Forecasting recipes train on a date column (commonly 'ds') that is a
                # string, not a numeric feature — has_temporal detection and the
                # slope-based feature_trends computation below both need it as a number.
                # Convert it to a fractional-year axis, the same role a numeric Date_year
                # column already plays for tabular pipelines.
                date_col_candidate = "ds" if "ds" in X_eval.columns else next(
                    (c for c in X_eval.columns if "date" in c.lower()), None
                )
                if date_col_candidate:
                    try:
                        parsed = pd.to_datetime(X_eval[date_col_candidate], errors="coerce")
                        if parsed.notna().sum() >= 5:
                            # Derive real calendar month/week BEFORE overwriting the date
                            # column itself, so the existing subcomponent-detection logic
                            # below (which scans column names for "month"/"week") picks
                            # these up automatically and computes genuine seasonal_profile
                            # entries for forecasting pipelines (Prophet/ARIMA), not just
                            # tabular ones — reusing the exact same machinery either way.
                            X_eval[f"{date_col_candidate}_month"] = parsed.dt.month
                            X_eval[f"{date_col_candidate}_week"] = parsed.dt.isocalendar().week.astype(int)
                            X_eval[date_col_candidate] = parsed.dt.year + (parsed.dt.dayofyear - 1) / 365.25
                    except Exception:
                        pass

        if X_eval is not None and isinstance(X_eval, pd.DataFrame):
            if not fn_list:
                fn_list = list(X_eval.columns)
            for col in fn_list:
                if col in X_eval.columns:
                    s = X_eval[col]
                    if pd.api.types.is_numeric_dtype(s):
                        mn = float(s.min()) if not s.empty and pd.notna(s.min()) else 0.0
                        mx = float(s.max()) if not s.empty and pd.notna(s.max()) else 100.0
                        med = float(s.median()) if not s.empty and pd.notna(s.median()) else 0.0
                        mean_v = float(s.mean()) if not s.empty and pd.notna(s.mean()) else 0.0
                        features_schema.append({
                            "name": col,
                            "data_type": "numeric",
                            "min_value": round(mn, 2),
                            "max_value": round(mx, 2),
                            "median_value": round(med, 2),
                            "mean_value": round(mean_v, 2),
                            "default_value": round(med, 2)
                        })
                        sample_payload[col] = round(med, 2)
                    else:
                        cats = [str(v) for v in s.dropna().unique()[:30]]
                        def_v = cats[0] if cats else "Unknown"
                        features_schema.append({
                            "name": col,
                            "data_type": "categorical",
                            "allowed_categories": cats,
                            "default_value": def_v
                        })
                        sample_payload[col] = def_v
        elif fn_list:
            for col in fn_list:
                features_schema.append({
                    "name": col,
                    "data_type": "numeric",
                    "default_value": 0.0
                })
                sample_payload[col] = 0.0

        # Detect temporal / year feature for future projection support
        split_mode_ctx = str(pipeline_context.get("split_mode", "")).lower().strip()
        is_shuffled_split = split_mode_ctx in ("stratified", "random")

        has_temporal = False
        temporal_col = None
        min_year = None
        max_year = None
        annual_trend_pct = None

        # When data was shuffled via stratified or random split, temporal projection is invalid
        if not is_shuffled_split:
            for f in features_schema:
                fn_low = f["name"].lower()
                if any(k in fn_low for k in ["year", "date", "time", "timestamp", "period", "ds"]):
                    has_temporal = True
                    if not temporal_col:
                        temporal_col = f["name"]
                    if "year" in fn_low and f.get("min_value") is not None and f.get("max_value") is not None:
                        if 1900 <= f["min_value"] <= 2100:
                            min_year = int(f["min_value"])
                            max_year = int(f["max_value"])

        # Compute empirical annual trend % if temporal regression target exists
        if has_temporal and temporal_col and y_eval is not None and X_eval is not None and temporal_col in X_eval.columns:
            try:
                t_series = pd.to_numeric(X_eval[temporal_col], errors="coerce")
                y_series = pd.to_numeric(y_eval, errors="coerce")
                valid_mask = t_series.notna() & y_series.notna()
                if valid_mask.sum() >= 5:
                    t_clean = t_series[valid_mask].values
                    y_clean = y_series[valid_mask].values
                    if np.std(t_clean) > 0 and abs(np.mean(y_clean)) > 1e-6:
                        slope, _ = np.polyfit(t_clean, y_clean, 1)
                        calc_trend = (slope / abs(np.mean(y_clean))) * 100.0
                        annual_trend_pct = round(float(calc_trend), 2)
            except Exception as e:
                logger.warning(f"Could not compute annual_trend_pct: {str(e)}")

        # Compute empirical per-feature drift (slope vs. the temporal column) for every
        # continuous numeric driver feature. This lets future-year projections evolve
        # each feature forward using its own historical trend (e.g. CPI, Unemployment,
        # Fuel_Price naturally drifting) instead of freezing every input at the value the
        # caller supplied for the base year. Calendar-position sub-features (month, day,
        # day-of-week, quarter...) and low-cardinality numeric columns (flags, IDs, store
        # numbers) are intentionally excluded and left frozen at the caller-supplied value,
        # since "trending" those would be meaningless.
        feature_trends: Dict[str, Dict[str, float]] = {}
        _DATE_SUBCOMPONENT_HINTS = ("month", "day", "dayofweek", "day_of_week", "quarter", "week", "hour", "minute", "second")
        if has_temporal and temporal_col and X_eval is not None and temporal_col in X_eval.columns:
            try:
                t_series_full = pd.to_numeric(X_eval[temporal_col], errors="coerce")
                for col in fn_list:
                    if col == temporal_col or col not in X_eval.columns:
                        continue
                    col_low = col.lower()
                    if any(h in col_low for h in _DATE_SUBCOMPONENT_HINTS):
                        continue
                    s = X_eval[col]
                    if not pd.api.types.is_numeric_dtype(s):
                        continue
                    unique_vals = s.dropna().unique()
                    if len(unique_vals) <= 10:
                        # Looks like a flag/ID/coded-category rather than a continuous driver.
                        continue
                    v_series = pd.to_numeric(s, errors="coerce")
                    valid_mask = t_series_full.notna() & v_series.notna()
                    if valid_mask.sum() < 5:
                        continue
                    t_clean = t_series_full[valid_mask].values
                    v_clean = v_series[valid_mask].values
                    if np.std(t_clean) > 0:
                        slope, _intercept = np.polyfit(t_clean, v_clean, 1)
                        mean_v = float(np.mean(v_clean))
                        feature_trends[col] = {
                            "slope_per_unit_time": round(float(slope), 6),
                            "pct_per_unit_time": round((float(slope) / abs(mean_v)) * 100.0, 4) if abs(mean_v) > 1e-9 else 0.0
                        }
            except Exception as e:
                logger.warning(f"Could not compute feature_trends: {str(e)}")
        # Anchor point for a "pure" future forecast (caller supplied no explicit inputs):
        # the actual last real historical record, not a synthetic dataset-wide median.
        # sample_payload above is intentionally a median/default row for cold-start single
        # predictions; last_historical_row reflects "where the real data actually left off"
        # so an unprompted forecast genuinely continues from history.
        last_historical_row: Dict[str, Any] = dict(sample_payload)
        if has_temporal and temporal_col and X_eval is not None and temporal_col in X_eval.columns:
            try:
                t_series_last = pd.to_numeric(X_eval[temporal_col], errors="coerce")
                if t_series_last.notna().any():
                    last_idx = t_series_last.idxmax()
                    last_row = X_eval.loc[last_idx]
                    for col in fn_list:
                        if col not in last_row.index:
                            continue
                        val = last_row[col]
                        if pd.isna(val):
                            continue
                        try:
                            last_historical_row[col] = round(float(val), 2)
                        except (TypeError, ValueError):
                            last_historical_row[col] = val
            except Exception as e:
                logger.warning(f"Could not compute last_historical_row: {str(e)}")

        # Capture distinct entity value sets (e.g. Stores 1..45) and seasonal profile (historical feature averages per week/month)
        entity_value_sets: Dict[str, List[Any]] = {}
        seasonal_profile: Dict[str, Dict[str, float]] = {}
        if X_eval is not None and isinstance(X_eval, pd.DataFrame):
            try:
                for col in fn_list:
                    if col not in X_eval.columns:
                        continue
                    s = X_eval[col].dropna()
                    uniques = s.unique()
                    # Low-cardinality entity grouping column (e.g., Store IDs, Category IDs, Flag columns)
                    if 1 < len(uniques) <= 50:
                        entity_value_sets[col] = [
                            int(v) if isinstance(v, (np.integer, int)) else (float(v) if isinstance(v, (np.floating, float)) else str(v))
                            for v in uniques
                        ]

                # Seasonal profiling: group continuous numeric features by sub-year calendar components (e.g. Date_week, Date_month)
                sub_date_cols = [
                    c for c in fn_list
                    if c in X_eval.columns and any(
                        h in c.lower().replace("_", " ").split() for h in ("month", "dayofweek", "day_of_week", "quarter", "week", "day")
                    ) and not c.lower().startswith("holiday")
                ]
                if sub_date_cols:
                    step_sub_col = sub_date_cols[0]
                    for col in fn_list:
                        if col == step_sub_col or col not in X_eval.columns:
                            continue
                        if pd.api.types.is_numeric_dtype(X_eval[col]):
                            grp_means = X_eval.groupby(step_sub_col)[col].mean().to_dict()
                            seasonal_profile[col] = {
                                str(k): round(float(v), 4)
                                for k, v in grp_means.items() if pd.notna(v)
                            }
            except Exception as e:
                logger.warning(f"Could not compute entity_value_sets or seasonal_profile: {str(e)}")

        # Resolve time-series frequency if available
        resolved_freq = (
            pipeline_context.get("frequency")
            or pipeline_context.get("freq")
            or pipeline_context.get("forecasting_summary", {}).get("frequency")
            or pipeline_context.get("forecasting_summary", {}).get("freq")
            or pipeline_context.get("forecasting_summary", {}).get("data_frequency")
        )

        inference_schema = {
            "execution_id": execution_id,
            "task_type": pipeline_context.get("task_type", "classification"),
            "target_column": pipeline_context.get("target_column"),
            "target_classes": pipeline_context.get("target_classes", []),
            "features": features_schema,
            "sample_payload": sample_payload,
            "last_historical_row": last_historical_row,
            "time_series_meta": pipeline_context.get("forecasting_summary"),
            "has_temporal_feature": has_temporal,
            "temporal_column": temporal_col,
            "min_year": min_year,
            "max_year": max_year,
            "annual_trend_pct": annual_trend_pct,
            "feature_trends": feature_trends,
            "entity_value_sets": entity_value_sets,
            "seasonal_profile": seasonal_profile,
            "frequency": resolved_freq,
            "freq": resolved_freq,
        }

        # Ensure model is preserved even if a downstream node produced outputs or was ordered differently
        resolved_model = pipeline_context.get("model")
        if resolved_model is None:
            for n_out in node_outputs.values():
                if isinstance(n_out, dict) and n_out.get("model") is not None:
                    resolved_model = n_out["model"]
                    break

        if resolved_model is not None and not resolved_freq:
            resolved_freq = getattr(resolved_model, "saved_freq", None)

        inference_bundle = {
            "execution_id": execution_id,
            "task_type": pipeline_context.get("task_type", "classification"),
            "model": resolved_model,
            "feature_names": fn_list,
            "target_column": pipeline_context.get("target_column"),
            "target_classes": pipeline_context.get("target_classes", []),
            "target_encoder": pipeline_context.get("target_encoder"),
            "scaler": pipeline_context.get("scaler"),
            "encoder": pipeline_context.get("encoder"),
            "vectorizer": pipeline_context.get("vectorizer"),
            "text_column": pipeline_context.get("text_column"),
            "imputer_stats": pipeline_context.get("imputer_stats", {}),
            "forecasting_summary": pipeline_context.get("forecasting_summary", {}),
            "sample_row": sample_payload,
            "last_historical_row": last_historical_row,
            "training_feature_summary": {f["name"]: f for f in features_schema},
            "has_temporal_feature": has_temporal,
            "temporal_column": temporal_col,
            "min_year": min_year,
            "max_year": max_year,
            "annual_trend_pct": annual_trend_pct,
            "feature_trends": feature_trends,
            "entity_value_sets": entity_value_sets,
            "seasonal_profile": seasonal_profile,
            "frequency": resolved_freq,
            "freq": resolved_freq,
            "split_mode": pipeline_context.get("split_mode"),
            "categorical_maps": pipeline_context.get("categorical_maps", {}),
            "historical_records": (
                pd.concat([X_eval, pd.Series(y_eval, name=pipeline_context.get("target_column") or "target")], axis=1)
                .tail(1000)
                .replace({float("nan"): None, float("inf"): None, float("-inf"): None})
                .to_dict(orient="records")
            ) if (X_eval is not None and isinstance(X_eval, pd.DataFrame) and y_eval is not None and len(y_eval) == len(X_eval)) else (
                X_eval.tail(1000).replace({float("nan"): None, float("inf"): None, float("-inf"): None}).to_dict(orient="records")
                if (X_eval is not None and isinstance(X_eval, pd.DataFrame)) else []
            ),
        }

        try:
            from backend.app.engine.execution.job_manager import job_manager
            job_manager.register_inference_bundle(execution_id, inference_bundle)
        except Exception as e:
            logger.warning(f"Could not register inference bundle with job_manager: {str(e)}")

        # Sanitize all outputs to be 100% JSON serializable for FastAPI responses
        safe_node_outputs = make_json_safe(node_outputs) if include_node_outputs else {}
        safe_final_metrics = make_json_safe(final_metrics)
        safe_anomaly_summary = make_json_safe(anomaly_summary)
        safe_forecasting_summary = make_json_safe(forecasting_summary)
        safe_governance_summary = make_json_safe(governance_summary)
        safe_step_snapshots = make_json_safe(step_snapshots)
        safe_inference_schema = make_json_safe(inference_schema)

        safe_node_results = []
        for nr in node_results:
            if hasattr(nr, "model_copy"):
                nr_c = nr.model_copy()
                nr_c.output_summary = make_json_safe(nr_c.output_summary)
                safe_node_results.append(nr_c)
            elif hasattr(nr, "copy"):
                nr_c = nr.copy()
                nr_c.output_summary = make_json_safe(nr_c.output_summary)
                safe_node_results.append(nr_c)
            else:
                safe_node_results.append(nr)

        return WorkflowExecutionResult(
            execution_id=execution_id,
            status=overall_status,
            total_duration_ms=total_duration,
            node_results=safe_node_results,
            final_metrics=safe_final_metrics,
            anomaly_summary=safe_anomaly_summary,
            forecasting_summary=safe_forecasting_summary,
            governance_summary=safe_governance_summary,
            logs=logs,
            node_outputs=safe_node_outputs,
            step_snapshots=safe_step_snapshots,
            execution_trace=execution_trace,
            inference_schema=safe_inference_schema
        )