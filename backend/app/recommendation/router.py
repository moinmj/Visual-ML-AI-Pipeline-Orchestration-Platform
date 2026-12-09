from fastapi import APIRouter, Depends, HTTPException, status, Body, Request
from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field
import pandas as pd
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.future import select

from backend.app.infrastructure.database.session import get_db
from backend.app.infrastructure.storage.storage_manager import storage_manager
from backend.app.datasets.models import Dataset
from backend.app.recommendation.recommender import AIRecommender
from backend.app.recommendation.llm_recommender import LLMRecommender
from backend.app.recipes.base.registry import recipe_registry
from backend.app.core.config import settings
from backend.app.core.security import get_current_user
from backend.app.workflows.router import extract_workflow_id_from_context

# Every route requires a valid Bearer token; dataset/workflow lookups below are
# automatically limited to the caller's tenant by the DB tenant guard.
router = APIRouter(prefix="/recommend", tags=["AI Recommendation & Auto-Architect"], dependencies=[Depends(get_current_user)])


class SourceSpec(BaseModel):
    """One configured source node: anything with the 'source' role (Data Ingestion, a connector, a trigger)."""
    node_id: Optional[str] = Field(None, description="The source node's id on the canvas (kept in the result)")
    recipe_id: str = Field(..., description="e.g. csv_loader, postgresql_connector, telegram_trigger")
    label: Optional[str] = Field(None, description="Display name")
    config: Dict[str, Any] = Field(default_factory=dict, description="The node's settings as configured. "
                                   "For a model: {'model_source': {'environment_id', 'model_id', 'dimensions', 'measures'}} "
                                   "or the dataset_id the Models tab created.")
    position: Optional[Dict[str, Any]] = Field(None, description="Canvas position to keep")


class CanvasSpec(BaseModel):
    """The canvas as it is now (configure_node / extend_from_node)."""
    nodes: List[Dict[str, Any]] = Field(default_factory=list, description="Canvas nodes: id, recipe_id, label, config, position")
    edges: List[Dict[str, Any]] = Field(default_factory=list, description="Canvas edges: source, target, sourceHandle")
    node_configs: Optional[Dict[str, Any]] = Field(None, description="Optional per-node settings, merged over each node's config")


class RecommendationRequest(BaseModel):
    mode: Optional[str] = Field(None, description="'build' (default): a pipeline onto sources. 'configure_node': settings for "
                                "target_node_id. 'extend_from_node': new steps after target_node_id. The node modes need canvas.")
    sources: Optional[List[SourceSpec]] = Field(None, description="One or more configured sources. The pipeline is built onto them.")
    dataset_id: Optional[str] = Field(None, description="Optional ID of an uploaded dataset")
    workflow_id: Optional[str] = Field(None, description="Optional ID of active workbook to preserve")
    workflow_name: Optional[str] = Field(None, description="Optional name of active workbook to preserve")
    query: Optional[str] = Field(None, description="Optional natural language prompt or objective for LLM pipeline synthesis")
    target_column: Optional[str] = Field(None, description="Optional target label column for supervised tasks")
    time_column: Optional[str] = Field(None, description="Optional timestamp column for time-series tasks")
    task_type: Optional[str] = Field(None, description="Optional forced task: 'classification', 'regression', 'time_series_forecasting', 'anomaly_detection'")
    preset: Optional[str] = Field("balanced", description="Optimization preset: 'balanced', 'speed', 'accuracy', 'explainability'")
    dataframe_records: Optional[List[Dict[str, Any]]] = Field(None, description="Optional inline list of records to profile")
    canvas: Optional[CanvasSpec] = Field(None, description="Required for configure_node / extend_from_node: the current canvas.")
    target_node_id: Optional[str] = Field(None, description="Required for configure_node / extend_from_node: the selected node's id.")
    session_id: Optional[str] = Field(None, description="Optional: the canvas test session, so columns of steps already "
                                      "tested come from their real output.")
    as_sub_workflow: bool = Field(False, description="build mode: return the logic as a sub-workflow (sub_workflow) "
                                  "and a parent (recommended_dag) whose Add Workflow node runs it. Save the sub-workflow "
                                  "first, then put its id into the Add Workflow node.")
    sub_workflow_name: Optional[str] = Field(None, description="Name for the sub-workflow (as_sub_workflow).")
    clarification_id: Optional[str] = Field(None, description="From a needs_clarification reply: send it back with "
                                            "the answers so the builder continues from what it understood.")
    answers: Optional[List[Dict[str, Any]]] = Field(None, description="Answers to a needs_clarification reply: "
                                                    "[{'question', 'answer', 'field'}] (echo each question's 'field').")


class AutoWireRequest(BaseModel):
    nodes: List[Dict[str, Any]] = Field(..., description="List of nodes on the whiteboard canvas to wire")


@router.post("/pipeline")
async def recommend_pipeline(
    payload: RecommendationRequest,
    request: Request,
    db: AsyncSession = Depends(get_db)
):
    """
    AI Recommendation & Pipeline Auto-Architect Endpoint.
    Analyzes dataset profile and user natural language query (via Groq LLM),
    determines optimal task type, ranks ML models, and returns a ready-to-render
    visual DAG (nodes, edges, layout, parameters) with architectural explanation.
    """
    # Recommend AI v2: build onto the user's sources. Old requests (dataset_id / dataframe_records
    # + query) are mapped to one source and use the same builder.
    sources = [s.model_dump() for s in (payload.sources or [])]
    # A dataset picked at the top of the window is a source too, also when other sources were
    # added (it used to be dropped then), unless one of them already is that dataset.
    if payload.dataset_id and not any(str((s.get("config") or {}).get("dataset_id") or "") == str(payload.dataset_id)
                                      for s in sources):
        sources.insert(0, {"node_id": "node_csv", "recipe_id": "csv_loader", "config": {"dataset_id": payload.dataset_id}})
    elif not sources and payload.dataframe_records:
        sources = [{"node_id": "node_data", "recipe_id": "manual_data_entry", "config": {"data": payload.dataframe_records}}]
    legacy_request = not payload.sources and not payload.mode
    if payload.sources or payload.mode or (sources and payload.query):
        import asyncio
        from backend.app.recommendation.workflow_builder import build_pipeline
        hints = {"target_column": payload.target_column, "time_column": payload.time_column, "task_type": payload.task_type}
        built = await asyncio.to_thread(
            build_pipeline, payload.query or "", sources, payload.mode or "build", hints, payload.answers,
            payload.canvas.model_dump() if payload.canvas else None, payload.target_node_id, payload.session_id,
            payload.as_sub_workflow, payload.sub_workflow_name, payload.clarification_id)
        if not (legacy_request and built.get("status") == "llm_unavailable"):
            return await _with_workbook_identity(built, payload, request, db)
        # No AI provider answered: an old-style request still gets the previous recommendation.
    elif payload.query and not sources:
        return {"status": "needs_source", "recommendation_source": "workflow_builder",
                "message": "Pick at least one source (Data Ingestion, a connector or a trigger)."}

    df = None
    dataset_name = "Sample Dataset"

    if payload.dataset_id:
        result = await db.execute(select(Dataset).where(Dataset.id == payload.dataset_id))
        ds = result.scalar_one_or_none()
        if ds and ds.storage_path:
            dataset_name = ds.name
            try:
                df = storage_manager.read_dataframe(ds.storage_path, ds.tenant_id)
            except Exception as e:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Could not read dataset file '{ds.storage_path}': {str(e)}"
                )
    elif payload.dataframe_records:
        df = pd.DataFrame(payload.dataframe_records)

    # Fallback to default tabular benchmark dataset if none supplied
    if df is None:
        df = pd.DataFrame({
            "age": [25, 34, 45, 52, 23, 40, 60, 31, 29, 48],
            "income": [50000, 65000, 85000, 110000, 48000, 72000, 95000, 58000, 62000, 89000],
            "tenure_months": [12, 36, 60, 48, 6, 24, 72, 18, 15, 50],
            "contract_type": ["Monthly", "Annual", "Two-Year", "Annual", "Monthly", "Monthly", "Two-Year", "Monthly", "Annual", "Two-Year"],
            "monthly_charges": [70.5, 89.0, 105.2, 98.4, 65.0, 80.0, 115.0, 75.0, 82.5, 102.0],
            "churn": [1, 0, 0, 0, 1, 0, 0, 1, 0, 0]
        })

    # If user provided a query or Groq key is configured, synthesize via LLM with fallback
    if payload.query or settings.GROQ_API_KEY:
        recommendation = await LLMRecommender.recommend_pipeline_async(
            df=df,
            query=payload.query,
            target_column=payload.target_column,
            time_column=payload.time_column,
            task_type=payload.task_type,
            preset=payload.preset,
            dataset_name=dataset_name
        )
    else:
        recommendation = AIRecommender.recommend_pipeline(
            df=df,
            target_column=payload.target_column,
            task_type=payload.task_type
        )

    # Update dataset_id in the synthesized ingestion node
    if payload.dataset_id and "recommended_dag" in recommendation:
        dag = recommendation["recommended_dag"]
        for n in dag.get("nodes", []):
            if n.get("recipe_id") == "csv_loader":
                n["config"]["dataset_id"] = payload.dataset_id
                n["label"] = f"📄 {dataset_name[:18]}"
                if "node_configs" in dag and n["id"] in dag["node_configs"]:
                    dag["node_configs"][n["id"]]["config"]["dataset_id"] = payload.dataset_id
                    dag["node_configs"][n["id"]]["label"] = f"📄 {dataset_name[:18]}"

    return await _with_workbook_identity(recommendation, payload, request, db)


async def _with_workbook_identity(recommendation: Dict[str, Any], payload: "RecommendationRequest",
                                  request: Request, db: AsyncSession) -> Dict[str, Any]:
    # Preserve active workbook identity so canvas/frontend does not rename or create a separate workbook
    active_wf_id = extract_workflow_id_from_context(request, payload.workflow_id)
    active_wf_name = payload.workflow_name
    if active_wf_id:
        from backend.app.workflows.models import Workflow
        wf_chk = await db.execute(select(Workflow).where(Workflow.id == active_wf_id))
        existing_wf = wf_chk.scalar_one_or_none()
        if existing_wf:
            active_wf_name = active_wf_name or existing_wf.name

    if active_wf_id or active_wf_name:
        if active_wf_id:
            recommendation["workflow_id"] = active_wf_id
            recommendation["id"] = active_wf_id
        if active_wf_name:
            recommendation["workflow_name"] = active_wf_name
            recommendation["name"] = active_wf_name
        if "recommended_dag" in recommendation:
            dag = recommendation["recommended_dag"]
            if active_wf_id:
                dag["id"] = active_wf_id
                dag["workflow_id"] = active_wf_id
                dag["pipeline_id"] = active_wf_id
            if active_wf_name:
                dag["name"] = active_wf_name
                dag["workflow_name"] = active_wf_name

    return recommendation


@router.post("/autowire")
async def autowire_nodes(payload: AutoWireRequest):
    """
    Intelligent DAG Auto-Wiring Endpoint.
    Analyzes unwired whiteboard components, sorts them topologically by recipe
    hierarchy (Ingestion -> Preprocessing -> Split -> Training -> Evaluation / Governance),
    and generates optimal directed connections (edges).
    """
    curr_nodes = payload.nodes
    if len(curr_nodes) < 2:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Auto-Wire requires at least 2 nodes on the canvas."
        )

    # Hierarchy ranking for automatic topological pipeline construction
    category_weights = {
        "ingestion": 1.0,
        "nlp": 1.5,
        "preprocessing": 2.0,
        "flow_control": 2.1,
        "splitting": 3.0,
        "training": 4.0,
        "forecasting": 4.0,
        "anomaly": 4.0,
        "evaluation": 5.0,
        "governance": 6.0,
        "integrations": 6.5
    }

    recipe_weights = {
        # Triggers / Ingestion
        "webhook_trigger": 1.0,
        "cron_trigger": 1.0,
        "email_trigger_imap": 1.0,
        "csv_loader": 1.1,
        "openweathermap": 1.15,
        "google_sheets": 1.25,
        "google_drive": 1.25,

        # Early Schema & Deduplication Pruning
        "column_selector": 1.2,
        "duplicate_remover": 1.2,
        "duplicates": 1.2,

        # Multi-Dataset Join / Merge
        "dataset_join": 1.3,
        "merge": 1.35,

        # Type Safety & Conversion
        "data_type_converter": 1.4,

        # Flow Control: Row Filter & Missing Values & Outlier Guardrails
        "row_filter": 1.55,
        "filter": 1.55,
        "missing_value_imputer": 1.6,
        "missing_values": 1.6,
        "outlier_handler": 1.6,
        "statistical_guardrail": 1.6,

        # NLP Text Processing & Vectorization
        "text_preprocessor": 1.8,
        "sentiment_analysis": 1.82,
        "text_vectorizer": 1.85,

        # Feature Encoders & Scalers
        "category_sanitizer": 2.0,
        "categorical_encoder": 2.05,
        "feature_scaler": 2.2,
        "lag_feature_engineering": 2.4,
        "lag_features": 2.4,

        # Flow Control: Routing, Branching & Delays
        # Flow Control & Custom Logic
        "if_condition": 2.45,
        "if_else": 2.45,
        "sql_step": 2.46,
        "custom_python_step": 2.47,
        "switch": 2.48,
        "limit": 2.482,
        "sort": 2.485,
        "aggregate": 2.49,
        "delay": 2.49,
        "wait": 2.49,
        "combine": 2.495,
        "loop": 2.495,
        "pivot": 2.498,

        # Feature Selection
        "correlation_filter": 2.5,
        "variance_filter": 2.6,
        "feature_selector": 2.7,

        # Splitting
        "train_test_split": 3.0,
        "stratified_split": 3.0,
        "time_series_split": 3.0,
        "walk_forward_split": 3.0,

        # Resampling / Balancing (Post-split training resampling)
        "class_imbalance_resampler": 3.5,

        # Training / Forecasting / Anomaly
        "xgboost_trainer": 4.0,
        "lightgbm_trainer": 4.0,
        "catboost_trainer": 4.0,
        "random_forest_trainer": 4.0,
        "logistic_regression_trainer": 4.0,
        "neural_network_trainer": 4.0,
        "isolation_forest": 4.0,
        "prophet_forecaster": 4.0,
        "arima_forecaster": 4.0,
        "survival_model": 4.0,
        "recommendation_engine": 4.0,

        # Tuning, Ensembling & Post-Processing (Meta-Estimators)
        "hyperparameter_tuner": 4.1,
        "automl_search": 4.15,
        "ensemble_stacker": 4.2,
        "model_calibration": 4.3,

        # Evaluation
        "model_evaluator": 5.0,

        # Governance
        "mlflow_tracker": 6.0,

        # Output / Export Sink Operators
        "export_writer": 6.4,

        # Alerts & Notifications (End of Pipeline)
        "slack": 6.5,
        "discord": 6.5,
        "telegram": 6.5,
        "gmail": 6.5,
        "email": 6.5
    }

    def get_node_weight(node: Dict[str, Any]) -> float:
        r_id = node.get("recipe_id") or node.get("data", {}).get("recipe_id")
        if not r_id and isinstance(node.get("data"), dict):
            r_id = node["data"].get("recipe")
        if not r_id:
            # Fallback to inspecting node id or label
            nid = str(node.get("id") or "").lower()
            for known_id in recipe_weights:
                if known_id in nid:
                    r_id = known_id
                    break

        if r_id and r_id in recipe_weights:
            return recipe_weights[r_id]

        # Prevent export_writer from inheriting ingestion weight 1.0
        if r_id == "export_writer" or (r_id and "export" in str(r_id).lower()):
            return 6.4

        recipe = recipe_registry.get(r_id) if r_id else None
        if recipe and recipe.recipe_id == "export_writer":
            return 6.4
        if recipe and recipe.category in category_weights:
            return category_weights[recipe.category]

        # Inferred from id/label fallback
        label = str(node.get("label") or node.get("id") or "").lower()
        if any(k in label for k in ["export", "writer", "export_writer", "write_operator"]):
            return 6.4
        elif any(k in label for k in ["python", "custom_python", "code"]):
            return 2.47
        elif any(k in label for k in ["sql_step", "sql"]):
            return 2.46
        elif any(k in label for k in ["csv", "loader", "trigger", "ingest"]):
            return 1.1
        elif any(k in label for k in ["column_select", "col_select", "dup", "dedup"]):
            return 1.2
        elif any(k in label for k in ["join", "merge", "dataset_join"]):
            return 1.3
        elif any(k in label for k in ["type_convert", "dtype", "cast"]):
            return 1.4
        elif any(k in label for k in ["impute", "missing", "nan", "guardrail", "outlier", "iqr", "zscore"]):
            return 1.6
        elif any(k in label for k in ["text_prep", "stem", "lemmatiz", "clean_text"]):
            return 1.8
        elif any(k in label for k in ["vector", "tfidf", "word2vec", "count_vec", "nlp"]):
            return 1.85
        elif any(k in label for k in ["encode", "onehot", "label_enc", "categorical", "sanitiz"]):
            return 2.0
        elif any(k in label for k in ["scale", "scaler", "standard", "minmax", "robust"]):
            return 2.2
        elif any(k in label for k in ["lag", "window"]):
            return 2.4
        elif any(k in label for k in ["corr", "var", "select_feat", "kbest"]):
            return 2.6
        elif any(k in label for k in ["split", "strat", "time_series", "walk"]):
            return 3.0
        elif any(k in label for k in ["imbalance", "smote", "resample", "oversample", "undersample"]):
            return 3.5
        elif any(k in label for k in ["calibrat", "platt", "isotonic"]):
            return 4.3
        elif any(k in label for k in ["stack", "ensemble"]):
            return 4.2
        elif any(k in label for k in ["tuner", "hyperparameter", "optuna", "grid_search", "automl"]):
            return 4.1
        elif any(k in label for k in ["xgb", "lightgbm", "catboost", "model", "train", "forest", "linear", "logistic"]):
            return 4.0
        elif any(k in label for k in ["eval", "metric", "performance"]):
            return 5.0
        elif any(k in label for k in ["gov", "audit", "mlflow"]):
            return 6.0
        return 2.5

    # Sort nodes by pipeline category weight, then by horizontal position x
    sorted_nodes = sorted(
        curr_nodes,
        key=lambda n: (
            get_node_weight(n),
            n.get("position", {}).get("x", 0) if isinstance(n.get("position"), dict) else 0
        )
    )

    edges = []
    split_node_id = None
    model_node_id = None
    eval_node_id = None

    # Check if a dataset_join node exists on the whiteboard
    join_indices = [
        i for i, n in enumerate(sorted_nodes)
        if (n.get("recipe_id") or n.get("data", {}).get("recipe_id")) == "dataset_join"
        or "join" in str(n.get("label") or n.get("id") or "").lower()
    ]

    if join_indices:
        # Multi-Branch Join Wiring:
        # All nodes before the join node represent upstream feeder branches (e.g. 2 CSV loaders).
        # Wire all upstream nodes directly into the join node with distinct left/right handles.
        join_idx = join_indices[0]
        join_node_id = sorted_nodes[join_idx]["id"]
        upstream_nodes = sorted_nodes[:join_idx]
        downstream_nodes = sorted_nodes[join_idx + 1:]

        for u_idx, u_node in enumerate(upstream_nodes):
            u_id = u_node["id"]
            handle = "left" if u_idx == 0 else "right"
            edges.append({
                "id": f"e_{u_id}_{join_node_id}",
                "source": u_id,
                "target": join_node_id,
                "target_handle": handle,
                "animated": True
            })

        prev_node_id = join_node_id
        for d_node in downstream_nodes:
            d_id = d_node["id"]
            edges.append({
                "id": f"e_{prev_node_id}_{d_id}",
                "source": prev_node_id,
                "target": d_id,
                "animated": True
            })
            prev_node_id = d_id
    else:
        # Standard Linear Sequential Pipeline
        prev_node_id = None
        for idx, node in enumerate(sorted_nodes):
            n_id = node["id"]
            if idx > 0 and prev_node_id:
                edges.append({
                    "id": f"e_{prev_node_id}_{n_id}",
                    "source": prev_node_id,
                    "target": n_id,
                    "source_handle": "output",
                    "target_handle": "input",
                    "animated": True
                })
            prev_node_id = n_id

    # Post-process edges with intelligent semantic handle assignment
    from backend.app.recommendation.autowire_utils import ensure_semantic_edge_handles
    edges = ensure_semantic_edge_handles(sorted_nodes, edges)

    # Validate whether any nodes have unconfigured required fields
    warnings = []
    for node in curr_nodes:
        r_id = node.get("recipe_id") or node.get("data", {}).get("recipe_id")
        recipe = recipe_registry.get(r_id) if r_id else None
        if recipe:
            schema = recipe.get_schema()
            reqs = schema.get("required", [])
            node_cfg = node.get("config") or node.get("data", {}).get("config") or {}
            for req in reqs:
                if r_id == "csv_loader" and req == "dataset_id":
                    continue
                val = node_cfg.get(req)
                if val is None or val == "" or str(val).strip() in ["-- Select Column --", "(None)"]:
                    field_title = schema.get("properties", {}).get(req, {}).get("title", req)
                    warnings.append(f"Node '{node.get('id')}' ({recipe.name}) has unconfigured required field '{field_title}'.")

    return {
        "status": "AUTOWIRED",
        "nodes_count": len(curr_nodes),
        "edges_count": len(edges),
        "edges": edges,
        "warnings": warnings
    }