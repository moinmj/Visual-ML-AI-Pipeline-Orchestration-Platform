from enum import Enum
from pydantic import BaseModel, Field, BeforeValidator, PlainSerializer, model_validator
from typing import List, Dict, Any, Optional, Union, Annotated
from datetime import datetime, timezone


def _ensure_utc_datetime(v: Any) -> Optional[datetime]:
    if v is None:
        return None
    if isinstance(v, str):
        v = datetime.fromisoformat(v.replace("Z", "+00:00"))
    if isinstance(v, datetime):
        if v.tzinfo is None:
            v = v.replace(tzinfo=timezone.utc)
        else:
            v = v.astimezone(timezone.utc)
    return v


UTCDateTime = Annotated[
    datetime,
    BeforeValidator(_ensure_utc_datetime),
    PlainSerializer(lambda dt: dt.isoformat().replace("+00:00", "Z"), return_type=str, when_used="json")
]

OptUTCDateTime = Annotated[
    Optional[datetime],
    BeforeValidator(_ensure_utc_datetime),
    PlainSerializer(lambda dt: dt.isoformat().replace("+00:00", "Z") if dt else None, return_type=Optional[str], when_used="json")
]


class WorkflowStatusFilter(str, Enum):
    SUCCESS = "success"
    FAILED = "failed"
    UNRUN = "unrun"


class WorkflowCreate(BaseModel):
    workflow_id: Optional[str] = Field(None, description="Workbook / pipeline ID (generated if not provided)")
    name: str = Field("Untitled Pipeline", description="Name of the pipeline workbook")
    description: Optional[str] = Field(None, description="Optional pipeline description")
    dataset_id: Optional[str] = Field(None, description="ID of the active dataset associated with this pipeline")
    dataset_name: Optional[str] = Field(None, description="Name of the active dataset associated with this pipeline")
    nodes: List[Dict[str, Any]] = Field(default_factory=list, description="Visual canvas nodes")
    edges: List[Dict[str, Any]] = Field(default_factory=list, description="DAG edges")
    node_configs: Dict[str, Any] = Field(default_factory=dict, description="Full recipe node configurations & parameters")
    execution_id: Optional[str] = Field(None, description="Execution ID from a recent run to link/attach reports")
    last_execution: Optional[Dict[str, Any]] = Field(None, description="Saved execution diagnostics, metrics, and logs")

    model_config = {"extra": "allow"}

    @model_validator(mode="before")
    @classmethod
    def normalize_aliases(cls, data: Any) -> Any:
        if isinstance(data, dict):
            if not data.get("workflow_id"):
                data["workflow_id"] = data.get("id") or data.get("pipeline_id")
            if not data.get("name") and data.get("workflow_name"):
                data["name"] = data.get("workflow_name")
            if not data.get("execution_id"):
                data["execution_id"] = data.get("executionId") or data.get("run_id") or data.get("job_id")
        return data

    @property
    def id(self) -> Optional[str]:
        return self.workflow_id


class WorkflowUpdate(BaseModel):
    workflow_id: Optional[str] = Field(None, description="Workbook / pipeline ID")
    name: Optional[str] = Field(None, description="Name of the pipeline workbook")
    description: Optional[str] = None
    dataset_id: Optional[str] = None
    dataset_name: Optional[str] = None
    nodes: Optional[List[Dict[str, Any]]] = None
    edges: Optional[List[Dict[str, Any]]] = None
    node_configs: Optional[Dict[str, Any]] = None
    execution_id: Optional[str] = Field(None, description="Execution ID from a recent run")
    last_execution: Optional[Dict[str, Any]] = None
    is_active: Optional[bool] = None

    model_config = {"extra": "allow"}

    @model_validator(mode="before")
    @classmethod
    def normalize_aliases(cls, data: Any) -> Any:
        if isinstance(data, dict):
            if not data.get("workflow_id"):
                data["workflow_id"] = data.get("id") or data.get("pipeline_id")
            if not data.get("name") and data.get("workflow_name"):
                data["name"] = data.get("workflow_name")
            if not data.get("execution_id"):
                data["execution_id"] = data.get("executionId") or data.get("run_id") or data.get("job_id")
        return data

    @property
    def id(self) -> Optional[str]:
        return self.workflow_id


class AssociatedDatasetItem(BaseModel):
    id: str = Field(..., description="Dataset UUID")
    name: str = Field(..., description="Dataset display or filename")
    role: Optional[str] = Field("Primary", description="Role e.g. 'Primary (Left)' or 'Secondary (Right)'")
    node_id: Optional[str] = Field(None, description="Canvas node ID loading this dataset")

    model_config = {"from_attributes": True}


class WorkflowResponse(BaseModel):
    id: str
    workflow_id: Optional[str] = None
    name: str
    description: Optional[str] = None
    dataset_id: Optional[str] = None
    dataset_name: Optional[str] = None
    datasets: List[AssociatedDatasetItem] = Field(default_factory=list, description="All associated datasets loaded in this pipeline")
    nodes: List[Dict[str, Any]] = Field(default_factory=list)
    edges: List[Dict[str, Any]] = Field(default_factory=list)
    node_configs: Dict[str, Any] = Field(default_factory=dict)
    last_execution: Optional[Dict[str, Any]] = None
    is_active: bool = True
    deleted_at: OptUTCDateTime = None
    created_at: UTCDateTime
    updated_at: UTCDateTime
    category: str = Field(
        "Workflows",
        description="Workflow category: 'Workflows' for normal workflows or 'Subworkflows' for sub-workflows",
    )
    is_sub_workflow: bool = Field(
        False,
        description="True when this workflow is a sub-workflow (has Workflow Inputs and Workflow Output)",
    )
    workflow_inputs: List[Dict[str, Any]] = Field(
        default_factory=list,
        description=(
            "Sub-workflows only: one entry per Workflow Inputs step {name, node_id, label, dataset_id, "
            "dataset_name, description, columns}, for the 'Input Mapping' of an Add Workflow node"
        ),
    )
    model_config = {"from_attributes": True}

    @model_validator(mode="after")
    def populate_workflow_id(self) -> "WorkflowResponse":
        if not self.workflow_id and self.id:
            self.workflow_id = self.id
        self.is_sub_workflow = bool(self.is_sub_workflow)
        self.category = "Subworkflows" if self.is_sub_workflow else "Workflows"
        return self


class WorkflowListItemResponse(BaseModel):
    id: str
    workflow_id: Optional[str] = None
    name: str
    description: Optional[str] = None
    dataset_id: Optional[str] = None
    dataset_name: Optional[str] = None
    datasets: List[AssociatedDatasetItem] = Field(default_factory=list, description="All associated datasets loaded in this pipeline")
    is_active: bool = True
    deleted_at: OptUTCDateTime = None
    created_at: UTCDateTime
    updated_at: UTCDateTime
    last_execution_status: Optional[str] = Field(None, description="Latest run status: SUCCESS, FAILED, or None if never executed")
    last_execution_id: Optional[str] = Field(None, description="Execution ID of the latest run")
    nodes_count: int = Field(0, description="Total number of nodes in this pipeline")
    edges_count: int = Field(0, description="Total number of edge connections in this pipeline")
    category: str = Field(
        "Workflows",
        description="Workflow category: 'Workflows' for normal workflows or 'Subworkflows' for sub-workflows",
    )
    is_sub_workflow: bool = Field(False, description="Has a Workflow Inputs and a Workflow Output step, so it can be used through 'Add Workflow'")
    latest_version: Optional[int] = Field(None, description="Latest saved sub-workflow version (sub-workflows only)")
    workflow_inputs: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Its Workflow Inputs steps as {id, recipe_id, label, category} (sub-workflows only)")

    model_config = {"from_attributes": True}

    @model_validator(mode="after")
    def populate_workflow_id(self) -> "WorkflowListItemResponse":
        if not self.workflow_id and self.id:
            self.workflow_id = self.id
        self.is_sub_workflow = bool(self.is_sub_workflow)
        self.category = "Subworkflows" if self.is_sub_workflow else "Workflows"
        return self


WorkflowSummaryResponse = WorkflowListItemResponse


class WorkflowListPaginatedResponse(BaseModel):
    total_records: int = Field(..., description="Total number of workflows matching filter")
    skip: int = Field(0, description="Number of records skipped")
    limit: int = Field(10, description="Page limit")
    current_page: int = Field(1, description="1-indexed current page number")
    total_pages: int = Field(1, description="Total number of pages")
    category_counts: Dict[str, int] = Field(
        default_factory=dict,
        description="Matching counts per category ('Workflows' and 'Subworkflows') for the current search/status filters",
    )
    data: List[WorkflowListItemResponse] = Field(default_factory=list, description="List of lightweight workflow summaries")

    model_config = {"from_attributes": True}


class WorkflowExecutionSummaryResponse(BaseModel):
    id: str
    workflow_id: str
    version_number: int
    run_label: Optional[str] = None
    status: str
    total_duration_ms: Optional[float] = 0.0
    metrics: Optional[Dict[str, Any]] = None
    nodes_count: int = 0
    edges_count: int = 0
    created_at: UTCDateTime

    model_config = {"from_attributes": True}


class WorkflowExecutionDetailResponse(BaseModel):
    id: str
    workflow_id: str
    version_number: int
    run_label: Optional[str] = None
    status: str
    total_duration_ms: Optional[float] = 0.0
    snapshot_nodes: List[Dict[str, Any]] = Field(default_factory=list)
    snapshot_edges: List[Dict[str, Any]] = Field(default_factory=list)
    snapshot_node_configs: Dict[str, Any] = Field(default_factory=dict)
    metrics: Optional[Dict[str, Any]] = None
    reports: Optional[Dict[str, Any]] = None
    step_snapshots: Optional[Dict[str, Any]] = None
    logs: Optional[Union[List[str], List[Dict[str, Any]]]] = None
    created_at: UTCDateTime

    model_config = {"from_attributes": True}


class WorkflowCompareResponse(BaseModel):
    workflow_id: str
    run_a: Dict[str, Any]
    run_b: Dict[str, Any]
    metrics_diff: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    config_diff: Dict[str, Any] = Field(default_factory=dict)


class NodeColumnInfo(BaseModel):
    name: str
    type: str = "string"  # numeric, categorical, datetime, text, boolean, string
    raw_dtype: Optional[str] = None


class NodePortSchema(BaseModel):
    port_id: str
    columns: List[str] = Field(default_factory=list)
    column_details: List[NodeColumnInfo] = Field(default_factory=list)


class NodeInferredSchema(BaseModel):
    node_id: str
    recipe_id: str
    columns: List[str] = Field(default_factory=list)
    column_details: List[NodeColumnInfo] = Field(default_factory=list)
    available_left_columns: List[str] = Field(default_factory=list)
    available_right_columns: List[str] = Field(default_factory=list)
    ports: Dict[str, NodePortSchema] = Field(default_factory=dict)
    saved_credential_id: Optional[str] = Field(None, description="ID of newly saved credential if save_credential was enabled")
    saved_credential_name: Optional[str] = Field(None, description="Name of newly saved credential if save_credential was enabled")


class WorkflowInferSchemaRequest(BaseModel):
    workflow_id: Optional[str] = None
    session_id: Optional[str] = None
    nodes: Optional[List[Dict[str, Any]]] = None
    edges: Optional[List[Dict[str, Any]]] = None
    node_configs: Optional[Dict[str, Any]] = None
    dataset_id: Optional[str] = Field(
        None, description="The workflow's chosen dataset: columns for Workflow Inputs steps without their own Test Dataset")


class WorkflowInferSchemaResponse(BaseModel):
    success: bool = True
    node_schemas: Dict[str, NodeInferredSchema] = Field(default_factory=dict)
    errors: List[str] = Field(default_factory=list)


class SubWorkflowParentConnection(BaseModel):
    """One wire connecting a parent step into a sub-workflow's Workflow Inputs step."""
    source_node_id: str = Field(..., description="Parent workflow node ID supplying the table")
    target_handle: Optional[str] = Field(None, description="Inner workflow_start node ID receiving the table")
    source_handle: Optional[str] = Field(None, description="Optional parent output port ID")
    execution_id: Optional[str] = Field(
        None, description="Optional per-connection execution ID; falls back to top-level execution_id"
    )


class SubWorkflowSchemaRequest(WorkflowInferSchemaRequest):
    """
    Sub-workflow schema request supporting both:
    - execution-backed parent connections: workflow_id (sub-workflow ID), execution_id, connections,
      plus optional sub_workflow_graph for unsaved inner edits;
    - legacy parent canvas payload: nodes, edges, node_configs, and add_workflow_node_id.
    """
    add_workflow_node_id: Optional[str] = Field(None, description="Id of the Add Workflow step on the parent canvas")
    sub_workflow_id: Optional[str] = Field(None, description="Sub-workflow to use; default: workflow_id or step's workflow_id")
    version: Optional[Any] = Field(None, description="'latest' or a version number; default: the step's workflow_version")
    execution_id: Optional[str] = Field(None, description="Parent execution ID containing cached outputs for connections")
    connections: Optional[List[SubWorkflowParentConnection]] = Field(
        None, description="Port connections from parent execution nodes into inner workflow_start nodes"
    )
    sub_workflow_graph: Optional[Dict[str, Any]] = Field(
        None, description="Optional unsaved sub-workflow graph {nodes, edges, node_configs}"
    )


class SubWorkflowInputColumns(BaseModel):
    node_id: str = Field(..., description="The Workflow Inputs step inside the sub-workflow")
    name: str = Field(..., description="Its Input Name")
    from_step: Optional[str] = Field(None, description="The parent step connected to it (None: nothing connected yet)")
    columns: List[NodeColumnInfo] = Field(default_factory=list, description="Columns that reach it from the parent")


class SubWorkflowSchemaResponse(WorkflowInferSchemaResponse):
    """node_schemas: every step inside the sub-workflow, with the parent's columns in its Workflow Inputs."""
    sub_workflow_id: str
    version: Any = "latest"
    inputs: List[SubWorkflowInputColumns] = Field(default_factory=list)


class NodeTestStepRequest(BaseModel):
    nodes: List[Dict[str, Any]] = Field(default_factory=list, description="Visual canvas nodes")
    edges: List[Dict[str, Any]] = Field(default_factory=list, description="DAG edges connecting nodes")
    node_configs: Dict[str, Any] = Field(default_factory=dict, description="Per-node parameter configurations")
    session_id: Optional[str] = Field(None, description="Optional session ID to link multi-step test caches (auto-generated if omitted)")
    sample_size: Optional[int] = Field(None, description="Optional row limit for fast testing of large datasets")
    auto_run_ancestors: bool = Field(True, description="Automatically execute and cache unrun ancestor nodes")
    dry_run: bool = Field(False, description="Simulate execution without external side effects (emails, messages)")


class NodeTestStepResponse(BaseModel):
    success: bool = True
    session_id: Optional[str] = Field(None, description="Active session ID used for caching")
    node_id: str
    recipe_id: str
    recipe_name: str = "Component"
    status: str = "SUCCESS"  # SUCCESS, FAILED, WARNING (ended without a result, see error_message)
    duration_ms: float = 0.0
    row_count: Optional[int] = None
    columns: List[str] = Field(default_factory=list)
    column_types: Dict[str, str] = Field(default_factory=dict)
    preview_rows: List[Dict[str, Any]] = Field(default_factory=list)
    output_summary: Dict[str, Any] = Field(default_factory=dict)
    metrics: Optional[Dict[str, Any]] = None
    error_message: Optional[str] = None
    error_title: Optional[str] = None
    error_suggestion: Optional[str] = None
    ancestors_executed: List[str] = Field(default_factory=list)
    available_left_columns: List[str] = Field(default_factory=list)
    available_right_columns: List[str] = Field(default_factory=list)
    ports: Dict[str, NodePortSchema] = Field(default_factory=dict)
    saved_credential_id: Optional[str] = Field(None, description="ID of newly saved credential if save_credential was enabled")
    saved_credential_name: Optional[str] = Field(None, description="Name of newly saved credential if save_credential was enabled")


class SessionClearResponse(BaseModel):
    success: bool = True
    session_id: str
    message: str

class WorkflowExportMetadata(BaseModel):
    name: str = Field(..., description="Name of the workflow")
    description: Optional[str] = Field(None, description="Workflow description")
    platform_version: str = Field("2.0", description="Exporting platform version")
    exported_by: Optional[str] = Field(None, description="Username or ID of exporter")


class WorkflowDatasetRequirement(BaseModel):
    node_id: Optional[str] = Field(None, description="Node ID referencing this dataset")
    original_dataset_id: Optional[str] = Field(None, description="Original dataset ID in source system")
    original_dataset_name: Optional[str] = Field(None, description="Display name or filename of dataset")
    role: Optional[str] = Field("Primary", description="Role e.g. Primary or Secondary")


class WorkflowPipelinePayload(BaseModel):
    nodes: List[Dict[str, Any]] = Field(default_factory=list, description="Visual canvas nodes")
    edges: List[Dict[str, Any]] = Field(default_factory=list, description="DAG edges connecting nodes")
    node_configs: Dict[str, Any] = Field(default_factory=dict, description="Component parameter configurations")


class WorkflowExportPayload(BaseModel):
    schema_version: str = Field("1.0.0", description="Schema version of export payload")
    exported_at: str = Field(..., description="UTC ISO timestamp of export")
    metadata: WorkflowExportMetadata = Field(..., description="Workflow metadata")
    dataset_requirements: List[WorkflowDatasetRequirement] = Field(default_factory=list, description="Datasets referenced by loader nodes")
    pipeline: WorkflowPipelinePayload = Field(..., description="DAG pipeline nodes, edges, and configs")
    last_execution_summary: Optional[Dict[str, Any]] = Field(None, description="Optional lightweight snapshot of last execution metrics")


class WorkflowImportRequest(BaseModel):
    name: Optional[str] = Field(None, description="Optional override name for imported workflow")
    target_dataset_id: Optional[str] = Field(None, description="Optional dataset ID to map primary loader node(s) to in current tenant")
    generate_new_ids: bool = Field(True, description="Generate fresh UUIDs for workflow and all nodes/edges to prevent collisions")
    export_payload: Optional[Union[WorkflowExportPayload, Dict[str, Any]]] = Field(None, description="Workflow export payload to import")

    model_config = {"extra": "allow"}
