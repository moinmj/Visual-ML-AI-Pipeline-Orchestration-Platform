"""Shape the agent's workflow like the frontend's saved workbooks.

The frontend (and ``GET /workflows/{id}``) keeps a workflow as three parts::

    nodes         [{id, recipe_id, label, category, position: {x, y}}]   no config inside
    edges         [{source, target, source_handle, target_handle}]
    node_configs  {node_id: {...flat config...}}

The agent builds its workflows internally with the config inside each node and no edge handles.
``to_frontend_workflow`` converts one of those into the frontend shape, using the platform's own
``ensure_semantic_edge_handles`` to give the train/test/model ports their correct handles
(split -> trainer ``output_1``/``input``, split -> evaluator ``output_2``/``input_2``,
trainer -> evaluator ``output``/``input_1``), exactly as the older recommender does.

It is only applied to what the API *returns*. The agent keeps working on its internal form, so the
plan summary, fingerprints and replay are unaffected. Posting the result to ``/workflows/execute``
works as before: ``WorkflowGraph`` merges ``node_configs`` back into the nodes.
"""

from typing import Any, Dict, List

from backend.app.recipes.base.registry import recipe_registry
from backend.app.recommendation.autowire_utils import ensure_semantic_edge_handles

_X_START = 40
_X_STEP = 240
_Y_MAIN = 100
_Y_TRAINER = 50  # trainers sit slightly above the row, as in the older recommender's canvas

_DEFAULT_SOURCE_HANDLE = "output"
_DEFAULT_TARGET_HANDLE = "input"


def to_frontend_workflow(workflow: Dict[str, Any]) -> Dict[str, Any]:
    """Convert an internal workflow dict (``WorkflowGraph.model_dump()``) to the frontend shape.

    Safe to call on a workflow that is already in the frontend shape.
    """
    raw_nodes: List[Dict[str, Any]] = [dict(n) for n in (workflow.get("nodes") or [])]
    raw_edges: List[Dict[str, Any]] = [dict(e) for e in (workflow.get("edges") or [])]
    existing_configs: Dict[str, Any] = workflow.get("node_configs") or {}

    nodes: List[Dict[str, Any]] = []
    node_configs: Dict[str, Dict[str, Any]] = {}
    for index, node in enumerate(raw_nodes):
        node_id = node["id"]
        recipe = recipe_registry.get(node["recipe_id"])
        category = getattr(recipe, "category", None)
        nodes.append(
            {
                "id": node_id,
                "recipe_id": node["recipe_id"],
                "label": node.get("label") or node_id,
                "category": category,
                "position": {
                    "x": _X_START + _X_STEP * index,
                    "y": _Y_TRAINER if category == "training" else _Y_MAIN,
                },
            }
        )
        config = node.get("config") or existing_configs.get(node_id) or {}
        node_configs[node_id] = dict(config)

    edges = []
    for edge in ensure_semantic_edge_handles(raw_nodes, raw_edges):
        edges.append(
            {
                "source": edge["source"],
                "target": edge["target"],
                "source_handle": edge.get("source_handle") or _DEFAULT_SOURCE_HANDLE,
                "target_handle": edge.get("target_handle") or _DEFAULT_TARGET_HANDLE,
            }
        )

    # The agent only puts the dataset id into the loader node's config; surface it at top level.
    dataset_id = workflow.get("dataset_id")
    if not dataset_id:
        for node in nodes:
            if node["category"] == "ingestion":
                dataset_id = node_configs.get(node["id"], {}).get("dataset_id")
                if dataset_id:
                    break

    return {
        "id": workflow.get("id"),
        "workflow_id": workflow.get("workflow_id"),
        "pipeline_id": workflow.get("pipeline_id"),
        "name": workflow.get("name"),
        "dataset_id": dataset_id,
        "dataset_name": workflow.get("dataset_name"),
        "nodes": nodes,
        "edges": edges,
        "node_configs": node_configs,
    }


def with_frontend_workflow(result: Dict[str, Any]) -> Dict[str, Any]:
    """Convert the workflow in a plan/replay result and in a run result's best candidate."""
    if isinstance(result.get("workflow"), dict):
        result["workflow"] = to_frontend_workflow(result["workflow"])
    best = result.get("best_candidate")
    if isinstance(best, dict) and isinstance(best.get("workflow"), dict):
        best["workflow"] = to_frontend_workflow(best["workflow"])
    return result