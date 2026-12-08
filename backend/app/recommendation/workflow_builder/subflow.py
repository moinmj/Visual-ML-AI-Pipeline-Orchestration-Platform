"""
Builds the result as a parent + sub-workflow (build mode, as_sub_workflow=True).

From the flat pipeline the builder already checked:
  sub_workflow      the user's sources become Workflow Inputs steps (Input Name from the source's
                    label or id), followed by all the pipeline's steps, ending in one Workflow Output
  recommended_dag   the parent: the user's sources wired into one Add Workflow step, whose
                    input_mapping says which source feeds which input

The sub-workflow must be saved before the parent can point at it, so Add Workflow's workflow_id
is left empty: the frontend saves sub_workflow (POST /api/v1/workflows/), puts the new id into
that node's config and then draws / saves the parent. Saving a workflow that has both Workflow
Inputs and Workflow Output marks it as a sub-workflow automatically.
"""
import re
from typing import Any, Dict, List, Optional, Set

from backend.app.recommendation.workflow_builder.layout import DX, DY, finish_edges

ADD_NODE_ID = "node_sub_workflow"
END_NODE_ID = "sub_output"


def _slug(text: Any) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", str(text or "").lower()).strip("_")
    return s[:40] or "input"


def _input_names(sources: List[Dict[str, Any]]) -> Dict[str, str]:
    """source node id -> unique Input Name."""
    names: Dict[str, str] = {}
    used: Set[str] = set()
    for s in sources:
        base = _slug(s.get("label") or s["node_id"])
        name, i = base, 2
        while name in used:
            name, i = f"{base}_{i}", i + 1
        used.add(name)
        names[s["node_id"]] = name
    return names


def _sub_name(query: str, given: Optional[str]) -> str:
    if given and str(given).strip():
        return str(given).strip()[:120]
    words = re.sub(r"\s+", " ", str(query or "")).strip().split(" ")[:6]
    return (" ".join(words).rstrip(",.;:") or "Pipeline") + " (sub-workflow)"


def _final_node(steps: List[Dict[str, Any]], edges: List[Dict[str, Any]]) -> Optional[str]:
    """The step whose output the sub-workflow returns: the end of the pipeline (a step with no
    outgoing edge); with several ends, the one with the most steps in front of it."""
    ids = {n["id"] for n in steps}
    has_out = {e["source"] for e in edges if e["source"] in ids and e["target"] in ids}
    ends = [n["id"] for n in steps if n["id"] not in has_out]
    if not ends:
        return None
    parents: Dict[str, List[str]] = {}
    for e in edges:
        parents.setdefault(e["target"], []).append(e["source"])

    def depth(n: str) -> int:
        seen, stack = set(), list(parents.get(n, []))
        while stack:
            p = stack.pop()
            if p not in seen:
                seen.add(p)
                stack.extend(parents.get(p, []))
        return len(seen)
    return max(ends, key=lambda n: (depth(n), -ends.index(n)))


def split_into_sub_workflow(built: Dict[str, Any], sources: List[Dict[str, Any]], query: str,
                            name: Optional[str] = None) -> Dict[str, Any]:
    dag = built["recommended_dag"]
    source_ids = [s["node_id"] for s in sources]
    used = {e["source"] for e in dag["edges"] if e["source"] in source_ids}
    used_sources = [s for s in sources if s["node_id"] in used]
    steps = [n for n in dag["nodes"] if n["id"] not in source_ids]
    step_edges = [e for e in dag["edges"] if e["source"] not in source_ids]
    final = _final_node(steps, step_edges)
    if not used_sources or final is None:
        built.setdefault("warnings", []).append("Kept as one workflow: there are no steps to move into a sub-workflow.")
        return built

    sub_name = _sub_name(query, name)
    names = _input_names(used_sources)
    pos = {n["id"]: n.get("position") or {"x": 40, "y": 100} for n in dag["nodes"]}

    # ── sub-workflow: Workflow Inputs instead of each source, then the steps, then Workflow Output ──
    inputs = []
    for s in used_sources:
        cfg = {"input_name": names[s["node_id"]]}
        if s.get("recipe_id") == "csv_loader" and (s.get("config") or {}).get("dataset_id"):
            cfg["dataset_id"] = s["config"]["dataset_id"]      # test data when the sub-workflow runs alone
        inputs.append({"id": f"in_{names[s['node_id']]}", "recipe_id": "workflow_start",
                       "label": f"Input: {names[s['node_id']]}", "config": cfg, "position": dict(pos[s["node_id"]]),
                       "explanation": f"Receives '{s.get('label') or s['node_id']}' from the parent workflow."})
    in_id = {s["node_id"]: f"in_{names[s['node_id']]}" for s in used_sources}
    rewired = []
    for e in dag["edges"]:
        if e["source"] in in_id:
            e2 = {k: v for k, v in e.items() if k not in ("id", "source", "sourceHandle", "source_handle")}
            rewired.append({**e2, "source": in_id[e["source"]]})
        elif e["source"] not in source_ids:
            rewired.append({k: v for k, v in e.items() if k != "id"})
    end_pos = {"x": pos[final]["x"] + DX, "y": pos[final]["y"]}
    end = {"id": END_NODE_ID, "recipe_id": "workflow_end", "label": "Workflow Output", "config": {},
           "position": end_pos, "explanation": f"Returns the result of '{final}' to the parent workflow."}
    rewired.append({"source": final, "target": END_NODE_ID})
    sub_nodes = inputs + steps + [end]
    sub = {
        "name": sub_name,
        "nodes": sub_nodes,
        "edges": finish_edges(sub_nodes, rewired),
        # Save-ready (POST /api/v1/workflows/): node_configs is {node id: settings}, as the canvas saves it.
        "node_configs": {n["id"]: dict(n.get("config") or {}) for n in sub_nodes},
        "inputs": [{"input_name": names[s["node_id"]], "parent_node_id": s["node_id"]} for s in used_sources],
    }

    # ── parent: the user's sources into one Add Workflow step ──
    parent_sources = [n for n in dag["nodes"] if n["id"] in source_ids]     # unused sources stay too
    xs = [p["x"] for p in (pos[s] for s in used)] or [40]
    ys = [p["y"] for p in (pos[s] for s in used)] or [100]
    add_node = {
        "id": ADD_NODE_ID, "recipe_id": "add_workflow", "label": sub_name,
        "position": {"x": max(xs) + DX, "y": int(sum(ys) / len(ys))},
        "config": {"workflow_id": "", "workflow_name": sub_name,
                   "input_mapping": {names[s["node_id"]]: s["node_id"] for s in used_sources}},
        "explanation": f"Runs the sub-workflow '{sub_name}' on the {len(used_sources)} source(s).",
    }
    parent_nodes = parent_sources + [add_node]
    parent_edges = [{"source": s["node_id"], "target": ADD_NODE_ID} for s in used_sources]
    built["recommended_dag"] = {
        "nodes": parent_nodes,
        "edges": finish_edges(parent_nodes, parent_edges),
        "node_configs": {**{k: v for k, v in dag["node_configs"].items() if k in source_ids},
                         ADD_NODE_ID: {"recipe_id": "add_workflow", "label": sub_name, "config": add_node["config"],
                                       "explanation": add_node["explanation"]}},
    }
    built["sub_workflow"] = sub
    built["save_order"] = ["sub_workflow", "recommended_dag"]
    built["sub_workflow_node_id"] = ADD_NODE_ID
    other_ends = [n["id"] for n in steps if n["id"] != final
                  and not any(e["source"] == n["id"] for e in step_edges)]
    if other_ends:
        built.setdefault("warnings", []).append(
            f"The sub-workflow returns the result of '{final}' only; {', '.join(other_ends)} still run inside it.")
    built["explanation"] = (f"{built.get('explanation') or ''}\n\nBuilt as the sub-workflow '{sub_name}' with "
                            f"{len(used_sources)} input(s), run from this workflow by one Add Workflow step. Save the "
                            "sub-workflow first; its id then goes into the Add Workflow step.").strip()
    return built
