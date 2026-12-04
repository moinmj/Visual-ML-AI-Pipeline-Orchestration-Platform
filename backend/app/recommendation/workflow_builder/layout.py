"""Canvas positions, edge ids and edge handles for a built pipeline."""
from collections import defaultdict, deque
from typing import Any, Dict, List

from backend.app.recommendation.workflow_builder.planner import HUB_RECIPES

X0, Y0, DX, DY = 40, 100, 260, 150


def layout(nodes: List[Dict[str, Any]], edges: List[Dict[str, Any]], source_ids: List[str]) -> None:
    """Left-to-right layers by longest path from the sources (hub<->worker back edges ignored);
    workers of a hub sit in a row under it. Positions the user's sources sent are kept."""
    ids = [n["id"] for n in nodes]
    recipe_of = {n["id"]: n.get("recipe_id") for n in nodes}
    pairs = {(e["source"], e["target"]) for e in edges}
    workers_of: Dict[str, List[str]] = defaultdict(list)
    for s, t in pairs:
        if recipe_of.get(s) in HUB_RECIPES and (t, s) in pairs:
            workers_of[s].append(t)
    worker_set = {w for ws in workers_of.values() for w in ws}
    # layers follow the forward flow; workers are placed under their hub afterwards
    fwd = [(s, t) for s, t in pairs if s not in worker_set and t not in worker_set]
    indeg: Dict[str, int] = {i: 0 for i in ids}
    adj: Dict[str, List[str]] = defaultdict(list)
    for s, t in fwd:
        if s in indeg and t in indeg:
            adj[s].append(t)
            indeg[t] += 1
    layer = {i: 0 for i in ids}
    q = deque(i for i in ids if indeg[i] == 0)
    while q:
        u = q.popleft()
        for v in adj[u]:
            layer[v] = max(layer[v], layer[u] + 1)
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    rows: Dict[int, int] = defaultdict(int)
    pos: Dict[str, Dict[str, int]] = {}
    for i in ids:
        if i in worker_set:
            continue
        pos[i] = {"x": X0 + layer[i] * DX, "y": Y0 + rows[layer[i]] * DY}
        rows[layer[i]] += 1
    for hub, ws in workers_of.items():
        base = pos.get(hub, {"x": X0, "y": Y0})
        for k, w in enumerate(sorted(ws)):
            pos[w] = {"x": base["x"] + (k - (len(ws) - 1) / 2) * DX * 0.9, "y": base["y"] + 2 * DY}
    for n in nodes:
        if n["id"] in source_ids and isinstance(n.get("position"), dict):
            continue
        p = pos.get(n["id"], {"x": X0, "y": Y0})
        n["position"] = {"x": int(p["x"]), "y": int(p["y"])}


def finish_edges(nodes: List[Dict[str, Any]], edges: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Edge ids, animation flag, and the semantic handles the canvas expects (split -> trainer etc.)."""
    out = []
    for e in edges:
        e = dict(e)
        e.setdefault("id", f"e_{e['source']}_{e['target']}")
        e.setdefault("animated", True)
        out.append(e)
    try:
        from backend.app.recommendation.autowire_utils import ensure_semantic_edge_handles
        out = ensure_semantic_edge_handles(nodes, out)
    except Exception:
        pass
    return out
