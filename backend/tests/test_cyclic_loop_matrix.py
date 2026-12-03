"""
Every agent / LLM-orchestration recipe must work inside cyclic (hub-and-spoke) agentic loops.

Runs the real DAGExecutor with the LLM mocked and outbound sockets blocked, so each recipe
takes its offline path for anything else it would call.

  spoke    ingest -> HUB <-> W, HUB -> end   hub routes W then FINISH
  reentry  same graph                         hub routes W, W, FINISH
  hub      ingest -> R <-> a, R <-> b, R -> end   R = every cycle-controller agent recipe
  ghost    hub routes to an id that does not exist: no fan-out, exits once
  nested   H1 <-> H2 <-> W: H2's FINISH returns to H1 instead of ending the run
"""
import json
import socket
import uuid
from collections import Counter
from unittest.mock import patch

import pytest

import backend.app.recipes  # noqa: F401  registers every recipe
from backend.app.recipes.base.registry import recipe_registry
from backend.app.engine.dag.graph import WorkflowGraph, WorkflowNode, WorkflowEdge, CYCLE_CONTROLLER_RECIPES
from backend.app.engine.execution.executor import DAGExecutor

AGENT_CATEGORIES = {"agents", "Agents & LLM Orchestration"}
AGENT_RECIPES = sorted(m.recipe_id for m in recipe_registry.list_all() if m.category in AGENT_CATEGORIES)
CONTROLLERS = sorted(c for c in CYCLE_CONTROLLER_RECIPES if c in AGENT_RECIPES)
HUBS = ["llm_agent", "multi_agent_orchestrator"]
TASK = "Summarise Acme Corp's SLA terms"
HUB_CFG = {"max_iterations": 5}
# Recipes that need a setting to run at all. The Voice AI Agent fails without a provider key
# (it no longer invents call results), so loop mechanics are tested with its simulation provider.
WORKER_CFG = {"voice_ai_agent": {"provider": "simulation"}}


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def _blocked(*a, **k):
        raise OSError("network disabled in tests")
    monkeypatch.setattr(socket.socket, "connect", _blocked)
    monkeypatch.setattr(socket, "create_connection", _blocked)


class FakeLLM:
    """A call whose prompt lists connected agents is a routing call: it follows the script of
    the node making it. Any other call gets a plain-text reply."""

    def __init__(self, scripts):
        self.scripts = scripts
        self.calls = []
        self.route_calls = Counter()
        self.current = None

    def __call__(self, system_prompt="", user_prompt="", **kw):
        text = f"{system_prompt}\n{user_prompt}"
        node = self.current
        self.calls.append((node, text))
        if "Connected Downstream Agents" in text:
            script = self.scripts.get(node, ["FINISH"])
            i = self.route_calls[node]
            nxt = script[i] if i < len(script) else "FINISH"
            self.route_calls[node] += 1
            ans = f"INSTR-{node}-{i}" if nxt != "FINISH" else f"FINAL-{node}"
            content = json.dumps({"next_node_id": nxt, "answer": ans})
        else:
            content = f"MOCK reply to: {user_prompt[:80]}"
        return {"content": content, "execution_mode": "ONLINE_LIVE", "provider_used": "fake",
                "model_used": "fake", "fallback_reason": ""}


def _run(nodes, edges, scripts):
    graph = WorkflowGraph(nodes=nodes, edges=edges)
    diag = graph.get_diagnostics()
    assert diag["is_valid"], diag["errors"]
    fake = FakeLLM(scripts)
    events = []

    def on_event(ev):
        events.append(ev)
        if ev.get("type") == "node_started":
            fake.current = ev["node_id"]

    with patch("backend.app.recipes.agents.llm_client.call_live_llm", side_effect=fake):
        res = DAGExecutor.execute_workflow(execution_id=f"cyc_{uuid.uuid4().hex[:8]}", workflow=graph, on_event=on_event)
    runs = Counter(e["node_id"] for e in events if e.get("type") == "node_finished")
    failed = [f"{nr.node_id}: {nr.error_message}" for nr in res.node_results if nr.status == "FAILED"]
    assert res.status == "SUCCESS", failed
    return res, runs, fake


def _ingest():
    return WorkflowNode(id="ingest", recipe_id="manual_data_entry",
                        config={"data": [{"task": TASK, "text": "Acme SLA is 99.9% uptime.",
                                          "query": "Acme SLA", "message": "What is Acme's SLA?"}]})


def _spoke_graph(hub_id, worker_id):
    nodes = [_ingest(), WorkflowNode(id="hub", recipe_id=hub_id, config=dict(HUB_CFG)),
             WorkflowNode(id="w", recipe_id=worker_id, config=dict(WORKER_CFG.get(worker_id, {}))),
             WorkflowNode(id="end", recipe_id="workflow_end", config={})]
    edges = [WorkflowEdge(source="ingest", target="hub"), WorkflowEdge(source="hub", target="w"),
             WorkflowEdge(source="w", target="hub"), WorkflowEdge(source="hub", target="end")]
    return nodes, edges


def _hub_graph(hub_id):
    nodes = [_ingest(), WorkflowNode(id="hub", recipe_id=hub_id, config=dict(HUB_CFG)),
             WorkflowNode(id="spoke_a", recipe_id="web_browsing_agent", config={}),
             WorkflowNode(id="spoke_b", recipe_id="document_qa_agent", config={}),
             WorkflowNode(id="end", recipe_id="workflow_end", config={})]
    edges = [WorkflowEdge(source="ingest", target="hub"),
             WorkflowEdge(source="hub", target="spoke_a"), WorkflowEdge(source="spoke_a", target="hub"),
             WorkflowEdge(source="hub", target="spoke_b"), WorkflowEdge(source="spoke_b", target="hub"),
             WorkflowEdge(source="hub", target="end")]
    return nodes, edges


def test_agent_recipe_list_is_complete():
    # Guards the matrix itself: a renamed category would silently drop recipes from it.
    assert len(AGENT_RECIPES) >= 19
    assert set(CONTROLLERS) >= {"llm_agent", "multi_agent_orchestrator", "agent_handoff_router", "rag_pipeline", "chatbot_endpoint"}


@pytest.mark.parametrize("hub_id", HUBS)
@pytest.mark.parametrize("worker_id", AGENT_RECIPES)
def test_recipe_as_spoke_returns_to_hub(hub_id, worker_id):
    res, runs, fake = _run(*_spoke_graph(hub_id, worker_id), {"hub": ["w", "FINISH"]})
    assert (runs["w"], runs["hub"], runs["end"]) == (1, 2, 1), dict(runs)
    assert not [l for l in res.logs if "Loop cap reached" in l]
    # the worker received the hub's instruction (in its own LLM prompt or its output)
    token = "INSTR-hub-0"
    worker_prompts = [t for n, t in fake.calls if n == "w"]
    assert any(token in t for t in worker_prompts) or token in json.dumps(res.step_snapshots.get("w") or {}, default=str)
    # the hub kept the original task when the worker's result came back
    hub_prompts = [t for n, t in fake.calls if n == "hub"]
    assert len(hub_prompts) >= 2 and TASK in hub_prompts[1]


@pytest.mark.parametrize("hub_id", HUBS)
@pytest.mark.parametrize("worker_id", AGENT_RECIPES)
def test_recipe_can_be_reentered(hub_id, worker_id):
    _, runs, _ = _run(*_spoke_graph(hub_id, worker_id), {"hub": ["w", "w", "FINISH"]})
    assert (runs["w"], runs["hub"], runs["end"]) == (2, 3, 1), dict(runs)


@pytest.mark.parametrize("hub_id", CONTROLLERS)
def test_controller_routes_each_spoke_then_finishes(hub_id):
    res, runs, _ = _run(*_hub_graph(hub_id), {"hub": ["spoke_a", "spoke_b", "FINISH"]})
    assert (runs["spoke_a"], runs["spoke_b"], runs["hub"], runs["end"]) == (1, 1, 3, 1), dict(runs)
    assert not [l for l in res.logs if "Loop cap reached" in l]


@pytest.mark.parametrize("hub_id", CONTROLLERS)
def test_unknown_route_does_not_fan_out(hub_id):
    res, runs, _ = _run(*_hub_graph(hub_id), {"hub": ["no_such_node", "FINISH"]})
    assert runs["spoke_a"] == 0 and runs["spoke_b"] == 0 and runs["end"] == 1, dict(runs)
    assert any("routed to unknown node" in l for l in res.logs)


@pytest.mark.parametrize("h1", HUBS)
@pytest.mark.parametrize("h2", HUBS)
def test_nested_hub_finish_returns_to_parent(h1, h2):
    nodes = [_ingest(), WorkflowNode(id="h1", recipe_id=h1, config=dict(HUB_CFG)),
             WorkflowNode(id="h2", recipe_id=h2, config=dict(HUB_CFG)),
             WorkflowNode(id="w", recipe_id="web_browsing_agent", config={}),
             WorkflowNode(id="end", recipe_id="workflow_end", config={})]
    edges = [WorkflowEdge(source="ingest", target="h1"), WorkflowEdge(source="h1", target="h2"),
             WorkflowEdge(source="h2", target="h1"), WorkflowEdge(source="h2", target="w"),
             WorkflowEdge(source="w", target="h2"), WorkflowEdge(source="h1", target="end")]
    _, runs, _ = _run(nodes, edges, {"h1": ["h2", "FINISH"], "h2": ["w", "FINISH"]})
    assert (runs["w"], runs["h2"], runs["h1"], runs["end"]) == (1, 2, 2, 1), dict(runs)


def test_loop_cap_still_runs_exit_steps_once():
    nodes, edges = _hub_graph("llm_agent")
    nodes[1] = WorkflowNode(id="hub", recipe_id="llm_agent", config={"max_iterations": 2})
    res, runs, _ = _run(nodes, edges, {"hub": ["spoke_a", "spoke_b", "spoke_a", "spoke_b"]})
    # 2 capped turns + 1 final turn to write the answer, then the exit step once.
    assert runs["hub"] == 3 and runs["end"] == 1, dict(runs)
    assert any("Loop cap reached" in l and "final turn" in l for l in res.logs)
    assert any(l.startswith("🧭 `hub`") and "forced_final" in l for l in res.logs), res.logs


def test_route_json_inside_prose_is_understood():
    from backend.app.recipes.agents.agent_routing import parse_route
    assert parse_route('Sure.\n```json\n{"next_node_id": "w", "answer": "go"}\n```') == ("w", "go")
    assert parse_route('I will delegate: {"next_node_id": "FINISH", "answer": "done"} thanks') == ("FINISH", "done")
    assert parse_route("Plain final answer with no JSON") == (None, None)


def test_observation_budget_keeps_the_newest():
    from backend.app.recipes.agents.agent_routing import format_observations
    ctx = {"agent_observations": [{"node_id": f"n{i}", "observation": "x" * 200} for i in range(20)]}
    text = format_observations(ctx, budget=1500)
    assert '"n19"' in text and '"n0"' not in text and "earlier observations omitted" in text


def test_orchestrator_runs_with_default_worker_roles():
    nodes, edges = _spoke_graph("multi_agent_orchestrator", "web_browsing_agent")
    nodes[1] = WorkflowNode(id="hub", recipe_id="multi_agent_orchestrator", config={})
    _, runs, _ = _run(nodes, edges, {"hub": ["w", "FINISH"]})
    assert (runs["w"], runs["hub"], runs["end"]) == (1, 2, 1)