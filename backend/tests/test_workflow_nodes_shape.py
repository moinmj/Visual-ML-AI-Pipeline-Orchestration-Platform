"""
GET /workflows/{id} (with or without ?execution_id=): every node has 'category' and 'position',
and settings are only in node_configs (no 'config' inside nodes).
"""
import uuid

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker

import backend.app.infrastructure.database.tenant_guard  # noqa: F401  (registers the tenant filter)
import backend.app.recipes  # noqa: F401  registers every recipe
from backend.app.core.tenant_context import set_current_tenant_id
from backend.app.infrastructure.database.session import Base
from backend.app.workflows.models import Workflow, WorkflowExecution
from backend.app.workflows.router import get_workflow, shape_nodes_for_frontend

MANUAL_CFG = {"data_format": "json_records", "data": "[]", "delimiter": ","}
BOT_CFG = {"bot_name": "Support Concierge", "llm_model": "llama-3.3-70b-versatile"}

# What a Telegram / scheduled run stores: no category, no position, config inside each node
SNAPSHOT_NODES = [
    {"id": "processor_manual_data_entry_1", "recipe_id": "manual_data_entry", "label": "Manual Data Entry",
     "content": "Manual Data Entry", "config": dict(MANUAL_CFG)},
    {"id": "processor_chatbot_endpoint_2", "recipe_id": "chatbot_endpoint", "label": "Chatbot Endpoint",
     "content": "Chatbot Endpoint", "config": dict(BOT_CFG)},
    {"id": "processor_telegram_6", "recipe_id": "telegram", "label": "Telegram", "content": "Telegram",
     "config": {"chat_id": "1", "bot_token": "ENCRYPTED"}},
]
EDGES = [{"source": "processor_manual_data_entry_1", "target": "processor_chatbot_endpoint_2"},
         {"source": "processor_chatbot_endpoint_2", "target": "processor_telegram_6"},
         {"source": "processor_telegram_6", "target": "processor_chatbot_endpoint_2"}]       # agent loop


def _check_shape(nodes, configs):
    for n in nodes:
        assert "config" not in n and "config" not in (n.get("data") or {}), n
        assert n["category"], n
        assert set(n["position"]) == {"x", "y"}, n
        assert n["id"] in configs


def test_shape_fills_category_position_and_moves_config():
    nodes, configs = shape_nodes_for_frontend(SNAPSHOT_NODES, {}, EDGES)
    _check_shape(nodes, configs)
    by_id = {n["id"]: n for n in nodes}
    assert by_id["processor_manual_data_entry_1"]["category"] == "ingestion"
    assert by_id["processor_manual_data_entry_1"]["position"] == {"x": 100, "y": 150}
    # left to right, even with the loop back to the chatbot
    xs = [by_id[i]["position"]["x"] for i in ("processor_manual_data_entry_1", "processor_chatbot_endpoint_2")]
    assert xs[0] < xs[1]
    assert configs["processor_manual_data_entry_1"] == MANUAL_CFG
    assert SNAPSHOT_NODES[0]["config"] == MANUAL_CFG             # input not changed


def test_saved_canvas_position_and_category_win_and_node_configs_win_on_clash():
    saved = [{"id": "processor_chatbot_endpoint_2", "position": {"x": 344.4, "y": -2.2},
              "category": "Agents & LLM Orchestration"}]
    nodes, configs = shape_nodes_for_frontend(
        SNAPSHOT_NODES, {"processor_chatbot_endpoint_2": {"bot_name": "From node_configs"}}, EDGES, saved)
    bot = next(n for n in nodes if n["id"] == "processor_chatbot_endpoint_2")
    assert bot["position"] == {"x": 344.4, "y": -2.2}
    assert bot["category"] == "Agents & LLM Orchestration"
    assert configs["processor_chatbot_endpoint_2"] == {**BOT_CFG, "bot_name": "From node_configs"}


def test_canvas_nodes_with_data_config_keep_their_own_fields():
    canvas = [{"id": "a", "recipe_id": "telegram", "position": {"x": 5, "y": 6}, "status": "SUCCESS",
               "data": {"label": "Telegram", "config": {"chat_id": "9"}}}]
    nodes, configs = shape_nodes_for_frontend(canvas, {}, [])
    assert nodes[0] == {"id": "a", "recipe_id": "telegram", "position": {"x": 5, "y": 6}, "status": "SUCCESS",
                        "data": {"label": "Telegram"}, "category": nodes[0]["category"]}
    assert nodes[0]["category"] and configs == {"a": {"chat_id": "9"}}


# ── Through the endpoint ──────────────────────────────────────────────────

@pytest_asyncio.fixture
async def db():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)()
    set_current_tenant_id(1)
    yield session
    await session.close()
    await engine.dispose()
    set_current_tenant_id(None)


@pytest.mark.asyncio
async def test_get_workflow_and_run_snapshot_are_shaped(db):
    wf_id = str(uuid.uuid4())
    canvas_nodes = [dict(n, position={"x": 10 * i, "y": 20 * i}) for i, n in enumerate(SNAPSHOT_NODES)]
    db.add(Workflow(id=wf_id, name="Agentic Customer Support Concierge", is_active=True,
                    nodes=canvas_nodes, edges=EDGES, node_configs={}))
    db.add(WorkflowExecution(id="tg_12a2d3a72958", workflow_id=wf_id, status="SUCCESS", run_label="Run #43",
                             version_number=43, snapshot_nodes=SNAPSHOT_NODES, snapshot_edges=EDGES,
                             snapshot_node_configs={}))
    await db.commit()

    run = await get_workflow(wf_id, execution_id="tg_12a2d3a72958", version=None, request=None, db=db)
    _check_shape(run.nodes, run.node_configs)
    assert [n["position"] for n in run.nodes] == [{"x": 0, "y": 0}, {"x": 10, "y": 20}, {"x": 20, "y": 40}]
    assert run.node_configs["processor_telegram_6"]["bot_token"] == "••••••••"     # still masked

    live = await get_workflow(wf_id, execution_id=None, version=None, request=None, db=db)
    _check_shape(live.nodes, live.node_configs)
    assert live.node_configs["processor_chatbot_endpoint_2"] == BOT_CFG


# ── Workflow list: workflow_inputs as steps ───────────────────────────────

def test_list_workflow_inputs_are_steps_with_id_recipe_label_category():
    from types import SimpleNamespace
    from backend.app.workflows.router import _input_steps_of
    from backend.app.workflows.schemas import WorkflowListItemResponse as WorkflowListItem
    wf = SimpleNamespace(is_sub_workflow=True, nodes=[
        {"id": "start_anchor_1", "recipe_id": "workflow_start", "label": "Workflow Input 2 to sort",
         "category": "flow_control", "position": {"x": 1, "y": 2}},
        {"id": "start_anchor_2", "recipe_id": "workflow_start", "data": {"label": "From canvas"}},     # no category saved
        {"id": "old", "recipe_id": "start_anchor"},                                                   # old id, no label
        {"id": "sort_1", "recipe_id": "sort", "label": "Sort"},
        {"id": "end", "recipe_id": "workflow_end", "label": "Workflow Output"},
    ])
    steps = _input_steps_of(wf)
    assert steps[0] == {"id": "start_anchor_1", "recipe_id": "workflow_start",
                        "label": "Workflow Input 2 to sort", "category": "flow_control"}
    assert steps[1] == {"id": "start_anchor_2", "recipe_id": "workflow_start", "label": "From canvas",
                        "category": "sub_workflow"}
    assert steps[2]["id"] == "old" and steps[2]["label"] == "Workflow Inputs" and steps[2]["category"] == "sub_workflow"
    assert len(steps) == 3
    assert _input_steps_of(SimpleNamespace(is_sub_workflow=False, nodes=wf.nodes)) == []
    assert WorkflowListItem.model_fields["workflow_inputs"].annotation.__args__[0].__origin__ is dict

    named_wf = SimpleNamespace(
        is_sub_workflow=True,
        nodes=[{"id": "s1", "recipe_id": "workflow_start", "label": "Workflow Inputs"}],
        node_configs={"s1": {"input_name": "sales"}},
    )
    named_steps = _input_steps_of(named_wf)
    assert named_steps == [{"id": "s1", "recipe_id": "workflow_start",
                            "label": "sales", "category": "sub_workflow", "name": "sales"}]
