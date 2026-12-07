"""
Opening a workflow that has never run: the history list gives it the placeholder run id
"unrun_<workflow id>", and the canvas loads GET /workflows/{id}?execution_id=unrun_<id>.
That used to return 404, so the canvas showed an empty pipeline.
"""
import uuid

import pytest
from httpx import ASGITransport, AsyncClient

from backend.app.core.security import TokenData, get_current_user
from backend.app.core.tenant_context import set_current_tenant_id
from backend.app.infrastructure.database.session import engine, init_db
from backend.app.main import app
from backend.app.workflows.router import _is_unrun_placeholder


async def _user():
    set_current_tenant_id(1)
    return TokenData("user-t1", 1, ["Tenant Admin", "Data Scientist", "ML Engineer"], ["*"])


@pytest.fixture(autouse=True)
def _as_tenant_1():
    saved = app.dependency_overrides.get(get_current_user)
    app.dependency_overrides[get_current_user] = _user
    yield
    if saved is not None:
        app.dependency_overrides[get_current_user] = saved
    else:
        app.dependency_overrides.pop(get_current_user, None)


NODES = [{"id": "n1", "recipe_id": "csv_loader"}, {"id": "n2", "recipe_id": "feature_scaler"},
         {"id": "n3", "recipe_id": "workflow_end"}]
EDGES = [{"source": "n1", "target": "n2"}, {"source": "n2", "target": "n3"}]


async def _fresh_db():
    await engine.dispose()  # pooled connections from earlier tests belong to a closed event loop
    await init_db()


def _client():
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://test")


async def _create(client, **extra):
    wf_id = f"wf_unrun_load_{uuid.uuid4().hex[:8]}"
    resp = await client.post("/api/v1/workflows/", json={
        "id": wf_id, "name": "Never Run Loop", "nodes": NODES, "edges": EDGES,
        "node_configs": {"n2": {"method": "standard"}}, **extra})
    assert resp.status_code == 201, resp.text
    return wf_id


def test_placeholder_detection():
    assert _is_unrun_placeholder("unrun") and _is_unrun_placeholder("unrun_abc")
    assert not _is_unrun_placeholder("3f2a-uuid") and not _is_unrun_placeholder("") and not _is_unrun_placeholder(None)


@pytest.mark.asyncio
async def test_open_never_run_workflow_with_placeholder_run_id():
    await _fresh_db()
    async with _client() as client:
        wf_id = await _create(client)
        hist = (await client.get(f"/api/v1/workflows/{wf_id}/history")).json()
        placeholder = hist[0]["id"]
        assert placeholder == f"unrun_{wf_id}"
        for query in (f"execution_id={placeholder}", f"executionId={placeholder}", "execution_id=unrun"):
            resp = await client.get(f"/api/v1/workflows/{wf_id}?{query}")
            assert resp.status_code == 200, (query, resp.text)
            body = resp.json()
            assert len(body["nodes"]) == 3 and len(body["edges"]) == 2, query
            assert body["node_configs"]["n2"] == {"method": "standard"}


@pytest.mark.asyncio
async def test_unknown_real_run_id_is_still_404():
    await _fresh_db()
    async with _client() as client:
        wf_id = await _create(client)
        resp = await client.get(f"/api/v1/workflows/{wf_id}?execution_id={uuid.uuid4()}")
        assert resp.status_code == 404
        assert (await client.get(f"/api/v1/workflows/{wf_id}")).status_code == 200


@pytest.mark.asyncio
async def test_unrun_history_detail_uses_saved_nodes():
    await _fresh_db()
    async with _client() as client:
        # A last-run record without a node list used to make the detail return 0 nodes.
        wf_id = await _create(client, last_execution={"status": "UNRUN"})
        detail = await client.get(f"/api/v1/workflows/{wf_id}/history/unrun_{wf_id}")
        assert detail.status_code == 200, detail.text
        body = detail.json()
        assert body["status"] == "UNRUN"
        assert len(body["snapshot_nodes"]) == 3 and len(body["snapshot_edges"]) == 2

        # An old last-run snapshot must not replace the nodes saved since.
        wf2 = await _create(client, last_execution={"status": "UNRUN",
                                                    "snapshot_nodes": [{"id": "old", "recipe_id": "csv_loader"}],
                                                    "snapshot_edges": []})
        body2 = (await client.get(f"/api/v1/workflows/{wf2}/history/unrun_{wf2}")).json()
        assert [n["id"] for n in body2["snapshot_nodes"]] == ["n1", "n2", "n3"]
