"""
Every recipe has a 'Description' text setting, and the recipe list / single-recipe responses
leave out parameters_schema (GET /recipes/{id}/schema still returns it for the settings form).
"""
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import backend.app.recipes  # noqa: F401  registers every recipe
from backend.app.core.security import TokenData, get_current_user
from backend.app.infrastructure.database.session import get_db
from backend.app.recipes import router as recipes_router_module
from backend.app.recipes.base.planned_recipes import PLANNED_RECIPES
from backend.app.recipes.base.registry import recipe_registry

OWN_DESCRIPTION = {          # recipes that already had their own 'description' setting keep it
    "workflow_start": "text", "workflow_end": "text", "canvas_group": "text",
    "version_snapshot": "textarea", "template_macro_library": "textarea",
}


def test_every_recipe_has_a_description_text_setting():
    for rid, recipe in recipe_registry._recipes.items():
        if rid.startswith("test_"):
            continue
        for schema in (recipe.get_schema(), recipe_registry.get_metadata(rid).parameters_schema):
            field = schema["properties"].get("description")
            assert field, f"{rid} has no description setting"
            if rid in OWN_DESCRIPTION:
                assert field["input_type"] == OWN_DESCRIPTION[rid], rid
            else:
                assert field["input_type"] == "text" and field["title"] == "Description", rid
                assert list(schema["properties"])[-1] == "description", rid     # last in the form
                sections = schema.get("sections") or []
                if sections:
                    assert field["section"] == sections[-1]["id"], rid


def test_planned_recipes_get_it_too_without_changing_the_shared_entry():
    for rid, meta in PLANNED_RECIPES.items():
        if recipe_registry.has(rid):
            continue
        schema = recipe_registry.get_metadata(rid).parameters_schema
        assert schema["properties"]["description"]["input_type"] == "text"
        assert "description" not in (meta.parameters_schema.get("properties") or {}) or \
            meta.parameters_schema["properties"]["description"].get("title") != "Description"
        break


def test_adding_it_twice_changes_nothing():
    from backend.app.recipes.base.recipe import BaseRecipe
    schema = recipe_registry.get_metadata("telegram").parameters_schema
    assert BaseRecipe.add_description_field(schema) == schema


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(recipes_router_module.router, prefix="/api/v1")

    async def _user():
        return TokenData("u1", 1, ["Tenant Admin"], ["*"])

    async def _db():
        class _NoDb:          # refresh_inactive keeps the last known state when the DB can't be read
            async def execute(self, *a, **k):
                raise RuntimeError("no database in this test")
        yield _NoDb()

    app.dependency_overrides[get_current_user] = _user
    app.dependency_overrides[get_db] = _db
    return TestClient(app)


def test_list_and_single_recipe_leave_out_parameters_schema(client):
    listed = client.get("/api/v1/recipes/")
    assert listed.status_code == 200, listed.text
    assert listed.json() and all("parameters_schema" not in r for r in listed.json())
    one = client.get("/api/v1/recipes/telegram")
    assert one.status_code == 200 and "parameters_schema" not in one.json()
    assert one.json()["recipe_id"] == "telegram"


def test_schema_endpoint_still_returns_the_form_with_description(client):
    resp = client.get("/api/v1/recipes/telegram/schema")
    assert resp.status_code == 200
    props = resp.json()["parameters_schema"]["properties"]
    assert props["description"]["input_type"] == "text" and "bot_token" in props
