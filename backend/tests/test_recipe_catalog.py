"""
The 'recipes' table: filled from the code at startup, and its is_active column hides a recipe
from the recipe list without a code change. Runs on a throwaway in-memory SQLite database.
"""
import asyncio

import pytest
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

import backend.app.recipes  # noqa: F401  registers every recipe
from backend.app.recipes.base.registry import recipe_registry
from backend.app.recipes.catalog import refresh_inactive, set_recipe_active, sync_recipe_catalog
from backend.app.recipes.models import Recipe


@pytest.fixture
def session_factory():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")

    async def _create():
        async with engine.begin() as conn:
            await conn.run_sync(Recipe.__table__.create)
    asyncio.run(_create())
    yield async_sessionmaker(engine, expire_on_commit=False)
    recipe_registry.set_inactive(set())          # don't leak table state into other tests
    recipe_registry.set_table_catalog({}, {})
    asyncio.run(engine.dispose())


def _run(factory, fn):
    async def _go():
        async with factory() as db:
            return await fn(db)
    return asyncio.run(_go())


def test_sync_adds_every_recipe_once(session_factory):
    in_code = recipe_registry.list_all(include_inactive=True)
    first = _run(session_factory, sync_recipe_catalog)
    assert first["added"] == len(in_code) and first["not_in_code"] == []
    second = _run(session_factory, sync_recipe_catalog)
    assert second["added"] == 0 and second["updated"] == 0

    async def _rows(db):
        return (await db.execute(select(Recipe))).scalars().all()
    rows = {r.recipe_id: r for r in _run(session_factory, _rows)}
    assert rows["add_workflow"].name == "Add Workflow" and rows["add_workflow"].is_active
    assert rows["add_workflow"].is_implemented


def test_hidden_recipe_leaves_the_list_but_still_runs(session_factory):
    _run(session_factory, sync_recipe_catalog)
    row = _run(session_factory, lambda db: set_recipe_active(db, "web_scraper", False, user_id="95"))
    assert row.is_active is False and row.updated_by == "95"

    listed = {m.recipe_id for m in recipe_registry.list_all()}
    assert "web_scraper" not in listed
    assert "web_scraper" in {m.recipe_id for m in recipe_registry.list_all(include_inactive=True)}
    assert recipe_registry.get_metadata("web_scraper").is_active is False   # existing workflows can still show it
    assert recipe_registry.get("web_scraper") is not None                   # and still run it

    _run(session_factory, lambda db: set_recipe_active(db, "web_scraper", True))
    assert "web_scraper" in {m.recipe_id for m in recipe_registry.list_all()}


def test_change_made_directly_in_the_table_is_picked_up(session_factory):
    _run(session_factory, sync_recipe_catalog)

    async def _hide(db):
        await db.execute(update(Recipe).where(Recipe.recipe_id == "csv_loader").values(is_active=False))
        await db.commit()
    _run(session_factory, _hide)
    assert "csv_loader" in {m.recipe_id for m in recipe_registry.list_all()}   # not read yet
    _run(session_factory, refresh_inactive)                                   # what GET /recipes does
    assert "csv_loader" not in {m.recipe_id for m in recipe_registry.list_all()}


def test_restart_keeps_hidden_recipes_hidden(session_factory):
    _run(session_factory, sync_recipe_catalog)
    _run(session_factory, lambda db: set_recipe_active(db, "web_scraper", False))
    _run(session_factory, sync_recipe_catalog)             # next startup
    recipe_registry.set_inactive(set())
    assert "web_scraper" in _run(session_factory, refresh_inactive)


def test_unknown_recipe_returns_none(session_factory):
    _run(session_factory, sync_recipe_catalog)
    assert _run(session_factory, lambda db: set_recipe_active(db, "no_such_recipe", False)) is None


def test_planned_recipe_can_be_hidden_without_changing_the_shared_entry(session_factory):
    planned = [m for m in recipe_registry.list_all(include_inactive=True) if not m.enabled]
    if not planned:
        pytest.skip("no planned recipes in this build")
    rid = planned[0].recipe_id
    _run(session_factory, sync_recipe_catalog)
    _run(session_factory, lambda db: set_recipe_active(db, rid, False))
    assert rid not in {m.recipe_id for m in recipe_registry.list_all()}
    assert PLANNED_RECIPES[rid].is_active is True


def _add_row(factory, **fields):
    async def _go(db):
        db.add(Recipe(**{"is_active": True, "is_implemented": True, "category": "ingestion", **fields}))
        await db.commit()
    _run(factory, _go)


def test_row_only_in_the_table_is_listed_as_coming_soon(session_factory):
    _run(session_factory, sync_recipe_catalog)
    _add_row(session_factory, recipe_id="sap_connector", name="SAP", connector_id=42, description="SAP ERP")
    _run(session_factory, refresh_inactive)

    listed = {m.recipe_id: m for m in recipe_registry.list_all()}
    sap = listed["sap_connector"]
    assert sap.enabled is False                       # no code: coming soon, even though is_implemented is true
    assert sap.name == "SAP" and sap.connector_id == 42 and sap.outputs[0].type == "dataframe"
    with pytest.raises(Exception, match="not available yet"):
        recipe_registry.get("sap_connector")          # cannot run
    again = _run(session_factory, sync_recipe_catalog)
    assert again["added"] == 0 and "sap_connector" in again["not_in_code"]   # sync leaves it alone


def test_hidden_table_only_row_is_not_listed(session_factory):
    _run(session_factory, sync_recipe_catalog)
    _add_row(session_factory, recipe_id="oracle_connector", name="Oracle", is_active=False)
    _run(session_factory, refresh_inactive)
    assert "oracle_connector" not in {m.recipe_id for m in recipe_registry.list_all()}


def test_code_recipes_carry_their_connector_id(session_factory):
    _run(session_factory, sync_recipe_catalog)

    async def _map(db):
        await db.execute(update(Recipe).where(Recipe.recipe_id == "csv_loader").values(connector_id=7))
        await db.commit()
    _run(session_factory, _map)
    _run(session_factory, refresh_inactive)
    assert recipe_registry.get_metadata("csv_loader").connector_id == 7
    assert recipe_registry.get_metadata("csv_loader").enabled is True


def test_list_endpoint_returns_only_implemented_and_active_recipes(session_factory):
    from backend.app.recipes.router import get_recipe_categories, list_recipes
    _run(session_factory, sync_recipe_catalog)

    async def _table_rows(db):
        db.add(Recipe(recipe_id="table_only_connector", name="Imported", category="ingestion",
                      is_implemented=False, is_active=True, connector_id=7))
        await db.execute(update(Recipe).where(Recipe.recipe_id == "web_scraper").values(is_active=False))
        await db.commit()
    _run(session_factory, _table_rows)

    def _list(**kw):
        params = {"category": None, "enabled": None, "include_coming_soon": False, "include_inactive": False}
        params.update(kw)
        return _run(session_factory, lambda db: list_recipes(db=db, **params))

    default = _list()
    ids = {m.recipe_id for m in default}
    assert default and all(m.enabled and m.is_active for m in default)
    assert "table_only_connector" not in ids                     # not implemented
    assert "web_scraper" not in ids                              # inactive in the table
    not_implemented = {m.recipe_id for m in recipe_registry.list_all(enabled=False, include_inactive=True)}
    assert not_implemented and not ids & not_implemented          # planned in code or table-only
    assert "add_workflow" in ids

    with_soon = {m.recipe_id for m in _list(include_coming_soon=True)}
    assert "table_only_connector" in with_soon and "web_scraper" not in with_soon

    categories = _run(session_factory, lambda db: get_recipe_categories(db=db))
    assert set(categories) == {m.category for m in default}
