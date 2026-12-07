"""
Recommend AI v2, rollout step 1:
  1a. A dataset picked from Models re-fetches the model's current rows on every run (with the
      chosen dimensions and measures), falling back to the saved copy only when the model
      cannot be reached.
  1b. Every recipe has a pipeline role (source / step / destination / canvas), and the recipe
      list can be filtered by role for the AI builder's source picker.
"""
import asyncio
import json
import uuid

import pandas as pd
import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session

import backend.app.recipes  # noqa: F401  (registers recipes)
from backend.app.core.config import settings
from backend.app.core.exceptions import NotFoundException, ValidationException
from backend.app.datasets.models import Dataset
from backend.app.recipes.base.registry import recipe_registry
from backend.app.recipes.base.roles import EXPLICIT_ROLES
from backend.app.recipes.ingestion.csv_loader import CSVLoaderRecipe, _model_source_from_profile
from backend.app.tenant_data import service as svc
from backend.app.tenant_data.models import (
    DimensionAttributeV3, DimensionV3, EnvironmentV3, ModelDimensionV3, ModelMeasureV3, ModelV3)
from backend.app.tenant_data.schemas import IngestModelTableRequest
from backend.app.infrastructure.database.tenant_session import TenantMetaBase

TENANT, OTHER_TENANT = 7, 8


# ── A tenant model database (SQLite) with one sales model ──────────────────────────────
@pytest.fixture
def model_db(tmp_path, monkeypatch):
    url = f"sqlite:///{tmp_path / 'tenant_meta.db'}"
    monkeypatch.setattr(settings, "P_DATABASE_URL", url)
    monkeypatch.setattr(settings, "SOURCE_DATABASE_URL", url)
    svc._tenant_sync_engine_cache.clear()
    svc._source_engine_cache.clear()
    eng = create_engine(url)
    TenantMetaBase.metadata.create_all(eng)
    with Session(eng) as s:
        env = EnvironmentV3(id=1, tenant_id=TENANT, name="Prod")
        dim = DimensionV3(id=1, environment_id=1, tenant_id=TENANT, name="Region", key_column="region_id")
        dim.attributes = [DimensionAttributeV3(id=1, column_name="region_name")]   # SQLite: BigInteger ids are given
        prod = DimensionV3(id=2, environment_id=1, tenant_id=TENANT, name="Product", key_column="product_id")
        model = ModelV3(id=41, environment_id=1, tenant_id=TENANT, name="sales", fact_table_name="sales_fact")
        model.measures = [ModelMeasureV3(id=1, name="revenue", display_name="Revenue", source_column="revenue"),
                          ModelMeasureV3(id=2, name="qty", display_name="Quantity", source_column="quantity")]
        model.model_dimensions = [ModelDimensionV3(id=1, dimension=dim, join_key_fact_column="region_id"),
                                  ModelDimensionV3(id=2, dimension=prod, join_key_fact_column="product_id")]
        s.add_all([env, dim, prod, model])
        s.commit()
    with eng.begin() as c:
        c.execute(text("CREATE TABLE sales_fact (region_id INT, region_name TEXT, product_id INT, "
                       "revenue REAL, quantity INT, internal_note TEXT)"))
        c.execute(text("INSERT INTO sales_fact VALUES (1,'North',10,100.0,2,'x'), (2,'South',11,50.0,1,'y')"))
    yield eng
    svc._tenant_sync_engine_cache.clear()
    svc._source_engine_cache.clear()
    eng.dispose()


def _add_sale(eng):
    with eng.begin() as c:
        c.execute(text("INSERT INTO sales_fact VALUES (3,'East',10,75.0,3,'z')"))


# ── 1a. Fetching a model ───────────────────────────────────────────────────────────────
def test_fetch_model_pulls_declared_columns_only(model_db):
    df, meta = svc.TenantDataService.fetch_model_dataframe(TENANT, 1, 41)
    assert set(df.columns) == {"revenue", "quantity", "region_id", "region_name", "product_id"}
    assert len(df) == 2 and meta["table"] == "sales_fact"


def test_fetch_model_with_chosen_dimensions_and_measures(model_db):
    df, _ = svc.TenantDataService.fetch_model_dataframe(TENANT, 1, 41, dimensions=["Region"], measures=["Revenue"])
    assert list(df.columns) == ["revenue", "region_id", "region_name"]


def test_select_star_result_is_trimmed_to_the_chosen_columns(model_db, monkeypatch):
    # When the warehouse cannot list its columns, the query falls back to SELECT *; the extra
    # columns (here internal_note) must still be dropped when dimensions/measures were chosen.
    import sqlalchemy
    monkeypatch.setattr(sqlalchemy, "inspect", lambda eng: (_ for _ in ()).throw(RuntimeError("no catalog")))
    df, _ = svc.TenantDataService.fetch_model_dataframe(TENANT, 1, 41, measures=["revenue"], dimensions=["Region"])
    assert list(df.columns) == ["revenue", "region_id", "region_name"]


def test_unknown_dimension_or_measure_lists_valid_names(model_db):
    with pytest.raises(ValidationException, match=r"Unknown measure.*'revenue', 'qty'"):
        svc.TenantDataService.fetch_model_dataframe(TENANT, 1, 41, measures=["profit"])
    with pytest.raises(ValidationException, match=r"Unknown dimension.*Region"):
        svc.TenantDataService.fetch_model_dataframe(TENANT, 1, 41, dimensions=["Country"])


def test_fetch_model_is_scoped_to_the_tenant(model_db):
    with pytest.raises(NotFoundException):
        svc.TenantDataService.fetch_model_dataframe(OTHER_TENANT, 1, 41)
    with pytest.raises(NotFoundException):
        svc.TenantDataService.fetch_model_dataframe(TENANT, 1, 999)


# ── 1a. Data Ingestion re-fetches on every run ─────────────────────────────────────────
def test_data_ingestion_with_model_source_sees_new_rows_on_rerun(model_db):
    cfg = {"tenant_id": TENANT, "model_source": {"environment_id": 1, "model_id": 41, "measures": ["revenue"]}}
    first = CSVLoaderRecipe().execute({}, cfg)
    assert len(first["dataframe"]) == 2 and first["metrics"]["data_source"] == "model_live"
    _add_sale(model_db)
    second = CSVLoaderRecipe().execute({}, cfg)
    assert len(second["dataframe"]) == 3 and 75.0 in second["dataframe"]["revenue"].tolist()


def test_data_ingestion_model_source_needs_a_tenant(model_db):
    with pytest.raises(RuntimeError, match="no tenant"):
        CSVLoaderRecipe().execute({}, {"model_source": {"environment_id": 1, "model_id": 41}})


@pytest.fixture
def platform_db(tmp_path, monkeypatch):
    """A platform DB holding one dataset made from the model (as the Models tab saves it)."""
    url = f"sqlite:///{tmp_path / 'platform.db'}"
    monkeypatch.setattr(settings, "DATABASE_URL", url.replace("sqlite:", "sqlite+aiosqlite:"))
    eng = create_engine(url)
    Dataset.__table__.create(eng)
    snapshot = pd.DataFrame({"revenue": [1.0], "region_id": [9]})
    from backend.app.infrastructure.storage.storage_manager import storage_manager
    monkeypatch.setattr(storage_manager, "read_dataframe", lambda path, tenant=None: snapshot)

    def add(profile):
        ds_id = str(uuid.uuid4())
        with Session(eng) as s:
            s.add(Dataset(id=ds_id, tenant_id=TENANT, name="sales", file_name="sales.parquet", file_format="parquet",
                          file_size_bytes=10, storage_path=f"s3://ml-workflow/t{TENANT}/datasets/{ds_id}.parquet",
                          profile=profile))
            s.commit()
        return ds_id
    yield add, snapshot
    eng.dispose()


MODEL_PROFILE = {"source": {"type": "tenant_model_table", "tenant_id": TENANT, "environment_id": 1, "model_id": 41,
                            "model_name": "sales", "table": "sales_fact", "datasource_name": "sales_fact",
                            "model_source": {"environment_id": 1, "model_id": 41, "dimensions": ["Region"],
                                             "measures": ["revenue"], "datasource_name": None, "row_limit": None}}}


def test_dataset_from_models_tab_is_refreshed_without_any_new_setting(model_db, platform_db):
    add, _ = platform_db
    ds_id = add(MODEL_PROFILE)
    out = CSVLoaderRecipe().execute({}, {"dataset_id": ds_id, "tenant_id": TENANT})
    assert out["metrics"]["data_source"] == "model_live"
    assert list(out["dataframe"].columns) == ["revenue", "region_id", "region_name"] and len(out["dataframe"]) == 2
    _add_sale(model_db)
    assert len(CSVLoaderRecipe().execute({}, {"dataset_id": ds_id, "tenant_id": TENANT})["dataframe"]) == 3


def test_saved_copy_is_used_when_model_unreachable_or_refresh_off(model_db, platform_db):
    add, snapshot = platform_db
    broken = json.loads(json.dumps(MODEL_PROFILE))
    broken["source"]["model_source"]["model_id"] = 999
    out = CSVLoaderRecipe().execute({}, {"dataset_id": add(broken), "tenant_id": TENANT})
    assert out["dataframe"].equals(snapshot)
    assert out["metrics"]["data_source"] == "model_snapshot_fallback" and "unreachable" in out["metrics"]["fallback_reason"]
    off = CSVLoaderRecipe().execute({}, {"dataset_id": add(MODEL_PROFILE), "tenant_id": TENANT, "refresh_from_model": False})
    assert off["dataframe"].equals(snapshot) and "metrics" not in off


def test_plain_uploaded_dataset_is_untouched(model_db, platform_db):
    add, snapshot = platform_db
    out = CSVLoaderRecipe().execute({}, {"dataset_id": add({"row_count": 1}), "tenant_id": TENANT})
    assert out["dataframe"].equals(snapshot) and "metrics" not in out


def test_unreachable_model_without_saved_copy_fails_clearly(model_db):
    with pytest.raises(RuntimeError, match="Could not pull fresh data from model 999"):
        CSVLoaderRecipe().execute({}, {"tenant_id": TENANT, "model_source": {"environment_id": 1, "model_id": 999}})


def test_model_source_from_old_and_new_profiles():
    assert _model_source_from_profile(MODEL_PROFILE)["dimensions"] == ["Region"]
    old = {"source": {"type": "tenant_model_table", "environment_id": 1, "model_id": 41, "datasource_name": "sales_fact"}}
    got = _model_source_from_profile(json.dumps(old))
    assert got["model_id"] == 41 and got["dimensions"] == [] and got["datasource_name"] == "sales_fact"
    assert _model_source_from_profile({"source": {"type": "upload"}}) is None
    assert _model_source_from_profile(None) is None


def test_refresh_setting_is_shown_on_the_node():
    prop = CSVLoaderRecipe().get_schema()["properties"]["refresh_from_model"]
    assert prop["default"] is True and prop["input_type"] == "checkbox"


# ── 1a. The Models tab records what it pulled ──────────────────────────────────────────
def test_ingest_request_accepts_dimensions_and_measures():
    req = IngestModelTableRequest(dimensions=["Region"], measures=["revenue"], row_limit=1000)
    assert req.dimensions == ["Region"] and req.measures == ["revenue"]


def test_extract_model_table_saves_the_model_source(model_db, monkeypatch):
    class FakeDB:
        def add(self, obj): self.obj = obj
        async def commit(self): pass
        async def refresh(self, obj): pass

    async def scoped(tenant_db, tenant_id, environment_id, model_id):
        s = Session(model_db)
        from sqlalchemy import select
        from sqlalchemy.orm import selectinload
        return s.execute(select(ModelV3).options(
            selectinload(ModelV3.measures),
            selectinload(ModelV3.model_dimensions).selectinload(ModelDimensionV3.dimension)
            .selectinload(DimensionV3.attributes)).where(ModelV3.id == model_id)).scalar_one()

    monkeypatch.setattr(svc.TenantDataService, "_get_model_scoped", staticmethod(scoped))
    monkeypatch.setattr(svc.storage_manager, "save_dataframe", lambda df, path, tenant_id=None, file_format=None: f"s3://x/{path}")
    db = FakeDB()
    ds = asyncio.run(svc.TenantDataService.extract_model_table(db, None, TENANT, 1, 41, dimensions=["Region"],
                                                                 measures=["revenue"], row_limit=500))
    src = ds.profile["source"]["model_source"]
    assert src == {"environment_id": 1, "model_id": 41, "dimensions": ["Region"], "measures": ["revenue"],
                   "datasource_name": None, "row_limit": 500}
    assert ds.column_count == 3


# ── 1b. Roles ──────────────────────────────────────────────────────────────────────────
ALLOWED = {"source", "step", "destination", "canvas"}


def _real_metas(enabled_only=False):
    """Metadata of the platform's own recipes. Other test files register throw-away recipes in
    the shared registry; those are skipped so these tests do not depend on run order."""
    out = []
    for rid, recipe in recipe_registry._recipes.items():
        if type(recipe).__module__.startswith("backend.tests"):
            continue
        out.append(recipe_registry.get_metadata(rid))
    if not enabled_only:
        for meta in recipe_registry._planned().values():
            out.append(recipe_registry._planned_with_status(meta))
    return out


def _roles(rid):
    return recipe_registry.get_metadata(rid).roles


def test_every_recipe_has_valid_roles():
    for m in _real_metas():
        assert m.roles and set(m.roles) <= ALLOWED, (m.recipe_id, m.roles)


def test_known_roles():
    for rid in ("csv_loader", "manual_data_entry", "telegram_trigger", "cron_trigger", "webhook_trigger",
                "email_trigger_imap", "postgresql_connector", "s3_data_lake_connector", "kafka_consumer",
                "hubspot_connector", "news_api"):
        assert "source" in _roles(rid), rid
    for rid in ("gmail", "slack", "telegram", "export_writer", "notifications"):
        assert _roles(rid) == ["destination"], rid
    assert _roles("google_sheets") == ["source", "destination"]
    assert _roles("missing_value_imputer") == ["step"]
    assert _roles("multi_agent_orchestrator") == ["step"]
    assert _roles("canvas_note") == ["canvas"]
    assert "source" not in _roles("workflow_start")


def test_every_integration_has_an_explicit_role():
    # Integrations all accept an input table, so rules cannot tell readers from senders:
    # each one (including new ones) must be listed in EXPLICIT_ROLES.
    missing = [m.recipe_id for m in _real_metas(enabled_only=True)
               if m.category == "integrations" and m.recipe_id not in EXPLICIT_ROLES]
    assert missing == []


@pytest.mark.asyncio
async def test_recipe_list_can_be_filtered_by_role():
    from backend.app.core.security import TokenData, get_current_user
    from backend.app.core.tenant_context import set_current_tenant_id
    from backend.app.infrastructure.database.session import engine, init_db
    from backend.app.main import app

    async def user():
        set_current_tenant_id(1)
        return TokenData("u", 1, ["Tenant Admin"], ["*"])

    saved = app.dependency_overrides.get(get_current_user)
    app.dependency_overrides[get_current_user] = user
    # drop throw-away recipes other test files left in the shared registry
    stray = {rid: r for rid, r in recipe_registry._recipes.items() if type(r).__module__.startswith("backend.tests")}
    for rid in stray:
        recipe_registry._recipes.pop(rid)
    try:
        await engine.dispose()
        await init_db()
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
            resp = await c.get("/api/v1/recipes/?role=source")
        assert resp.status_code == 200, resp.text
        ids = {r["recipe_id"]: r for r in resp.json()}
        assert "csv_loader" in ids and "telegram_trigger" in ids and "google_sheets" in ids
        assert "gmail" not in ids and "export_writer" not in ids and "missing_value_imputer" not in ids
        assert all("source" in r["roles"] for r in ids.values())
    finally:
        recipe_registry._recipes.update(stray)
        if saved is not None:
            app.dependency_overrides[get_current_user] = saved
        else:
            app.dependency_overrides.pop(get_current_user, None)
