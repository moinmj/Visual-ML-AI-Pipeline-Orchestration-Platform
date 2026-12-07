import pandas as pd
from typing import Dict, Any, Optional
from backend.app.recipes.base.recipe import BaseRecipe


class CSVLoaderRecipe(BaseRecipe):
    recipe_id = "csv_loader"
    name = "Data Ingestion"
    version = "1.0.0"
    category = "ingestion"
    description = ("Loads data from storage into the pipeline. A table (CSV, Excel, JSON, Parquet) becomes a DataFrame; "
                   "an audio, image or video file becomes a one-row file-reference table for the nodes that read media.")
    input_types = []
    output_types = ["dataframe"]

    def get_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "dataset_id": {
                    "type": "string",
                    "title": "Dataset ID",
                    "input_type": "dataset_select",
                    "description": "ID of the dataset previously uploaded to the platform."
                },
                "delimiter": {
                    "type": "string",
                    "title": "Delimiter",
                    "default": ",",
                    "enum": [",", ";", "\t", "|"],
                    "input_type": "dropdown",
                    "description": "Character separating columns in the CSV file (e.g. comma ',', tab '\\t', or semicolon ';')."
                },
                "refresh_from_model": {
                    "type": "boolean",
                    "title": "Fresh Model Data on Every Run",
                    "input_type": "checkbox",
                    "default": True,
                    "description": "For a dataset picked from Models: pull the model's current rows each time the pipeline runs. Off: always use the copy made when the model was picked."
                }
            },
            "required": ["dataset_id"]
        }

    def execute(self, inputs: Dict[str, Any], config: Dict[str, Any], context: Optional[Any] = None) -> Dict[str, Any]:
        # 1. Check if DataFrame was already passed from an upstream node
        if "dataframe" in inputs and inputs["dataframe"] is not None:
            return {"dataframe": inputs["dataframe"]}

        # 2. Check if inline records were provided in config
        if "dataframe_records" in config and isinstance(config["dataframe_records"], list) and config["dataframe_records"]:
            return {"dataframe": pd.DataFrame(config["dataframe_records"])}
        if "dataframe" in config and isinstance(config["dataframe"], pd.DataFrame):
            return {"dataframe": config["dataframe"]}

        storage_path = config.get("storage_path") or config.get("file_path")
        dataset_id = config.get("dataset_id")
        refresh_model = bool(config.get("refresh_from_model", True))
        model_source = config.get("model_source") if isinstance(config.get("model_source"), dict) else None
        dataset_profile = None
        delimiter = config.get("delimiter", ",")

        # Tenant of the workflow run (injected by the executor). When present, only
        # that tenant's datasets/Ozone folder can be read.
        tenant_id = config.get("tenant_id")
        tenant_id = int(tenant_id) if tenant_id is not None else None
        dataset_tenant_id = None

        # Only Ozone paths are accepted; a local filesystem path in the node
        # config could otherwise read any file on the server.
        if storage_path and not str(storage_path).startswith("s3://"):
            raise RuntimeError(
                f"Only Ozone datasets (s3://...) can be loaded; got '{storage_path}'. "
                "Use a dataset_id or a path returned by the Datasets API."
            )

        # 3. Resolve dataset_id to storage_path (from the datasets table) if not directly provided
        if dataset_id and not storage_path:
            from backend.app.core.config import settings

            # Look up the dataset record in the platform database (SQLite or PostgreSQL)
            try:
                from sqlalchemy import create_engine, text
                from sqlalchemy.pool import NullPool
                sync_url = (
                    settings.DATABASE_URL
                    .replace("+aiosqlite", "")
                    .replace("+asyncpg", "")
                )
                if sync_url.startswith(("postgres://", "postgresql://")):
                    sync_url = "postgresql+psycopg2://" + sync_url.split("://", 1)[1]
                eng = create_engine(sync_url, poolclass=NullPool)
                try:
                    with eng.connect() as conn:
                        if tenant_id is not None:
                            row = conn.execute(
                                text("SELECT storage_path, tenant_id, profile FROM datasets WHERE id = :id AND tenant_id = :tid LIMIT 1"),
                                {"id": str(dataset_id), "tid": tenant_id},
                            ).fetchone()
                        else:
                            row = conn.execute(
                                text("SELECT storage_path, tenant_id, profile FROM datasets WHERE id = :id LIMIT 1"),
                                {"id": str(dataset_id)},
                            ).fetchone()
                        if row and row[0]:
                            storage_path = row[0]
                            dataset_tenant_id = row[1]
                            dataset_profile = row[2]
                finally:
                    eng.dispose()
            except Exception:
                pass

        # 4. A dataset picked from Models (or a model_source in the config): pull the model's
        #    current rows, so a rerun next week sees next week's data. The copy made when the
        #    model was picked is only a fallback when the model cannot be reached.
        if model_source is None:
            model_source = _model_source_from_profile(dataset_profile)
        if model_source and refresh_model:
            fetch_tenant = tenant_id if tenant_id is not None else dataset_tenant_id
            try:
                if fetch_tenant is None:
                    raise RuntimeError("no tenant for this run")
                from backend.app.tenant_data.client import fetch_model_data
                df, meta = fetch_model_data(
                    tenant_id=int(fetch_tenant),
                    environment_id=int(model_source["environment_id"]),
                    model_id=int(model_source["model_id"]),
                    dimensions=model_source.get("dimensions") or None,
                    measures=model_source.get("measures") or None,
                    datasource_name=model_source.get("datasource_name"),
                    row_limit=model_source.get("row_limit"),
                )
                return {"dataframe": df, "metrics": {
                    "data_source": "model_live", "model_id": int(model_source["model_id"]),
                    "table": meta.get("table"), "rows": int(len(df)),
                }}
            except Exception as e:
                if not storage_path:
                    raise RuntimeError(f"Could not pull fresh data from model {model_source.get('model_id')}: {e}")
                from backend.app.core.logging import logger
                logger.warning(f"Model {model_source.get('model_id')} unreachable ({e}); using the saved copy of dataset {dataset_id}.")
                fallback_reason = f"Model unreachable ({e}); used the copy saved when the model was picked."
        else:
            fallback_reason = None

        # 5. Load from storage_path
        if storage_path:
            try:
                from backend.app.infrastructure.storage.storage_manager import storage_manager
                read_tenant = tenant_id if tenant_id is not None else dataset_tenant_id
                from backend.app.recipes.ingestion.media_reference import is_media_path, load_media_reference
                if is_media_path(storage_path):
                    # unstructured file (audio / image / video): hand over a reference table instead of failing
                    df = load_media_reference(storage_path, read_tenant)
                else:
                    df = storage_manager.read_dataframe(storage_path, read_tenant)
            except Exception as e:
                raise RuntimeError(f"Could not load uploaded dataset '{dataset_id or storage_path}': {str(e)}")
        elif context and isinstance(context, dict) and "dataframe" in context and context["dataframe"] is not None:
            df = context["dataframe"]
        elif dataset_id:
            # If dataset_id was explicitly supplied but file could not be found, raise clear error instead of silent mock fallback
            raise RuntimeError(f"Dataset with ID '{dataset_id}' was not found in storage or database. Please ensure the file was uploaded successfully.")
        else:
            # Fallback to sample demo dataset only when NO dataset_id was requested
            import numpy as np
            np.random.seed(42)
            n = 300
            df = pd.DataFrame({
                "Age": np.random.randint(18, 70, size=n).astype(float),
                "Salary": np.random.normal(55000, 15000, size=n),
                "Experience": np.random.randint(1, 20, size=n),
                "Churn": np.random.choice([0, 1], size=n, p=[0.7, 0.3])
            })

        if model_source and refresh_model and fallback_reason:
            return {"dataframe": df, "metrics": {"data_source": "model_snapshot_fallback",
                                                 "fallback_reason": fallback_reason, "rows": int(len(df))}}
        return {"dataframe": df}


def _model_source_from_profile(profile: Any) -> Optional[Dict[str, Any]]:
    """The model a dataset was pulled from, read from the profile the Models tab saved with it
    (source.type == 'tenant_model_table'). Older datasets have no model_source block, so
    environment and model ids are taken from the source itself (all dimensions and measures)."""
    if isinstance(profile, str):
        try:
            import json
            profile = json.loads(profile)
        except Exception:
            return None
    if not isinstance(profile, dict):
        return None
    src = profile.get("source")
    if not isinstance(src, dict) or src.get("type") != "tenant_model_table":
        return None
    ms = src.get("model_source") if isinstance(src.get("model_source"), dict) else {}
    env_id = ms.get("environment_id", src.get("environment_id"))
    model_id = ms.get("model_id", src.get("model_id"))
    if env_id is None or model_id is None:
        return None
    return {
        "environment_id": env_id,
        "model_id": model_id,
        "dimensions": ms.get("dimensions") or [],
        "measures": ms.get("measures") or [],
        "datasource_name": ms.get("datasource_name", src.get("datasource_name")),
        "row_limit": ms.get("row_limit"),
    }