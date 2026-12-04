from sqlalchemy.ext.asyncio import AsyncSession
from backend.app.infrastructure.database.session import get_db
from backend.app.credentials.service import CredentialService
import json
import os
from fastapi import APIRouter, Depends, HTTPException, Query, status
from backend.app.core.security import TokenData, get_current_user, require_role
from typing import Annotated, List, Optional, Dict, Any
from pydantic import BaseModel, Field
from backend.app.recipes.base.recipe import RecipeMetadata
from backend.app.recipes.base.registry import recipe_registry
import backend.app.recipes  # Trigger registration

# Requires a valid Bearer token (no tenant data here, but no anonymous access either).
router = APIRouter(prefix="/recipes", tags=["Recipes & Components"], dependencies=[Depends(get_current_user)])

CurrentUser = Annotated[TokenData, Depends(get_current_user)]


@router.get("/", response_model=List[RecipeMetadata], response_model_exclude={"__all__": {"parameters_schema"}})
async def list_recipes(
    category: Optional[str] = Query(None, description="Filter by category"),
    enabled: Optional[bool] = Query(None, description="Only with include_coming_soon=true: true = only usable recipes, false = only upcoming ones"),
    include_coming_soon: bool = Query(False, description="true = also list recipes not implemented yet (enabled: false)"),
    include_inactive: bool = Query(False, description="true = also list recipes hidden in the workflow_recipes table (for admins)"),
    role: Optional[str] = Query(None, description="Only recipes with this pipeline role: source, step, destination or canvas (e.g. role=source for a source picker)"),
    db: AsyncSession = Depends(get_db),
):
    """
    The recipes users can use: implemented in code and active in the 'workflow_recipes' table.
    Recipes not implemented yet (planned in code, or rows that exist only in the table) and
    recipes hidden in the table (is_active = false) are left out by default.
    """
    from backend.app.recipes.catalog import refresh_inactive
    await refresh_inactive(db)   # a change made directly in the table shows on the next request
    if not include_coming_soon:
        enabled = True
    metas = recipe_registry.list_all(category=category, enabled=enabled, include_inactive=include_inactive)
    if role:
        metas = [m for m in metas if role.strip().lower() in m.roles]
    return metas


@router.get("/categories", response_model=List[str])
async def get_recipe_categories(db: AsyncSession = Depends(get_db)):
    """
    Get all unique categories of (visible) recipes.
    """
    from backend.app.recipes.catalog import refresh_inactive
    await refresh_inactive(db)
    return recipe_registry.get_categories()


class RecipeStatusUpdate(BaseModel):
    is_active: bool = Field(..., description="false = hide the recipe from the recipe list for everyone; true = show it again")


@router.patch(
    "/{recipe_id}/status",
    dependencies=[Depends(require_role("Tenant Admin"))],
)
async def update_recipe_status(
    recipe_id: str,
    body: RecipeStatusUpdate,
    user: CurrentUser,
    db: AsyncSession = Depends(get_db),
):
    """
    **Show or hide a recipe** (stored in the 'workflow_recipes' table, applies to all tenants).

    A hidden recipe is left out of the recipe list, so nobody can add it to a workflow.
    Workflows that already use it keep running. No code change or redeploy is needed.
    """
    from backend.app.recipes.catalog import set_recipe_active
    row = await set_recipe_active(db, recipe_id, body.is_active, user_id=getattr(user, "sub", None))
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                            detail=f"Recipe '{recipe_id}' is not in the workflow_recipes table.")
    return {
        "recipe_id": row.recipe_id,
        "name": row.name,
        "is_active": row.is_active,
        "updated_by": row.updated_by,
        "updated_at": row.updated_at,
        "message": f"Recipe '{row.name}' is now {'shown' if row.is_active else 'hidden'} in the recipe list.",
    }


@router.get("/{recipe_id}", response_model=RecipeMetadata, response_model_exclude={"parameters_schema"})
async def get_recipe(recipe_id: str):
    """
    Get recipe metadata by ID (works for enabled and planned recipes).
    """
    return recipe_registry.get_metadata(recipe_id)


@router.get("/{recipe_id}/schema", response_model=Dict[str, Any])
async def get_recipe_schema(recipe_id: str):
    """
    Retrieve JSON Schema for dynamic form rendering on the frontend.
    """
    meta = recipe_registry.get_metadata(recipe_id)
    return {
        "recipe_id": meta.recipe_id,
        "name": meta.name,
        "media_type": meta.media_type,
        "parameters_schema": meta.parameters_schema,
        "enabled": meta.enabled,
        "is_active": meta.is_active,
        "icon": meta.icon,
        "icon_url": meta.icon_url,
    }


@router.get("/{recipe_id}/icon")
async def get_recipe_icon(recipe_id: str):
    """
    Directly stream the official SVG icon for a recipe.
    """
    from fastapi.responses import FileResponse
    from backend.app.main import ROOT_DIR
    meta = recipe_registry.get_metadata(recipe_id)
    if meta.icon_url and meta.icon_url.startswith("/static/"):
        rel_path = meta.icon_url.replace("/static/", "", 1).strip("/")
        full_path = os.path.normpath(os.path.join(ROOT_DIR, "backend", "app", "static", *rel_path.split("/")))
        if os.path.exists(full_path):
            return FileResponse(full_path, media_type="image/svg+xml")

    default_path = os.path.normpath(os.path.join(ROOT_DIR, "backend", "app", "static", "icons", "recipes", "default.svg"))
    if os.path.exists(default_path):
        return FileResponse(default_path, media_type="image/svg+xml")
    raise HTTPException(status_code=404, detail="Icon not found")


# ---------------------------------------------------------------------------
# Recipe Run endpoint
# ---------------------------------------------------------------------------

class RecipeRunRequest(BaseModel):
    config: Dict[str, Any] = Field(
        ...,
        description=(
            "Recipe configuration matching the recipe's JSON schema. "
            "Example for **object_detection** (images from your unstructured files): "
            '{"image_files": ["unstructured/commute.jpg"], "model": "yolov8n.pt", '
            '"confidence_threshold": 0.25, "save_annotated_images": true}'
        ),
        examples=[{
            "image_files": ["unstructured/commute.jpg"],
            "model": "yolov8n.pt",
            "confidence_threshold": 0.25,
            "save_annotated_images": True,
        }],
    )
    inputs: Dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Optional pre-loaded inputs for the recipe (e.g. a serialised dataframe). "
            "For object_detection with image_files, leave this empty: the images are "
            "read from your Ozone folder using the paths in config."
        ),
    )


class RecipeRunResponse(BaseModel):
    recipe_id: str
    status: str = "success"
    metrics: Optional[Dict[str, Any]] = None
    output_summary: Optional[Dict[str, Any]] = None
    preview_items: Optional[List[Dict[str, Any]]] = Field(
        None, description="Optional previews, only if the recipe provides them."
    )
    rows: Optional[List[Dict[str, Any]]] = Field(
        None,
        description="Output rows (dataframe serialised as list of dicts). Up to 500 rows shown.",
    )
    columns: Optional[List[str]] = None
    total_rows: Optional[int] = None
    errors: Optional[List[str]] = None
    saved_credential_id: Optional[str] = None
    saved_credential_name: Optional[str] = None


def _plain(obj: Any) -> Any:
    """Turns NumPy numbers, timestamps etc. into plain JSON types so the response can always be serialised."""
    if obj is None:
        return None
    return json.loads(json.dumps(obj, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


@router.post(
    "/{recipe_id}/run",
    response_model=RecipeRunResponse,
    status_code=status.HTTP_200_OK,
)
async def run_recipe(
    recipe_id: str,
    body: RecipeRunRequest,
    user: CurrentUser,
    db: AsyncSession = Depends(get_db),
):
    """
    **Run a single recipe and get its result back immediately.**

    A quick way to test one recipe on its own. For real pipelines (several
    steps, connected tables), use the workflow engine instead.

    - `config`: the recipe's settings, as described by `GET /recipes/{recipe_id}/schema`.
    - `inputs`: optional pre-loaded inputs. Recipes that need an upstream table
      won't work here, because the request body is not converted into a DataFrame.
    - The response has `metrics`, plus `rows`, `columns` and `total_rows` when the
      recipe returns a table (the first 500 rows).
    - Your `tenant_id` is added from your login token, so the recipe can only
      read and write your own Ozone folder.

    ### Example: Object Detection on uploaded images

    **Step 1 - Upload an image** with `POST /datasets/upload`, `data_type=unstructured`
    (note the `path` in the response, e.g. `unstructured/commute.jpg`).

    **Step 2 - Run detection** with `recipe_id = object_detection`:
    ```json
    {
      "config": {
        "image_files": ["unstructured/commute.jpg"],
        "model": "yolov8n.pt",
        "confidence_threshold": 0.25,
        "save_annotated_images": true
      },
      "inputs": {}
    }
    ```

    Annotated images (if requested) are saved in your Ozone folder under
    `outputs/object_detection/<model>_<time>/`, one new folder per run.

    ### Example: load a dataset
    `recipe_id = csv_loader`, with `{"config": {"dataset_id": "<uuid>"}, "inputs": {}}`
    """
    from starlette.concurrency import run_in_threadpool

    recipe = recipe_registry.get(recipe_id)

    # Inject tenant context - recipes need it to scope Ozone reads/writes.
    # It is added AFTER the body config, so a caller cannot override it.
    config = {**body.config, "tenant_id": user.tenant_id}

    # Resolve stored credential if credential_id is supplied
    run_cred_id = str(config.get("credential_id", "")).strip()
    if run_cred_id:
        try:
            stored_data = await CredentialService.get_credential_data(db=db, credential_id=run_cred_id, tenant_id=user.tenant_id)
            if stored_data and isinstance(stored_data, dict):
                for ck, cv in stored_data.items():
                    if ck in ("save_credential", "credential_name", "credential_id"):
                        continue
                    if ck not in config or not config[ck]:
                        config[ck] = cv
                config["save_credential"] = False
        except Exception as cred_err:
            logger.warning(f"Failed to resolve credential '{run_cred_id}' in run_recipe: {cred_err}")

    # Validate config before executing
    errors = recipe.validate_config(config)
    if errors:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={"message": "Recipe configuration is invalid.", "errors": errors},
        )

    try:
        result = await run_in_threadpool(recipe.execute, body.inputs, config)
    except PermissionError as e:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(e))
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={"message": "Recipe execution failed.", "error": str(e)},
        )
    except RuntimeError as e:
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail={"message": "Recipe dependency missing.", "error": str(e)},
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"message": "Recipe execution error.", "error": str(e)},
        )

    # Serialise the output dataframe (if any) to plain JSON rows.
    df = result.get("dataframe")
    rows: Optional[List[Dict[str, Any]]] = None
    columns: Optional[List[str]] = None
    total_rows: Optional[int] = None
    if df is not None:
        total_rows = len(df)
        columns = [str(c) for c in df.columns]
        # to_json handles NumPy ints/bools, NaN (-> null) and timestamps
        rows = json.loads(df.head(500).to_json(orient="records", double_precision=15))

    metrics = _plain(result.get("metrics") or result.get("output_summary"))
    output_summary = _plain(result.get("output_summary"))
    preview_items = (metrics or {}).get("preview_items") if metrics else None

    saved_cred_id = None
    saved_cred_name = None
    is_using_existing_cred = (
        str(config.get("connection_mode", "")).strip().lower() == "credential"
        or bool(run_cred_id)
        or bool(str(config.get("credential_id", "")).strip())
    )
    if bool(config.get("save_credential", False)) and not is_using_existing_cred:
        try:
            provider = recipe_id.replace("_connector", "").lower()
            default_name = str(config.get("credential_name") or f"{recipe.name} ({config.get('host', config.get('database', 'Connection'))})").strip()
            safe_meta = {
                k: config[k]
                for k in ("host", "port", "database", "username", "account", "warehouse", "ssl_mode", "bucket", "project_id", "email")
                if k in config and config[k]
            }
            cred_payload = {
                k: v for k, v in config.items()
                if k not in ("save_credential", "credential_name", "credential_id", "tenant_id", "dry_run", "sample_size") and v is not None and v != ""
            }
            cred = await CredentialService.create_credential(
                db=db,
                provider=provider,
                name=default_name,
                data=cred_payload,
                tenant_id=user.tenant_id,
                user_id=getattr(user, 'user_id', getattr(user, 'sub', None)),
                metadata_info=safe_meta,
                auth_type="database" if "database" in getattr(recipe, "subgroup", "").lower() else "basic",
            )
            saved_cred_id = cred.id
            saved_cred_name = cred.name
            if isinstance(output_summary, dict):
                output_summary["saved_credential_id"] = saved_cred_id
                output_summary["saved_credential_name"] = saved_cred_name
        except Exception as save_err:
            logger.warning(f"Failed to auto-save credential in run_recipe: {save_err}")

    return RecipeRunResponse(
        recipe_id=recipe_id,
        status="success",
        metrics=metrics,
        output_summary=output_summary,
        preview_items=preview_items,
        rows=rows,
        columns=columns,
        total_rows=total_rows,
        saved_credential_id=saved_cred_id,
        saved_credential_name=saved_cred_name,
    )


# ---------------------------------------------------------------------------
# Recipe Dynamic Inspection endpoint (Databases, Schemas, Tables, Columns)
# ---------------------------------------------------------------------------

class RecipeInspectRequest(BaseModel):
    action: str = Field(
        default="test_connection",
        description="Inspection action: 'test_connection', 'databases', 'schemas', 'tables', 'columns'",
        examples=["schemas"],
    )
    config: Dict[str, Any] = Field(
        default_factory=dict,
        description="Connection and connector configuration (e.g. host, port, database, username, password, connection_string, credential_id)",
    )
    database_name: Optional[str] = Field(None, description="Target database name for 'databases', 'schemas', 'tables', or 'columns'")
    schema_name: Optional[str] = Field(None, description="Schema name for 'tables' or 'columns' action")
    table_name: Optional[str] = Field(None, description="Table name for 'columns' action")
    custom_query: Optional[str] = Field(None, description="Optional custom query for test query execution")
    save_credential: Optional[bool] = Field(False, description="If true and connection succeeds, automatically stores as a saved credential for this tenant")
    credential_name: Optional[str] = Field(None, description="User-friendly name if save_credential is true")


class RecipeInspectResponse(BaseModel):
    recipe_id: str
    action: str
    success: bool
    data: Dict[str, Any] = Field(default_factory=dict)
    message: Optional[str] = None
    error: Optional[str] = None
    saved_credential_id: Optional[str] = None
    saved_credential_name: Optional[str] = None


@router.post(
    "/{recipe_id}/inspect",
    response_model=RecipeInspectResponse,
    status_code=status.HTTP_200_OK,
)
async def inspect_recipe(
    recipe_id: str,
    body: RecipeInspectRequest,
    user: CurrentUser,
    db: AsyncSession = Depends(get_db),
):
    """
    **Inspect an external database or service connected to a recipe.**

    Enables real-time dynamic UI exploration across all database & warehouse connectors:
    - `action = "test_connection"`: Verifies database credentials and connectivity.
    - `action = "databases"`: Discovers all databases available on the host.
    - `action = "schemas"`: Discovers all database schemas (e.g. 'public', 'analytics').
    - `action = "tables"`: Discovers all tables and views within a schema.
    - `action = "columns"`: Discovers column names, types, and nullability for a table.
    - `save_credential = true`: Automatically stores validated connection credentials for the tenant.
    """
    from starlette.concurrency import run_in_threadpool

    recipe = recipe_registry.get(recipe_id)
    if not hasattr(recipe, "inspect"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Recipe '{recipe_id}' does not support dynamic inspection.",
        )

    from backend.app.core.crypto import decrypt_node_config_secrets
    config = decrypt_node_config_secrets(dict(body.config or {}))
    config["tenant_id"] = user.tenant_id

    # Resolve stored credential if credential_id is supplied
    cred_id = str(config.get("credential_id", "")).strip() or str(getattr(body, "credential_id", "") or "").strip()
    if cred_id:
        try:
            stored_data = await CredentialService.get_credential_data(db=db, credential_id=cred_id, tenant_id=user.tenant_id)
            if stored_data and isinstance(stored_data, dict):
                for ck, cv in stored_data.items():
                    if ck in ("save_credential", "credential_name", "credential_id"):
                        continue
                    if ck not in config or not config[ck]:
                        config[ck] = cv
                config["save_credential"] = False
        except Exception as cred_err:
            logger.warning(f"Failed to resolve credential '{cred_id}': {cred_err}")

    if body.database_name and not config.get("database"):
        config["database"] = body.database_name
    if body.custom_query and not config.get("query"):
        config["query"] = body.custom_query

    res = await run_in_threadpool(
        recipe.inspect,
        action=body.action,
        config=config,
        schema_name=body.schema_name,
        table_name=body.table_name,
    )

    saved_cred_id = None
    saved_cred_name = None
    is_using_existing_cred = (
        str(config.get("connection_mode", "")).strip().lower() == "credential"
        or bool(cred_id)
        or bool(getattr(body, "credential_id", None))
    )
    if (body.save_credential or config.get("save_credential")) and res.get("success", False) and not is_using_existing_cred:
        try:
            provider = recipe_id.replace("_connector", "").lower()
            default_name = (
                body.credential_name
                or config.get("credential_name")
                or f"{recipe.name} ({config.get('host', config.get('database', 'Connection'))})"
            )
            safe_meta = {
                k: config[k]
                for k in ("host", "port", "database", "username", "account", "warehouse", "ssl_mode")
                if k in config and config[k]
            }
            cred_payload = {
                k: v for k, v in config.items()
                if k not in ("save_credential", "credential_name", "credential_id", "tenant_id", "dry_run", "sample_size") and v is not None and v != ""
            }
            cred = await CredentialService.create_credential(
                db=db,
                provider=provider,
                name=default_name,
                data=cred_payload,
                tenant_id=user.tenant_id,
                user_id=getattr(user, 'user_id', getattr(user, 'sub', None)),
                metadata_info=safe_meta,
                auth_type="database",
            )
            saved_cred_id = cred.id
            saved_cred_name = cred.name
            res["saved_credential_id"] = cred.id
            res["saved_credential_name"] = cred.name
        except Exception as save_err:
            logger.warning(f"Failed to auto-save credential in inspect: {save_err}")

    return RecipeInspectResponse(
        recipe_id=recipe_id,
        action=body.action,
        success=res.get("success", True),
        data=res,
        message=res.get("message"),
        error=res.get("error"),
        saved_credential_id=saved_cred_id,
        saved_credential_name=saved_cred_name,
    )

