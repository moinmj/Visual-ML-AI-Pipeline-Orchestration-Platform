"""
Keeps the 'workflow_recipes' table and the code's recipe registry in step.

- sync_recipe_catalog: at startup, adds a row for every recipe in the code (implemented and
  planned) and refreshes name/category/description. It never changes is_active, so a recipe
  someone hid stays hidden after a restart or a deploy.
- refresh_inactive: reads the table into the registry: which recipes are hidden (is_active = false),
  each recipe's connector_id, and rows that exist only in the table (added by an admin, no code
  yet), which are listed as "coming soon". Called at startup and on every recipe-list request, so
  a change made directly in the table shows on the next request.
- set_recipe_active: the API's switch.
"""
from typing import Dict, Optional, Set

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.core.logging import logger
from backend.app.recipes.base.recipe import RecipeMetadata
from backend.app.recipes.base.registry import recipe_registry
from backend.app.recipes.models import Recipe


def _catalog_fields(meta) -> dict:
    return {
        "name": meta.name,
        "category": meta.category,
        "group_name": meta.group,
        "subgroup": meta.subgroup,
        "description": meta.description,
        "version": meta.version,
        "is_implemented": bool(meta.enabled),
    }


async def sync_recipe_catalog(db: AsyncSession) -> dict:
    """Adds missing recipes and refreshes their details from the code. Returns counts."""
    metas = recipe_registry.code_metadata()   # only what the code defines, never the table-only rows
    existing = {r.recipe_id: r for r in (await db.execute(select(Recipe))).scalars().all()}
    added = updated = 0
    for meta in metas:
        fields = _catalog_fields(meta)
        row = existing.get(meta.recipe_id)
        if row is None:
            db.add(Recipe(recipe_id=meta.recipe_id, is_active=True, **fields))
            added += 1
        elif any(getattr(row, k) != v for k, v in fields.items()):
            for k, v in fields.items():
                setattr(row, k, v)
            updated += 1
    await db.commit()
    in_code = {m.recipe_id for m in metas}
    orphans = sorted(set(existing) - in_code)   # rows with no code (added in the table): kept, listed as coming soon
    logger.info(f"Recipe catalog synced: {added} added, {updated} updated, {len(metas)} in code"
                + (f", {len(orphans)} rows no longer in code" if orphans else ""))
    return {"added": added, "updated": updated, "in_code": len(metas), "not_in_code": orphans}


def _coming_soon(row: Recipe) -> RecipeMetadata:
    """A table-only row as a "coming soon" recipe, in the same shape as the planned ones in code."""
    from backend.app.recipes.base.icons import resolve_recipe_icon
    from backend.app.recipes.base.planned_recipes import _PORTS
    category = row.category or "ingestion"
    inputs, outputs = _PORTS["source" if category.lower() == "ingestion" else "transform"]
    icon, icon_url = resolve_recipe_icon(recipe_id=row.recipe_id, category=category)
    return RecipeMetadata(
        recipe_id=row.recipe_id,
        name=row.name or row.recipe_id,
        version=row.version or "0.0.0",
        category=category,
        group=row.group_name,
        subgroup=row.subgroup,
        description=row.description or "",
        input_types=[p.type for p in inputs],
        output_types=[p.type for p in outputs],
        inputs=[p.model_copy() for p in inputs],
        outputs=[p.model_copy() for p in outputs],
        parameters_schema={"type": "object", "properties": {}},
        enabled=False,              # no code to run it, whatever is_implemented says
        icon=icon,
        icon_url=icon_url,
    )


async def refresh_inactive(db: AsyncSession) -> Set[str]:
    """
    Loads the table into the registry: hidden recipes, connector ids and table-only ("coming soon")
    recipes. Returns the hidden recipe ids. On a database error the last known state is kept.
    """
    try:
        rows = (await db.execute(select(Recipe))).scalars().all()
    except Exception as e:
        logger.warning(f"Could not read the workflow_recipes table; keeping the last known list: {e}")
        return recipe_registry.inactive_ids()
    inactive = {r.recipe_id for r in rows if not r.is_active}
    connector_ids: Dict[str, int] = {r.recipe_id: int(r.connector_id) for r in rows if r.connector_id is not None}
    in_code = {m.recipe_id for m in recipe_registry.code_metadata()}
    table_only = {r.recipe_id: _coming_soon(r) for r in rows if r.recipe_id not in in_code}
    recipe_registry.set_inactive(inactive)
    recipe_registry.set_table_catalog(connector_ids, table_only)
    return inactive


async def set_recipe_active(db: AsyncSession, recipe_id: str, is_active: bool,
                            user_id: Optional[str] = None) -> Optional[Recipe]:
    """Shows or hides one recipe. Returns the row, or None when the recipe isn't in the table."""
    row = (await db.execute(select(Recipe).where(Recipe.recipe_id == recipe_id))).scalar_one_or_none()
    if row is None:
        return None
    row.is_active = bool(is_active)
    row.updated_by = user_id
    await db.commit()
    await db.refresh(row)
    await refresh_inactive(db)
    return row
