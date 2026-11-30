"""
Keeps the 'recipes' table and the code's recipe registry in step.

- sync_recipe_catalog: at startup, adds a row for every recipe in the code (implemented and
  planned) and refreshes name/category/description. It never changes is_active, so a recipe
  someone hid stays hidden after a restart or a deploy.
- refresh_inactive: reads which recipes are hidden (is_active = false) into the registry, so
  the recipe list leaves them out. Called at startup and on every recipe-list request, so a
  change made directly in the table shows on the next request.
- set_recipe_active: the API's switch.
"""
from typing import Optional, Set

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.core.logging import logger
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
    metas = recipe_registry.list_all(include_inactive=True)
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
    orphans = sorted(set(existing) - in_code)   # rows for recipes removed from the code: kept, never listed
    logger.info(f"Recipe catalog synced: {added} added, {updated} updated, {len(metas)} in code"
                + (f", {len(orphans)} rows no longer in code" if orphans else ""))
    return {"added": added, "updated": updated, "in_code": len(metas), "not_in_code": orphans}


async def refresh_inactive(db: AsyncSession) -> Set[str]:
    """Loads the hidden recipes into the registry. On a database error the last known list is kept."""
    try:
        rows = await db.execute(select(Recipe.recipe_id).where(Recipe.is_active.is_(False)))
        inactive = {r for (r,) in rows.all()}
    except Exception as e:
        logger.warning(f"Could not read hidden recipes from the recipes table; keeping the last known list: {e}")
        return recipe_registry.inactive_ids()
    recipe_registry.set_inactive(inactive)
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
