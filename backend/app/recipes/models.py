"""
Recipe catalog table (workflow_recipes in user_management_db). The code still implements each recipe; this table controls which ones
users can see, so a recipe can be hidden without changing or redeploying code.

One row per recipe (global, not per tenant). Rows are created and kept in sync with the code
at startup (backend/app/recipes/catalog.py). The only column people change is is_active:
  UPDATE workflow_recipes SET is_active = false WHERE recipe_id = 'web_scraper';
Hidden recipes disappear from the recipe list on the canvas; workflows that already use them
keep running.

connector_id links a connector recipe to its row in connector_types (user_management_db). It stays
NULL until connectors are mapped. The foreign key itself is added by init_db (connector_types is
not one of this service's models), see infrastructure/database/session.py.
"""
from datetime import datetime, timezone

from sqlalchemy import BigInteger, Boolean, Column, DateTime, Integer, String, Text

from backend.app.infrastructure.database.session import Base


class Recipe(Base):
    __tablename__ = "workflow_recipes"

    id = Column(Integer, primary_key=True, autoincrement=True)
    recipe_id = Column(String(100), nullable=False, unique=True)
    # -> connector_types.id (bigint); NULL until connectors are mapped
    connector_id = Column(BigInteger, nullable=True, index=True)
    name = Column(String(255), nullable=False)
    category = Column(String(100), nullable=False, index=True)
    group_name = Column(String(150), nullable=True)
    subgroup = Column(String(150), nullable=True)
    description = Column(Text, nullable=True)
    version = Column(String(50), nullable=True)

    # True: implemented in code. False: planned / coming soon (listed, cannot run yet).
    is_implemented = Column(Boolean, nullable=False, default=True)
    # The switch: False hides the recipe from the recipe list for everyone.
    is_active = Column(Boolean, nullable=False, default=True, index=True)

    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    updated_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc),
                        onupdate=lambda: datetime.now(timezone.utc))
    updated_by = Column(String(255), nullable=True)   # user id of the last person who changed is_active
