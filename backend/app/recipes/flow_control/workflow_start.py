"""
Workflow Inputs Recipe (Ingestion & Orchestration -> Control Flow & Reliability).

First step of a sub-process. When a parent workflow runs it through 'Add Workflow', this step
receives the parent's table and passes it to the steps after it; it also declares the
Parameters the parent can pass in.
Run on its own, it uses the workflow's chosen dataset, so the sub-process can be built and
tested with real data. (recipe_id stays 'workflow_start' so saved workflows keep working.)
"""

from typing import Dict, Any, Optional
import pandas as pd
from datetime import datetime, timezone

from backend.app.recipes.base.recipe import BaseRecipe, RecipePort


class WorkflowStartRecipe(BaseRecipe):
    recipe_id = "workflow_start"
    name = "Workflow Inputs"
    version = "1.1.0"
    category = "flow_control"
    group = "Ingestion & Orchestration"
    subgroup = "Control Flow & Reliability"
    description = (
        "First step of a sub-process: receives the table from the parent workflow and the "
        "Parameters it passes in. Run on its own, it uses the workflow's chosen dataset."
    )
    input_types = []
    output_types = ["dataframe"]

    inputs = []

    outputs = [
        RecipePort(
            id="output",
            label="Input Table",
            type="dataframe",
            description="The parent workflow's table (or the chosen dataset when run on its own)"
        )
    ]

    def get_schema(self) -> Dict[str, Any]:
        # 'Expected Input Columns' (input_columns) was removed: column dropdowns come from the
        # chosen dataset. Saved configs that still contain it are ignored.
        return {
            "type": "object",
            "properties": {
                "description": {
                    "type": "string",
                    "title": "Description",
                    "default": "Data this sub-process receives",
                    "description": "Notes for people using this sub-process: what data it expects.",
                    "input_type": "text"
                },
                "parameters": {
                    "type": "array",
                    "title": "Parameters",
                    "default": [],
                    "input_type": "table",
                    "description": (
                        "Values the calling 'Add Workflow' step passes in. Steps of this sub-process use them "
                        "in any text setting as {{params.<name>}}."
                    ),
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string", "title": "Name", "pattern": "^[A-Za-z_][A-Za-z0-9_]*$"},
                            "type": {"type": "string", "title": "Type", "default": "string",
                                     "enum": ["string", "integer", "number", "boolean"]},
                            "required": {"type": "boolean", "title": "Required", "default": False},
                            "default": {"title": "Default value"},
                            "description": {"type": "string", "title": "Description"},
                        },
                        "required": ["name"],
                    },
                },
                "mock_record_count": {
                    "type": "integer",
                    "title": "Sample Rows (no dataset chosen)",
                    "default": 5,
                    "minimum": 1,
                    "maximum": 500,
                    "description": "Rows of demo data used only when the sub-process runs on its own without a chosen dataset.",
                    "input_type": "number"
                },
            }
        }

    def execute(self, inputs: Dict[str, Any], config: Dict[str, Any], context: Optional[Any] = None) -> Dict[str, Any]:
        mock_count = int(config.get("mock_record_count", 5))

        # Called by a parent through Add Workflow: always use the parent's table as-is, even with
        # 0 rows (an empty result upstream must stay empty, never become other data).
        called_by_parent = isinstance(context, dict) and "sub_workflow_input" in context
        in_df = None
        dataset_df = None
        if called_by_parent:
            val = context.get("sub_workflow_input")
            in_df = val if isinstance(val, pd.DataFrame) else pd.DataFrame()
        else:
            # Run on its own: the chosen dataset, preloaded into this step's config
            val = config.get("dataframe")
            if isinstance(val, pd.DataFrame):
                dataset_df = val
            elif inputs:
                for k in ("dataframe", "input"):
                    if isinstance(inputs.get(k), pd.DataFrame) and not inputs[k].empty:
                        dataset_df = inputs[k]
                        break
            if dataset_df is None and isinstance(context, dict):
                for k in ("parent_dataframe", "dataframe"):
                    val = context.get(k)
                    if isinstance(val, pd.DataFrame) and not val.empty:
                        dataset_df = val
                        break

        if in_df is not None:
            mode = "FROM_PARENT"
            out_df = in_df.copy()
            status_msg = (
                f"Received {len(out_df):,} rows from the parent workflow."
                if len(out_df) else "The parent workflow passed an empty table (0 rows); passing it on unchanged."
            )
        elif dataset_df is not None:
            mode = "CHOSEN_DATASET"
            out_df = dataset_df.copy()
            status_msg = (
                f"Running on its own with the chosen dataset ({len(out_df):,} rows). "
                "Called from a parent workflow, the parent's table is used instead."
            )
        else:
            # Run on its own with no dataset chosen: small demo table so the run still works
            mode = "SAMPLE_DATA"
            out_df = pd.DataFrame([
                {
                    "id": i,
                    "customer_id": f"CUST-00{100 + i}",
                    "name": ["Alpha Corp", "Beta Solutions", "Gamma Global", "Delta Systems", "Epsilon Tech"][i % 5],
                    "status": "Active" if i % 2 == 0 else "Pending",
                    "amount": 1250.0 + (i * 350.0),
                    "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")
                }
                for i in range(1, mock_count + 1)
            ])
            status_msg = (
                f"No dataset chosen for this workflow, so {len(out_df)} rows of demo data were used. "
                "Choose a dataset to test the sub-process with real data."
            )

        return {
            "dataframe": out_df,
            "output_summary": {
                "title": "Workflow Inputs",
                "status": mode,
                "records": len(out_df),
                "columns": list(out_df.columns),
                "message": status_msg
            },
            "metrics": {
                "records_injected": len(out_df),
                "mode": mode,
                "anchor_type": "start"
            }
        }
