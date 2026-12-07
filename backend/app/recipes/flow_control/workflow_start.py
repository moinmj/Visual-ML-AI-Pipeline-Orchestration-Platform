"""
Workflow Inputs Recipe (Ingestion & Orchestration -> Control Flow & Reliability).

First step of a sub-process. When a parent workflow runs it through 'Add Workflow', this step
receives one of the parent's tables and passes it to the steps after it.
Run on its own, it uses its Test Dataset (or the workflow's chosen dataset), so the sub-process
can be built and tested with real data. (recipe_id stays 'workflow_start' so saved workflows keep working.)

A sub-process can have several Workflow Inputs steps, each with its own Input Name (for example
'sales' and 'customers'). The name is only a label: the parent's Add Workflow step decides which
of its connected tables goes into which input ('Input Mapping').
"""

from typing import Dict, Any, Optional
import pandas as pd

from backend.app.recipes.base.recipe import BaseRecipe, RecipePort
from backend.app.workflows.sub_workflows import SUB_WORKFLOW_INPUTS_CONTEXT_KEY, input_name_of


class WorkflowStartRecipe(BaseRecipe):
    recipe_id = "workflow_start"
    name = "Workflow Inputs"
    version = "1.2.0"
    category = "flow_control"
    group = "Ingestion & Orchestration"
    subgroup = "Control Flow & Reliability"
    description = (
        "First step of a sub-process: receives a table from the parent workflow. "
        "Give each Workflow Inputs step a name when the sub-process needs several tables. "
        "Run on its own, it uses its Test Dataset."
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
        # 'Expected Input Columns' (input_columns) and 'Parameters' were removed to keep sub-processes
        # simple: column dropdowns come from the chosen dataset, and steps use plain values.
        # Saved input_columns are ignored; saved parameters still work (see sub_workflows.py).
        return {
            "type": "object",
            "properties": {
                "input_name": {
                    "type": "string",
                    "title": "Input Name",
                    "default": "",
                    "description": (
                        "A label for this input, e.g. 'sales' or 'customers'. Needed only when the sub-process "
                        "has several Workflow Inputs steps; each needs a different name. In the parent workflow, "
                        "Add Workflow's 'Input Mapping' decides which table goes into which input. "
                        "Left empty, the input is called 'input'."
                    ),
                    "input_type": "text"
                },
                "dataset_id": {
                    "type": "string",
                    "title": "Test Dataset",
                    "input_type": "dataset_select",
                    "description": (
                        "Data used when the sub-process runs on its own, and for the column lists of the steps "
                        "after this one. Called from a parent, the parent's table is used instead. "
                        "Empty: the workflow's chosen dataset."
                    )
                },
                "description": {
                    "type": "string",
                    "title": "Description",
                    "default": "Data this sub-process receives",
                    "description": "Notes for people using this sub-process: what data it expects.",
                    "input_type": "text"
                },
            }
        }

    def execute(self, inputs: Dict[str, Any], config: Dict[str, Any], context: Optional[Any] = None) -> Dict[str, Any]:
        input_name = input_name_of(config)

        # Called by a parent through Add Workflow: always use the parent's table as-is, even with
        # 0 rows (an empty result upstream must stay empty, never become other data).
        # Several inputs: the parent's tables arrive by Input Name. One input: the single table.
        tables_by_name = context.get(SUB_WORKFLOW_INPUTS_CONTEXT_KEY) if isinstance(context, dict) else None
        hydrated_from_parent = bool(config.get("__hydrated_from_parent")) and isinstance(config.get("dataframe"), pd.DataFrame)
        called_by_parent = hydrated_from_parent or (
            isinstance(context, dict) and (isinstance(tables_by_name, dict) or "sub_workflow_input" in context)
        )
        in_df = None
        dataset_df = None
        if hydrated_from_parent:
            in_df = config["dataframe"]
        elif called_by_parent:
            val = tables_by_name.get(input_name) if isinstance(tables_by_name, dict) else context.get("sub_workflow_input")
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
                f"Input '{input_name}': received {len(out_df):,} rows from the parent workflow."
                if len(out_df) else
                f"Input '{input_name}': the parent workflow passed an empty table (0 rows); passing it on unchanged."
            )
        elif dataset_df is not None:
            mode = "CHOSEN_DATASET"
            out_df = dataset_df.copy()
            status_msg = (
                f"Input '{input_name}': running on its own with the test dataset ({len(out_df):,} rows). "
                "Called from a parent workflow, the parent's table is used instead."
            )
        else:
            # Run on its own with no dataset chosen: return an empty table instead of synthetic demo rows
            mode = "NO_DATASET"
            out_df = pd.DataFrame()
            status_msg = (
                f"Input '{input_name}': no test dataset chosen. "
                "Choose a Test Dataset to run this sub-process on its own with data."
            )

        return {
            "dataframe": out_df,
            "output_summary": {
                "title": f"Workflow Inputs: {input_name}",
                "input_name": input_name,
                "status": mode,
                "records": len(out_df),
                "columns": list(out_df.columns),
                "message": status_msg
            },
            "metrics": {
                "records_injected": len(out_df),
                "mode": mode,
                "input_name": input_name,
                "anchor_type": "start"
            }
        }
