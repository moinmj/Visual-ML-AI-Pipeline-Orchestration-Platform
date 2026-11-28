import asyncio
import hashlib
import json
import threading
import time
from copy import deepcopy
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from jsonschema import Draft202012Validator, ValidationError as JsonSchemaValidationError, validate
from jsonschema.exceptions import SchemaError
from openai import AsyncOpenAI, BadRequestError, OpenAIError

import backend.app.recipes
from backend.app.core.config import settings
from backend.app.core.logging import logger
from backend.app.engine.dag.graph import WorkflowEdge, WorkflowGraph, WorkflowNode
from backend.app.profiling.profiler import DataProfiler
from backend.app.recipes.base.registry import recipe_registry
from backend.app.recommendation.agent_telemetry import (
    current_telemetry,
    telemetry_run,
    timed,
)


TRANSFORM_CATEGORIES = {"preprocessing", "nlp"}
SUPPORTED_TASK_TYPES = ("classification", "regression")

# Providers limit tokens per minute (e.g. Groq's free tier allows 8,000 for one request).
# The recipe tools are the bulk of each request, so they are compacted and trimmed to
# this estimated budget. Trainers are always kept; preprocessing tools are dropped
# largest-first when the budget is exceeded.
AGENT_TOOL_TOKEN_BUDGET = 4500
_STRIP_SCHEMA_KEYS = {"description", "title", "examples", "$comment"}


def _compact_schema(node: Any) -> Any:
    """Drop prose-only keywords from a JSON schema to save tokens (validation is unchanged)."""
    if isinstance(node, dict):
        return {
            key: _compact_schema(value)
            for key, value in node.items()
            if not (key in _STRIP_SCHEMA_KEYS and not isinstance(value, dict))
        }
    if isinstance(node, list):
        return [_compact_schema(value) for value in node]
    return node


# Recipes that execute user/LLM-supplied code or SQL must never be offered to the planner.
AGENT_EXCLUDED_RECIPES = frozenset({"custom_python_step", "sql_step", "formula_calculator"})

# Core tabular preprocessing recipes: kept last when the tool list has to be trimmed.
AGENT_PREFERRED_PREPROCESSING = frozenset(
    {
        "missing_value_imputer",
        "categorical_encoder",
        "feature_scaler",
        "outlier_handler",
        "feature_selector",
        "category_sanitizer",
        "class_imbalance_resampler",
        "text_vectorizer",
        "parse_date",
    }
)

_JSON_SCHEMA_TYPES = {"array", "boolean", "integer", "null", "number", "object", "string"}
_UNTOUCHED_SCHEMA_KEYS = {"default", "enum", "const", "examples"}


def _normalize_ui_types(node: Any, name: str = "") -> Any:
    """Map UI-only `type` values (select, column, textarea, ...) to JSON Schema types.

    Recipe schemas also drive the form UI, so some use types such as "select" or
    "column". Providers reject those, so they are mapped to the nearest JSON type.
    """
    if isinstance(node, list):
        return [_normalize_ui_types(item) for item in node]
    if not isinstance(node, dict):
        return node

    result: Dict[str, Any] = {}
    for key, value in node.items():
        if key == "properties" and isinstance(value, dict):
            result[key] = {
                prop_name: _normalize_ui_types(prop_schema, prop_name)
                for prop_name, prop_schema in value.items()
            }
        elif key in _UNTOUCHED_SCHEMA_KEYS:
            result[key] = value
        else:
            result[key] = _normalize_ui_types(value)

    node_type = result.get("type")
    if isinstance(node_type, str) and node_type not in _JSON_SCHEMA_TYPES:
        ui_type = node_type.lower()
        if name == "columns" or name.endswith("_columns") or "multi" in ui_type:
            result["type"] = "array"
            result.setdefault("items", {"type": "string"})
        elif ui_type in {"checkbox", "switch", "toggle"}:
            result["type"] = "boolean"
        elif ui_type in {"slider", "float", "double", "decimal"}:
            result["type"] = "number"
        elif ui_type == "int":
            result["type"] = "integer"
        else:
            result["type"] = "string"
    return result


def _estimate_tokens(obj: Any) -> int:
    """Rough, slightly pessimistic token estimate for a JSON-serializable object."""
    return len(json.dumps(obj, ensure_ascii=True)) // 3


class AgentPlanningError(Exception):
    """Raised when the model returns a plan that cannot safely become a workflow."""


class AgentConfigurationError(AgentPlanningError):
    """Raised when no supported model provider is configured."""


class AgentCapacityError(AgentPlanningError):
    """Raised when the process has reached its agent request concurrency limit."""


_AGENT_CAPACITY = threading.BoundedSemaphore(settings.AGENT_MAX_GROQ_CONCURRENT)

# Models occasionally answer in plain text instead of calling a tool, which the provider
# rejects with a 400. Retry that one case once, after a pause so a per-minute token
# limit has time to recover.
_NO_TOOL_CALL_MARKER = "did not call a tool"
# Providers also reject a tool call whose arguments break the tool schema (400). The model
# usually fixes it when shown the error, so retry with that error as feedback (no pause needed).
_TOOL_VALIDATION_MARKER = "tool call validation failed"
_TOOL_VALIDATION_MAX_RETRIES = 2
_NO_TOOL_CALL_RETRY_DELAY_SECONDS = 20


def agent_provider_available() -> bool:
    return any(
        api_key and api_key.strip()
        for api_key in (settings.OPENAI_API_KEY, settings.GROQ_API_KEY)
    )


def _get_agent_provider() -> Tuple[str, str, str, Optional[str]]:
    if settings.OPENAI_API_KEY and settings.OPENAI_API_KEY.strip():
        return "OpenAI", settings.OPENAI_API_KEY.strip(), settings.OPENAI_MODEL, None
    if settings.GROQ_API_KEY and settings.GROQ_API_KEY.strip():
        return (
            "Groq",
            settings.GROQ_API_KEY.strip(),
            settings.GROQ_MODEL,
            "https://api.groq.com/openai/v1",
        )
    raise AgentConfigurationError(
        "No recommendation-agent provider is configured. Set OPENAI_API_KEY or GROQ_API_KEY."
    )


def _describe_completion(completion: Any) -> Dict[str, Any]:
    """Pull model, token and tool-call details out of a chat completion (all optional)."""
    usage = getattr(completion, "usage", None)
    choices = getattr(completion, "choices", None) or []
    choice = choices[0] if choices else None
    message = getattr(choice, "message", None)
    tool_calls = getattr(message, "tool_calls", None) or []
    usage_dump = None
    if usage is not None and hasattr(usage, "model_dump"):
        usage_dump = usage.model_dump(exclude_none=True)
    return {
        "response_id": getattr(completion, "id", None),
        "response_model": getattr(completion, "model", None),
        "system_fingerprint": getattr(completion, "system_fingerprint", None),
        "finish_reason": getattr(choice, "finish_reason", None),
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
        "total_tokens": getattr(usage, "total_tokens", None),
        "usage": usage_dump,
        "tool_calls": [
            {"name": call.function.name, "arguments": call.function.arguments}
            for call in tool_calls
        ],
    }


def _normalize_tool_call_names(completion: Any) -> None:
    """Some providers (Groq gpt-oss) return names like 'functions.select_recipe_x'; strip the prefix."""
    for choice in getattr(completion, "choices", None) or []:
        for call in getattr(choice.message, "tool_calls", None) or []:
            name = call.function.name or ""
            if "." in name:
                call.function.name = name.rsplit(".", 1)[-1]


async def _request_agent_tools(
    *,
    messages: List[Dict[str, Any]],
    tools: List[Dict[str, Any]],
    operation: str,
):
    provider, api_key, model, base_url = _get_agent_provider()
    if not _AGENT_CAPACITY.acquire(blocking=False):
        raise AgentCapacityError("The agent request capacity is full; retry shortly.")

    telemetry = current_telemetry()
    wall_started = time.perf_counter()
    record: Dict[str, Any] = {
        "operation": operation,
        "provider": provider,
        "model": model,
        "base_url": base_url or "https://api.openai.com/v1",
        "tool_choice": "required",
        "parallel_tool_calls": True,
        "message_count": len(messages),
        "tools_offered": len(tools),
        "tool_schema_tokens_estimate": _estimate_tokens(tools),
        "retried_no_tool_call": False,
        "status": "error",
    }
    try:
        client_options = {"api_key": api_key, "timeout": 30.0, "max_retries": 2}
        if base_url:
            client_options["base_url"] = base_url
        async with AsyncOpenAI(**client_options) as client:
            attempt_messages = messages
            for attempt in range(1 + _TOOL_VALIDATION_MAX_RETRIES):
                api_started = time.perf_counter()
                try:
                    completion = await client.chat.completions.create(
                        model=model,
                        messages=attempt_messages,
                        tools=tools,
                        tool_choice="required",
                        parallel_tool_calls=True,
                    )
                    _normalize_tool_call_names(completion)
                    record.update(_describe_completion(completion))
                    record["latency_ms"] = round((time.perf_counter() - api_started) * 1000, 2)
                    record["status"] = "ok"
                    return completion
                except BadRequestError as exc:
                    error_text = str(exc)
                    if (
                        attempt < _TOOL_VALIDATION_MAX_RETRIES
                        and _TOOL_VALIDATION_MARKER in error_text.lower()
                    ):
                        record["tool_validation_retries"] = attempt + 1
                        logger.warning(
                            "%s agent %s: tool arguments rejected (%s); retrying with feedback",
                            provider,
                            operation,
                            error_text[:300],
                        )
                        attempt_messages = messages + [
                            {
                                "role": "user",
                                "content": (
                                    "Your previous tool call was rejected: "
                                    + error_text[:600]
                                    + " Call the tools again. Use only properties defined in each "
                                    "tool's schema, never null for an array (omit the property "
                                    "instead), and do not use options from another recipe."
                                ),
                            }
                        ]
                        continue
                    if attempt == 0 and _NO_TOOL_CALL_MARKER in error_text.lower():
                        record["retried_no_tool_call"] = True
                        logger.warning(
                            "%s agent %s: model did not call a tool; retrying once in %ss",
                            provider,
                            operation,
                            _NO_TOOL_CALL_RETRY_DELAY_SECONDS,
                        )
                        await asyncio.sleep(_NO_TOOL_CALL_RETRY_DELAY_SECONDS)
                        attempt_messages = messages + [
                            {
                                "role": "user",
                                "content": (
                                    "Respond only by calling the available tools, with "
                                    "arguments that match their schemas exactly."
                                ),
                            }
                        ]
                        continue
                    raise
    except OpenAIError as exc:
        record["error"] = str(exc)[:300]
        logger.error("%s agent %s request failed: %s", provider, operation, exc)
        raise AgentPlanningError(f"{provider} could not {operation}.") from exc
    finally:
        record["total_wall_ms"] = round((time.perf_counter() - wall_started) * 1000, 2)
        record.setdefault("latency_ms", record["total_wall_ms"])
        if telemetry is not None:
            telemetry.record_llm(**record)
        _AGENT_CAPACITY.release()


@timed
def build_dataset_context(df: pd.DataFrame) -> Dict[str, Any]:
    """Return schema and aggregate profile only; never send data rows or category values."""
    return build_dataset_context_from_profile(DataProfiler.profile_dataframe(df))


@timed
def build_dataset_context_from_profile(profile: Dict[str, Any]) -> Dict[str, Any]:
    """Keep only the safe schema fields needed for planning from a stored data profile."""
    columns = {}
    profile_columns = profile.get("columns")
    if not isinstance(profile_columns, dict):
        profile_columns = {}
    for column_name, metadata in profile_columns.items():
        if not isinstance(metadata, dict):
            continue
        columns[column_name] = {
            "inferred_type": metadata.get("inferred_type"),
            "dtype": metadata.get("raw_dtype"),
            "null_count": metadata.get("null_count"),
            "null_percentage": metadata.get("null_percentage"),
            "unique_count": metadata.get("unique_count"),
        }

    return {
        "row_count": profile.get("row_count", 0),
        "column_count": profile.get("column_count") or len(columns),
        "columns": columns,
    }


def _recipe_tool_name(recipe_id: str) -> str:
    return f"select_recipe_{recipe_id}"


def _recipe_task_types(recipe_id: str) -> List[str]:
    schema = recipe_registry.get(recipe_id).get_schema()
    task_schema = schema.get("properties", {}).get("task_type", {})
    supported = task_schema.get("enum")
    if isinstance(supported, list):
        return [task for task in SUPPORTED_TASK_TYPES if task in supported]
    return []


def _recipe_parameters(
    recipe_id: str,
    task_type: Optional[str] = None,
) -> Dict[str, Any]:
    recipe = recipe_registry.get(recipe_id)
    schema = _normalize_ui_types(deepcopy(recipe.get_schema()))
    schema.setdefault("additionalProperties", False)

    if recipe.category == "training":
        properties = schema.setdefault("properties", {})
        task_schema = properties.setdefault("task_type", {"type": "string"})
        compatible_tasks = _recipe_task_types(recipe_id)
        task_schema["enum"] = (
            [task_type] if task_type in compatible_tasks else compatible_tasks
        )
        if not task_schema["enum"]:
            raise AgentPlanningError(
                f"Training recipe '{recipe_id}' does not support a supervised task."
            )
        task_schema["default"] = task_type or (
            "classification" if "classification" in compatible_tasks else compatible_tasks[0]
        )
        required = schema.setdefault("required", [])
        if "task_type" not in required:
            required.append("task_type")
    elif recipe_id == "categorical_encoder":
        methods = schema.get("properties", {}).get("method", {}).get("enum", [])
        schema["properties"]["method"]["enum"] = [
            method for method in methods if method not in {"target", "woe"}
        ]

    return schema


def _available_task_types() -> List[str]:
    return sorted(
        {
            task
            for metadata in recipe_registry.list_all(category="training")
            if "train_data" in metadata.input_types and "model" in metadata.output_types
            for task in _recipe_task_types(metadata.recipe_id)
        }
    )


@timed
def build_agent_tools(
    column_names: List[str],
    task_type: Optional[str] = None,
    target_fixed: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, str]]:
    available_tasks = _available_task_types()
    if task_type is not None and task_type not in available_tasks:
        raise AgentPlanningError(f"Unsupported supervised task type '{task_type}'.")

    choose_task_type_tool = {
        "type": "function",
        "function": {
            "name": "choose_task_type",
            "description": (
                "Choose the supervised learning task requested by the user. "
                "Use regression for a numeric continuous outcome and classification "
                "for a discrete class label. Ask the user if the intent is ambiguous."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "task_type": {
                        "type": "string",
                        "enum": available_tasks,
                    },
                    "reason": {"type": "string"},
                },
                "required": ["task_type", "reason"],
                "additionalProperties": False,
            },
        },
    }
    choose_target_column_tool = {
        "type": "function",
        "function": {
            "name": "choose_target_column",
            "description": "Choose the dataset column the user wants the model to predict.",
            "parameters": {
                "type": "object",
                "properties": {
                    "column": {"type": "string", "enum": column_names},
                    "reason": {"type": "string"},
                },
                "required": ["column", "reason"],
                "additionalProperties": False,
            },
        },
    }
    ask_user_tool = {
        "type": "function",
        "function": {
            "name": "ask_user",
            "description": "Ask a concise clarification question when a safe plan cannot be made.",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["question", "reason"],
                "additionalProperties": False,
            },
        },
    }

    # Only expose choose_* tools when the answer is not already fixed by the user.
    # Otherwise the model can satisfy tool_choice="required" with a redundant call
    # and never select a trainer.
    tools: List[Dict[str, Any]] = [ask_user_tool]
    if task_type is None:
        tools.append(choose_task_type_tool)
    if not target_fixed:
        tools.append(choose_target_column_tool)

    tool_recipes: Dict[str, str] = {}

    for metadata in recipe_registry.list_all():
        is_transform = (
            metadata.category in TRANSFORM_CATEGORIES
            and "dataframe" in metadata.input_types
            and "dataframe" in metadata.output_types
        )
        is_trainer = (
            metadata.category == "training"
            and "train_data" in metadata.input_types
            and "model" not in metadata.input_types  # stackers/tuners need an existing model
            and "model" in metadata.output_types
            and bool(_recipe_task_types(metadata.recipe_id))
            and (
                task_type is None
                or task_type in _recipe_task_types(metadata.recipe_id)
            )
        )
        if not (is_transform or is_trainer):
            continue
        if metadata.recipe_id in AGENT_EXCLUDED_RECIPES:
            continue

        # Groq validates every tool schema against JSON Schema draft 2020-12 and rejects
        # the whole request if one is invalid. Skip such recipes instead of failing.
        try:
            Draft202012Validator.check_schema(
                _recipe_parameters(metadata.recipe_id, task_type)
            )
        except SchemaError as exc:
            logger.warning(
                "Skipping recipe '%s' for the agent: invalid tool schema (%s)",
                metadata.recipe_id,
                exc.message,
            )
            continue

        recipe = recipe_registry.get(metadata.recipe_id)
        name = _recipe_tool_name(metadata.recipe_id)
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": (
                        f"Add the registered {recipe.category} recipe "
                        f"'{recipe.name}'. {(recipe.description or '')[:140]}"
                    ),
                    "parameters": _compact_schema(
                        _recipe_parameters(metadata.recipe_id, task_type)
                    ),
                },
            }
        )
        tool_recipes[name] = metadata.recipe_id

    # Keep the request under the provider's tokens-per-minute limit.
    total_tokens = sum(_estimate_tokens(tool) for tool in tools)
    if total_tokens > AGENT_TOOL_TOKEN_BUDGET:
        droppable = sorted(
            (
                tool
                for tool in tools
                if tool["function"]["name"] in tool_recipes
                and recipe_registry.get(tool_recipes[tool["function"]["name"]]).category
                != "training"
            ),
            key=lambda tool: (
                tool_recipes[tool["function"]["name"]] in AGENT_PREFERRED_PREPROCESSING,
                -_estimate_tokens(tool),
            ),
        )
        dropped = []
        for tool in droppable:
            if total_tokens <= AGENT_TOOL_TOKEN_BUDGET:
                break
            tools.remove(tool)
            total_tokens -= _estimate_tokens(tool)
            tool_recipes.pop(tool["function"]["name"], None)
            dropped.append(tool["function"]["name"])
        logger.warning(
            "Agent tool list trimmed to fit the token budget; dropped %d preprocessing tools: %s",
            len(dropped),
            dropped,
        )
    logger.info(
        "Agent tools: %d tools, ~%d estimated tokens (budget %d)",
        len(tools),
        total_tokens,
        AGENT_TOOL_TOKEN_BUDGET,
    )

    return tools, tool_recipes


@timed
def build_agent_workflow(
    dataset_id: str,
    target_column: str,
    recipe_selections: List[Tuple[str, Dict[str, Any]]],
    task_type: str = "classification",
) -> WorkflowGraph:
    """Build and validate a supervised workflow from compatible registered recipes."""
    if task_type not in SUPPORTED_TASK_TYPES:
        raise AgentPlanningError(f"Unsupported supervised task type '{task_type}'.")
    if recipe_registry.get("model_evaluator") is None:
        raise AgentPlanningError("The model evaluator recipe is not registered.")

    trainer_selections = []
    preprocessing_selections = []
    for recipe_id, config in recipe_selections:
        recipe = recipe_registry.get(recipe_id)
        try:
            validate(config, _recipe_parameters(recipe_id, task_type))
        except JsonSchemaValidationError as exc:
            raise AgentPlanningError(
                f"Invalid configuration for recipe '{recipe_id}': {exc.message}"
            ) from exc

        if recipe.category == "training":
            if config.get("task_type") != task_type:
                raise AgentPlanningError(
                    f"Trainer '{recipe_id}' must use task type '{task_type}'."
                )
            trainer_selections.append((recipe_id, config))
        elif recipe.category in TRANSFORM_CATEGORIES:
            preprocessing_selections.append((recipe_id, config))
        else:
            raise AgentPlanningError(f"Recipe '{recipe_id}' is not supported by this planner.")

    if len(trainer_selections) != 1:
        raise AgentPlanningError("The plan must select exactly one compatible trainer.")

    nodes = [
        WorkflowNode(
            id="agent_data",
            recipe_id="csv_loader",
            label="Uploaded dataset",
            config={"dataset_id": dataset_id},
        )
    ]
    edges = []
    previous_node = "agent_data"

    for index, (recipe_id, config) in enumerate(preprocessing_selections, start=1):
        recipe = recipe_registry.get(recipe_id)
        step_config = dict(config)
        if "target_column" in recipe.get_schema().get("properties", {}):
            step_config.setdefault("target_column", target_column)
        node_id = f"agent_preprocess_{index}"
        nodes.append(
            WorkflowNode(
                id=node_id,
                recipe_id=recipe_id,
                label=recipe.name,
                config=step_config,
            )
        )
        edges.append(WorkflowEdge(source=previous_node, target=node_id))
        previous_node = node_id

    nodes.extend(
        [
            WorkflowNode(
                id="agent_split",
                recipe_id="train_test_split",
                label="Train / test split",
                config={
                    "target_column": target_column,
                    "test_size": 0.2,
                    "stratify": task_type == "classification",
                    "random_state": 42,
                },
            ),
            WorkflowNode(
                id="agent_trainer",
                recipe_id=trainer_selections[0][0],
                label=recipe_registry.get(trainer_selections[0][0]).name,
                config=trainer_selections[0][1],
            ),
            WorkflowNode(
                id="agent_evaluator",
                recipe_id="model_evaluator",
                label=f"Evaluate {task_type} model",
                config={
                    "report_type": (
                        "Regression Diagnostics (MAE, RMSE, R2, MAPE)"
                        if task_type == "regression"
                        else "Comprehensive (All Metrics + Confusion Matrix)"
                    )
                },
            ),
        ]
    )
    edges.extend(
        [
            WorkflowEdge(source=previous_node, target="agent_split"),
            WorkflowEdge(source="agent_split", target="agent_trainer"),
            WorkflowEdge(source="agent_split", target="agent_evaluator"),
            WorkflowEdge(source="agent_trainer", target="agent_evaluator"),
        ]
    )

    workflow = WorkflowGraph(nodes=nodes, edges=edges)
    diagnostics = workflow.get_diagnostics()
    if not diagnostics["is_valid"]:
        raise AgentPlanningError(
            "The generated recipe workflow is invalid: "
            + " | ".join(diagnostics["errors"])
        )
    return workflow


PLAN_SUMMARY_SCHEMA_VERSION = 1
PLAN_SUMMARY_KIND = "pipeline_recommendation_plan"
_SERVER_ADDED_NODES = frozenset({"agent_data", "agent_split", "agent_evaluator"})
_MAX_STORED_REQUEST_CHARS = 1000
_MAX_SUMMARY_COLUMNS = 30
_MAX_RATIONALE_CHARS = 300

REPLAY_INSTRUCTIONS = (
    "This is a finalized plan. Do NOT analyze the dataset or reconsider recipe choices. "
    "Use task_type and target_column exactly as given: do not call choose_task_type or "
    "choose_target_column. Call exactly the tools listed in replay_tool_calls, in the same order, "
    "with exactly the given arguments: add, remove or change nothing, and do not call ask_user. "
    "Dataset loading, the train/test split and evaluation are added by the server "
    "(added_by='server' steps): never call tools for them."
)

_RATIONALE_LABELS = (
    ("task_type", "Task type reason"),
    ("target_column", "Target column reason"),
    ("planner_notes", "Planner notes"),
    ("final_decision", "Reviewer verdict"),
)


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def _pipeline_fingerprint(task_type: str, target_column: str, steps: List[Dict[str, Any]]) -> str:
    """Stable hash of what the pipeline does. Ignores dataset_id so re-uploads still match."""
    payload = {
        "task_type": task_type,
        "target_column": target_column,
        "steps": [
            {
                "recipe_id": step["recipe_id"],
                "config": {k: v for k, v in step["config"].items() if k != "dataset_id"},
            }
            for step in steps
        ],
    }
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()[:16]


def _short(text: Any, limit: int = _MAX_RATIONALE_CHARS) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _plan_paragraph(
    task_type: str,
    target_column: str,
    steps: List[Dict[str, Any]],
    dataset_context: Dict[str, Any],
    rationale: Dict[str, Any],
    outcome: Optional[Dict[str, Any]],
    fingerprint: str,
) -> str:
    """One self-contained paragraph that is enough to rebuild the exact pipeline.

    It is generated from the validated workflow (not from model prose), so it cannot drift
    from what was actually built, and it costs no extra LLM call.
    """
    llm_steps = [step for step in steps if step["added_by"] == "llm_tool_call"]
    server_steps = [step for step in steps if step["added_by"] == "server"]
    columns = dataset_context.get("columns") or {}

    parts = [f"Supervised {task_type} pipeline that predicts the target column '{target_column}'."]

    if columns:
        shown = [
            f"{name} ({(meta or {}).get('inferred_type') or 'unknown'})"
            for name, meta in list(columns.items())[:_MAX_SUMMARY_COLUMNS]
        ]
        extra = len(columns) - len(shown)
        row_count = dataset_context.get("row_count")
        rows_text = f"{row_count} rows, " if row_count else ""
        parts.append(
            f"It was planned for a dataset with {rows_text}{len(columns)} columns: "
            + ", ".join(shown)
            + (f" and {extra} more." if extra > 0 else ".")
        )

    step_text = "; ".join(
        f"{index}) {step['recipe_id']} (tool {step['tool_name']}) with exactly these arguments "
        f"{_canonical_json(step['config'])}"
        for index, step in enumerate(llm_steps, start=1)
    )
    parts.append(f"Planned steps, in this order: {step_text}.")

    server_text = []
    for step in server_steps:
        config = {k: v for k, v in step["config"].items() if k != "dataset_id"}
        server_text.append(
            f"{step['recipe_id']}" + (f" with {_canonical_json(config)}" if config else "")
        )
    parts.append(
        "The server adds the remaining nodes by itself, so never call tools for them: "
        + "; ".join(server_text)
        + ". Full execution order: "
        + " -> ".join(step["recipe_id"] for step in steps)
        + "."
    )

    reasons = [
        f"{label}: {_short(rationale[key])}"
        for key, label in _RATIONALE_LABELS
        if rationale.get(key)
    ]
    if reasons:
        parts.append(" ".join(reasons if reasons[-1].endswith(".") else [*reasons[:-1], reasons[-1] + "."]))

    if outcome:
        score_value = outcome.get("score_value")
        score_text = (
            f", {outcome.get('score_metric')} {score_value:.4f}"
            if isinstance(score_value, (int, float)) and outcome.get("score_metric")
            else ""
        )
        attempts = outcome.get("attempts_used")
        parts.append(
            "When this pipeline was run it was "
            + ("accepted" if outcome.get("accepted") else "not accepted")
            + score_text
            + (f" after {attempts} attempt(s)." if attempts else ".")
        )

    parts.append(
        "To recreate exactly this pipeline, call exactly these tools in this order with exactly "
        "these arguments; do not add, remove, reorder or change anything, do not reconsider the "
        "recipe choices, and do not call choose_task_type, choose_target_column or ask_user. "
        f"Pipeline fingerprint: {fingerprint}."
    )
    return " ".join(parts)


def build_plan_summary(
    workflow: Dict[str, Any],
    task_type: str,
    target_column: str,
    dataset_context: Dict[str, Any],
    rationale: Optional[Dict[str, Any]] = None,
    outcome: Optional[Dict[str, Any]] = None,
    source: str = "initial_plan",
    user_request: Optional[str] = None,
) -> Dict[str, Any]:
    """Describe a workflow so a model can reproduce it exactly, without re-planning."""
    steps = []
    replay_tool_calls = []
    for node in workflow.get("nodes", []):
        recipe_id = node["recipe_id"]
        config = dict(node.get("config") or {})
        llm_selected = node["id"] not in _SERVER_ADDED_NODES
        recipe = recipe_registry.get(recipe_id)
        step = {
            "order": len(steps) + 1,
            "node_id": node["id"],
            "recipe_id": recipe_id,
            "category": getattr(recipe, "category", None),
            "added_by": "llm_tool_call" if llm_selected else "server",
            "config": config,
        }
        if llm_selected:
            step["tool_name"] = _recipe_tool_name(recipe_id)
            replay_tool_calls.append({"tool": step["tool_name"], "arguments": config})
        steps.append(step)

    rationale = {key: value for key, value in (rationale or {}).items() if value}
    columns = dataset_context.get("columns") or {}
    fingerprint = _pipeline_fingerprint(task_type, target_column, steps)

    summary: Dict[str, Any] = {
        "schema_version": PLAN_SUMMARY_SCHEMA_VERSION,
        "kind": PLAN_SUMMARY_KIND,
        "source": source,
        "fingerprint": fingerprint,
        "user_request": (user_request or "")[:_MAX_STORED_REQUEST_CHARS] or None,
        "llm_summary": _plan_paragraph(
            task_type, target_column, steps, dataset_context, rationale, outcome, fingerprint
        ),
        "pipeline": " -> ".join(step["recipe_id"] for step in steps),
        "replay_instructions": REPLAY_INSTRUCTIONS,
        "task_type": task_type,
        "target_column": target_column,
        "dataset_signature": {
            "row_count": dataset_context.get("row_count"),
            "column_count": dataset_context.get("column_count") or len(columns),
            "columns": {
                name: (meta or {}).get("inferred_type") for name, meta in columns.items()
            },
        },
        "replay_tool_calls": replay_tool_calls,
        "steps": steps,
    }
    if rationale:
        summary["rationale"] = rationale
    if outcome:
        summary["outcome"] = outcome
    return summary


@timed
async def _create_agent_plan(
    dataset_id: str,
    dataset_context: Dict[str, Any],
    user_request: str,
    requested_target: Optional[str],
    requested_task_type: Optional[str] = None,
) -> Dict[str, Any]:
    column_names = list(dataset_context["columns"])
    tools, tool_recipes = build_agent_tools(
        column_names,
        requested_task_type,
        target_fixed=bool(requested_target),
    )
    logger.info("========== AGENT PLANNER DEBUG ==========")
    logger.info("Requested task type: %s", requested_task_type)

    logger.info(
        "Registered training recipes: %s",
        [
            {
                "recipe_id": metadata.recipe_id,
                "name": metadata.name,
                "category": metadata.category,
                "input_types": metadata.input_types,
                "output_types": metadata.output_types,
                "supported_tasks": _recipe_task_types(metadata.recipe_id),
            }
            for metadata in recipe_registry.list_all(category="training")
        ],
    )

    logger.info(
        "Trainer tools exposed to recommendation agent: %s",
        [
            {"tool": name, "recipe_id": recipe_id}
            for name, recipe_id in tool_recipes.items()
            if recipe_registry.get(recipe_id).category == "training"
        ],
    )
    tool_schemas = {
        tool["function"]["name"]: tool["function"]["parameters"]
        for tool in tools
    }
    trainer_tool_names = [
        name
        for name, recipe_id in tool_recipes.items()
        if recipe_registry.get(recipe_id).category == "training"
    ]

    logger.info("Mandatory trainer choices available: %s", trainer_tool_names)
    # choose_task_type may not be exposed when the task is fixed, so don't read it from tools[0].
    supported_tasks = (
        [requested_task_type]
        if requested_task_type
        else _available_task_types()
    )
    task_instruction = (
        f"The user explicitly selected task type '{requested_task_type}'. "
        "Use it and do not select a different task."
        if requested_task_type
        else f"Select the task type from the available options: {supported_tasks}. "
        "If the request describes a different task family, explain the limitation and ask the user how to proceed."
    )
    target_instruction = (
        f"The user explicitly selected target column '{requested_target}'. "
        "Use it and do not select a different target."
        if requested_target
        else "Select a target column using choose_target_column. If the user's intent is ambiguous, call ask_user instead."
    )
    messages = [
        {
            "role": "system",
            "content": (
                "You are a constrained supervised-pipeline planner. Use the supplied recipe tools "
                "to select zero or more preprocessing steps followed by exactly one compatible "
                "trainer. The server will add dataset loading, a train/test split used for candidate "
                "validation, and model evaluation. Call ask_user if required information is unclear. "
                "Never claim that a model has been trained or saved during planning. Tool calls only "
                "draft a plan; they do not execute recipes. Only choose recipe tools compatible with "
                "the selected task; the recipe catalog is informational and does not authorize direct execution. "

                # Dataset-aware trainer selection
                "IMPORTANT: You MUST select exactly one trainer based on the supplied dataset profile. "
                "Analyze the available dataset information, including row count, column count, feature "
                "types, target type, categorical feature cardinality, missing values, and other supplied "
                "statistics. Consider the characteristics of the dataset and the suitability of each "
                "available trainer. Compare the available trainer descriptions and select the most "
                "appropriate one. Do not always choose the same trainer, do not select the first trainer "
                "in the recipe catalog, and do not choose randomly. "
                "Your trainer selection must be supported by the dataset characteristics. "
                "If the user's request names a specific trainer, select that trainer. "
                "If the available dataset information is insufficient to make a reasonable choice, "
                "call ask_user rather than inventing dataset characteristics. "

                "Avoid target encoding because it can leak labels. For classification, do not choose "
                "a numeric target with many unique values without asking for confirmation. For "
                "regression, require a numeric target. Do not request or infer raw data values. "

                + task_instruction
                + " "
                + target_instruction
            ),

        },
        {
            "role": "user",
            "content": json.dumps(
                {
                    "request": user_request,
                    "dataset_profile": dataset_context,
                },
                ensure_ascii=True,
            ),
        },
    ]

    completion = await _request_agent_tools(
        messages=messages,
        tools=tools,
        operation="create a pipeline plan",
    )

    # Log the raw tool calls before parsing so failures can be diagnosed.
    logger.info(
        "Agent finish reason: %s",
        completion.choices[0].finish_reason if completion.choices else None,
    )
    if completion.choices:
        logger.info(
            "Agent tool calls: %s",
            [
                {
                    "name": call.function.name,
                    "arguments": call.function.arguments,
                }
                for call in (completion.choices[0].message.tool_calls or [])
            ],
        )

    if not completion.choices or not completion.choices[0].message.tool_calls:
        raise AgentPlanningError("The model returned no recipe selections for the pipeline plan.")

    message = completion.choices[0].message
    tool_calls = list(message.tool_calls)

    # parallel_tool_calls is not reliably honored: if the model skipped the trainer,
    # retry once with only recipe tools (plus ask_user).
    picked_trainer = any(tc.function.name in trainer_tool_names for tc in tool_calls)
    asked_user = any(tc.function.name == "ask_user" for tc in tool_calls)
    if not picked_trainer and not asked_user:
        logger.info("No trainer selected on first pass; retrying with trainer tools only.")
        # Offer only trainers (plus ask_user) so the model cannot answer with another
        # preprocessing step again; preprocessing from the first pass is kept.
        retry_tools = [
            t
            for t in tools
            if t["function"]["name"] in trainer_tool_names
            or t["function"]["name"] == "ask_user"
        ]
        retry_messages = messages + [
            {
                "role": "system",
                "content": (
                    "Task type, target and preprocessing are already settled. "
                    "Now call exactly one trainer recipe tool."
                ),
            }
        ]
        retry = await _request_agent_tools(
            messages=retry_messages,
            tools=retry_tools,
            operation="select a trainer",
        )
        if retry.choices and retry.choices[0].message.tool_calls:
            logger.info(
                "Agent retry tool calls: %s",
                [
                    {"name": call.function.name, "arguments": call.function.arguments}
                    for call in retry.choices[0].message.tool_calls
                ],
            )
            tool_calls.extend(retry.choices[0].message.tool_calls)

    questions = []
    selected_target = requested_target
    selected_task_type = requested_task_type
    recipe_selections = []
    used_recipe_ids = set()
    rationale: Dict[str, Any] = {}

    for tool_call in tool_calls:
        function_name = tool_call.function.name
        try:
            arguments = json.loads(tool_call.function.arguments)
        except json.JSONDecodeError as exc:
            raise AgentPlanningError("OpenAI returned malformed recipe configuration.") from exc
        if not isinstance(arguments, dict):
            raise AgentPlanningError("OpenAI returned invalid tool arguments.")
        try:
            validate(arguments, tool_schemas[function_name])
        except (KeyError, JsonSchemaValidationError) as exc:
            raise AgentPlanningError("OpenAI returned invalid tool arguments.") from exc

        if function_name == "ask_user":
            questions.append(
                {
                    "question": arguments["question"],
                    "reason": arguments["reason"],
                }
            )
        elif function_name == "choose_task_type":
            task = arguments.get("task_type")
            if task not in supported_tasks:
                raise AgentPlanningError("OpenAI selected a task type that is not supported.")
            if requested_task_type and task != requested_task_type:
                raise AgentPlanningError("OpenAI did not use the explicitly requested task type.")
            if selected_task_type and task != selected_task_type:
                raise AgentPlanningError("OpenAI returned conflicting task types.")
            selected_task_type = task
            rationale["task_type"] = arguments.get("reason")
        elif function_name == "choose_target_column":
            column = arguments.get("column")
            if column not in column_names:
                raise AgentPlanningError("OpenAI selected a target column not present in the dataset.")
            if requested_target and column != requested_target:
                raise AgentPlanningError("OpenAI did not use the explicitly requested target column.")
            if selected_target and column != selected_target:
                raise AgentPlanningError("OpenAI returned conflicting target columns.")
            selected_target = column
            rationale["target_column"] = arguments.get("reason")
        elif function_name in tool_recipes:
            recipe_id = tool_recipes[function_name]
            if recipe_id in used_recipe_ids:
                # Models sometimes emit the same tool call twice in one response.
                # Keep the first selection instead of failing the whole plan.
                logger.warning(
                    "Planner selected recipe '%s' more than once; ignoring the duplicate.",
                    recipe_id,
                )
                continue
            used_recipe_ids.add(recipe_id)
            recipe_selections.append((recipe_id, arguments))
        else:
            raise AgentPlanningError("OpenAI returned a tool that is not available to the planner.")

    if questions:
        return {"status": "needs_clarification", "questions": questions}
    if not selected_task_type:
        return {
            "status": "needs_clarification",
            "questions": [
                {
                    "question": "Should the model classify categories or predict a numeric value?",
                    "reason": "The request and dataset profile do not make the supervised task type clear.",
                }
            ],
        }
    if not selected_target:
        return {
            "status": "needs_clarification",
            "questions": [
                {
                    "question": "Which column should the model predict?",
                    "reason": "A supervised workflow requires a target column.",
                }
            ],
        }
    target_profile = dataset_context["columns"][selected_target]
    unique_count = target_profile.get("unique_count")
    if not isinstance(unique_count, (int, float)) or unique_count < 2:
        return {
            "status": "needs_clarification",
            "questions": [
                {
                    "question": f"'{selected_target}' has fewer than two distinct values. Which target column should be used?",
                    "reason": "A supervised target must contain at least two distinct values.",
                }
            ],
        }
    if (
        selected_task_type == "regression"
        and target_profile.get("inferred_type") != "numeric"
    ):
        return {
            "status": "needs_clarification",
            "questions": [
                {
                    "question": f"'{selected_target}' does not appear numeric. Which numeric column should be predicted for regression?",
                    "reason": "The selected regression task requires a numeric target column.",
                }
            ],
        }

    # Log parsed selections BEFORE building the workflow. The workflow builder
    # can raise when zero or multiple compatible trainers were selected.
    logger.info("========== AGENT SELECTION DEBUG ==========")
    logger.info("Selected task type: %s", selected_task_type)
    logger.info("Selected target column: %s", selected_target)
    logger.info("All recipes selected by agent: %s", recipe_selections)
    logger.info(
        "Selected trainers: %s",
        [
            recipe_id
            for recipe_id, _ in recipe_selections
            if recipe_registry.get(recipe_id).category == "training"
        ],
    )
    logger.info("========== END GROQ SELECTION DEBUG ==========")

    workflow = build_agent_workflow(
        dataset_id=dataset_id,
        target_column=selected_target,
        recipe_selections=recipe_selections,
        task_type=selected_task_type,
    )
    workflow_dump = workflow.model_dump()
    plan_summary = build_plan_summary(
        workflow_dump,
        selected_task_type,
        selected_target,
        dataset_context,
        rationale={**rationale, "planner_notes": message.content},
        user_request=user_request,
    )
    return {
        "status": "ready_for_review",
        "task_type": selected_task_type,
        "target_column": selected_target,
        "summary": plan_summary["llm_summary"],
        "workflow": workflow_dump,
        "plan_summary": plan_summary,
        "validation": workflow.get_diagnostics(),
        "notes": (
            [
                "Some preprocessing recipes learn values before the train/test split in the current engine; "
                "evaluation scores may be optimistic when those recipes are selected."
            ]
            if any(
                recipe_registry.get(recipe_id).category in TRANSFORM_CATEGORIES
                for recipe_id, _ in recipe_selections
            )
            else []
        ),
        "execution_endpoint": "/api/v1/workflows/execute",
        "approval_required": True,
    }


async def create_agent_plan(
    dataset_id: str,
    dataset_context: Dict[str, Any],
    user_request: str,
    requested_target: Optional[str],
    requested_task_type: Optional[str] = None,
) -> Dict[str, Any]:
    """Plan a pipeline. Adds `llm` and `latency` objects when called outside an agent run."""
    owns_telemetry = current_telemetry() is None
    with telemetry_run() as telemetry:
        plan = await _create_agent_plan(
            dataset_id=dataset_id,
            dataset_context=dataset_context,
            user_request=user_request,
            requested_target=requested_target,
            requested_task_type=requested_task_type,
        )
        if owns_telemetry:
            plan = {**plan, **telemetry.snapshot()}
    return plan