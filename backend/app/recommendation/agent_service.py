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
from backend.app.recommendation.pipeline_families import (
    ALL_PROBLEM_TYPES,
    FAMILIES,
    SHAPE_DIRECT,
    SHAPE_FORECAST_ML,
    SUPERVISED_TASK_TYPES,
    available_problem_types,
    bind_role_config,
    family_model_recipes,
    family_preprocessing,
    family_refiners,
    hidden_params,
    is_supervised_trainer,
    pipeline_shape,
    recipe_runtime_available,
)
from backend.app.recommendation.problem_detector import detect_problem


TRANSFORM_CATEGORIES = {"preprocessing", "nlp"}
# Every problem family the agent can plan for (classification, regression, forecasting,
# clustering, anomaly detection, survival, recommendation, market basket, graph, PCA).
SUPPORTED_TASK_TYPES = ALL_PROBLEM_TYPES

# Providers limit tokens per minute (e.g. Groq's free tier allows 8,000 for one request).
# The recipe tools are the bulk of each request, so they are compacted and trimmed to
# this estimated budget. Model, trainer and refiner tools are always kept; preprocessing
# tools are dropped largest-first when the budget is exceeded.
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


# ============================================================================== recipe tools

SELECTION_REASON_PROPERTY = "selection_reason"
_SELECTION_REASON_SCHEMA = {
    "type": "string",
    "description": "One sentence: why this recipe and these settings fit this dataset.",
}


def _recipe_tool_name(recipe_id: str) -> str:
    return f"select_recipe_{recipe_id}"


def _recipe_task_types(recipe_id: str) -> List[str]:
    schema = recipe_registry.get(recipe_id).get_schema()
    task_schema = schema.get("properties", {}).get("task_type", {})
    supported = task_schema.get("enum")
    if isinstance(supported, list):
        return [task for task in SUPERVISED_TASK_TYPES if task in supported]
    return []


def trainer_task_for(problem_type: Optional[str]) -> Optional[str]:
    """The supervised task a trainer runs with inside a problem family."""
    if problem_type in SUPERVISED_TASK_TYPES:
        return problem_type
    if problem_type == "time_series_forecasting":
        return "regression"  # lag-feature forecasting trains a regressor
    return None


def _recipe_parameters(
    recipe_id: str,
    task_type: Optional[str] = None,
) -> Dict[str, Any]:
    """Full JSON schema of a recipe's config, constrained for the agent."""
    recipe = recipe_registry.get(recipe_id)
    schema = _normalize_ui_types(deepcopy(recipe.get_schema()))
    schema.setdefault("additionalProperties", False)
    task_type = trainer_task_for(task_type) if task_type not in SUPERVISED_TASK_TYPES else task_type

    compatible_tasks = _recipe_task_types(recipe_id) if recipe.category == "training" else []
    if compatible_tasks:
        properties = schema.setdefault("properties", {})
        task_schema = properties.setdefault("task_type", {"type": "string"})
        task_schema["enum"] = (
            [task_type] if task_type in compatible_tasks else compatible_tasks
        )
        task_schema["default"] = task_type if task_type in compatible_tasks else (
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


def _tool_parameters(recipe_id: str, task_type: Optional[str] = None) -> Dict[str, Any]:
    """Schema the LLM sees: server-bound column parameters removed, a reason field added."""
    schema = _recipe_parameters(recipe_id, task_type)
    properties = schema.setdefault("properties", {})
    for param in hidden_params(recipe_id):
        properties.pop(param, None)
        if param in schema.get("required", []):
            schema["required"] = [name for name in schema["required"] if name != param]
    if not schema.get("required"):
        schema.pop("required", None)
    properties[SELECTION_REASON_PROPERTY] = dict(_SELECTION_REASON_SCHEMA)
    return schema


def split_selection_reason(arguments: Dict[str, Any]) -> Tuple[Dict[str, Any], Optional[str]]:
    config = dict(arguments)
    reason = config.pop(SELECTION_REASON_PROPERTY, None)
    return config, (str(reason).strip() or None) if reason else None


def supervised_trainers(task_type: Optional[str] = None) -> List[str]:
    return [
        metadata.recipe_id
        for metadata in recipe_registry.list_all(category="training")
        if is_supervised_trainer(metadata.recipe_id)
        and recipe_runtime_available(metadata.recipe_id)
        and (task_type is None or task_type in _recipe_task_types(metadata.recipe_id))
    ]


def _available_task_types() -> List[str]:
    """Problem families with at least one runnable model recipe."""
    return available_problem_types()


def _is_tabular_transform(metadata: Any) -> bool:
    return (
        metadata.category in TRANSFORM_CATEGORIES
        and "dataframe" in metadata.input_types
        and "dataframe" in metadata.output_types
        and metadata.recipe_id not in AGENT_EXCLUDED_RECIPES
    )


def recipe_role(recipe_id: str, problem_type: str) -> str:
    """'model', 'refiner' or 'preprocessing' for a recipe inside a family."""
    if problem_type in SUPERVISED_TASK_TYPES:
        if recipe_id in family_refiners(problem_type):
            return "refiner"
        if is_supervised_trainer(recipe_id):
            return "model"
        return "preprocessing"
    if recipe_id in family_model_recipes(problem_type):
        return "model"
    return "preprocessing"


def family_recipe_ids(problem_type: str) -> Dict[str, List[str]]:
    """Recipe ids per role that the agent may use for one family."""
    if problem_type in SUPERVISED_TASK_TYPES:
        preprocessing = [
            metadata.recipe_id
            for metadata in recipe_registry.list_all()
            if _is_tabular_transform(metadata)
        ]
        return {
            "preprocessing": preprocessing,
            "model": supervised_trainers(problem_type),
            "refiner": family_refiners(problem_type),
        }
    return {
        "preprocessing": family_preprocessing(problem_type) or [],
        "model": family_model_recipes(problem_type),
        "refiner": [],
    }


def _recipe_tool(recipe_id: str, task_type: Optional[str], role: str) -> Dict[str, Any]:
    recipe = recipe_registry.get(recipe_id)
    role_text = {
        "model": "MODEL step",
        "refiner": "optional REFINER that runs after the trainer",
        "preprocessing": "preprocessing step",
    }[role]
    return {
        "type": "function",
        "function": {
            "name": _recipe_tool_name(recipe_id),
            "description": (
                f"Add the {role_text} '{recipe.name}' ({recipe.category}). "
                f"{(recipe.description or '')[:140]}"
            ),
            "parameters": _compact_schema(_tool_parameters(recipe_id, task_type)),
        },
    }


# Preprocessing recipes that a detected dataset trait calls for. They are kept when the tool
# list has to be trimmed to the token budget.
TRAIT_RECIPES: Dict[str, Tuple[str, ...]] = {
    "missing_values": ("missing_value_imputer",),
    "categorical_features": ("categorical_encoder",),
    "high_cardinality_categoricals": ("category_sanitizer",),
    "class_imbalance": ("class_imbalance_resampler",),
    "outliers": ("outlier_handler",),
    "mixed_scales": ("feature_scaler",),
    "free_text": ("text_vectorizer",),
    "datetime_columns": ("parse_date",),
    "wide_dataset": ("feature_selector",),
}


def trait_priority_recipes(traits: Optional[List[Dict[str, str]]]) -> List[str]:
    recipes: List[str] = []
    for item in traits or []:
        for recipe_id in TRAIT_RECIPES.get(item.get("trait", ""), ()):
            if recipe_id not in recipes:
                recipes.append(recipe_id)
    return recipes


EXPLAIN_PLAN_TOOL = {
    "type": "function",
    "function": {
        "name": "explain_plan",
        "description": "Call once with the recipe tools: justify the choices from the dataset traits.",
        "parameters": {
            "type": "object",
            "properties": {
                "problem_type_reason": {"type": "string"},
                "model_choice_reason": {"type": "string"},
                "preprocessing_reason": {"type": "string"},
                "alternatives_considered": {"type": "string"},
                "expected_risks": {"type": "string"},
            },
            "required": ["problem_type_reason", "model_choice_reason"],
            "additionalProperties": False,
        },
    },
}


@timed
def build_agent_tools(
    column_names: List[str],
    task_type: Optional[str] = None,
    target_fixed: bool = False,
    *,
    families: Optional[List[str]] = None,
    include_explain: bool = False,
    include_refiners: bool = True,
    priority_recipes: Optional[List[str]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, str]]:
    """Tools for one planning call.

    task_type fixed -> tools for that family only. Otherwise the recipes of ``families`` are
    offered (default: the two supervised families, the original behaviour) and the model must
    call ``choose_task_type``, whose enum spans every available problem family.
    """
    available = _available_task_types()
    if task_type is not None and task_type not in available:
        raise AgentPlanningError(f"Unsupported problem type '{task_type}'.")
    offered_families = [task_type] if task_type else list(families or SUPERVISED_TASK_TYPES)
    offered_families = [family for family in offered_families if family in available]

    choose_task_type_tool = {
        "type": "function",
        "function": {
            "name": "choose_task_type",
            "description": (
                "Choose the problem type to solve. Use the detector's evidence in "
                "problem_detection; override it only with a reason."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "task_type": {"type": "string", "enum": available},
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
    tools: List[Dict[str, Any]] = [ask_user_tool]
    if task_type is None:
        tools.append(choose_task_type_tool)
    needs_target = any(FAMILIES[family].needs_target for family in offered_families) or task_type is None
    if not target_fixed and needs_target:
        tools.append(choose_target_column_tool)
    if include_explain:
        tools.append(EXPLAIN_PLAN_TOOL)

    tool_recipes: Dict[str, str] = {}
    protected: set = set()
    supervised_offered = [family for family in offered_families if family in SUPERVISED_TASK_TYPES]
    schema_task = task_type if task_type else (
        supervised_offered[0] if len(supervised_offered) == 1 and len(offered_families) == 1 else None
    )
    if schema_task is None and len(offered_families) == 1:
        schema_task = offered_families[0]

    for family in offered_families:
        recipes = family_recipe_ids(family)
        if family in SUPERVISED_TASK_TYPES and task_type is None and len(supervised_offered) > 1:
            # Both supervised families offered: trainers accept either task (original behaviour).
            recipes["model"] = supervised_trainers(None)
        if not include_refiners or task_type is None:
            # Refiners depend on one fixed supervised task; never offer them while it is open.
            recipes["refiner"] = []
        for role in ("preprocessing", "model", "refiner"):
            for recipe_id in recipes[role]:
                name = _recipe_tool_name(recipe_id)
                if name in tool_recipes:
                    if role != "preprocessing":
                        protected.add(name)
                    continue
                try:
                    parameters = _tool_parameters(recipe_id, schema_task)
                    Draft202012Validator.check_schema(parameters)
                except SchemaError as exc:
                    logger.warning(
                        "Skipping recipe '%s' for the agent: invalid tool schema (%s)",
                        recipe_id,
                        exc.message,
                    )
                    continue
                except AgentPlanningError:
                    continue
                tools.append(_recipe_tool(recipe_id, schema_task, role))
                tool_recipes[name] = recipe_id
                if role != "preprocessing":
                    protected.add(name)

    # Keep the request under the provider's tokens-per-minute limit. Model/trainer/refiner tools
    # are never dropped; preprocessing that the dataset traits call for is dropped last, then
    # the core tabular set, then everything else (largest first).
    priority = set(priority_recipes or ())
    total_tokens = sum(_estimate_tokens(tool) for tool in tools)
    if total_tokens > AGENT_TOOL_TOKEN_BUDGET:
        droppable = sorted(
            (
                tool
                for tool in tools
                if tool["function"]["name"] in tool_recipes
                and tool["function"]["name"] not in protected
            ),
            key=lambda tool: (
                tool_recipes[tool["function"]["name"]] in priority,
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
        "Agent tools for %s: %d tools, ~%d estimated tokens (budget %d)",
        offered_families,
        len(tools),
        total_tokens,
        AGENT_TOOL_TOKEN_BUDGET,
    )

    return tools, tool_recipes


# ============================================================================ workflow build

_SERVER_ADDED_NODES = frozenset(
    {"agent_data", "agent_split", "agent_evaluator", "agent_drop_non_features", "agent_lag_features"}
)


def _validated_config(recipe_id: str, config: Dict[str, Any], task_type: str) -> Dict[str, Any]:
    config, _ = split_selection_reason(config)
    try:
        validate(config, _recipe_parameters(recipe_id, task_type))
    except JsonSchemaValidationError as exc:
        raise AgentPlanningError(
            f"Invalid configuration for recipe '{recipe_id}': {exc.message}"
        ) from exc
    return config


def _bind(
    recipe_id: str,
    config: Dict[str, Any],
    task_type: str,
    roles: Optional[Dict[str, Any]],
    previous: List[Tuple[str, Dict[str, Any]]],
) -> Dict[str, Any]:
    if not roles:
        return dict(config)
    bound = bind_role_config(recipe_id, task_type, roles, previous)
    return {**config, **bound}


@timed
def build_agent_workflow(
    dataset_id: str,
    target_column: Optional[str],
    recipe_selections: List[Tuple[str, Dict[str, Any]]],
    task_type: str = "classification",
    column_roles: Optional[Dict[str, Any]] = None,
) -> WorkflowGraph:
    """Build and validate a workflow for any problem family from registered recipes.

    Shapes (see pipeline_families):
      supervised   loader -> prep* -> split -> trainer [-> refiner] -> evaluator
      forecast_ml  loader -> prep* -> lag features -> time split -> regressor -> evaluator
      direct       loader [-> drop identifiers] -> prep* -> model
    """
    if task_type not in FAMILIES:
        raise AgentPlanningError(f"Unsupported problem type '{task_type}'.")
    family = FAMILIES[task_type]
    if recipe_registry.get("model_evaluator") is None:
        raise AgentPlanningError("The model evaluator recipe is not registered.")
    roles = dict(column_roles or {})
    if target_column:
        roles["target"] = target_column
    trainer_task = trainer_task_for(task_type)

    models: List[Tuple[str, Dict[str, Any]]] = []
    refiners: List[Tuple[str, Dict[str, Any]]] = []
    preprocessing: List[Tuple[str, Dict[str, Any]]] = []
    lag_selection: Optional[Tuple[str, Dict[str, Any]]] = None
    for recipe_id, config in recipe_selections:
        recipe = recipe_registry.get(recipe_id)
        if recipe is None:
            raise AgentPlanningError(f"Recipe '{recipe_id}' is not registered.")
        role = recipe_role(recipe_id, task_type)
        if role == "preprocessing":
            allowed = family_recipe_ids(task_type)["preprocessing"]
            if recipe_id not in allowed:
                raise AgentPlanningError(
                    f"Recipe '{recipe_id}' is not supported by the {family.label} planner."
                )
        config = dict(config)
        if role in {"model", "refiner"} and trainer_task and "task_type" in (
            _recipe_parameters(recipe_id, task_type).get("properties", {})
        ):
            config.setdefault("task_type", trainer_task)
        # Server-owned column parameters are injected before validation (they may be required).
        config = _bind(recipe_id, config, task_type, roles, [])
        config = _validated_config(recipe_id, config, task_type)
        if role == "model":
            if is_supervised_trainer(recipe_id) and config.get("task_type") != trainer_task:
                raise AgentPlanningError(
                    f"Trainer '{recipe_id}' must use task type '{trainer_task}'."
                )
            models.append((recipe_id, config))
        elif role == "refiner":
            refiners.append((recipe_id, config))
        elif recipe_id == "lag_feature_engineering":
            lag_selection = (recipe_id, config)
        else:
            preprocessing.append((recipe_id, config))

    if len(models) != 1:
        noun = "trainer" if task_type in SUPERVISED_TASK_TYPES else "model recipe"
        raise AgentPlanningError(f"The plan must select exactly one compatible {noun}.")
    model_id, model_config = models[0]
    shape = pipeline_shape(task_type, model_id)
    if family.needs_target and not target_column:
        raise AgentPlanningError(f"{family.label} requires a target column.")

    nodes = [
        WorkflowNode(
            id="agent_data",
            recipe_id="csv_loader",
            label="Uploaded dataset",
            config={"dataset_id": dataset_id},
        )
    ]
    edges: List[WorkflowEdge] = []
    previous_node = "agent_data"
    applied: List[Tuple[str, Dict[str, Any]]] = []

    def add_node(node_id: str, recipe_id: str, config: Dict[str, Any], label: Optional[str] = None) -> None:
        nonlocal previous_node
        nodes.append(
            WorkflowNode(
                id=node_id,
                recipe_id=recipe_id,
                label=label or recipe_registry.get(recipe_id).name,
                config=config,
            )
        )
        edges.append(WorkflowEdge(source=previous_node, target=node_id))
        previous_node = node_id
        applied.append((recipe_id, config))

    if shape == SHAPE_DIRECT and family.drop_non_features:
        to_drop = [c for c in roles.get("non_feature_columns") or [] if c != target_column]
        if to_drop:
            add_node(
                "agent_drop_non_features",
                "column_selector",
                {"mode": "drop", "columns": list(to_drop)},
                "Drop identifier / date / text columns",
            )

    for index, (recipe_id, config) in enumerate(preprocessing, start=1):
        recipe = recipe_registry.get(recipe_id)
        step_config = _bind(recipe_id, dict(config), task_type, roles, applied)
        if target_column and "target_column" in recipe.get_schema().get("properties", {}):
            step_config.setdefault("target_column", target_column)
        add_node(f"agent_preprocess_{index}", recipe_id, step_config)

    if shape == SHAPE_FORECAST_ML:
        if not roles.get("date"):
            raise AgentPlanningError("Lag-feature forecasting requires a date column.")
        lag_id, lag_config = lag_selection or ("lag_feature_engineering", {})
        lag_node_id = "agent_preprocess_lag" if lag_selection else "agent_lag_features"
        add_node(lag_node_id, lag_id, _bind(lag_id, dict(lag_config), task_type, roles, applied))
    elif lag_selection is not None:
        logger.info("Lag features are only used with lag-feature regressors; ignoring them for '%s'.", model_id)

    if shape == SHAPE_DIRECT:
        add_node("agent_model", model_id, _bind(model_id, dict(model_config), task_type, roles, applied))
    else:
        if shape == SHAPE_FORECAST_ML:
            split_id = "time_series_split"
            split_config = _bind(split_id, {"test_size": 0.2}, task_type, roles, applied)
            split_label = "Chronological train / test split"
        else:
            split_id = "train_test_split"
            split_config = {
                "target_column": target_column,
                "test_size": 0.2,
                "stratify": task_type == "classification",
                "random_state": 42,
            }
            split_label = "Train / test split"
        add_node("agent_split", split_id, split_config, split_label)
        trainer_node = WorkflowNode(
            id="agent_trainer",
            recipe_id=model_id,
            label=recipe_registry.get(model_id).name,
            config=model_config,
        )
        nodes.append(trainer_node)
        edges.append(WorkflowEdge(source="agent_split", target="agent_trainer"))
        model_node = "agent_trainer"
        if refiners:
            refiner_id, refiner_config = refiners[0]
            if len(refiners) > 1:
                logger.info("Planner selected several refiners; keeping '%s'.", refiner_id)
            nodes.append(
                WorkflowNode(
                    id="agent_refiner",
                    recipe_id=refiner_id,
                    label=recipe_registry.get(refiner_id).name,
                    config=refiner_config,
                )
            )
            edges.append(WorkflowEdge(source="agent_trainer", target="agent_refiner"))
            edges.append(WorkflowEdge(source="agent_split", target="agent_refiner"))
            model_node = "agent_refiner"
        nodes.append(
            WorkflowNode(
                id="agent_evaluator",
                recipe_id="model_evaluator",
                label=f"Evaluate {trainer_task} model",
                config={
                    "report_type": (
                        "Regression Diagnostics (MAE, RMSE, R2, MAPE)"
                        if trainer_task == "regression"
                        else "Comprehensive (All Metrics + Confusion Matrix)"
                    )
                },
            )
        )
        edges.append(WorkflowEdge(source="agent_split", target="agent_evaluator"))
        edges.append(WorkflowEdge(source=model_node, target="agent_evaluator"))

    workflow = WorkflowGraph(nodes=nodes, edges=edges)
    diagnostics = workflow.get_diagnostics()
    if not diagnostics["is_valid"]:
        raise AgentPlanningError(
            "The generated recipe workflow is invalid: "
            + " | ".join(
                error["message"] if isinstance(error, dict) else str(error)
                for error in diagnostics["errors"]
            )
        )
    return workflow


# ============================================================================== plan summary

PLAN_SUMMARY_SCHEMA_VERSION = 2
PLAN_SUMMARY_KIND = "pipeline_recommendation_plan"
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
    ("problem_type_reason", "Problem type reason"),
    ("target_column", "Target column reason"),
    ("model_choice_reason", "Model choice reason"),
    ("planner_notes", "Planner notes"),
    ("final_decision", "Reviewer verdict"),
)
_ROLE_KEYS_IN_SUMMARY = (
    "date", "group", "duration", "event", "strata", "user", "item", "rating", "transaction",
    "item_list", "source_node", "target_node", "weight", "feature_columns", "non_feature_columns",
)


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def _pipeline_fingerprint(task_type: str, target_column: Optional[str], steps: List[Dict[str, Any]]) -> str:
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


def summary_roles(column_roles: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        key: value
        for key, value in (column_roles or {}).items()
        if key in _ROLE_KEYS_IN_SUMMARY and value not in (None, "", [])
    }


def _plan_paragraph(
    task_type: str,
    target_column: Optional[str],
    steps: List[Dict[str, Any]],
    dataset_context: Dict[str, Any],
    rationale: Dict[str, Any],
    outcome: Optional[Dict[str, Any]],
    fingerprint: str,
    column_roles: Optional[Dict[str, Any]] = None,
) -> str:
    """One self-contained paragraph that is enough to rebuild the exact pipeline.

    It is generated from the validated workflow (not from model prose), so it cannot drift
    from what was actually built, and it costs no extra LLM call.
    """
    llm_steps = [step for step in steps if step["added_by"] == "llm_tool_call"]
    server_steps = [step for step in steps if step["added_by"] == "server"]
    columns = dataset_context.get("columns") or {}

    if task_type in SUPERVISED_TASK_TYPES:
        parts = [f"Supervised {task_type} pipeline that predicts the target column '{target_column}'."]
    else:
        label = FAMILIES[task_type].label if task_type in FAMILIES else task_type
        parts = [
            f"{label} pipeline (problem type '{task_type}')"
            + (f" that models the target column '{target_column}'." if target_column else ".")
        ]
        roles = summary_roles(column_roles)
        if roles:
            parts.append(f"Column roles: {_canonical_json(roles)}.")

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
    target_column: Optional[str],
    dataset_context: Dict[str, Any],
    rationale: Optional[Dict[str, Any]] = None,
    outcome: Optional[Dict[str, Any]] = None,
    source: str = "initial_plan",
    user_request: Optional[str] = None,
    column_roles: Optional[Dict[str, Any]] = None,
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

    rationale = {
        key: value
        for key, value in (rationale or {}).items()
        if value and isinstance(value, (str, int, float))
    }
    columns = dataset_context.get("columns") or {}
    fingerprint = _pipeline_fingerprint(task_type, target_column, steps)

    summary: Dict[str, Any] = {
        "schema_version": PLAN_SUMMARY_SCHEMA_VERSION,
        "kind": PLAN_SUMMARY_KIND,
        "source": source,
        "fingerprint": fingerprint,
        "user_request": (user_request or "")[:_MAX_STORED_REQUEST_CHARS] or None,
        "llm_summary": _plan_paragraph(
            task_type, target_column, steps, dataset_context, rationale, outcome, fingerprint,
            column_roles,
        ),
        "pipeline": " -> ".join(step["recipe_id"] for step in steps),
        "replay_instructions": REPLAY_INSTRUCTIONS,
        "task_type": task_type,
        "problem_type": task_type,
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
    roles = summary_roles(column_roles)
    if roles and task_type not in SUPERVISED_TASK_TYPES:
        summary["column_roles"] = roles
    if rationale:
        summary["rationale"] = rationale
    if outcome:
        summary["outcome"] = outcome
    return summary


# ================================================================================== planner


def _slim_detection(detection: Dict[str, Any]) -> Dict[str, Any]:
    """What the LLM sees from the detector: names and aggregates only."""
    roles = {
        key: value
        for key, value in (detection.get("column_roles") or {}).items()
        if key not in {"feature_columns", "non_feature_columns"}
    }
    return {
        "detected_problem_type": detection.get("detected_problem_type"),
        "confidence": detection.get("confidence"),
        "ambiguous": detection.get("ambiguous"),
        "top_candidates": [
            {
                "problem_type": candidate["problem_type"],
                "score": candidate["score"],
                "evidence": candidate["evidence"][:4],
            }
            for candidate in (detection.get("candidates") or [])[:3]
        ],
        "suggested_target_column": detection.get("target_column"),
        "column_roles": roles,
        "dataset_traits": detection.get("dataset_traits") or [],
    }


def public_detection(detection: Dict[str, Any]) -> Dict[str, Any]:
    """Detector output for API responses (drops the per-column profile)."""
    return {key: value for key, value in detection.items() if key != "column_profile"}


def _planner_system_prompt(
    task_instruction: str,
    target_instruction: str,
    family_key: Optional[str],
) -> str:
    family_text = ""
    if family_key:
        family = FAMILIES[family_key]
        family_text = (
            f" The problem family is '{family_key}' ({family.label}): {family.description} "
            + family.metric_guidance
            + " "
        )
        if family_key not in SUPERVISED_TASK_TYPES:
            family_text += (
                "Select zero or more preprocessing steps and exactly ONE model recipe. Dataset "
                "column parameters (dates, ids, users, items, durations, events, feature lists) "
                "are bound by the server from the detected column roles, so you only choose "
                "recipes and their hyper-parameters. "
            )
    return (
        "You are a constrained machine-learning pipeline planner. Use the supplied recipe tools "
        "to select zero or more preprocessing steps followed by exactly one compatible model "
        "recipe (for supervised problems: exactly one trainer, optionally one refiner such as "
        "hyperparameter tuning or calibration). The server adds dataset loading and, for "
        "supervised problems, the train/test split and evaluation. Tool calls only draft a plan; "
        "they do not execute recipes. Never claim a model has been trained or saved. "
        + family_text
        + "A deterministic problem detector has already analysed the dataset: its result is in "
        "problem_detection (candidate problem types with evidence, suggested target, column "
        "roles, dataset traits). Base every choice on that evidence and on the dataset profile: "
        "row count, feature types, missing values, cardinality, class balance, skew. Do not "
        "always choose the same model, do not pick the first tool, and do not choose randomly. "
        "If the user names a specific model, use it. Fill selection_reason in every recipe tool "
        "with one sentence tying the choice to a dataset trait, and call explain_plan once to "
        "justify the problem type, the model and the alternatives you rejected. "
        "Avoid target encoding because it can leak labels. For classification, do not choose a "
        "numeric target with many unique values without asking. For regression, require a "
        "numeric target. Do not request or infer raw data values. "
        + task_instruction
        + " "
        + target_instruction
    )


def _parse_planner_calls(
    tool_calls: List[Any],
    tool_schemas: Dict[str, Any],
    tool_recipes: Dict[str, str],
) -> Dict[str, Any]:
    parsed: Dict[str, Any] = {
        "questions": [],
        "task_types": [],
        "targets": [],
        "selections": [],
        "reasons": {},
        "explanation": {},
    }
    used_recipe_ids = set()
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
            parsed["questions"].append(
                {"question": arguments["question"], "reason": arguments["reason"]}
            )
        elif function_name == "choose_task_type":
            parsed["task_types"].append((arguments["task_type"], arguments.get("reason")))
        elif function_name == "choose_target_column":
            parsed["targets"].append((arguments["column"], arguments.get("reason")))
        elif function_name == "explain_plan":
            parsed["explanation"].update({k: v for k, v in arguments.items() if v})
        elif function_name in tool_recipes:
            recipe_id = tool_recipes[function_name]
            if recipe_id in used_recipe_ids:
                # Models sometimes emit the same tool call twice in one response.
                logger.warning(
                    "Planner selected recipe '%s' more than once; ignoring the duplicate.",
                    recipe_id,
                )
                continue
            used_recipe_ids.add(recipe_id)
            config, reason = split_selection_reason(arguments)
            parsed["selections"].append((recipe_id, config))
            if reason:
                parsed["reasons"][recipe_id] = reason
        else:
            raise AgentPlanningError("OpenAI returned a tool that is not available to the planner.")
    return parsed


def _clarification(questions: List[Dict[str, Any]], detection: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    result: Dict[str, Any] = {"status": "needs_clarification", "questions": questions}
    if detection is not None:
        result["problem_detection"] = public_detection(detection)
        suggestions = [q.get("suggested_problem_type") for q in questions if q.get("suggested_problem_type")]
        if suggestions:
            result["suggested_problem_type"] = suggestions[0]
    return result


def default_model_recipe(problem_type: str, row_count: int) -> Optional[str]:
    """A robust model recipe for a family, used only when the LLM selects none."""
    if problem_type in SUPERVISED_TASK_TYPES or problem_type == "time_series_forecasting":
        candidates = (
            family_model_recipes(problem_type)
            if problem_type == "time_series_forecasting"
            else supervised_trainers(problem_type)
        )
        preference = (
            ["linear_trainer", "random_forest_trainer"]
            if row_count and row_count < 200
            else ["random_forest_trainer", "lightgbm_trainer", "linear_trainer"]
        )
        if problem_type == "time_series_forecasting":
            preference = ["arima_forecaster", "random_forest_trainer", "lightgbm_trainer"]
        for recipe_id in preference:
            if recipe_id in candidates:
                return recipe_id
        return candidates[0] if candidates else None
    models = family_model_recipes(problem_type)
    return models[0] if models else None


def recipe_reason_list(
    selections: List[Tuple[str, Dict[str, Any]]],
    reasons: Dict[str, str],
    problem_type: str,
) -> List[Dict[str, Any]]:
    return [
        {
            "recipe_id": recipe_id,
            "role": recipe_role(recipe_id, problem_type),
            "config": config,
            "reason": reasons.get(recipe_id) or "No reason was given by the model.",
        }
        for recipe_id, config in selections
    ]


@timed
async def _create_agent_plan(
    dataset_id: str,
    dataset_context: Dict[str, Any],
    user_request: str,
    requested_target: Optional[str],
    requested_task_type: Optional[str] = None,
    dataframe: Optional[pd.DataFrame] = None,
    column_roles: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    column_names = list(dataset_context["columns"])

    # ---- 1. Deterministic problem framing ---------------------------------------------------
    try:
        detection = detect_problem(
            dataframe=dataframe,
            dataset_context=dataset_context,
            user_request=user_request,
            requested_target=requested_target,
            requested_problem_type=requested_task_type,
            column_role_overrides=column_roles,
        )
    except ValueError as exc:
        raise AgentPlanningError(str(exc)) from exc
    if requested_task_type and detection["issues"]:
        # The user fixed the problem type and it conflicts with the data: ask before any LLM call.
        return _clarification(detection["issues"], detection)

    if requested_task_type:
        offered = [requested_task_type]
    else:
        top = detection["detected_problem_type"]
        offered = list(SUPERVISED_TASK_TYPES) if top in SUPERVISED_TASK_TYPES else [top]
        if top not in _available_task_types():
            offered = list(SUPERVISED_TASK_TYPES)

    logger.info("========== AGENT PLANNER DEBUG ==========")
    logger.info(
        "Requested problem type: %s | detected: %s (confidence %s, ambiguous %s) | offered families: %s",
        requested_task_type,
        detection["detected_problem_type"],
        detection["confidence"],
        detection["ambiguous"],
        offered,
    )

    async def plan_call(fixed_type: Optional[str], families: List[str], extra_messages: List[Dict[str, Any]]):
        tools, tool_recipes = build_agent_tools(
            column_names,
            fixed_type,
            target_fixed=bool(requested_target),
            families=families,
            include_explain=True,
            # Tuning / calibration refine a baseline, so the reviewer proposes them in later
            # iterations once a first result exists; this also keeps the first call in budget.
            include_refiners=False,
            priority_recipes=trait_priority_recipes(detection.get("dataset_traits")),
        )
        tool_schemas = {tool["function"]["name"]: tool["function"]["parameters"] for tool in tools}
        model_tool_names = [
            name
            for name, recipe_id in tool_recipes.items()
            if any(recipe_role(recipe_id, family) == "model" for family in families)
        ]
        if fixed_type:
            task_instruction = (
                f"The problem type is fixed to '{fixed_type}'. Use it and do not select a different one."
            )
        else:
            task_instruction = (
                f"Select the problem type with choose_task_type from: {_available_task_types()}. "
                f"The detector suggests '{detection['detected_problem_type']}'"
                + (" but is not sure; decide from the request and the evidence." if detection["ambiguous"] else ".")
                + f" Recipe tools are currently offered for {families}; if you choose another problem "
                "type, call only choose_task_type (and explain_plan) and you will get its recipes next."
            )
        if requested_target:
            target_instruction = (
                f"The user explicitly selected target column '{requested_target}'. "
                "Use it and do not select a different target."
            )
        elif detection.get("target_column"):
            target_instruction = (
                f"The detector suggests target column '{detection['target_column']}'. Confirm it with "
                "choose_target_column or choose a better one; call ask_user if the intent is ambiguous."
            )
        else:
            target_instruction = (
                "Select a target column with choose_target_column only if the problem needs one. "
                "If the user's intent is ambiguous, call ask_user instead."
            )
        messages = [
            {
                "role": "system",
                "content": _planner_system_prompt(
                    task_instruction, target_instruction, fixed_type or (families[0] if len(families) == 1 else None)
                ),
            },
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "request": user_request,
                        "dataset_profile": dataset_context,
                        "problem_detection": _slim_detection(detection),
                    },
                    ensure_ascii=True,
                ),
            },
            *extra_messages,
        ]
        completion = await _request_agent_tools(
            messages=messages,
            tools=tools,
            operation="create a pipeline plan",
        )
        if not completion.choices or not completion.choices[0].message.tool_calls:
            raise AgentPlanningError("The model returned no recipe selections for the pipeline plan.")
        message = completion.choices[0].message
        tool_calls = list(message.tool_calls)
        logger.info(
            "Agent tool calls: %s",
            [{"name": c.function.name, "arguments": c.function.arguments} for c in tool_calls],
        )

        picked_model = any(tc.function.name in model_tool_names for tc in tool_calls)
        asked_user = any(tc.function.name == "ask_user" for tc in tool_calls)
        switched_family = any(
            tc.function.name == "choose_task_type"
            and json.loads(tc.function.arguments or "{}").get("task_type") not in families
            for tc in tool_calls
        )
        if not picked_model and not asked_user and not switched_family and model_tool_names:
            # Many models (e.g. Groq-hosted Llama) answer with a single tool call per response,
            # often just choose_task_type. Follow up instead of failing:
            #   1) same recipe tools, framing settled: pick preprocessing + one model;
            #   2) model tools ONLY (tool_choice=required leaves no way out but a model).
            settled = []
            for tc in tool_calls:
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    continue
                if tc.function.name == "choose_task_type":
                    settled.append(f"problem type '{args.get('task_type')}'")
                elif tc.function.name == "choose_target_column":
                    settled.append(f"target column '{args.get('column')}'")
            settled_text = ", ".join(settled) or "the problem framing"
            follow_ups = [
                (
                    [
                        t for t in tools
                        if t["function"]["name"] in tool_recipes
                        or t["function"]["name"] == "explain_plan"
                    ],
                    f"Already decided: {settled_text}. Now, in this one response, call the "
                    "preprocessing recipe tools you need (possibly none) AND exactly one "
                    "model/trainer recipe tool, filling selection_reason in each, plus explain_plan.",
                    "select recipes",
                ),
                (
                    [t for t in tools if t["function"]["name"] in model_tool_names],
                    f"Already decided: {settled_text}. Call exactly one model/trainer recipe tool "
                    "now and fill its selection_reason with why it suits this dataset.",
                    "select a trainer",
                ),
            ]
            for follow_tools, instruction, operation in follow_ups:
                logger.info("No model recipe selected yet; follow-up call: %s.", operation)
                retry = await _request_agent_tools(
                    messages=messages + [{"role": "system", "content": instruction}],
                    tools=follow_tools,
                    operation=operation,
                )
                retry_calls = (
                    list(retry.choices[0].message.tool_calls)
                    if retry.choices and retry.choices[0].message.tool_calls
                    else []
                )
                logger.info(
                    "Agent follow-up tool calls: %s",
                    [{"name": c.function.name, "arguments": c.function.arguments} for c in retry_calls],
                )
                tool_calls.extend(retry_calls)
                if any(tc.function.name in model_tool_names for tc in retry_calls):
                    break
        return _parse_planner_calls(tool_calls, tool_schemas, tool_recipes), message.content

    parsed, planner_notes = await plan_call(requested_task_type, offered, [])
    if parsed["questions"]:
        return _clarification(parsed["questions"], detection)

    # ---- 2. Resolve the problem type -----------------------------------------------------
    rationale: Dict[str, Any] = {}
    selected_task_type = requested_task_type
    for task, reason in parsed["task_types"]:
        if task not in _available_task_types():
            raise AgentPlanningError("OpenAI selected a task type that is not supported.")
        if requested_task_type and task != requested_task_type:
            raise AgentPlanningError("OpenAI did not use the explicitly requested task type.")
        if selected_task_type and task != selected_task_type:
            raise AgentPlanningError("OpenAI returned conflicting task types.")
        selected_task_type = task
        rationale["task_type"] = reason
    problem_type_source = "user" if requested_task_type else "llm"
    if not selected_task_type:
        if detection["ambiguous"]:
            return _clarification(
                [
                    {
                        "question": "Which kind of problem should be solved? "
                        + ", ".join(c["problem_type"] for c in detection["candidates"][:3]),
                        "reason": "The request and dataset profile do not make the problem type clear.",
                    }
                ],
                detection,
            )
        selected_task_type = detection["detected_problem_type"]
        problem_type_source = "detected"
        rationale["task_type"] = "; ".join(detection["candidates"][0]["evidence"])

    if selected_task_type not in offered:
        # The LLM re-framed the problem: plan again with that family's recipes only.
        logger.info("Planner switched problem type to '%s'; planning with its recipes.", selected_task_type)
        switch_note = {
            "role": "system",
            "content": (
                f"You chose problem type '{selected_task_type}' because: {rationale.get('task_type')}. "
                "Now select its recipes."
            ),
        }
        reparsed, planner_notes = await plan_call(selected_task_type, [selected_task_type], [switch_note])
        if reparsed["questions"]:
            return _clarification(reparsed["questions"], detection)
        reparsed["targets"] = parsed["targets"] + reparsed["targets"]
        reparsed["explanation"] = {**parsed["explanation"], **reparsed["explanation"]}
        parsed = reparsed

    family = FAMILIES[selected_task_type]

    # ---- 3. Resolve the target ------------------------------------------------------------
    selected_target = requested_target
    for column, reason in parsed["targets"]:
        if column not in column_names:
            raise AgentPlanningError("OpenAI selected a target column not present in the dataset.")
        if requested_target and column != requested_target:
            raise AgentPlanningError("OpenAI did not use the explicitly requested target column.")
        if selected_target and column != selected_target:
            raise AgentPlanningError("OpenAI returned conflicting target columns.")
        selected_target = column
        rationale["target_column"] = reason
    if not family.needs_target:
        selected_target = None
    elif not selected_target:
        selected_target = detection.get("target_column")
        if selected_target:
            rationale.setdefault("target_column", f"suggested by the detector ({detection.get('target_strength')} signal)")
    if family.needs_target and not selected_target:
        return _clarification(
            [
                {
                    "question": "Which column should the model predict?",
                    "reason": f"{family.label} requires a target column.",
                }
            ],
            detection,
        )

    # ---- 4. Deterministic guard on the final framing ---------------------------------------
    final_detection = detect_problem(
        dataframe=dataframe,
        dataset_context=dataset_context,
        user_request=user_request,
        requested_target=selected_target,
        requested_problem_type=selected_task_type,
        column_role_overrides=column_roles,
    )
    final_detection["detected_problem_type"] = detection["detected_problem_type"]
    final_detection["candidates"] = detection["candidates"]
    final_detection["confidence"] = detection["confidence"]
    final_detection["ambiguous"] = detection["ambiguous"]
    final_detection["problem_type_source"] = problem_type_source
    if final_detection["issues"]:
        return _clarification(final_detection["issues"], final_detection)
    roles = final_detection["column_roles"]

    recipe_selections = parsed["selections"]
    fallback_note = None
    if not any(recipe_role(r, selected_task_type) == "model" for r, _ in recipe_selections):
        fallback = default_model_recipe(selected_task_type, detection.get("row_count") or 0)
        if fallback is None:
            raise AgentPlanningError("The plan must select exactly one compatible trainer.")
        recipe_selections = [*recipe_selections, (fallback, {})]
        parsed["reasons"][fallback] = (
            "Server fallback: the model did not choose a model recipe, so a robust default "
            "for this problem type and data size was used."
        )
        fallback_note = (
            f"The LLM did not select a model recipe; the server used '{fallback}' as a default. "
            "The reflexive loop can still replace it in later iterations."
        )
        logger.warning("Planner selected no model recipe; falling back to '%s'.", fallback)
    trainer_task = trainer_task_for(selected_task_type)
    if trainer_task and len(offered) > 1:
        # Both supervised families were offered, so trainer schemas allowed either task; align
        # them with the task that was finally chosen.
        recipe_selections = [
            (recipe_id, {**config, "task_type": trainer_task})
            if "task_type" in config and recipe_role(recipe_id, selected_task_type) in {"model", "refiner"}
            else (recipe_id, config)
            for recipe_id, config in recipe_selections
        ]
    explanation = parsed["explanation"]
    logger.info("========== AGENT SELECTION DEBUG ==========")
    logger.info("Selected problem type: %s (source %s)", selected_task_type, problem_type_source)
    logger.info("Selected target column: %s", selected_target)
    logger.info("All recipes selected by agent: %s", recipe_selections)

    workflow = build_agent_workflow(
        dataset_id=dataset_id,
        target_column=selected_target,
        recipe_selections=recipe_selections,
        task_type=selected_task_type,
        column_roles=roles,
    )
    workflow_dump = workflow.model_dump()
    plan_rationale = {
        **rationale,
        **{key: value for key, value in explanation.items() if isinstance(value, str)},
        "planner_notes": planner_notes,
    }
    plan_summary = build_plan_summary(
        workflow_dump,
        selected_task_type,
        selected_target,
        dataset_context,
        rationale=plan_rationale,
        user_request=user_request,
        column_roles=roles,
    )
    notes = []
    if any(
        recipe_role(recipe_id, selected_task_type) == "preprocessing"
        for recipe_id, _ in recipe_selections
    ) and selected_task_type in SUPERVISED_TASK_TYPES:
        notes.append(
            "Some preprocessing recipes learn values before the train/test split in the current engine; "
            "evaluation scores may be optimistic when those recipes are selected."
        )
    if fallback_note:
        notes.append(fallback_note)
    if not family.score_metrics:
        notes.append(
            f"{family.label} has no ground-truth metric; attempts are compared by the reviewer's judgement."
        )
    return {
        "status": "ready_for_review",
        "task_type": selected_task_type,
        "problem_type": selected_task_type,
        "problem_type_source": problem_type_source,
        "target_column": selected_target,
        "column_roles": roles,
        "problem_detection": public_detection(final_detection),
        "recipe_reasons": recipe_reason_list(recipe_selections, parsed["reasons"], selected_task_type),
        "plan_rationale": {k: v for k, v in plan_rationale.items() if v},
        "summary": plan_summary["llm_summary"],
        "workflow": workflow_dump,
        "plan_summary": plan_summary,
        "validation": workflow.get_diagnostics(),
        "notes": notes,
        "execution_endpoint": "/api/v1/workflows/execute",
        "approval_required": True,
    }


async def create_agent_plan(
    dataset_id: str,
    dataset_context: Dict[str, Any],
    user_request: str,
    requested_target: Optional[str],
    requested_task_type: Optional[str] = None,
    dataframe: Optional[pd.DataFrame] = None,
    column_roles: Optional[Dict[str, Any]] = None,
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
            dataframe=dataframe,
            column_roles=column_roles,
        )
        if owns_telemetry:
            plan = {**plan, **telemetry.snapshot()}
    return plan