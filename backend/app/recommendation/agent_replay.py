"""Recreate a saved pipeline from its summary paragraph.

The saved summary (see ``_plan_paragraph`` in agent_service.py) contains everything needed:
task type, target column, and every planned step with its exact arguments. This module:

1. parses the paragraph back into a spec (``parse_plan_summary``),
2. checks the spec fits the chosen dataset and the current recipe catalog,
3. rebuilds the workflow, either
   * ``llm``    - asks the model to call exactly the saved tools (one LLM call, only those
                  tools offered), and accepts its answer only if it matches the spec exactly;
   * ``direct`` - rebuilds straight from the parsed spec, no LLM, always exact;
   * ``auto``   - tries ``llm`` first and falls back to ``direct`` if the model is
                  unavailable or does not reproduce the pipeline exactly,
4. proves the result by comparing the rebuilt pipeline's fingerprint with the saved one.
"""

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Tuple

from jsonschema import ValidationError as JsonSchemaValidationError, validate

from backend.app.core.logging import logger
from backend.app.recipes.base.registry import recipe_registry
from backend.app.recommendation.agent_audit_log import audit
from backend.app.recommendation.agent_service import (
    AgentConfigurationError,
    AgentPlanningError,
    SUPPORTED_TASK_TYPES,
    _canonical_json,
    _compact_schema,
    _recipe_parameters,
    _recipe_tool_name,
    _request_agent_tools,
    agent_provider_available,
    build_agent_workflow,
    build_plan_summary,
)
from backend.app.recommendation.agent_telemetry import current_telemetry, telemetry_run, track

ReplayMode = Literal["auto", "llm", "direct"]


class AgentReplayError(Exception):
    """The saved summary cannot be replayed (unreadable, or it does not fit the dataset/catalog)."""


class AgentReplayMismatchError(AgentPlanningError):
    """The model did not reproduce the saved pipeline exactly."""


@dataclass(frozen=True)
class ReplayStep:
    recipe_id: str
    arguments: Dict[str, Any]


@dataclass(frozen=True)
class ReplaySpec:
    task_type: str
    target_column: Optional[str]
    steps: List[ReplayStep]
    fingerprint: Optional[str]
    column_roles: Optional[Dict[str, Any]] = None


_STEPS_MARKER = "Planned steps, in this order: "
_HEADER_RE = re.compile(
    r"Supervised (\w+) pipeline that predicts the target column '(.*?)'\.\s+(?:It was planned|Planned steps)"
)
# Non-supervised families: "<Label> pipeline (problem type 'clustering') [that models the target column 'x']."
_FAMILY_HEADER_RE = re.compile(
    r"pipeline \(problem type '(\w+)'\)(?: that models the target column '(.*?)')?\."
)
_ROLES_MARKER = "Column roles: "
_STEP_RE = re.compile(r"(\d+)\) (\S+) \(tool (\S+)\) with exactly these arguments ")
_FINGERPRINT_RE = re.compile(r"Pipeline fingerprint: ([0-9a-f]{8,64})")
_UNREADABLE = "This summary does not follow the expected format, so it cannot be replayed."


def parse_plan_summary(text: str) -> ReplaySpec:
    """Read task type, target, steps and fingerprint back out of a saved summary paragraph."""
    if not text or not text.strip():
        raise AgentReplayError("The saved summary is empty.")
    header = _HEADER_RE.search(text) or _FAMILY_HEADER_RE.search(text)
    start = text.find(_STEPS_MARKER)
    if not header or start < 0:
        raise AgentReplayError(_UNREADABLE)
    task_type, target_column = header.group(1), header.group(2)
    if task_type not in SUPPORTED_TASK_TYPES:
        raise AgentReplayError(f"Unsupported task type '{task_type}' in the saved summary.")

    decoder = json.JSONDecoder()
    column_roles: Optional[Dict[str, Any]] = None
    roles_at = text.find(_ROLES_MARKER)
    if 0 <= roles_at < start:
        try:
            column_roles, _ = decoder.raw_decode(text, roles_at + len(_ROLES_MARKER))
        except json.JSONDecodeError as exc:
            raise AgentReplayError("Could not read the column roles in the saved summary.") from exc
    position = start + len(_STEPS_MARKER)
    steps: List[ReplayStep] = []
    while True:
        match = _STEP_RE.match(text, position)
        if not match:
            break
        if int(match.group(1)) != len(steps) + 1:
            raise AgentReplayError("The planned steps in the saved summary are not numbered in order.")
        try:
            arguments, end = decoder.raw_decode(text, match.end())
        except json.JSONDecodeError as exc:
            raise AgentReplayError(
                f"Could not read the arguments of step {match.group(1)} in the saved summary."
            ) from exc
        if not isinstance(arguments, dict):
            raise AgentReplayError(f"Step {match.group(1)} arguments in the saved summary are not an object.")
        steps.append(ReplayStep(match.group(2), arguments))
        position = end
        if text.startswith("; ", position):
            position += 2
            continue
        break
    if not steps:
        raise AgentReplayError(_UNREADABLE)

    fingerprint = _FINGERPRINT_RE.search(text)
    return ReplaySpec(
        task_type,
        target_column,
        steps,
        fingerprint.group(1) if fingerprint else None,
        column_roles if isinstance(column_roles, dict) else None,
    )


def _check_spec(spec: ReplaySpec, dataset_context: Dict[str, Any]) -> None:
    """The saved plan must fit the catalog and the dataset it is being applied to."""
    for step in spec.steps:
        if recipe_registry.get(step.recipe_id) is None:
            raise AgentReplayError(
                f"Recipe '{step.recipe_id}' from this summary is no longer registered."
            )
    columns = set((dataset_context.get("columns") or {}).keys())
    needed = [spec.target_column] if spec.target_column else []
    for value in (spec.column_roles or {}).values():
        if isinstance(value, str):
            needed.append(value)
    for step in spec.steps:
        if isinstance(step.arguments.get("columns"), list):
            needed.extend(step.arguments["columns"])
        if isinstance(step.arguments.get("target_column"), str):
            needed.append(step.arguments["target_column"])
    missing = sorted({c for c in needed if isinstance(c, str) and c not in columns})
    if missing:
        raise AgentReplayError(
            "This saved plan needs columns that the chosen dataset does not have: "
            + ", ".join(missing)
        )


_REPLAY_SYSTEM_PROMPT = (
    "You are a pipeline replay executor. The user message holds the saved summary of a finished "
    "pipeline plan. Recreate exactly that pipeline: call exactly the recipe tools named under "
    "'Planned steps', once each, in the listed order, with exactly the arguments given there. "
    "Do not analyze the dataset, do not add, remove, reorder or change any step or argument, and "
    "do not call a tool for the nodes the summary says the server adds by itself. "
    "Respond only by calling tools."
)


def _replay_tools(spec: ReplaySpec) -> List[Dict[str, Any]]:
    tools = []
    for step in spec.steps:
        recipe = recipe_registry.get(step.recipe_id)
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": _recipe_tool_name(step.recipe_id),
                    "description": f"Add the registered {recipe.category} recipe '{recipe.name}'.",
                    "parameters": _compact_schema(_recipe_parameters(step.recipe_id, spec.task_type)),
                },
            }
        )
    return tools


def _read_tool_calls(completion: Any, schemas: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any]]]:
    """Tool calls from one model answer, checked against the offered tools' schemas."""
    tool_calls = completion.choices[0].message.tool_calls if completion.choices else None
    if not tool_calls:
        raise AgentReplayMismatchError("The model returned no tool calls for the replay.")
    calls: List[Tuple[str, Dict[str, Any]]] = []
    for tool_call in tool_calls:
        name = tool_call.function.name
        try:
            arguments = json.loads(tool_call.function.arguments)
        except json.JSONDecodeError as exc:
            raise AgentReplayMismatchError("The model returned malformed tool arguments.") from exc
        if not isinstance(arguments, dict) or name not in schemas:
            raise AgentReplayMismatchError("The model returned an unexpected tool call.")
        try:
            validate(arguments, schemas[name])
        except JsonSchemaValidationError as exc:
            raise AgentReplayMismatchError("The model returned invalid tool arguments.") from exc
        calls.append((name, arguments))
    return calls


async def _replay_with_llm(spec: ReplaySpec, summary_text: str) -> List[Tuple[str, Dict[str, Any]]]:
    """Ask the model for the saved steps. Returns the selections only if they are exact.

    Models often answer with just the first tool call even when several are needed (the planner
    sees the same). So the model is asked again for whatever is still missing, offering only the
    remaining tools, until every saved step has been produced, in order and with exact arguments.
    A wrong tool, order or argument at any point is a mismatch.
    """
    tools = _replay_tools(spec)
    schemas = {tool["function"]["name"]: tool["function"]["parameters"] for tool in tools}
    expected = [(_recipe_tool_name(step.recipe_id), step.arguments) for step in spec.steps]
    base_messages = [
        {"role": "system", "content": _REPLAY_SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps({"saved_summary": summary_text}, ensure_ascii=True)},
    ]

    collected: List[Tuple[str, Dict[str, Any]]] = []
    while len(collected) < len(expected):
        messages = base_messages
        if collected:
            messages = base_messages + [
                {
                    "role": "system",
                    "content": (
                        "Already recorded, in order: "
                        + ", ".join(name for name, _ in collected)
                        + ". Now call the remaining tools, in the listed order, with exactly the "
                        "arguments given in the saved summary."
                    ),
                }
            ]
        completion = await _request_agent_tools(
            messages=messages,
            tools=tools[len(collected):],  # only the steps still missing
            operation="replay a saved pipeline" if not collected else "replay the remaining steps",
        )
        for call in _read_tool_calls(completion, schemas):
            index = len(collected)
            if index >= len(expected) or _canonical_json(call) != _canonical_json(expected[index]):
                raise AgentReplayMismatchError(
                    "The model did not reproduce the saved pipeline exactly (different tools, order or arguments)."
                )
            collected.append(call)
    return [(step.recipe_id, arguments) for step, (_, arguments) in zip(spec.steps, collected)]


async def _replay(
    *,
    summary_id: Optional[int],
    summary_text: str,
    expected_fingerprint: Optional[str],
    dataset_id: str,
    dataset_context: Dict[str, Any],
    user_request: Optional[str],
    mode: str,
) -> Dict[str, Any]:
    with track("parse_plan_summary"):
        spec = parse_plan_summary(summary_text)
    _check_spec(spec, dataset_context)
    expected = expected_fingerprint or spec.fingerprint

    selections: Optional[List[Tuple[str, Dict[str, Any]]]] = None
    mode_used = "direct"
    fallback_reason: Optional[str] = None
    if mode in ("auto", "llm"):
        try:
            if not agent_provider_available():
                raise AgentConfigurationError(
                    "No recommendation-agent provider is configured. Set OPENAI_API_KEY or GROQ_API_KEY."
                )
            with track("replay_with_llm"):
                selections = await _replay_with_llm(spec, summary_text)
            mode_used = "llm"
        except AgentPlanningError as exc:
            if mode == "llm":
                raise
            fallback_reason = str(exc)
            logger.warning(f"Replay of summary {summary_id}: LLM path failed ({exc}); rebuilding directly.")
            audit("replay_llm_fallback", summary_id=summary_id, reason=fallback_reason)
    if selections is None:
        selections = [(step.recipe_id, dict(step.arguments)) for step in spec.steps]

    try:
        workflow = build_agent_workflow(
            dataset_id=dataset_id,
            target_column=spec.target_column,
            recipe_selections=selections,
            task_type=spec.task_type,
            column_roles=spec.column_roles,
        )
    except AgentPlanningError as exc:
        raise AgentReplayError(f"The saved pipeline can no longer be built: {exc}") from exc

    workflow_dump = workflow.model_dump()
    plan_summary = build_plan_summary(
        workflow_dump,
        spec.task_type,
        spec.target_column,
        dataset_context,
        source="replay",
        user_request=user_request,
        column_roles=spec.column_roles,
    )
    actual = plan_summary["fingerprint"]
    verified = expected is not None and actual == expected
    notes: List[str] = []
    if expected is None:
        notes.append("This summary has no fingerprint, so the rebuilt pipeline could not be verified.")
    elif not verified:
        notes.append(
            "The rebuilt pipeline differs from the saved one (fingerprint mismatch). Recipes or their "
            "defaults may have changed since the summary was saved; review it before running."
        )

    return {
        "status": "ready_for_review",
        "task_type": spec.task_type,
        "target_column": spec.target_column,
        "summary": plan_summary["llm_summary"],
        "workflow": workflow_dump,
        "plan_summary": plan_summary,
        "validation": workflow.get_diagnostics(),
        "replay": {
            "summary_id": summary_id,
            "mode_requested": mode,
            "mode_used": mode_used,
            "verified": verified,
            "fingerprint_expected": expected,
            "fingerprint_actual": actual,
            "fallback_reason": fallback_reason,
        },
        "notes": notes,
        "execution_endpoint": "/api/v1/workflows/execute",
        "approval_required": True,
    }


async def replay_agent_plan(
    *,
    summary_id: Optional[int],
    summary_text: str,
    expected_fingerprint: Optional[str],
    dataset_id: str,
    dataset_context: Dict[str, Any],
    user_request: Optional[str] = None,
    mode: ReplayMode = "auto",
) -> Dict[str, Any]:
    """Rebuild a saved pipeline. Adds ``llm`` and ``latency`` objects when called on its own."""
    owns_telemetry = current_telemetry() is None
    with telemetry_run() as telemetry:
        result = await _replay(
            summary_id=summary_id,
            summary_text=summary_text,
            expected_fingerprint=expected_fingerprint,
            dataset_id=dataset_id,
            dataset_context=dataset_context,
            user_request=user_request,
            mode=mode,
        )
        if owns_telemetry:
            result = {**result, **telemetry.snapshot()}
    return result