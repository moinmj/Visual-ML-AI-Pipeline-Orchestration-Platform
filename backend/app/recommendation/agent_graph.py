"""Plan -> execute -> reflect -> revise loop (LangGraph) for every problem family.

Graph:  planner_agent -> execute_pipeline -> evaluator_reviser_agent -> (revise_pipeline ->
        execute_pipeline -> ...)* -> finalize

What changed compared with the classification/regression-only version:

* The planner frames the problem first (deterministic detector + LLM confirmation), so the loop
  works for forecasting, clustering, anomaly detection, survival, recommendation, market basket,
  graph analysis and dimensionality reduction as well as classification and regression.
* Every iteration is recorded in ``iteration_trace``: which pipeline ran, why each recipe was
  chosen (the LLM's ``selection_reason``), what changed versus the previous iteration, the
  metrics and score, whether it became the best so far, and the reviewer's reflection
  (critique of the result + hypothesis behind the next change).
* ``selection_explanation`` explains deterministically why the final pipeline was chosen: the
  ranking rule, the full ranking, the margin over the runner-up and the changes that produced it.
* ``explore_all_attempts=True`` forbids early stopping, so all ``max_attempts`` iterations run and
  can be compared side by side.
* A repeated pipeline no longer ends the run: the reviewer is told and asked once for a
  different proposal.
"""

import inspect
import json
import math
import os
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple, TypedDict

import pandas as pd
from fastapi.concurrency import run_in_threadpool
from langgraph.graph import END, START, StateGraph
from jsonschema import ValidationError as JsonSchemaValidationError, validate

from backend.app.core.config import settings  # noqa: F401  (tests patch agent_graph.settings)
from backend.app.core.logging import logger
from backend.app.engine.dag.graph import WorkflowGraph
from backend.app.engine.execution.executor import DAGExecutor
from backend.app.engine.execution.job_manager import job_manager
from backend.app.recipes.base.registry import recipe_registry
from backend.app.recommendation.agent_service import (
    _SERVER_ADDED_NODES,
    AgentPlanningError,
    _recipe_parameters,
    _request_agent_tools,
    build_agent_tools,
    build_agent_workflow,
    build_plan_summary,
    create_agent_plan,
    recipe_role,
    split_selection_reason,
    trait_priority_recipes,
)
from backend.app.recommendation.agent_telemetry import telemetry_run, timed, track
from backend.app.recommendation.pipeline_families import (
    FAMILIES,
    SUPERVISED_TASK_TYPES,
    default_target_metric,
    metric_direction,
    normalize_target_score,
    rank_key,
    score_attempt,
    target_direction,
    valid_target_metrics,
)

_MAX_TRACE_METRICS = 12
_MAX_REPEAT_RETRIES = 1


def _candidate_fingerprint(workflow: WorkflowGraph) -> str:
    selections = [
        (node.recipe_id, node.config)
        for node in workflow.nodes
        if node.id not in _SERVER_ADDED_NODES
    ]
    return json.dumps(selections, sort_keys=True, separators=(",", ":"), default=str)


def _numeric_metrics(metrics: Optional[Dict[str, Any]]) -> Dict[str, float]:
    if not metrics:
        return {}
    return {
        key: float(value)
        for key, value in metrics.items()
        if isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    }


def _candidate_score(
    metrics: Dict[str, float],
    task_type: str,
) -> Tuple[Optional[float], Optional[str], Optional[float]]:
    """(signed score, metric, raw value); higher signed score is better."""
    score, metric, value, _ = score_attempt(metrics, task_type)
    return score, metric, value


def _key_metrics(metrics: Dict[str, float], task_type: str) -> Dict[str, float]:
    family = FAMILIES.get(task_type)
    preferred = [name for name, _ in (family.score_metrics if family else ())]
    ordered = [name for name in preferred if name in metrics] + [
        name for name in metrics if name not in preferred
    ]
    return {name: round(metrics[name], 6) for name in ordered[:_MAX_TRACE_METRICS]}


def _llm_steps(workflow: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any]]]:
    return [
        (node["recipe_id"], dict(node.get("config") or {}))
        for node in workflow.get("nodes", [])
        if node["id"] not in _SERVER_ADDED_NODES
    ]


def _pipeline_text(workflow: Dict[str, Any]) -> str:
    return " -> ".join(node["recipe_id"] for node in workflow.get("nodes", []))


def _meets(value: float, target: float, direction: str) -> bool:
    """True when ``value`` reaches the user's target (>= for 'max' metrics, <= for 'min')."""
    return value >= target if direction == "max" else value <= target


def _target_gap(value: Optional[float], target: float, direction: str) -> Optional[float]:
    """How far short of the target (0 when reached, None when the metric was not reported)."""
    if value is None:
        return None
    short = (target - value) if direction == "max" else (value - target)
    return round(max(0.0, short), 6)


def _resolve_target(state: Dict[str, Any], task_type: str) -> Dict[str, Any]:
    """Turn the caller's raw target score into the metric, direction and attempt cap to use.

    Runs after planning because the default metric depends on the detected problem type.
    """
    raw = state.get("target_score_requested")
    if raw is None:
        return {"target_score": None}
    allowed = valid_target_metrics(task_type)
    metric = state.get("target_metric_requested") or default_target_metric(task_type)
    if not allowed or metric is None:
        label = FAMILIES[task_type].label if task_type in FAMILIES else task_type
        return {
            "target_score": None,
            "target_note": f"{label} has no comparable metric, so the target score was ignored.",
        }
    if metric not in allowed:
        raise AgentPlanningError(
            f"Target metric '{metric}' is not reported for {task_type} problems. "
            f"Choose one of: {', '.join(allowed)}."
        )
    try:
        score = normalize_target_score(metric, float(raw))
    except ValueError as exc:
        raise AgentPlanningError(str(exc)) from exc
    hard_max = max(
        int(state["max_attempts"]), int(getattr(settings, "AGENT_HARD_MAX_ATTEMPTS", 5))
    )
    return {
        "target_score": score,
        "target_metric": metric,
        "target_direction": target_direction(task_type, metric),
        "hard_max_attempts": hard_max,
    }


def _diff_pipelines(
    previous: Optional[Dict[str, Any]],
    current: Dict[str, Any],
) -> Dict[str, Any]:
    if previous is None:
        return {"added": [], "removed": [], "reconfigured": [], "summary": "first pipeline"}
    old = dict(_llm_steps(previous))
    new = dict(_llm_steps(current))
    added = [recipe for recipe in new if recipe not in old]
    removed = [recipe for recipe in old if recipe not in new]
    reconfigured = []
    for recipe in new:
        if recipe in old and new[recipe] != old[recipe]:
            keys = sorted(set(old[recipe]) | set(new[recipe]))
            changed = {
                key: [old[recipe].get(key), new[recipe].get(key)]
                for key in keys
                if old[recipe].get(key) != new[recipe].get(key)
            }
            reconfigured.append({"recipe_id": recipe, "changed": changed})
    parts = []
    if added:
        parts.append("added " + ", ".join(added))
    if removed:
        parts.append("removed " + ", ".join(removed))
    for item in reconfigured:
        parts.append(
            f"re-tuned {item['recipe_id']} ("
            + ", ".join(f"{k}: {v[0]} -> {v[1]}" for k, v in item["changed"].items())
            + ")"
        )
    return {
        "added": added,
        "removed": removed,
        "reconfigured": reconfigured,
        "summary": "; ".join(parts) or "no change",
    }


# ===================================================================================== review

REFLECT_TOOL = {
    "type": "function",
    "function": {
        "name": "reflect",
        "description": (
            "Always call this first: critique the latest result against the goal and the history, "
            "and state the hypothesis behind your next move."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "critique": {"type": "string"},
                "hypothesis": {"type": "string"},
                "expected_effect": {"type": "string"},
            },
            "required": ["critique", "hypothesis"],
            "additionalProperties": False,
        },
    },
}


@timed
def _review_tools(
    column_names: List[str],
    task_type: str,
    include_recipe_tools: bool,
    allow_rejection: bool,
    allow_finish: bool = True,
    priority_recipes: Optional[List[str]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, str]]:
    tools, recipe_tools = build_agent_tools(
        column_names, task_type, priority_recipes=priority_recipes
    )
    tools = [
        tool
        for tool in tools
        if tool["function"]["name"] not in {"choose_target_column", "choose_task_type"}
        and (include_recipe_tools or tool["function"]["name"] not in recipe_tools)
    ]
    available_recipe_tools = {
        name: recipe_id
        for name, recipe_id in recipe_tools.items()
        if any(tool["function"]["name"] == name for tool in tools)
    }
    tools.append(REFLECT_TOOL)
    if allow_finish:
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": "finish_search",
                    "description": (
                        "Stop searching and report whether the best candidate meets the user's goal. "
                        "best_attempt names the attempt you consider best."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "accepted": (
                                {"type": "boolean"}
                                if allow_rejection
                                else {"type": "boolean", "enum": [True]}
                            ),
                            "reason": {"type": "string"},
                            "best_attempt": {"type": "integer", "minimum": 1},
                        },
                        "required": ["accepted", "reason"],
                        "additionalProperties": False,
                    },
                },
            }
        )
    return tools, available_recipe_tools


@timed
async def _review_attempt(
    *,
    dataset_context: Dict[str, Any],
    user_request: str,
    target_column: Optional[str],
    task_type: str,
    history: List[Dict[str, Any]],
    attempt_number: int,
    max_attempts: int,
    explore_all_attempts: bool = False,
    repeat_feedback: Optional[str] = None,
    priority_recipes: Optional[List[str]] = None,
    target: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    final_attempt = attempt_number >= max_attempts
    tools, recipe_tools = _review_tools(
        list(dataset_context["columns"]),
        task_type=task_type,
        include_recipe_tools=not final_attempt,
        allow_rejection=final_attempt,
        allow_finish=final_attempt or not explore_all_attempts,
        priority_recipes=priority_recipes,
    )
    tool_schemas = {tool["function"]["name"]: tool["function"]["parameters"] for tool in tools}
    family = FAMILIES.get(task_type)
    family_label = family.label if family else task_type
    metric_guidance = family.metric_guidance if family else ""
    if final_attempt:
        phase = "This is the final allowed attempt; call reflect and finish_search (or ask_user) and do not propose more recipes."
    elif explore_all_attempts:
        phase = (
            "Exploration mode: you must use every attempt. Propose a meaningfully DIFFERENT pipeline "
            "(another model, different preprocessing or different hyper-parameters) that tests a new "
            "hypothesis; finish_search is not available until the final attempt."
        )
    else:
        phase = "This is not the final attempt: revise the pipeline when results are not good. You may only accept early, not reject early."
    target_text = ""
    if target:
        target_text = (
            f" The user set a target: {target['metric']} must be "
            f"{'at least' if target['direction'] == 'max' else 'at most'} {target['score']}. "
            f"Best so far: {target.get('best_value')} (still short by {target.get('gap')}). "
            "Propose a pipeline likely to close that gap: build on what the history shows worked "
            "and avoid what did not."
        )
        if target.get("extended"):
            target_text += (
                f" The user's own budget of {target['requested_max_attempts']} attempts is used up "
                f"without reaching the target, so the search was extended; the absolute limit is "
                f"{max_attempts} attempts."
            )
    system_message = (
        f"You are the evaluation and revision controller for a {family_label} pipeline "
        f"(problem type '{task_type}'). Judge the latest and best candidates using the user's "
        "objective, the reported metrics, the dataset profile and traits, and the full attempt "
        "history. "
        + metric_guidance
        + " First call reflect: critique what the latest result shows and state the hypothesis "
        "behind your next move. To revise, call recipe-selection tools that define a complete "
        "replacement pipeline (all preprocessing plus exactly one model/trainer, and optionally "
        "one refiner such as hyperparameter_tuner or model_calibration after the trainer), and "
        "fill selection_reason in each. Never repeat a pipeline from the history. Column "
        "parameters are bound by the server. Call ask_user only if the objective cannot be "
        "judged safely. "
        + phase
        + target_text
    )
    payload: Dict[str, Any] = {
        "request": user_request,
        "target_column": target_column,
        "dataset_profile": dataset_context,
        "attempt": attempt_number,
        "max_attempts": max_attempts,
        "attempt_history": history,
    }
    if repeat_feedback:
        payload["rejected_proposal"] = repeat_feedback
    if target:
        payload["user_target"] = target
    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=True, default=str)},
    ]
    completion = await _request_agent_tools(
        messages=messages,
        tools=tools,
        operation="review the pipeline result",
    )

    if not completion.choices or not completion.choices[0].message.tool_calls:
        raise AgentPlanningError("The model returned no decision for the pipeline result.")

    recipe_selections = []
    reasons: Dict[str, str] = {}
    questions = []
    finish_decisions = []
    reflection: Dict[str, Any] = {}
    used_recipe_ids = set()
    message = completion.choices[0].message
    tool_calls = list(message.tool_calls)

    decisive = {"ask_user", "finish_search", *recipe_tools}
    if not any(call.function.name in decisive for call in tool_calls):
        # Single-tool-per-response models often only call reflect. Ask for the decision,
        # without the reflect tool, so tool_choice=required forces a recipe or a stop.
        reflected = next(
            (call.function.arguments for call in tool_calls if call.function.name == "reflect"),
            "{}",
        )
        decision_tools = [tool for tool in tools if tool["function"]["name"] != "reflect"]
        follow_up = await _request_agent_tools(
            messages=messages
            + [
                {
                    "role": "system",
                    "content": (
                        f"Your reflection: {reflected}. Now act on it in this response: "
                        + (
                            "call finish_search."
                            if final_attempt
                            else "call the recipe tools for the complete replacement pipeline "
                            "(preprocessing plus exactly one model/trainer), filling selection_reason"
                            + ("." if explore_all_attempts else ", or finish_search to stop.")
                        )
                    ),
                }
            ],
            tools=decision_tools,
            operation="decide the next pipeline",
        )
        if follow_up.choices and follow_up.choices[0].message.tool_calls:
            tool_calls.extend(follow_up.choices[0].message.tool_calls)

    model_tools = {
        name for name, recipe_id in recipe_tools.items() if recipe_role(recipe_id, task_type) == "model"
    }
    chose_recipes = [call.function.name for call in tool_calls if call.function.name in recipe_tools]
    stopped = any(call.function.name in {"finish_search", "ask_user"} for call in tool_calls)
    if chose_recipes and not stopped and not any(name in model_tools for name in chose_recipes):
        # Only preprocessing came back (one tool per response). Without a model choice the
        # revision would usually rebuild a pipeline that was already tried, so ask for the model.
        tried = sorted({r for entry in history for r in entry.get("recipes", [])})
        model_follow_up = await _request_agent_tools(
            messages=messages
            + [
                {
                    "role": "system",
                    "content": (
                        "You selected the preprocessing "
                        + ", ".join(name.replace("select_recipe_", "") for name in chose_recipes)
                        + ". Now call exactly one model/trainer recipe tool for the new pipeline. "
                        f"Recipes already tried: {tried}. Prefer an untried model, or change the "
                        "hyper-parameters if you keep the same one. Fill selection_reason."
                    ),
                }
            ],
            tools=[tool for tool in tools if tool["function"]["name"] in model_tools],
            operation="choose the next model",
        )
        if model_follow_up.choices and model_follow_up.choices[0].message.tool_calls:
            tool_calls.extend(model_follow_up.choices[0].message.tool_calls)

    for tool_call in tool_calls:
        function_name = tool_call.function.name
        try:
            arguments = json.loads(tool_call.function.arguments)
        except json.JSONDecodeError as exc:
            raise AgentPlanningError("The model returned malformed pipeline review arguments.") from exc
        if not isinstance(arguments, dict):
            raise AgentPlanningError("OpenAI returned invalid pipeline review arguments.")
        try:
            validate(arguments, tool_schemas[function_name])
        except (KeyError, JsonSchemaValidationError) as exc:
            raise AgentPlanningError("OpenAI returned invalid pipeline review arguments.") from exc

        if function_name == "ask_user":
            questions.append({"question": arguments["question"], "reason": arguments["reason"]})
        elif function_name == "reflect":
            reflection.update(arguments)
        elif function_name == "finish_search":
            finish_decisions.append(arguments)
        elif function_name in recipe_tools:
            recipe_id = recipe_tools[function_name]
            if recipe_id in used_recipe_ids:
                logger.warning(
                    "Reviewer selected recipe '%s' more than once; ignoring the duplicate.",
                    recipe_id,
                )
                continue
            config, reason = split_selection_reason(arguments)
            try:
                validate(config, _recipe_parameters(recipe_id, task_type))
            except JsonSchemaValidationError:
                # Required server-bound parameters are injected later by build_agent_workflow.
                pass
            used_recipe_ids.add(recipe_id)
            recipe_selections.append((recipe_id, config))
            if reason:
                reasons[recipe_id] = reason
        else:
            raise AgentPlanningError("OpenAI returned a tool that is not available to the reviewer.")

    if questions:
        return {"action": "needs_clarification", "questions": questions, "reflection": reflection}
    if finish_decisions and recipe_selections:
        raise AgentPlanningError("OpenAI returned conflicting stop and recipe-change decisions.")
    if len(finish_decisions) > 1:
        raise AgentPlanningError("OpenAI returned multiple pipeline stop decisions.")
    if finish_decisions:
        return {
            "action": "finish",
            "accepted": finish_decisions[0]["accepted"],
            "reason": finish_decisions[0]["reason"],
            "best_attempt": finish_decisions[0].get("best_attempt"),
            "reflection": reflection,
        }
    if not recipe_selections:
        raise AgentPlanningError("OpenAI returned no replacement recipe selections.")
    return {
        "action": "revise",
        "recipe_selections": recipe_selections,
        "reasons": reasons,
        "reflection": reflection,
    }


# The agent saves accepted models to a local SQLite MLflow store only.
# It never touches the Postgres database or settings.MLFLOW_TRACKING_URI.
MLFLOW_LOCAL_URI = "sqlite:///./data/mlflow.db"


@timed
async def _save_accepted_model(
    execution_id: str,
    metrics: Dict[str, float],
    task_type: str = "classification",
) -> Dict[str, Any]:
    bundle = job_manager.get_inference_bundle(execution_id)
    model = bundle.get("model") if bundle else None
    if model is None:
        raise AgentPlanningError("The accepted candidate has no fitted model to save.")

    from backend.app.recipes.governance.mlflow_tracker import MLFLOW_AVAILABLE

    if not MLFLOW_AVAILABLE:
        return {"saved": False, "error": "MLflow is not installed."}

    tracker = recipe_registry.get("mlflow_tracker")
    task_label = "".join(part.title() for part in task_type.split("_"))
    model_name = f"Agent{task_label}_{uuid.uuid4().hex[:10]}"
    os.makedirs("data", exist_ok=True)
    config = {
        "experiment_name": f"Agent_{task_label}_Pipelines",
        "registered_model_name": model_name,
        "stage": "Staging",
        "tracking_uri": MLFLOW_LOCAL_URI,
    }
    try:
        saved = await run_in_threadpool(
            tracker.execute,
            inputs={"model": model, "metrics": metrics},
            config=config,
            context=None,
        )
    except Exception as exc:  # registry problems must not fail the job
        logger.error(f"Could not save accepted agent model: {exc}")
        return {"saved": False, "error": str(exc)}
    return {"saved": True, "store": "local_sqlite", **saved.get("governance_record", {})}


class PipelineAgentState(TypedDict, total=False):
    dataset_id: str
    dataframe: Any
    dataset_context: Dict[str, Any]
    user_request: str
    requested_target: Optional[str]
    requested_task_type: Optional[str]
    column_roles_override: Optional[Dict[str, Any]]
    explore_all_attempts: bool
    task_type: str
    column_roles: Dict[str, Any]
    max_attempts: int
    plan: Dict[str, Any]
    target_column: Optional[str]
    review_context: Dict[str, Any]
    workflow: Dict[str, Any]
    attempt_number: int
    attempts: List[Dict[str, Any]]
    history: List[Dict[str, Any]]
    tried_candidates: List[str]
    best_candidate: Optional[Dict[str, Any]]
    review: Dict[str, Any]
    decision: Dict[str, Any]
    final_result: Dict[str, Any]
    # explanation / trace
    iteration_trace: List[Dict[str, Any]]
    pending_reasons: Dict[str, str]
    pending_origin: str
    pending_motivation: Dict[str, Any]
    repeat_feedback: Optional[str]
    repeat_retries: int
    rejected_proposals: List[Dict[str, Any]]
    # user-set target score
    target_score_requested: Optional[float]
    target_metric_requested: Optional[str]
    target_score: Optional[float]
    target_metric: Optional[str]
    target_direction: str
    hard_max_attempts: int
    target_note: Optional[str]
    target_met: bool


def _review_context_for(
    task_type: str,
    dataframe: pd.DataFrame,
    dataset_context: Dict[str, Any],
    target_column: Optional[str],
    plan: Dict[str, Any],
) -> Dict[str, Any]:
    review_context = dict(dataset_context)
    detection = plan.get("problem_detection") or {}
    if detection.get("dataset_traits"):
        review_context["dataset_traits"] = detection["dataset_traits"]
    if plan.get("column_roles"):
        review_context["column_roles"] = {
            key: value
            for key, value in plan["column_roles"].items()
            if key not in {"feature_columns", "non_feature_columns"}
        }
    if not target_column or target_column not in getattr(dataframe, "columns", []):
        return review_context
    if task_type == "classification":
        target_counts = dataframe[target_column].value_counts(dropna=True)
        review_context["classification_summary"] = {
            "class_count": int(target_counts.size),
            "majority_class_baseline_accuracy": (
                float(target_counts.max() / target_counts.sum()) if target_counts.sum() else 0.0
            ),
        }
    elif task_type in {"regression", "time_series_forecasting"}:
        numeric_target = pd.to_numeric(dataframe[target_column], errors="coerce").dropna()
        review_context["regression_summary"] = {
            "valid_target_count": int(numeric_target.size),
            "target_min": float(numeric_target.min()) if not numeric_target.empty else None,
            "target_median": float(numeric_target.median()) if not numeric_target.empty else None,
            "target_max": float(numeric_target.max()) if not numeric_target.empty else None,
            "target_std": float(numeric_target.std()) if numeric_target.size > 1 else None,
        }
    return review_context


@timed
async def _plan_pipeline(state: PipelineAgentState) -> Dict[str, Any]:
    plan = await create_agent_plan(
        dataset_id=state["dataset_id"],
        dataset_context=state["dataset_context"],
        user_request=state["user_request"],
        requested_target=state.get("requested_target"),
        requested_task_type=state.get("requested_task_type"),
        dataframe=state.get("dataframe"),
        column_roles=state.get("column_roles_override"),
    )
    if plan.get("status") != "ready_for_review":
        return {"plan": plan, "final_result": plan}

    workflow = WorkflowGraph(**plan["workflow"])
    target_column = plan.get("target_column")
    task_type = plan.get("task_type", "classification")
    target_state = _resolve_target(state, task_type)
    reasons = {
        item["recipe_id"]: item["reason"]
        for item in plan.get("recipe_reasons") or []
        if item.get("reason")
    }
    return {
        "plan": plan,
        "target_column": target_column,
        "task_type": task_type,
        "column_roles": plan.get("column_roles") or {},
        "review_context": _review_context_for(
            task_type, state["dataframe"], state["dataset_context"], target_column, plan
        ),
        "workflow": workflow.model_dump(),
        "attempt_number": 0,
        "attempts": [],
        "history": [],
        "tried_candidates": [_candidate_fingerprint(workflow)],
        "best_candidate": None,
        "iteration_trace": [],
        "pending_reasons": reasons,
        "pending_origin": "initial_plan",
        "pending_motivation": plan.get("plan_rationale") or {},
        "repeat_feedback": None,
        "repeat_retries": 0,
        "rejected_proposals": [],
        "target_met": False,
        **target_state,
    }


def _route_after_planning(state: PipelineAgentState) -> str:
    return END if state.get("final_result") else "execute_pipeline"


@timed
async def _execute_pipeline(state: PipelineAgentState) -> Dict[str, Any]:
    workflow = WorkflowGraph(**state["workflow"])
    task_type = state.get("task_type", "classification")
    execution_id = str(uuid.uuid4())
    exec_started = time.perf_counter()
    context = {"target_column": state["target_column"]} if state.get("target_column") else {}
    with track("execute_workflow"):
        result = await run_in_threadpool(
            DAGExecutor.execute_workflow,
            execution_id=execution_id,
            workflow=workflow,
            initial_df=state["dataframe"],
            context=context,
            include_node_outputs=False,
        )
    exec_ms = round((time.perf_counter() - exec_started) * 1000, 2)
    metrics = _numeric_metrics(result.final_metrics)
    recipes = [node.recipe_id for node in workflow.nodes]
    failed_recipes = [
        node.recipe_id for node in result.node_results if node.status == "FAILED"
    ]
    failure_messages = [
        f"{node.recipe_id}: {(getattr(node, 'error_message', None) or '')[:200]}"
        for node in result.node_results
        if node.status == "FAILED"
    ]
    attempt_number = state["attempt_number"] + 1
    score, score_metric, score_value, metric_rank = score_attempt(metrics, task_type)
    # With a user target, attempts are compared on that metric, so "best so far" and the
    # stop check mean the same thing.
    target_score = state.get("target_score")
    target_metric = state.get("target_metric")
    target_dir = state.get("target_direction") or "max"
    target_check = None
    if target_score is not None and target_metric:
        value = metrics.get(target_metric)
        if value is not None:
            score = value if target_dir == "max" else -value
            score_metric, score_value, metric_rank = target_metric, value, 0
        target_check = {
            "metric": target_metric,
            "target": target_score,
            "value": value,
            "direction": target_dir,
            "met": bool(
                value is not None
                and result.status == "SUCCESS"
                and _meets(value, target_score, target_dir)
            ),
            "gap": _target_gap(value, target_score, target_dir),
        }
    workflow_dump = workflow.model_dump()
    llm_steps = _llm_steps(workflow_dump)

    attempt = {
        "attempt": attempt_number,
        "execution_id": execution_id,
        "status": result.status,
        "metrics": metrics,
        "recipes": recipes,
        "failed_recipes": failed_recipes,
        "latency_ms": exec_ms,
        "score_metric": score_metric,
        "score_value": score_value,
        "target_check": target_check,
        "node_latency_ms": [
            {
                "node_id": node.node_id,
                "recipe_id": node.recipe_id,
                "status": node.status,
                "latency_ms": node.duration_ms,
            }
            for node in result.node_results
        ],
    }
    history_entry = {
        "attempt": attempt_number,
        "status": result.status,
        "metrics": _key_metrics(metrics, task_type),
        "score": {"metric": score_metric, "value": score_value} if score_metric else None,
        "recipes": recipes,
        "configs": [{"recipe_id": r, "config": c} for r, c in llm_steps],
        "failed_recipes": failed_recipes,
    }
    if failure_messages:
        history_entry["errors"] = failure_messages
    if target_check:
        history_entry["target_check"] = target_check

    best = state.get("best_candidate")
    became_best = False
    if result.status == "SUCCESS" and score is not None:
        candidate = {
            "score": score,
            "score_metric": score_metric,
            "score_value": score_value,
            "metric_rank": metric_rank,
            "attempt": attempt_number,
            "execution_id": execution_id,
            "metrics": metrics,
            "workflow": workflow_dump,
        }
        if best is None or best.get("score") is None or rank_key(candidate) > rank_key(best):
            best = candidate
            became_best = True
    elif result.status == "SUCCESS" and (best is None or best.get("score") is None):
        # Families without a comparable metric (anomaly detection): keep the latest success
        # as a provisional best; the reviewer's best_attempt decides at the end.
        best = {
            "score": None,
            "score_metric": None,
            "score_value": None,
            "metric_rank": None,
            "attempt": attempt_number,
            "execution_id": execution_id,
            "metrics": metrics,
            "workflow": workflow_dump,
        }

    trace = list(state.get("iteration_trace") or [])
    previous_workflow = trace[-1]["workflow"] if trace else None
    reasons = state.get("pending_reasons") or {}
    if target_check and score_metric == target_metric:
        direction = target_dir
    else:
        direction = metric_direction(task_type, score_metric)
    trace.append(
        {
            "iteration": attempt_number,
            "origin": state.get("pending_origin") or ("initial_plan" if attempt_number == 1 else "revision"),
            "pipeline": _pipeline_text(workflow_dump),
            "recipes": [
                {
                    "recipe_id": recipe_id,
                    "role": recipe_role(recipe_id, task_type),
                    "config": config,
                    "reason": reasons.get(recipe_id) or "No reason was given by the model.",
                }
                for recipe_id, config in llm_steps
            ],
            "changes_from_previous": _diff_pipelines(previous_workflow, workflow_dump),
            "motivation": state.get("pending_motivation") or {},
            "execution": {
                "execution_id": execution_id,
                "status": result.status,
                "failed_recipes": failed_recipes,
                "errors": failure_messages,
                "latency_ms": exec_ms,
            },
            "metrics": _key_metrics(metrics, task_type),
            "score": (
                {
                    "metric": score_metric,
                    "value": score_value,
                    "better": "higher" if direction == "max" else "lower",
                }
                if score_metric
                else None
            ),
            "best_so_far": became_best,
            "target_check": target_check,
            "review": None,
            "workflow": workflow_dump,
        }
    )

    return {
        "attempt_number": attempt_number,
        "attempts": [*state["attempts"], attempt],
        "history": [*state["history"], history_entry],
        "best_candidate": best,
        "iteration_trace": trace,
        "repeat_retries": 0,
        "repeat_feedback": None,
        "target_met": bool(target_check and target_check["met"]),
    }


@timed
async def _accept_on_target(state: PipelineAgentState) -> Dict[str, Any]:
    """The latest attempt reached the user's target: finish without calling the reviewer."""
    trace = [dict(item) for item in state.get("iteration_trace") or []]
    check = trace[-1]["target_check"]
    reason = (
        f"Target reached at attempt {state['attempt_number']}: {check['metric']} = "
        f"{_fmt(check['value'])} meets the required {_fmt(check['target'])}. "
        "The search stopped without using the remaining attempts."
    )
    trace[-1]["review"] = {
        "decision": "finish",
        "critique": None,
        "hypothesis": None,
        "expected_effect": None,
        "finish_reason": reason,
        "accepted": True,
        "reviewer_best_attempt": state["attempt_number"],
        "proposed_next": [],
        "decided_by": "target_check",
    }
    return {
        "review": {
            "action": "finish",
            "accepted": True,
            "reason": reason,
            "best_attempt": state["attempt_number"],
            "reflection": {},
        },
        "iteration_trace": trace,
    }


def _route_after_execution(state: PipelineAgentState) -> str:
    return "accept_on_target" if state.get("target_met") else "evaluator_reviser_agent"


@timed
async def _evaluate_candidate(state: PipelineAgentState) -> Dict[str, Any]:
    used = [
        recipe_id
        for entry in state.get("history") or []
        for recipe_id in entry.get("recipes", [])
    ]
    priority = trait_priority_recipes((state.get("review_context") or {}).get("dataset_traits"))
    priority += [recipe_id for recipe_id in used if recipe_id not in priority]
    target_score = state.get("target_score")
    target_metric = state.get("target_metric")
    effective_max = state["max_attempts"]
    target_info = None
    if target_score is not None and target_metric:
        # Target unmet (otherwise the run would already have stopped): the caller's budget is a
        # starting point, and the search may extend up to the hard cap, keeping all the history.
        direction = state.get("target_direction") or "max"
        effective_max = max(effective_max, state.get("hard_max_attempts") or effective_max)
        best_value = ((state.get("best_candidate") or {}).get("metrics") or {}).get(target_metric)
        target_info = {
            "metric": target_metric,
            "score": target_score,
            "direction": direction,
            "best_value": None if best_value is None else round(best_value, 6),
            "gap": _target_gap(best_value, target_score, direction),
            "requested_max_attempts": state["max_attempts"],
            "extended": state["attempt_number"] >= state["max_attempts"],
        }
    kwargs = dict(
        dataset_context=state["review_context"],
        user_request=state["user_request"],
        target_column=state.get("target_column"),
        task_type=state.get("task_type", "classification"),
        history=state["history"],
        attempt_number=state["attempt_number"],
        max_attempts=effective_max,
    )
    # Only pass the newer arguments when they are set and the reviewer accepts them, so simple
    # review stubs (tests, custom reviewers) keep working.
    optional = {
        # With a target the reviewer may not stop early: only reaching the target stops the run.
        "explore_all_attempts": bool(state.get("explore_all_attempts")) or target_info is not None,
        "repeat_feedback": state.get("repeat_feedback"),
        "priority_recipes": priority,
        "target": target_info,
    }
    parameters = inspect.signature(_review_attempt).parameters
    accepts_any = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values())
    for key, value in optional.items():
        if value and (accepts_any or key in parameters):
            kwargs[key] = value
    review = await _review_attempt(**kwargs)

    trace = [dict(item) for item in state.get("iteration_trace") or []]
    if trace:
        reflection = review.get("reflection") or {}
        trace[-1]["review"] = {
            "decision": review["action"],
            "critique": reflection.get("critique"),
            "hypothesis": reflection.get("hypothesis"),
            "expected_effect": reflection.get("expected_effect"),
            "finish_reason": review.get("reason"),
            "accepted": review.get("accepted"),
            "reviewer_best_attempt": review.get("best_attempt"),
            "proposed_next": [recipe_id for recipe_id, _ in review.get("recipe_selections") or []],
        }
    return {"review": review, "iteration_trace": trace}


def _route_after_evaluation(state: PipelineAgentState) -> str:
    if state["review"]["action"] == "revise":
        return "revise_pipeline"
    return "finalize"


def _is_trainer(recipe_id: str, task_type: str = "classification") -> bool:
    recipe = recipe_registry.get(recipe_id)
    return bool(recipe) and recipe_role(recipe_id, task_type) == "model"


@timed
async def _revise_pipeline(state: PipelineAgentState) -> Dict[str, Any]:
    task_type = state.get("task_type", "classification")
    selections = list(state["review"]["recipe_selections"])
    trainer_positions = [
        index for index, (recipe_id, _) in enumerate(selections) if _is_trainer(recipe_id, task_type)
    ]
    if not trainer_positions:
        # The reviewer changed preprocessing only: keep the model that was just executed.
        for node in state["workflow"]["nodes"]:
            if node["id"] not in _SERVER_ADDED_NODES and _is_trainer(node["recipe_id"], task_type):
                logger.info(
                    "Reviewer selected no model; keeping '%s' from the current pipeline.",
                    node["recipe_id"],
                )
                selections.append((node["recipe_id"], dict(node.get("config") or {})))
                break
    elif len(trainer_positions) > 1:
        logger.info("Reviewer selected several models; keeping the first one.")
        selections = [
            item
            for index, item in enumerate(selections)
            if index == trainer_positions[0] or index not in trainer_positions
        ]

    workflow = build_agent_workflow(
        dataset_id=state["dataset_id"],
        target_column=state.get("target_column"),
        recipe_selections=selections,
        task_type=task_type,
        column_roles=state.get("column_roles") or None,
    )
    fingerprint = _candidate_fingerprint(workflow)
    if fingerprint in state["tried_candidates"]:
        rejected = [
            *(state.get("rejected_proposals") or []),
            {
                "after_iteration": state["attempt_number"],
                "pipeline": _pipeline_text(workflow.model_dump()),
                "reason": "identical to a pipeline already tried",
            },
        ]
        if state.get("repeat_retries", 0) < _MAX_REPEAT_RETRIES:
            return {
                "repeat_feedback": (
                    f"Your proposal ({_pipeline_text(workflow.model_dump())}) repeats a pipeline that "
                    "was already tried. Propose a different one."
                ),
                "repeat_retries": state.get("repeat_retries", 0) + 1,
                "rejected_proposals": rejected,
            }
        return {
            "rejected_proposals": rejected,
            "decision": {
                "accepted": False,
                "reason": "The agent repeated a pipeline already tried; stopped to avoid redundant runs.",
            },
        }

    review = state["review"]
    return {
        "workflow": workflow.model_dump(),
        "tried_candidates": [*state["tried_candidates"], fingerprint],
        "pending_reasons": review.get("reasons") or {},
        "pending_origin": "revision",
        "pending_motivation": review.get("reflection") or {},
        "repeat_feedback": None,
    }


def _route_after_revision(state: PipelineAgentState) -> str:
    if state.get("decision"):
        return "finalize"
    if state.get("repeat_feedback"):
        return "evaluator_reviser_agent"
    return "execute_pipeline"


# ============================================================================ final selection


def _fmt(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def build_selection_explanation(
    task_type: str,
    trace: List[Dict[str, Any]],
    best: Optional[Dict[str, Any]],
    review: Dict[str, Any],
    selected_by: str,
    target_metric: Optional[str] = None,
    target_dir: str = "max",
) -> Dict[str, Any]:
    """Deterministic account of why the final pipeline was chosen over the other iterations."""
    family = FAMILIES.get(task_type)
    metrics = family.score_metrics if family else ()
    if target_metric:
        rule = (
            f"The user set a target for {target_metric}, so successful iterations are ranked by "
            f"{target_metric} ({'higher' if target_dir == 'max' else 'lower'} is better); "
            "ties go to the earlier iteration."
        )
    elif metrics:
        rule = "Rank successful iterations by " + ", then ".join(
            f"{name} ({'higher' if direction == 'max' else 'lower'} is better)"
            for name, direction in metrics
        ) + "; an iteration scored on an earlier metric ranks first; ties go to the earlier iteration."
    else:
        rule = (
            "No objective metric exists for this problem type, so the reviewer's best_attempt is used "
            "(falling back to the latest successful iteration)."
        )

    scored = [
        {
            "attempt": item["iteration"],
            "score": None if item["score"] is None else (
                item["score"]["value"] if item["score"]["better"] == "higher" else -item["score"]["value"]
            ),
            "metric_rank": next(
                (i for i, (name, _) in enumerate(metrics) if item["score"] and name == item["score"]["metric"]),
                0,
            ),
            "item": item,
        }
        for item in trace
    ]
    ranked = sorted(
        (s for s in scored if s["score"] is not None and s["item"]["execution"]["status"] == "SUCCESS"),
        key=rank_key,
        reverse=True,
    )
    unranked = [s for s in scored if s not in ranked]
    ranking = [
        {
            "rank": position,
            "iteration": s["attempt"],
            "pipeline": s["item"]["pipeline"],
            "score_metric": s["item"]["score"]["metric"],
            "score_value": s["item"]["score"]["value"],
            "status": s["item"]["execution"]["status"],
        }
        for position, s in enumerate(ranked, start=1)
    ] + [
        {
            "rank": None,
            "iteration": s["attempt"],
            "pipeline": s["item"]["pipeline"],
            "score_metric": None,
            "score_value": None,
            "status": s["item"]["execution"]["status"],
            "note": (
                "failed: " + ", ".join(s["item"]["execution"]["failed_recipes"])
                if s["item"]["execution"]["status"] != "SUCCESS"
                else "no comparable metric"
            ),
        }
        for s in unranked
    ]

    if best is None:
        return {
            "selection_rule": rule,
            "ranking": ranking,
            "chosen_iteration": None,
            "why_best": "No iteration completed successfully with usable metrics.",
        }

    chosen_iteration = best.get("attempt")
    chosen = next((item for item in trace if item["iteration"] == chosen_iteration), None)
    lines = []
    if chosen is not None:
        if chosen["score"]:
            lines.append(
                f"Iteration {chosen_iteration} ({chosen['pipeline']}) scored "
                f"{chosen['score']['metric']} = {_fmt(chosen['score']['value'])} "
                f"({chosen['score']['better']} is better)."
            )
            runner = next((r for r in ranking if r["rank"] == 2), None)
            if runner and runner["score_metric"] == chosen["score"]["metric"]:
                margin = abs(chosen["score"]["value"] - runner["score_value"])
                relative = margin / max(abs(runner["score_value"]), 1e-9)
                if margin < 1e-12:
                    lines.append(
                        f"It tied with iteration {runner['iteration']} ({_fmt(runner['score_value'])}); "
                        "ties go to the earlier iteration, which was proposed first."
                    )
                else:
                    lines.append(
                        f"Runner-up was iteration {runner['iteration']} with {_fmt(runner['score_value'])}, "
                        f"so the chosen pipeline is better by {margin:.4f} ({relative:.1%})."
                    )
                if relative < 0.01:
                    lines.append(
                        "The margin is small; on a small validation split this difference may be noise."
                    )
            elif runner:
                lines.append(
                    f"Runner-up iteration {runner['iteration']} was scored on {runner['score_metric']}, "
                    f"a less preferred metric, so it ranks lower."
                )
        else:
            lines.append(f"Iteration {chosen_iteration} ({chosen['pipeline']}) was chosen {selected_by}.")
        if chosen["changes_from_previous"]["summary"] not in {"first pipeline", "no change"}:
            lines.append(
                f"It differed from the previous iteration by: {chosen['changes_from_previous']['summary']}."
            )
        motivation = chosen.get("motivation") or {}
        hypothesis = motivation.get("hypothesis") or motivation.get("model_choice_reason")
        if hypothesis:
            lines.append(f"The reasoning that produced it: {hypothesis}")
    reviewer_best = review.get("best_attempt")
    return {
        "selection_rule": rule,
        "selected_by": selected_by,
        "chosen_iteration": chosen_iteration,
        "ranking": ranking,
        "why_best": " ".join(lines),
        "recipe_reasons": (chosen or {}).get("recipes", []),
        "reviewer_verdict": review.get("reason"),
        "reviewer_best_attempt": reviewer_best,
        "reviewer_agrees": (None if reviewer_best is None else reviewer_best == chosen_iteration),
    }


@timed
async def _finalize_run(state: PipelineAgentState) -> Dict[str, Any]:
    review = state["review"]
    task_type = state.get("task_type", "classification")
    family = FAMILIES.get(task_type)
    trace = state.get("iteration_trace") or []
    public_trace = [{k: v for k, v in item.items() if k != "workflow"} for item in trace]
    plan = state.get("plan") or {}
    shared = {
        "task_type": task_type,
        "problem_type": task_type,
        "problem_detection": plan.get("problem_detection"),
        "iteration_trace": public_trace,
        "rejected_proposals": state.get("rejected_proposals") or [],
    }
    if review["action"] == "needs_clarification":
        return {
            "final_result": {
                "status": "needs_clarification",
                "questions": review["questions"],
                "attempts": state["attempts"],
                "best_candidate": state.get("best_candidate"),
                **shared,
            }
        }

    decision = state.get("decision") or {
        "accepted": review["accepted"],
        "reason": review["reason"],
    }
    best = state.get("best_candidate")
    selected_by = "by the deterministic score ranking"
    # No comparable metric: honour the reviewer's pick when it names a successful attempt.
    reviewer_pick = review.get("best_attempt")
    if (best is None or best.get("score") is None) and reviewer_pick:
        picked = next(
            (a for a in state["attempts"] if a["attempt"] == reviewer_pick and a["status"] == "SUCCESS"),
            None,
        )
        picked_trace = next((t for t in trace if t["iteration"] == reviewer_pick), None)
        if picked and picked_trace:
            best = {
                "score": None,
                "score_metric": None,
                "score_value": None,
                "attempt": reviewer_pick,
                "execution_id": picked["execution_id"],
                "metrics": picked["metrics"],
                "workflow": picked_trace["workflow"],
            }
            selected_by = "by the reviewer (no comparable metric)"
    elif best is not None and best.get("score") is None:
        selected_by = "as the latest successful iteration (no comparable metric)"

    target_score = state.get("target_score")
    target_metric = state.get("target_metric")
    target_dir = state.get("target_direction") or "max"
    if target_score is not None and target_metric:
        best_value = ((best or {}).get("metrics") or {}).get(target_metric)
        met = best_value is not None and _meets(best_value, target_score, target_dir)
        attempts_used = len(state["attempts"])
        requested_max = state["max_attempts"]
        shared["target"] = {
            "metric": target_metric,
            "score": target_score,
            "direction": target_dir,
            "met": bool(met),
            "best_attempt": (best or {}).get("attempt"),
            "best_value": best_value,
            "closest_gap": _target_gap(best_value, target_score, target_dir),
            "requested_max_attempts": requested_max,
            "hard_max_attempts": state.get("hard_max_attempts"),
            "attempts_used": attempts_used,
            "extended_beyond_requested": attempts_used > requested_max,
        }
        if not met:
            # Deterministic verdict: the reviewer's own text cannot claim success.
            reviewer_reason = decision.get("reason")
            decision = {
                "accepted": False,
                "reason": (
                    f"Target not reached: {target_metric} should be "
                    f"{'at least' if target_dir == 'max' else 'at most'} {_fmt(target_score)} but the "
                    f"closest of {attempts_used} attempt(s) was "
                    + (
                        f"attempt {(best or {}).get('attempt')} with {_fmt(best_value)} "
                        f"(short by {_fmt(shared['target']['closest_gap'])})."
                        if best_value is not None
                        else "not measurable (the metric was never reported)."
                    )
                    + (f" Reviewer's note: {reviewer_reason}" if reviewer_reason else "")
                ),
            }

    explanation = build_selection_explanation(
        task_type,
        trace,
        best,
        review,
        selected_by,
        target_metric=target_metric if target_score is not None else None,
        target_dir=target_dir,
    )
    shared["selection_explanation"] = explanation

    if best is None:
        return {
            "final_result": {
                "status": "no_successful_candidate",
                "accepted": False,
                "reason": "No candidate completed successfully with usable evaluation metrics.",
                "attempts": state["attempts"],
                "model_saved": False,
                **shared,
            }
        }

    model_save: Dict[str, Any] = {"saved": False}
    saves_model = family.saves_model if family else True
    if decision["accepted"] and saves_model:
        try:
            model_save = await _save_accepted_model(
                best["execution_id"],
                best["metrics"],
                task_type,
            )
        except AgentPlanningError as exc:
            model_save = {"saved": False, "error": str(exc)}

    if decision["accepted"] and (model_save["saved"] or not saves_model or model_save.get("skipped")):
        status_text = "completed"
    elif decision["accepted"]:
        status_text = "accepted_but_model_save_failed"
    else:
        status_text = "best_candidate_not_accepted"

    notes = []
    if task_type in SUPERVISED_TASK_TYPES or task_type == "time_series_forecasting":
        notes.append(
            "The same validation split is used to compare attempts. Its score is for model selection, not an unbiased final test score."
        )
    if task_type in SUPERVISED_TASK_TYPES:
        notes.append(
            "Some preprocessing recipes learn values before the split in the current engine and may leak validation information."
        )
    if not saves_model:
        notes.append(f"{family.label} produces results tables rather than a reusable model; nothing is registered in MLflow.")
    if state.get("target_note"):
        notes.append(state["target_note"])
    if state.get("target_score") is not None and shared.get("target", {}).get("best_value") is None:
        notes.append(
            f"The metric '{state.get('target_metric')}' was not reported by any successful attempt, "
            "so the target could not be checked."
        )
    validation_rows = None
    if best is not None and task_type in SUPERVISED_TASK_TYPES:
        validation_rows = (best.get("metrics") or {}).get("sample_size")
    if validation_rows is not None and validation_rows < 30:
        notes.append(
            f"The validation split has only {int(validation_rows)} rows, so scores (and the ranking) are very noisy."
        )

    return {
        "final_result": {
            "status": status_text,
            "accepted": decision["accepted"],
            "reason": decision["reason"],
            "target_column": state.get("target_column"),
            "column_roles": state.get("column_roles"),
            "best_candidate": {
                "attempt": best.get("attempt"),
                "execution_id": best["execution_id"],
                "metrics": best["metrics"],
                "score_metric": best["score_metric"],
                "score_value": best["score_value"],
                "workflow": best["workflow"],
            },
            "plan_summary": build_plan_summary(
                best["workflow"],
                task_type,
                state.get("target_column"),
                state["review_context"],
                rationale={
                    **(plan.get("plan_summary") or {}).get("rationale", {}),
                    "final_decision": decision["reason"],
                },
                outcome={
                    "accepted": decision["accepted"],
                    "metrics": best["metrics"],
                    "score_metric": best["score_metric"],
                    "score_value": best["score_value"],
                    "attempts_used": len(state["attempts"]),
                },
                source="best_candidate",
                user_request=state["user_request"],
                column_roles=state.get("column_roles"),
            ),
            "attempts": state["attempts"],
            "model_saved": model_save["saved"],
            "model_registry": {
                key: value for key, value in model_save.items() if key != "saved"
            },
            "evaluation_role": "validation",
            "notes": notes,
            **shared,
        }
    }


def build_pipeline_agent_graph():
    graph = StateGraph(PipelineAgentState)
    graph.add_node("planner_agent", _plan_pipeline)
    graph.add_node("execute_pipeline", _execute_pipeline)
    graph.add_node("accept_on_target", _accept_on_target)
    graph.add_node("evaluator_reviser_agent", _evaluate_candidate)
    graph.add_node("revise_pipeline", _revise_pipeline)
    graph.add_node("finalize", _finalize_run)

    graph.add_edge(START, "planner_agent")
    graph.add_conditional_edges(
        "planner_agent",
        _route_after_planning,
        {END: END, "execute_pipeline": "execute_pipeline"},
    )
    graph.add_conditional_edges(
        "execute_pipeline",
        _route_after_execution,
        {
            "accept_on_target": "accept_on_target",
            "evaluator_reviser_agent": "evaluator_reviser_agent",
        },
    )
    graph.add_edge("accept_on_target", "finalize")
    graph.add_conditional_edges(
        "evaluator_reviser_agent",
        _route_after_evaluation,
        {"revise_pipeline": "revise_pipeline", "finalize": "finalize"},
    )
    graph.add_conditional_edges(
        "revise_pipeline",
        _route_after_revision,
        {
            "execute_pipeline": "execute_pipeline",
            "evaluator_reviser_agent": "evaluator_reviser_agent",
            "finalize": "finalize",
        },
    )
    graph.add_edge("finalize", END)
    return graph.compile()


async def run_pipeline_agent(
    *,
    dataset_id: str,
    dataframe: Any,
    dataset_context: Dict[str, Any],
    user_request: str,
    max_attempts: int,
    requested_target: Optional[str] = None,
    requested_task_type: Optional[str] = None,
    column_roles: Optional[Dict[str, Any]] = None,
    explore_all_attempts: bool = False,
    target_score: Optional[float] = None,
    target_metric: Optional[str] = None,
) -> Dict[str, Any]:
    graph = build_pipeline_agent_graph()
    attempt_cap = max_attempts
    if target_score is not None:
        # The run may extend past max_attempts, up to the hard cap, while the target is unmet.
        attempt_cap = max(max_attempts, int(getattr(settings, "AGENT_HARD_MAX_ATTEMPTS", 5)))
    with telemetry_run() as telemetry:
        result = await graph.ainvoke(
            {
                "dataset_id": dataset_id,
                "dataframe": dataframe,
                "dataset_context": dataset_context,
                "user_request": user_request,
                "requested_target": requested_target,
                "requested_task_type": requested_task_type,
                "column_roles_override": column_roles,
                "explore_all_attempts": explore_all_attempts,
                "max_attempts": max_attempts,
                "target_score_requested": target_score,
                "target_metric_requested": target_metric,
            },
            config={"recursion_limit": attempt_cap * 6 + 12},
        )
        final_result = result.get("final_result")
        if final_result is None:
            raise AgentPlanningError("The LangGraph agent run ended without a final result.")
        return {**final_result, **telemetry.snapshot()}