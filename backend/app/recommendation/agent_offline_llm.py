"""A deterministic, offline stand-in for the LLM provider, for backend testing only.

It answers the planner and reviewer with valid tool calls built from the tool schemas it is
given, so the full plan -> execute -> reflect -> revise loop (real recipes, real DAG executor)
can be exercised without OPENAI_API_KEY / GROQ_API_KEY and without network access.

It is never used by the API. Install it explicitly::

    from backend.app.recommendation.agent_offline_llm import use_offline_llm
    with use_offline_llm():
        result = await run_pipeline_agent(...)

Behaviour (simple, but it reads the same inputs a real model gets):
* planner: confirms the detector's problem type and target, adds the preprocessing that the
  dataset traits call for, picks a model suited to the data size, and explains why;
* reviewer: reflects on the latest metrics, then tries an untried model, then a refiner
  (tuning / calibration) on the best model, then different hyper-parameters; on the final
  attempt it names the best attempt in finish_search.
"""

from __future__ import annotations

import contextlib
import json
from types import SimpleNamespace
from typing import Any, Dict, Iterator, List, Optional

from backend.app.recommendation.agent_service import TRAIT_RECIPES

_TOOL_PREFIX = "select_recipe_"

# Preferred model order per data size: simple models first on tiny data.
_SMALL_DATA_ORDER = [
    "linear_trainer", "random_forest_trainer", "lightgbm_trainer", "xgboost_trainer",
    "catboost_trainer", "neural_network_trainer", "automl_search",
]
_DEFAULT_ORDER = [
    "random_forest_trainer", "lightgbm_trainer", "linear_trainer", "xgboost_trainer",
    "catboost_trainer", "automl_search", "neural_network_trainer",
]


def _call(name: str, arguments: Dict[str, Any]) -> SimpleNamespace:
    return SimpleNamespace(function=SimpleNamespace(name=name, arguments=json.dumps(arguments)))


def _completion(calls: List[SimpleNamespace], content: str) -> SimpleNamespace:
    return SimpleNamespace(
        id="offline",
        model="offline-scripted",
        choices=[
            SimpleNamespace(
                finish_reason="tool_calls",
                message=SimpleNamespace(content=content, tool_calls=calls),
            )
        ],
        usage=None,
    )


def _value_for(prop: Dict[str, Any], variant: int = 0) -> Any:
    if "enum" in prop and prop["enum"]:
        if "default" in prop and prop["default"] in prop["enum"] and variant == 0:
            return prop["default"]
        return prop["enum"][variant % len(prop["enum"])]
    if "default" in prop and variant == 0:
        return prop["default"]
    kind = prop.get("type")
    if kind == "integer":
        base = int(prop.get("default", prop.get("minimum", 1)))
        value = base + variant
        if "maximum" in prop:
            value = min(value, int(prop["maximum"]))
        if "minimum" in prop:
            value = max(value, int(prop["minimum"]))
        return value
    if kind == "number":
        return prop.get("default", prop.get("minimum", 0.1))
    if kind == "boolean":
        return bool(prop.get("default", False))
    if kind == "array":
        return []
    return prop.get("default", "")


def _arguments(schema: Dict[str, Any], reason: str, overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    properties = schema.get("properties", {})
    arguments: Dict[str, Any] = {}
    for name in schema.get("required", []):
        if name in properties:
            arguments[name] = _value_for(properties[name])
    for name, value in (overrides or {}).items():
        if name in properties:
            arguments[name] = value
    if "selection_reason" in properties:
        arguments["selection_reason"] = reason
    return arguments


def _tool_index(tools: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {tool["function"]["name"]: tool["function"] for tool in tools}


def _role(tool: Dict[str, Any]) -> str:
    description = tool.get("description", "")
    if "MODEL step" in description:
        return "model"
    if "REFINER" in description:
        return "refiner"
    return "preprocessing"


def _payload(messages: List[Dict[str, Any]]) -> Dict[str, Any]:
    for message in messages:
        if message.get("role") == "user":
            try:
                return json.loads(message["content"])
            except (TypeError, ValueError):
                return {}
    return {}


def _ordered_models(model_names: List[str], row_count: int) -> List[str]:
    order = _SMALL_DATA_ORDER if row_count and row_count < 500 else _DEFAULT_ORDER
    ranked = sorted(
        model_names,
        key=lambda name: order.index(name[len(_TOOL_PREFIX):]) if name[len(_TOOL_PREFIX):] in order else 99,
    )
    return ranked


def _plan(tools: List[Dict[str, Any]], payload: Dict[str, Any]) -> SimpleNamespace:
    index = _tool_index(tools)
    detection = payload.get("problem_detection") or {}
    profile = payload.get("dataset_profile") or {}
    row_count = int(profile.get("row_count") or 0)
    traits = detection.get("dataset_traits") or []
    calls: List[SimpleNamespace] = []

    if "choose_task_type" in index:
        problem = detection.get("detected_problem_type")
        enum = index["choose_task_type"]["parameters"]["properties"]["task_type"]["enum"]
        if problem in enum:
            evidence = "; ".join((detection.get("top_candidates") or [{}])[0].get("evidence") or [])
            calls.append(_call("choose_task_type", {"task_type": problem, "reason": f"Detector evidence: {evidence}"}))
    if "choose_target_column" in index and detection.get("suggested_target_column"):
        enum = index["choose_target_column"]["parameters"]["properties"]["column"]["enum"]
        if detection["suggested_target_column"] in enum:
            calls.append(
                _call(
                    "choose_target_column",
                    {"column": detection["suggested_target_column"], "reason": "Suggested by the detector and consistent with the request."},
                )
            )

    chosen_prep = []
    for trait in traits:
        for recipe_id in TRAIT_RECIPES.get(trait.get("trait", ""), ()):
            name = _TOOL_PREFIX + recipe_id
            if name in index and name not in chosen_prep and recipe_id not in {"feature_selector", "parse_date"}:
                chosen_prep.append(name)
                overrides = {"method": "one_hot"} if recipe_id == "categorical_encoder" else {}
                calls.append(
                    _call(name, _arguments(index[name]["parameters"], f"Addresses dataset trait '{trait['trait']}': {trait['detail']}", overrides))
                )

    models = _ordered_models([n for n, t in index.items() if _role(t) == "model"], row_count)
    if models:
        model = models[0]
        size_reason = (
            f"{row_count} rows is small, so a simple, low-variance model is the safest first baseline"
            if row_count and row_count < 500
            else "a robust general-purpose baseline for this data size"
        )
        calls.append(_call(model, _arguments(index[model]["parameters"], size_reason)))
        if "explain_plan" in index:
            calls.append(
                _call(
                    "explain_plan",
                    {
                        "problem_type_reason": "Confirmed the detector's top candidate from its evidence.",
                        "model_choice_reason": f"{model[len(_TOOL_PREFIX):]}: {size_reason}.",
                        "preprocessing_reason": "Only steps required by detected dataset traits were added.",
                        "alternatives_considered": ", ".join(m[len(_TOOL_PREFIX):] for m in models[1:4]) or "none",
                    },
                )
            )
    return _completion(calls, "Offline planner: baseline pipeline drafted.")


def _review(tools: List[Dict[str, Any]], payload: Dict[str, Any]) -> SimpleNamespace:
    index = _tool_index(tools)
    history: List[Dict[str, Any]] = payload.get("attempt_history") or []
    attempt = int(payload.get("attempt") or len(history))
    row_count = int((payload.get("dataset_profile") or {}).get("row_count") or 0)
    latest = history[-1] if history else {}
    scored = [h for h in history if h.get("score") and h["status"] == "SUCCESS"]

    def signed(entry: Dict[str, Any]) -> float:
        value = entry["score"]["value"]
        metric = entry["score"]["metric"] or ""
        lower_better = metric in {"rmse", "mae", "mape"}
        return -value if lower_better else value

    best = max(scored, key=signed) if scored else (history[-1] if history else None)
    latest_score = latest.get("score") or {}
    critique = (
        f"Attempt {latest.get('attempt')} ({' -> '.join(latest.get('recipes', []))}) finished "
        f"{latest.get('status')}"
        + (f" with {latest_score.get('metric')} = {latest_score.get('value'):.4f}." if latest_score.get("metric") else ".")
        + (f" Best so far is attempt {best['attempt']}." if best else "")
    )

    calls: List[SimpleNamespace] = []
    models = _ordered_models([n for n, t in index.items() if _role(t) == "model"], row_count)
    refiners = [n for n, t in index.items() if _role(t) == "refiner"]
    tried_models = {
        recipe
        for entry in history
        for recipe in entry.get("recipes", [])
    }

    if "finish_search" in index and not models and not any(_role(t) != "model" for t in index.values() if t["name"].startswith(_TOOL_PREFIX)):
        # Final attempt: stop and name the best attempt.
        if "reflect" in index:
            calls.append(_call("reflect", {"critique": critique, "hypothesis": "No attempts left; select the best result."}))
        reason = (
            f"Attempt {best['attempt']} is best on {best['score']['metric']}."
            if best and best.get("score")
            else "Selected the most plausible successful attempt."
        )
        arguments = {"accepted": True, "reason": reason}
        if best:
            arguments["best_attempt"] = int(best["attempt"])
        calls.append(_call("finish_search", arguments))
        return _completion(calls, "Offline reviewer: finished.")

    # Keep the preprocessing that ran in the best attempt.
    base_configs = (best or latest).get("configs") or []
    keep_prep = [
        (_TOOL_PREFIX + item["recipe_id"], item["config"])
        for item in base_configs
        if _TOOL_PREFIX + item["recipe_id"] in index and _role(index[_TOOL_PREFIX + item["recipe_id"]]) == "preprocessing"
    ]
    untried = [m for m in models if m[len(_TOOL_PREFIX):] not in tried_models]
    best_model = next(
        (
            _TOOL_PREFIX + item["recipe_id"]
            for item in base_configs
            if _TOOL_PREFIX + item["recipe_id"] in index and _role(index[_TOOL_PREFIX + item["recipe_id"]]) == "model"
        ),
        models[0] if models else None,
    )
    rejected = payload.get("rejected_proposal")

    variant = attempt + (1 if rejected else 0)
    if untried and not rejected:
        model, hypothesis = untried[0], f"A different model family ({untried[0][len(_TOOL_PREFIX):]}) may fit this data better than {best_model[len(_TOOL_PREFIX):] if best_model else 'the baseline'}."
        model_args = _arguments(index[model]["parameters"], "Untried model family; tests whether a different inductive bias helps.")
        refiner = None
    elif refiners and not any(r[len(_TOOL_PREFIX):] in tried_models for r in refiners) and best_model:
        model, refiner = best_model, refiners[0]
        hypothesis = f"Every model family was tried; tuning/refining the best one ({best_model[len(_TOOL_PREFIX):]}) may add the last bit of performance."
        model_args = _arguments(index[model]["parameters"], "Best model so far, kept as the base for refinement.")
    else:
        model, refiner = best_model, None
        hypothesis = "Vary the model hyper-parameters around the best configuration."
        schema = index[model]["parameters"] if model else {}
        overrides = {
            name: _value_for(prop, variant)
            for name, prop in schema.get("properties", {}).items()
            if name not in {"random_state", "task_type", "selection_reason"}
            and ((prop.get("type") == "integer" and "minimum" in prop) or prop.get("enum"))
        }
        model_args = _arguments(schema, f"Hyper-parameter variant {variant} of the best model.", overrides)

    if "reflect" in index:
        calls.append(_call("reflect", {"critique": critique, "hypothesis": hypothesis, "expected_effect": "Higher validation score than the best attempt so far."}))
    for name, config in keep_prep:
        arguments = dict(config)
        arguments["selection_reason"] = "Kept from the best attempt: it addresses a detected dataset trait."
        allowed = index[name]["parameters"].get("properties", {})
        calls.append(_call(name, {k: v for k, v in arguments.items() if k in allowed}))
    if model:
        calls.append(_call(model, model_args))
    if refiner:
        overrides = {"n_trials": 5, "cv_folds": 2}
        calls.append(_call(refiner, _arguments(index[refiner]["parameters"], "Refines the best model found so far.", overrides)))
    return _completion(calls, "Offline reviewer: revising.")


async def offline_request_agent_tools(*, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]], operation: str):
    names = {tool["function"]["name"] for tool in tools}
    payload = _payload(messages)
    if "reflect" in names or "attempt_history" in payload:
        return _review(tools, payload)
    return _plan(tools, payload)


@contextlib.contextmanager
def use_offline_llm() -> Iterator[None]:
    """Route every agent LLM call (planner, reviewer, replay) to the offline scripted model."""
    from backend.app.recommendation import agent_graph, agent_replay, agent_service

    originals = (
        agent_service._request_agent_tools,
        agent_graph._request_agent_tools,
        agent_replay._request_agent_tools,
    )
    agent_service._request_agent_tools = offline_request_agent_tools
    agent_graph._request_agent_tools = offline_request_agent_tools
    agent_replay._request_agent_tools = offline_request_agent_tools
    try:
        yield
    finally:
        (
            agent_service._request_agent_tools,
            agent_graph._request_agent_tools,
            agent_replay._request_agent_tools,
        ) = originals