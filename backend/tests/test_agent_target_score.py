"""Tests for the user-set target score: stop when reached, extend past max_attempts when not.

Everything runs offline (scripted LLM, real recipes and DAG executor), like the other agent tests.
"""

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

import backend.app.recipes  # noqa: F401
from backend.app.recommendation import agent_graph
from backend.app.recommendation.agent_offline_llm import use_offline_llm
from backend.app.recommendation.agent_router import AgentRunRequest
from backend.app.recommendation.agent_service import AgentPlanningError, build_dataset_context
from backend.app.recommendation.pipeline_families import (
    default_target_metric,
    normalize_target_score,
    target_direction,
    valid_target_metrics,
)

N = 240


def _classification_df(noisy: bool) -> pd.DataFrame:
    rng = np.random.default_rng(5)
    age = rng.integers(22, 60, N)
    salary = rng.integers(20000, 120000, N)
    label = ((age > 40) & (salary > 60000)).astype(int)
    if noisy:  # labels unrelated to the features: accuracy stays near chance
        label = rng.integers(0, 2, N)
    return pd.DataFrame({"age": age, "salary": salary, "city": rng.choice(list("ABC"), N), "purchased": label})


def _regression_df() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    sqft = rng.normal(1500, 300, N)
    return pd.DataFrame({"sqft": sqft, "rooms": rng.integers(1, 6, N), "price": sqft * 200 + rng.normal(0, 5e4, N)})


@pytest.fixture
def no_model_save(monkeypatch):
    async def _no_save(*args, **kwargs):
        return {"saved": False, "error": "disabled in tests"}

    monkeypatch.setattr(agent_graph, "_save_accepted_model", _no_save)


async def _run(df, request, **kwargs):
    with use_offline_llm():
        return await agent_graph.run_pipeline_agent(
            dataset_id="ds",
            dataframe=df,
            dataset_context=build_dataset_context(df),
            user_request=request,
            max_attempts=kwargs.pop("max_attempts", 5),
            **kwargs,
        )


# ------------------------------------------------------------------------------- helpers


def test_percentage_targets_are_normalised_only_for_fraction_metrics():
    assert normalize_target_score("accuracy", 80) == pytest.approx(0.8)
    assert normalize_target_score("accuracy", 0.8) == 0.8
    assert normalize_target_score("rmse", 1500) == 1500
    with pytest.raises(ValueError):
        normalize_target_score("accuracy", 180)


def test_metric_defaults_and_directions():
    assert default_target_metric("classification") == "accuracy"
    assert "accuracy" in valid_target_metrics("classification")
    assert "accuracy" not in valid_target_metrics("regression")
    assert target_direction("classification", "accuracy") == "max"
    assert target_direction("regression", "rmse") == "min"
    assert target_direction("regression", "mape") == "min"


def test_request_validation_rejects_bad_targets():
    ok = AgentRunRequest(dataset_id="d", request="predict x", target_score=80, target_metric=" Accuracy ")
    assert ok.target_metric == "accuracy"
    with pytest.raises(ValidationError):
        AgentRunRequest(dataset_id="d", request="predict x", target_metric="accuracy")
    with pytest.raises(ValidationError):
        AgentRunRequest(dataset_id="d", request="predict x", target_score=0.8, target_metric="vibes")
    with pytest.raises(ValidationError):
        AgentRunRequest(dataset_id="d", request="predict x", target_score=0, target_metric="accuracy")
    assert AgentRunRequest(dataset_id="d", request="predict x").target_score is None


# ------------------------------------------------------------------------- stop when met


@pytest.mark.asyncio
async def test_run_stops_at_first_attempt_when_target_is_met(no_model_save):
    result = await _run(_classification_df(noisy=False), "predict who purchased", target_score=0.5)

    assert len(result["attempts"]) == 1 and len(result["iteration_trace"]) == 1
    target = result["target"]
    assert target["met"] is True and target["metric"] == "accuracy"
    assert target["attempts_used"] == 1 and target["extended_beyond_requested"] is False
    assert target["closest_gap"] == 0
    assert result["iteration_trace"][0]["review"]["decided_by"] == "target_check"
    assert result["iteration_trace"][0]["target_check"]["met"] is True
    assert result["accepted"] is True and "Target reached at attempt 1" in result["reason"]
    assert result["status"] != "best_candidate_not_accepted"


@pytest.mark.asyncio
async def test_percentage_and_fraction_targets_behave_the_same(no_model_save):
    as_percent = await _run(_classification_df(noisy=False), "predict who purchased", target_score=50)
    assert as_percent["target"]["score"] == pytest.approx(0.5)
    assert len(as_percent["attempts"]) == 1


@pytest.mark.asyncio
async def test_lower_is_better_target_stops_when_error_is_small_enough(no_model_save):
    result = await _run(
        _regression_df(), "predict the price", target_score=1e9, target_metric="rmse"
    )
    assert result["target"]["direction"] == "min" and result["target"]["met"] is True
    assert len(result["attempts"]) == 1


# --------------------------------------------------------------- extend past max_attempts


@pytest.mark.asyncio
async def test_unreachable_target_extends_beyond_requested_attempts_and_returns_closest(no_model_save):
    result = await _run(
        _classification_df(noisy=True), "predict who purchased", target_score=0.99, max_attempts=3
    )

    target = result["target"]
    assert target["met"] is False
    assert target["requested_max_attempts"] == 3 and target["hard_max_attempts"] == 5
    assert target["attempts_used"] == 5 and target["extended_beyond_requested"] is True
    assert len(result["iteration_trace"]) == 5

    values = [a["metrics"]["accuracy"] for a in result["attempts"] if a["status"] == "SUCCESS"]
    assert result["best_candidate"]["metrics"]["accuracy"] == max(values)
    assert target["best_value"] == max(values)
    assert target["closest_gap"] == pytest.approx(round(0.99 - max(values), 6))

    # the explanation ranks on the target metric, and the verdict is not a reviewer claim of success
    explanation = result["selection_explanation"]
    assert "accuracy" in explanation["selection_rule"]
    assert explanation["chosen_iteration"] == result["best_candidate"]["attempt"]
    assert result["status"] == "best_candidate_not_accepted"
    assert result["accepted"] is False and "Target not reached" in result["reason"]


@pytest.mark.asyncio
async def test_no_extension_when_requested_attempts_already_equal_the_cap(no_model_save):
    result = await _run(
        _classification_df(noisy=True), "predict who purchased", target_score=0.99, max_attempts=5
    )
    assert result["target"]["attempts_used"] == 5
    assert result["target"]["extended_beyond_requested"] is False


@pytest.mark.asyncio
async def test_without_target_nothing_changes(no_model_save):
    result = await _run(_classification_df(noisy=False), "predict who purchased", max_attempts=3)
    assert "target" not in result
    assert len(result["attempts"]) <= 3


# --------------------------------------------------------------------------- bad metrics


@pytest.mark.asyncio
async def test_metric_that_does_not_fit_the_problem_type_is_rejected_early(no_model_save):
    with pytest.raises(AgentPlanningError) as exc:
        await _run(_regression_df(), "predict the price", target_score=0.8, target_metric="accuracy")
    assert "accuracy" in str(exc.value) and "r2_score" in str(exc.value)