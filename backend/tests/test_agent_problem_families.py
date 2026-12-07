"""Backend tests for problem-type detection, multi-family planning and the iteration trace.

Everything runs offline: LLM calls go to the scripted ``agent_offline_llm`` (or small fakes),
while recipes and the DAG executor are real.
"""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import backend.app.recipes  # noqa: F401
from backend.app.engine.dag.graph import WorkflowEdge, WorkflowGraph, WorkflowNode
from backend.app.engine.execution.executor import DAGExecutor
from backend.app.recommendation import agent_graph, agent_service
from backend.app.recommendation.agent_offline_llm import use_offline_llm
from backend.app.recommendation.agent_replay import parse_plan_summary, replay_agent_plan
from backend.app.recommendation.agent_service import (
    AGENT_TOOL_TOKEN_BUDGET,
    _estimate_tokens,
    build_agent_tools,
    build_agent_workflow,
    build_dataset_context,
    build_plan_summary,
    create_agent_plan,
)
from backend.app.recommendation.pipeline_families import (
    FAMILIES,
    available_problem_types,
    family_model_recipes,
    hidden_params,
)
from backend.app.recommendation.problem_detector import detect_problem

RNG = np.random.default_rng(11)
N = 240


def _datasets():
    t = np.arange(N)
    rng = np.random.default_rng(5)
    age = rng.integers(22, 60, N)
    salary = rng.integers(20000, 120000, N)
    return {
        "classification": (
            pd.DataFrame({
                "age": age,
                "salary": salary,
                "city": rng.choice(list("ABC"), N),
                "purchased": ((age > 40) & (salary > 60000)).astype(int),
            }),
            "predict who purchased",
        ),
        "regression": (
            pd.DataFrame({"sqft": rng.normal(1500, 300, N), "rooms": rng.integers(1, 6, N), "price": rng.normal(3e5, 5e4, N)}),
            "predict the price",
        ),
        "time_series_forecasting": (
            pd.DataFrame({
                "date": pd.date_range("2024-01-01", periods=N).strftime("%Y-%m-%d"),
                "sales": 200 + 0.4 * t + 25 * np.sin(t / 7 * 2 * np.pi) + rng.normal(0, 6, N),
            }),
            "forecast next month sales",
        ),
        "clustering": (
            pd.DataFrame({
                "customer_id": np.arange(N),
                "income": np.r_[rng.normal(30, 5, N // 2), rng.normal(80, 5, N // 2)],
                "spend": np.r_[rng.normal(70, 8, N // 2), rng.normal(20, 8, N // 2)],
            }),
            "segment my customers",
        ),
        "anomaly_detection": (
            pd.DataFrame({"temp": rng.normal(20, 2, N), "pressure": rng.normal(1, 0.1, N), "vibration": rng.normal(0, 1, N)}),
            "find unusual sensor readings",
        ),
        "survival_analysis": (
            pd.DataFrame({"patient_id": np.arange(N), "duration": rng.integers(1, 100, N), "event": rng.integers(0, 2, N), "dose": rng.normal(5, 1, N)}),
            "how long until the event happens",
        ),
        "recommendation": (
            pd.DataFrame({"user_id": rng.integers(0, 40, N), "movie_id": rng.integers(0, 30, N), "rating": rng.integers(1, 6, N)}),
            "recommend movies to users",
        ),
        "market_basket": (
            pd.DataFrame({"order_id": rng.integers(0, 60, N), "product": rng.choice(list("ABCDEFG"), N)}),
            "which products are bought together",
        ),
        "graph_analysis": (
            pd.DataFrame({
                "source": rng.choice([f"n{i}" for i in range(25)], N),
                "target": rng.choice([f"n{i}" for i in range(25)], N),
            }),
            "find communities in this network",
        ),
        "dimensionality_reduction": (
            pd.DataFrame({c: rng.normal(0, 1, N) for c in "abcdefghijkl"}),
            "reduce dimensions with pca",
        ),
    }


DATASETS = _datasets()


@pytest.fixture
def no_model_save(monkeypatch):
    async def _no_save(*args, **kwargs):
        return {"saved": False, "error": "disabled in tests"}

    monkeypatch.setattr(agent_graph, "_save_accepted_model", _no_save)


# --------------------------------------------------------------------------------- detection


@pytest.mark.parametrize("expected", list(DATASETS))
def test_detector_identifies_every_problem_family(expected):
    df, request = DATASETS[expected]
    detection = detect_problem(dataframe=df, user_request=request)
    assert detection["problem_type"] == expected, detection["candidates"]
    assert detection["candidates"][0]["evidence"], "the winning family must explain itself"


def test_detector_without_request_text_uses_data_shape_only():
    df, _ = DATASETS["market_basket"]
    assert detect_problem(dataframe=df)["problem_type"] == "market_basket"
    df, _ = DATASETS["graph_analysis"]
    detection = detect_problem(dataframe=df)
    assert detection["problem_type"] == "graph_analysis"
    assert detection["target_column"] is None  # a column called "target" in an edge list is not a label


def test_generic_recommend_wording_does_not_mean_recommender():
    df, _ = DATASETS["classification"]
    detection = detect_problem(dataframe=df, user_request="Recommend the best pipeline for this dataset")
    assert detection["problem_type"] == "classification"
    assert all(c["problem_type"] != "recommendation" for c in detection["candidates"])


def test_continuous_target_with_classification_is_flagged_with_suggested_fix():
    df = pd.DataFrame({
        "age": np.arange(22, 42),
        "salary": RNG.integers(20000, 90000, 20),
        "experience": RNG.integers(0, 15, 20),
        "purchased": RNG.integers(0, 2, 20),
    })
    conflict = detect_problem(dataframe=df, requested_target="salary", requested_problem_type="classification")
    assert conflict["issues"] and conflict["issues"][0]["suggested_problem_type"] == "regression"
    ok = detect_problem(dataframe=df, requested_target="purchased", requested_problem_type="classification")
    assert ok["issues"] == []
    assert any(t["trait"] == "tiny_dataset" for t in ok["dataset_traits"])


def test_detector_output_contains_no_row_values():
    df = pd.DataFrame({"name": ["Secret Alice", "Secret Bob"] * 20, "y": [0, 1] * 20})
    detection = detect_problem(dataframe=df)
    assert "Secret" not in json.dumps(detection, default=str)


def test_explicit_request_beats_a_numeric_column_named_like_a_target():
    df, _ = DATASETS["clustering"]  # has an "income" column
    assert detect_problem(dataframe=df, user_request="segment my customers")["problem_type"] == "clustering"


# ------------------------------------------------------------------------- tools & workflows


@pytest.mark.parametrize("problem_type", [p for p in FAMILIES if p in available_problem_types()])
def test_family_tools_offer_only_family_recipes_with_hidden_column_params(problem_type):
    tools, tool_recipes = build_agent_tools(["a", "b"], problem_type, include_explain=True)
    assert sum(_estimate_tokens(t) for t in tools) <= AGENT_TOOL_TOKEN_BUDGET + 200
    if problem_type not in {"classification", "regression"}:
        assert set(family_model_recipes(problem_type)) <= set(tool_recipes.values())
        for tool in tools:
            name = tool["function"]["name"]
            if name in tool_recipes:
                properties = tool["function"]["parameters"].get("properties", {})
                assert "selection_reason" in properties
                for param in hidden_params(tool_recipes[name]):
                    assert param not in properties, f"{param} must be bound by the server"


_FAMILY_SELECTIONS = {
    "classification": [("categorical_encoder", {"method": "one_hot"}), ("random_forest_trainer", {"task_type": "classification"})],
    "regression": [("linear_trainer", {"task_type": "regression"})],
    "time_series_forecasting": [("lag_feature_engineering", {"lag_periods": "1, 7", "rolling_windows": "7"}), ("random_forest_trainer", {"task_type": "regression"})],
    "clustering": [("feature_scaler", {"method": "standard"}), ("clustering", {"algorithm": "KMeans", "n_clusters": 2})],
    "anomaly_detection": [("isolation_forest", {"contamination": 0.05})],
    "survival_analysis": [("survival_model", {"model_type": "cox_ph"})],
    "recommendation": [("recommendation_engine", {"n_factors": 4})],
    "market_basket": [("association_rule_mining", {"min_support": 0.05})],
    "graph_analysis": [("graph_network_analysis", {})],
    "dimensionality_reduction": [("pca", {"n_components": 3})],
}


@pytest.mark.parametrize("problem_type", list(_FAMILY_SELECTIONS))
def test_every_family_builds_a_valid_workflow_that_executes(problem_type):
    if problem_type not in available_problem_types():
        pytest.skip(f"{problem_type} needs an optional package that is not installed")
    df, request = DATASETS[problem_type]
    detection = detect_problem(dataframe=df, user_request=request, requested_problem_type=problem_type)
    workflow = build_agent_workflow(
        "dataset-1",
        detection["target_column"],
        _FAMILY_SELECTIONS[problem_type],
        problem_type,
        detection["column_roles"],
    )
    assert workflow.get_diagnostics()["is_valid"]
    result = DAGExecutor.execute_workflow(
        execution_id=f"family-{problem_type}",
        workflow=workflow,
        initial_df=df,
        context={"target_column": detection["target_column"]} if detection["target_column"] else {},
    )
    assert result.status == "SUCCESS", [n.error_message for n in result.node_results if n.status == "FAILED"]
    assert result.final_metrics


def test_arima_pipeline_receives_server_bound_date_and_target():
    if "arima_forecaster" not in family_model_recipes("time_series_forecasting"):
        pytest.skip("statsmodels is not installed")
    df, request = DATASETS["time_series_forecasting"]
    detection = detect_problem(dataframe=df, user_request=request)
    workflow = build_agent_workflow("ds", "sales", [("arima_forecaster", {"p": 1, "d": 1, "q": 1})], "time_series_forecasting", detection["column_roles"])
    model = workflow.nodes[-1]
    assert model.config["date_column"] == "date" and model.config["target_column"] == "sales"


def test_dataframe_training_recipes_are_not_forced_behind_a_split():
    workflow = WorkflowGraph(
        nodes=[
            WorkflowNode(id="agent_data", recipe_id="csv_loader", config={"dataset_id": "x"}),
            WorkflowNode(id="agent_model", recipe_id="survival_model", config={"duration_col": "duration", "event_col": "event"}),
        ],
        edges=[WorkflowEdge(source="agent_data", target="agent_model")],
    )
    assert workflow.get_diagnostics()["is_valid"]


# ---------------------------------------------------------------------------------- planner


@pytest.mark.asyncio
async def test_conflicting_user_choice_is_answered_without_calling_the_llm(monkeypatch):
    async def must_not_be_called(**kwargs):
        pytest.fail("No LLM call is needed for a deterministic conflict.")

    monkeypatch.setattr(agent_service, "_request_agent_tools", must_not_be_called)
    df = pd.DataFrame({"age": np.arange(20), "salary": RNG.integers(1, 10**5, 20), "purchased": [0, 1] * 10})
    plan = await create_agent_plan(
        dataset_id="ds",
        dataset_context=build_dataset_context(df),
        user_request="classify salary",
        requested_target="salary",
        requested_task_type="classification",
        dataframe=df,
    )
    assert plan["status"] == "needs_clarification"
    assert plan["suggested_problem_type"] == "regression"


@pytest.mark.asyncio
@pytest.mark.parametrize("problem_type", ["classification", "clustering", "market_basket", "survival_analysis"])
async def test_offline_planner_detects_family_and_explains_each_recipe(problem_type):
    if problem_type not in available_problem_types():
        pytest.skip("optional package missing")
    df, request = DATASETS[problem_type]
    with use_offline_llm():
        plan = await create_agent_plan(
            dataset_id="ds",
            dataset_context=build_dataset_context(df),
            user_request=request,
            requested_target=None,
            dataframe=df,
        )
    assert plan["status"] == "ready_for_review", plan
    assert plan["problem_type"] == problem_type
    assert plan["recipe_reasons"] and all(item["reason"] for item in plan["recipe_reasons"])
    assert plan["plan_rationale"].get("model_choice_reason")
    assert plan["validation"]["is_valid"]


@pytest.mark.asyncio
async def test_planner_switches_family_when_the_llm_reframes_the_problem(monkeypatch):
    df, _ = DATASETS["clustering"]
    calls = []

    async def fake_llm(*, messages, tools, operation):
        names = {tool["function"]["name"] for tool in tools}
        calls.append(names)
        if "choose_task_type" in names:
            tool_calls = [SimpleNamespace(function=SimpleNamespace(name="choose_task_type", arguments=json.dumps({"task_type": "clustering", "reason": "User wants segments."})))]
        else:
            tool_calls = [SimpleNamespace(function=SimpleNamespace(name="select_recipe_clustering", arguments=json.dumps({"n_clusters": 2, "selection_reason": "two income groups"})))]
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason="tool_calls", message=SimpleNamespace(content="", tool_calls=tool_calls))])

    monkeypatch.setattr(agent_service, "_request_agent_tools", fake_llm)
    plan = await create_agent_plan(
        dataset_id="ds",
        dataset_context=build_dataset_context(df),
        user_request="predict income",  # detector says regression; the model re-frames it
        requested_target=None,
        dataframe=df,
    )
    assert plan["status"] == "ready_for_review"
    assert plan["problem_type"] == "clustering"
    assert len(calls) == 2 and "select_recipe_clustering" in calls[1]
    assert plan["recipe_reasons"][0]["reason"] == "two income groups"


# ------------------------------------------------------------------------ reflexive loop


async def _run(problem_type, **kwargs):
    df, request = DATASETS[problem_type]
    with use_offline_llm():
        return await agent_graph.run_pipeline_agent(
            dataset_id="ds",
            dataframe=df,
            dataset_context=build_dataset_context(df),
            user_request=request,
            max_attempts=kwargs.pop("max_attempts", 5),
            **kwargs,
        )


@pytest.mark.asyncio
async def test_explore_all_runs_five_distinct_iterations_and_explains_the_winner(no_model_save):
    result = await _run("classification", explore_all_attempts=True)
    trace = result["iteration_trace"]

    assert len(trace) == 5 and len(result["attempts"]) == 5
    assert len({item["pipeline"] + json.dumps(item["recipes"], sort_keys=True, default=str) for item in trace}) == 5
    for item in trace:
        assert item["recipes"] and all(recipe["reason"] for recipe in item["recipes"])
        assert item["review"] and item["review"]["critique"]
        assert "summary" in item["changes_from_previous"]
    assert all(item["review"]["decision"] == "revise" for item in trace[:-1])
    assert trace[-1]["review"]["decision"] == "finish"

    explanation = result["selection_explanation"]
    scored = [i for i in trace if i["score"] and i["execution"]["status"] == "SUCCESS"]
    best = max(scored, key=lambda i: i["score"]["value"])
    assert explanation["chosen_iteration"] == best["iteration"]
    assert result["best_candidate"]["attempt"] == best["iteration"]
    assert explanation["ranking"][0]["iteration"] == best["iteration"]
    assert f"Iteration {best['iteration']}" in explanation["why_best"]
    assert result["problem_detection"]["problem_type"] == "classification"


@pytest.mark.asyncio
async def test_lower_is_better_metrics_rank_correctly_for_forecasting(no_model_save):
    result = await _run("time_series_forecasting", explore_all_attempts=True, max_attempts=3)
    ranking = [row for row in result["selection_explanation"]["ranking"] if row["rank"]]
    values = [row["score_value"] for row in ranking]
    assert ranking[0]["score_metric"] == "rmse"
    assert values == sorted(values)


@pytest.mark.asyncio
async def test_family_without_metric_uses_the_reviewers_pick(no_model_save):
    result = await _run("anomaly_detection", explore_all_attempts=True, max_attempts=3)
    explanation = result["selection_explanation"]
    assert result["accepted"] is True  # model saving is stubbed out in tests
    assert explanation["chosen_iteration"] == explanation["reviewer_best_attempt"]
    assert "reviewer" in explanation["selected_by"]


@pytest.mark.asyncio
async def test_repeated_proposal_is_sent_back_once_then_stops(monkeypatch, no_model_save):
    df, request = DATASETS["regression"]
    seen_feedback = []

    async def stubborn_reviewer(**kwargs):
        seen_feedback.append(kwargs.get("repeat_feedback"))
        return {
            "action": "revise",
            "recipe_selections": [("linear_trainer", {"task_type": "regression"})],
            "reasons": {"linear_trainer": "same again"},
            "reflection": {"critique": "c", "hypothesis": "h"},
        }

    monkeypatch.setattr(agent_graph, "_review_attempt", stubborn_reviewer)

    async def plan(**kwargs):
        workflow = build_agent_workflow("ds", "price", [("linear_trainer", {"task_type": "regression"})], "regression")
        return {"status": "ready_for_review", "task_type": "regression", "target_column": "price", "workflow": workflow.model_dump()}

    monkeypatch.setattr(agent_graph, "create_agent_plan", plan)
    result = await agent_graph.run_pipeline_agent(
        dataset_id="ds", dataframe=df, dataset_context=build_dataset_context(df),
        user_request=request, max_attempts=5,
    )
    assert seen_feedback[0] is None and seen_feedback[1] and "repeats" in seen_feedback[1]
    assert len(result["attempts"]) == 1
    assert len(result["rejected_proposals"]) == 2
    assert "repeated a pipeline" in result["reason"]


# ------------------------------------------------------------------------------------ replay


@pytest.mark.asyncio
async def test_non_supervised_summary_replays_to_the_same_fingerprint():
    df, request = DATASETS["clustering"]
    detection = detect_problem(dataframe=df, user_request=request)
    workflow = build_agent_workflow("ds", None, _FAMILY_SELECTIONS["clustering"], "clustering", detection["column_roles"])
    context = build_dataset_context(df)
    summary = build_plan_summary(workflow.model_dump(), "clustering", None, context, column_roles=detection["column_roles"])

    spec = parse_plan_summary(summary["llm_summary"])
    assert spec.task_type == "clustering" and spec.column_roles

    replayed = await replay_agent_plan(
        summary_id=1,
        summary_text=summary["llm_summary"],
        expected_fingerprint=summary["fingerprint"],
        dataset_id="ds",
        dataset_context=context,
        mode="direct",
    )
    assert replayed["replay"]["verified"] is True


# ------------------------------------------- models that return one tool call per response


def _one_tool_per_response(log):
    """Wrap the offline LLM so it behaves like Groq-hosted models: one tool call per reply."""
    from backend.app.recommendation import agent_offline_llm

    async def fake(*, messages, tools, operation):
        reply = await agent_offline_llm.offline_request_agent_tools(messages=messages, tools=tools, operation=operation)
        reply.choices[0].message.tool_calls = reply.choices[0].message.tool_calls[:1]
        log.append((operation, [c.function.name for c in reply.choices[0].message.tool_calls]))
        return reply

    return fake


@pytest.mark.asyncio
async def test_planner_follows_up_when_the_model_only_chooses_the_task_type(monkeypatch):
    log = []
    monkeypatch.setattr(agent_service, "_request_agent_tools", _one_tool_per_response(log))
    df, request = DATASETS["classification"]
    plan = await create_agent_plan(
        dataset_id="ds", dataset_context=build_dataset_context(df), user_request=request,
        requested_target=None, dataframe=df,
    )
    assert plan["status"] == "ready_for_review"
    assert log[0][1] == ["choose_task_type"]  # the exact failure seen with Groq
    assert any(r["role"] == "model" for r in plan["recipe_reasons"])


@pytest.mark.asyncio
async def test_planner_falls_back_to_a_default_model_when_none_is_ever_chosen(monkeypatch):
    async def stubborn(*, messages, tools, operation):
        names = {tool["function"]["name"] for tool in tools}
        calls = []
        if "choose_task_type" in names:
            calls = [SimpleNamespace(function=SimpleNamespace(
                name="choose_task_type",
                arguments=json.dumps({"task_type": "classification", "reason": "binary label"}),
            ))]
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="", tool_calls=calls))])

    monkeypatch.setattr(agent_service, "_request_agent_tools", stubborn)
    df, request = DATASETS["classification"]
    plan = await create_agent_plan(
        dataset_id="ds", dataset_context=build_dataset_context(df), user_request=request,
        requested_target=None, dataframe=df,
    )
    assert plan["status"] == "ready_for_review"
    model = next(r for r in plan["recipe_reasons"] if r["role"] == "model")
    assert model["reason"].startswith("Server fallback")
    assert any("did not select a model recipe" in note for note in plan["notes"])


@pytest.mark.asyncio
async def test_full_loop_with_one_tool_per_response_still_explores_every_iteration(monkeypatch, no_model_save):
    log = []
    fake = _one_tool_per_response(log)
    monkeypatch.setattr(agent_service, "_request_agent_tools", fake)
    monkeypatch.setattr(agent_graph, "_request_agent_tools", fake)
    df, request = DATASETS["classification"]
    result = await agent_graph.run_pipeline_agent(
        dataset_id="ds", dataframe=df, dataset_context=build_dataset_context(df),
        user_request=request, max_attempts=4, explore_all_attempts=True,
    )
    assert len(result["attempts"]) == 4
    assert len({item["pipeline"] for item in result["iteration_trace"]}) == 4
    assert ("review the pipeline result", ["reflect"]) in log  # reflect-only replies are followed up
    assert result["selection_explanation"]["chosen_iteration"] is not None


# ------------------------------------------------------------- planning steps in /plan


@pytest.mark.asyncio
async def test_plan_response_lists_every_planning_step_as_attempts(monkeypatch):
    log = []
    monkeypatch.setattr(agent_service, "_request_agent_tools", _one_tool_per_response(log))
    df, request = DATASETS["classification"]
    plan = await create_agent_plan(
        dataset_id="ds", dataset_context=build_dataset_context(df), user_request=request,
        requested_target=None, dataframe=df,
    )
    attempts = plan["attempts"]
    assert [a["attempt"] for a in attempts] == list(range(1, len(attempts) + 1))
    assert attempts[0]["step"] == "problem_detection" and attempts[0]["llm_call"] is False
    llm_steps = [a for a in attempts if a["llm_call"]]
    assert len(llm_steps) == len(log)  # one entry per LLM call
    assert llm_steps[0]["tool_calls"][0]["tool"] == "choose_task_type"
    assert "follow-up is needed" in llm_steps[0]["outcome"]
    model_calls = [c for a in llm_steps for c in a["tool_calls"] if c.get("recipe_id") == "linear_trainer"]
    assert model_calls and model_calls[0]["reason"] and "selection_reason" not in model_calls[0]["arguments"]


@pytest.mark.asyncio
async def test_clarification_still_reports_the_detection_step(monkeypatch):
    async def must_not_be_called(**kwargs):
        pytest.fail("no LLM call expected")

    monkeypatch.setattr(agent_service, "_request_agent_tools", must_not_be_called)
    df = pd.DataFrame({"age": np.arange(20), "salary": RNG.integers(1, 10**5, 20), "purchased": [0, 1] * 10})
    plan = await create_agent_plan(
        dataset_id="ds", dataset_context=build_dataset_context(df), user_request="classify salary",
        requested_target="salary", requested_task_type="classification", dataframe=df,
    )
    assert plan["status"] == "needs_clarification"
    assert [a["step"] for a in plan["attempts"]] == ["problem_detection"]
    assert plan["attempts"][0]["issues"][0]["suggested_problem_type"] == "regression"


@pytest.mark.asyncio
async def test_run_result_includes_planning_attempts(no_model_save):
    result = await _run("clustering", max_attempts=2)
    steps = [a["step"] for a in result["planning_attempts"]]
    assert steps[0] == "problem_detection" and "plan" in steps
    assert all(a["attempt"] for a in result["attempts"])  # /run's attempts are still executions