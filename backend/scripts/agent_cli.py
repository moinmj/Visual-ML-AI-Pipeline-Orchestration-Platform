"""Test the recommendation agent from the backend only: no frontend, no auth, no database.

Run from the folder that contains ``backend/``::

    # 1. What problem is this dataset? (deterministic, no LLM)
    python -m backend.scripts.agent_cli detect data.csv --request "predict who purchased"

    # 2. One planning call: which recipes, and why
    python -m backend.scripts.agent_cli plan data.csv --request "predict who purchased" --offline

    # 3. Full plan -> execute -> reflect loop, every iteration printed with its reasons
    python -m backend.scripts.agent_cli run data.csv --request "predict who purchased" \\
        --max-attempts 5 --explore-all --offline --json result.json

    # 4. Same, but with the real model (needs OPENAI_API_KEY or GROQ_API_KEY in the env/.env)
    python -m backend.scripts.agent_cli run data.csv --request "segment customers" --explore-all

Options: --target COLUMN, --problem-type TYPE, --role ROLE=COLUMN (repeatable, overrides a
detected column role), --save-model (register the accepted model in the local MLflow store;
off by default so test runs leave nothing behind).

--offline uses ``agent_offline_llm``: a scripted stand-in for the LLM that still drives the
real recipes and the real DAG executor, so the whole loop can be tested without an API key.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd


def _load(path: str) -> pd.DataFrame:
    suffix = Path(path).suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".json":
        return pd.read_json(path)
    return pd.read_csv(path)


def _roles(pairs: Optional[List[str]]) -> Optional[Dict[str, Any]]:
    if not pairs:
        return None
    roles: Dict[str, Any] = {}
    for pair in pairs:
        if "=" not in pair:
            raise SystemExit(f"--role expects ROLE=COLUMN, got '{pair}'")
        key, value = pair.split("=", 1)
        roles[key.strip()] = value.strip()
    return roles


def _rule(title: str) -> None:
    print("\n" + "=" * 100 + f"\n{title}\n" + "=" * 100)


def _print_detection(detection: Dict[str, Any]) -> None:
    _rule("PROBLEM DETECTION (deterministic, no LLM)")
    print(f"problem type : {detection['problem_type']} (source: {detection['problem_type_source']}, "
          f"detected: {detection['detected_problem_type']}, confidence {detection['confidence']}, "
          f"ambiguous: {detection['ambiguous']})")
    print(f"target       : {detection.get('target_column')} ({detection.get('target_source')})")
    roles = {k: v for k, v in (detection.get("column_roles") or {}).items() if k not in {"feature_columns", "non_feature_columns"}}
    print(f"column roles : {roles}")
    print("candidates   :")
    for candidate in detection["candidates"][:5]:
        print(f"   {candidate['score']:.3f}  {candidate['problem_type']:<26} " + " | ".join(candidate["evidence"]))
    if detection.get("dataset_traits"):
        print("traits       :")
        for trait in detection["dataset_traits"]:
            print(f"   - {trait['trait']}: {trait['detail']}")
    for issue in detection.get("issues") or []:
        print(f"ISSUE        : {issue['question']}  (suggested: {issue.get('suggested_problem_type')})")


def _print_plan(plan: Dict[str, Any]) -> None:
    _rule(f"PLAN  status={plan['status']}")
    if plan["status"] != "ready_for_review":
        for question in plan.get("questions", []):
            print(f"QUESTION: {question['question']}\n  reason: {question['reason']}")
        if plan.get("suggested_problem_type"):
            print(f"suggested problem type: {plan['suggested_problem_type']}")
        return
    print(f"problem type : {plan['problem_type']} (decided by: {plan.get('problem_type_source')})")
    print(f"target       : {plan.get('target_column')}")
    print(f"pipeline     : {plan['plan_summary']['pipeline']}")
    print("why each recipe:")
    for item in plan.get("recipe_reasons", []):
        print(f"   [{item['role']:<13}] {item['recipe_id']:<28} {item['reason']}")
    for key, value in (plan.get("plan_rationale") or {}).items():
        if key != "planner_notes":
            print(f"{key:<24}: {value}")


def _print_run(result: Dict[str, Any]) -> None:
    _rule(f"RUN  status={result['status']}  problem={result.get('problem_type')}  attempts={len(result.get('attempts', []))}")
    if result["status"] == "needs_clarification":
        for question in result.get("questions", []):
            print(f"QUESTION: {question['question']}")
        return
    for item in result.get("iteration_trace", []):
        score = item.get("score") or {}
        score_text = f"{score.get('metric')}={score.get('value'):.4f}" if score.get("metric") else "no comparable score"
        print(f"\n--- iteration {item['iteration']} ({item['origin']}){'  <== best so far' if item['best_so_far'] else ''}")
        print(f"  pipeline : {item['pipeline']}")
        print(f"  status   : {item['execution']['status']}  {score_text}  ({item['execution']['latency_ms']} ms)")
        if item["execution"].get("errors"):
            print(f"  errors   : {item['execution']['errors']}")
        print(f"  changed  : {item['changes_from_previous']['summary']}")
        motivation = item.get("motivation") or {}
        why = motivation.get("hypothesis") or motivation.get("model_choice_reason")
        if why:
            print(f"  because  : {why}")
        for recipe in item["recipes"]:
            print(f"     [{recipe['role']:<13}] {recipe['recipe_id']:<28} {recipe['reason']}")
        review = item.get("review") or {}
        if review:
            print(f"  review   : {review.get('decision')} | critique: {review.get('critique')}")
            if review.get("finish_reason"):
                print(f"             verdict: {review['finish_reason']}")
    explanation = result.get("selection_explanation") or {}
    _rule("WHY THE FINAL PIPELINE WAS CHOSEN")
    print(f"rule      : {explanation.get('selection_rule')}")
    for row in explanation.get("ranking", []):
        value = row.get("score_value")
        print(f"   rank {row['rank'] if row['rank'] is not None else '-'}: iteration {row['iteration']}  "
              f"{row.get('score_metric') or ''} {'' if value is None else f'{value:.4f}'}  {row['pipeline']} {row.get('note', '')}")
    print(f"chosen    : iteration {explanation.get('chosen_iteration')} ({explanation.get('selected_by')})")
    print(f"why best  : {explanation.get('why_best')}")
    print(f"reviewer  : {explanation.get('reviewer_verdict')} (agrees: {explanation.get('reviewer_agrees')})")
    print(f"accepted  : {result.get('accepted')}  model saved: {result.get('model_saved')}")


async def _main(args: argparse.Namespace) -> Dict[str, Any]:
    import backend.app.recipes  # noqa: F401  registers every recipe
    from backend.app.recommendation import agent_graph
    from backend.app.recommendation.agent_offline_llm import use_offline_llm
    from backend.app.recommendation.agent_service import (
        agent_provider_available,
        build_dataset_context,
        create_agent_plan,
    )
    from backend.app.recommendation.problem_detector import detect_problem

    dataframe = _load(args.dataset)
    roles = _roles(args.role)
    if args.command == "detect":
        detection = detect_problem(
            dataframe=dataframe,
            user_request=args.request,
            requested_target=args.target,
            requested_problem_type=args.problem_type,
            column_role_overrides=roles,
        )
        _print_detection(detection)
        return detection

    if not args.offline and not agent_provider_available():
        raise SystemExit("No OPENAI_API_KEY / GROQ_API_KEY configured: pass --offline to use the scripted LLM.")
    if not args.save_model:
        async def _no_save(*_args, **_kwargs):
            return {"saved": False, "skipped": True, "error": "model saving disabled in agent_cli (use --save-model)"}

        agent_graph._save_accepted_model = _no_save

    context = build_dataset_context(dataframe)
    offline = use_offline_llm() if args.offline else _null_context()
    with offline:
        if args.command == "plan":
            plan = await create_agent_plan(
                dataset_id=args.dataset_id,
                dataset_context=context,
                user_request=args.request,
                requested_target=args.target,
                requested_task_type=args.problem_type,
                dataframe=dataframe,
                column_roles=roles,
            )
            if plan.get("problem_detection"):
                _print_detection(plan["problem_detection"])
            _print_plan(plan)
            return plan
        result = await agent_graph.run_pipeline_agent(
            dataset_id=args.dataset_id,
            dataframe=dataframe,
            dataset_context=context,
            user_request=args.request,
            max_attempts=args.max_attempts,
            requested_target=args.target,
            requested_task_type=args.problem_type,
            column_roles=roles,
            explore_all_attempts=args.explore_all,
        )
        if result.get("problem_detection"):
            _print_detection(result["problem_detection"])
        _print_run(result)
        return result


class _null_context:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["detect", "plan", "run"])
    parser.add_argument("dataset", help="CSV / Excel / Parquet / JSON file")
    parser.add_argument("--request", default="Recommend the best pipeline for this dataset.")
    parser.add_argument("--target")
    parser.add_argument("--problem-type")
    parser.add_argument("--role", action="append", help="ROLE=COLUMN override, e.g. date=order_date")
    parser.add_argument("--max-attempts", type=int, default=5)
    parser.add_argument("--explore-all", action="store_true", help="run every attempt, no early stop")
    parser.add_argument("--offline", action="store_true", help="use the scripted offline LLM")
    parser.add_argument("--save-model", action="store_true")
    parser.add_argument("--dataset-id", default="cli-dataset")
    parser.add_argument("--json", help="write the full result to this JSON file")
    parser.add_argument("--verbose", action="store_true", help="show the backend's logs")
    args = parser.parse_args(argv)

    if not args.verbose:
        logging.disable(logging.WARNING)
        warnings.filterwarnings("ignore")
    result = asyncio.run(_main(args))
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=2, default=str))
        print(f"\nfull result written to {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())