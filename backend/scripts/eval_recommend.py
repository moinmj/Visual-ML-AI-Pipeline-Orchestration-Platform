"""
Live evaluation of Recommend AI: runs the cases in eval_cases.json against the real LLM providers
(the keys in your .env) and prints a scorecard. Nothing is saved to the database and no recipe that
sends, writes or calls a paid service is run (the dry run never runs those).

Usage (from the repo root):
    python -m backend.scripts.eval_recommend                      # all cases once
    python -m backend.scripts.eval_recommend --only bogus_query churn_predict_and_email
    python -m backend.scripts.eval_recommend --repeat 3 --out eval_report.json --csv eval_report.csv
    python -m backend.scripts.eval_recommend --cases my_cases.json --min-pass-rate 0.8

Exit code 1 when the pass rate is below --min-pass-rate (default 0, never fails).
"""
import argparse
import json
import sys
from pathlib import Path


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Live evaluation of Recommend AI")
    p.add_argument("--cases", type=Path, default=None, help="Cases JSON (default: workflow_builder/eval_cases.json)")
    p.add_argument("--only", nargs="*", default=None, help="Case ids to run")
    p.add_argument("--repeat", type=int, default=1, help="Runs per case (LLM answers vary)")
    p.add_argument("--out", type=Path, default=None, help="Write the full JSON report here")
    p.add_argument("--csv", type=Path, default=None, help="Write one row per run here")
    p.add_argument("--min-pass-rate", type=float, default=0.0)
    a = p.parse_args(argv)

    from backend.app.recommendation.workflow_builder import evaluation as ev

    cases = ev.load_cases(a.cases, a.only)
    if not cases:
        print("No cases matched.")
        return 1
    print(f"Running {len(cases)} case(s) x {a.repeat}...\n")
    report = ev.run_suite(cases, repeat=max(1, a.repeat), progress=lambda line: print("  " + line, flush=True))
    s = report["summary"]

    print("\nFailed checks:")
    any_failed = False
    for r in report["cases"]:
        for c in r["checks"]:
            if not c["passed"]:
                any_failed = True
                print(f"  {r['id']} #{r['round']}: {c['check']} -> {c['detail']}")
    if not any_failed:
        print("  none")

    print("\nScorecard")
    print(f"  pass rate         {s['pass_rate']:.0%} of {s['runs']} runs")
    for m, v in s["pass_rate_by_mode"].items():
        print(f"    {m:<16} {v:.0%}")
    print(f"  asked questions   {s['ask_rate']:.0%} of runs (avg {s['avg_questions']} questions)")
    print(f"  avg time          {s['avg_seconds']}s, {s['avg_llm_calls']} LLM calls, {s['avg_repairs']} repairs")
    print(f"  crashes           {s['crashes']}")
    print("  by check          " + ", ".join(f"{k} {v:.0%}" for k, v in s["check_pass_rates"].items()))

    if a.out:
        a.out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        print(f"\nReport: {a.out}")
    if a.csv:
        a.csv.write_text(ev.to_csv(report["cases"]), encoding="utf-8")
        print(f"CSV: {a.csv}")
    return 1 if s["pass_rate"] < a.min_pass_rate else 0


if __name__ == "__main__":
    sys.exit(main())
