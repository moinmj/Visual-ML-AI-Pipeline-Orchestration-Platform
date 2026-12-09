"""
Evaluation of Recommend AI against a live LLM: runs a set of real requests (eval_cases.json) through
build_pipeline in every mode, answers its questions from each case's script, and scores the result
against what the case expects. Run it with backend/scripts/eval_recommend.py.

A case:
  {"id", "mode": build|extend_from_node|configure_node, "query",
   "sources": [{"node_id", "label", "data": {"generate": "<generator>", "n": 60, ...}}]   (build)
   "canvas": {...}, "target_node_id": "..."                                                (node modes)
   "as_sub_workflow": true,
   "answers": [{"field": "ml_anyway", "answer": "..."}],   answers to give when asked (by field)
   "expect": {...}}

What "expect" can check (all optional):
  status_in             final status is one of these
  first_asks_field      the first reply asks a question with this field
  asks_nothing          the first reply asks no question
  max_questions         no reply asks more than this many questions
  never_asks_about      no question mentions any of these words (choices the builder must make itself)
  recipes_include       each entry: a recipe id, or "a|b" (any of them) must be in the result
  recipes_exclude       none of these recipe ids may appear
  target_column         the result's target column
  column_map            {"word": "column"} pairs the understanding must contain
  steps_built_min       share (0-1) of understood steps that were built
  dry_run_status_in     dry run status is one of these
  needs_setup_fields    these fields must be listed for setup
  sub_workflow          a sub-workflow was returned
  suggest_mode          configure: the reply suggests this mode
  changed_fields_any    configure: at least one of these settings was changed
  config_equals         configure: these settings have these values afterwards
  max_seconds           the whole case (all rounds) took at most this long
"""
import json
import random
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

CASES_FILE = Path(__file__).with_name("eval_cases.json")
MAX_ROUNDS = 3


# ── Data generators (deterministic) ─────────────────────────────────────────────────────
def _rng(seed: int) -> random.Random:
    return random.Random(seed)


def gen_churn(n: int = 80, seed: int = 1) -> List[Dict[str, Any]]:
    r = _rng(seed)
    return [{"customer_id": f"C{i:04d}", "email": f"user{i}@example.com", "tenure_months": r.randint(1, 72),
             "monthly_charges": round(r.uniform(20, 120), 2), "contract": r.choice(["monthly", "yearly", "two_year"]),
             "region": r.choice(["North", "South", "East", "West"]), "churned": r.choice(["yes", "no", "no"])}
            for i in range(n)]


def gen_leads(n: int = 40, seed: int = 2) -> List[Dict[str, Any]]:
    r = _rng(seed)
    return [{"lead_name": f"Lead {i}", "email": f"lead{i}@example.com", "phone": f"+9170000{i:05d}",
             "budget_k": r.randint(250, 900),
             "inquiry": f"Looking for a {r.randint(1, 4)}BR apartment in {r.choice(['Marina', 'Downtown', 'Hills'])} "
                        f"around ${r.randint(300, 900)}k, ready to view soon.",
             "status": r.choice(["hot", "warm", "cold"])} for i in range(n)]


def gen_one_lead(n: int = 1, seed: int = 3) -> List[Dict[str, Any]]:
    return gen_leads(1, seed)


def gen_sales(n: int = 60, seed: int = 4, year: int = 2021) -> List[Dict[str, Any]]:
    r = _rng(seed + year)
    return [{"OrderDate": f"{year}-{r.randint(1, 12):02d}-{r.randint(1, 28):02d}", "OrderNumber": f"SO{year}{i:04d}",
             "OrderLineItem": 1, "ProductKey": r.randint(1, 6), "CustomerKey": r.randint(1, 30),
             "TerritoryKey": r.randint(1, 4), "OrderQuantity": r.randint(1, 5)} for i in range(n)]


def gen_products(n: int = 6, seed: int = 5) -> List[Dict[str, Any]]:
    r = _rng(seed)
    return [{"ProductKey": k, "ProductName": f"Product {k}", "ProductSubcategoryKey": r.randint(1, 3),
             "ProductCost": round(r.uniform(5, 50), 2), "ProductPrice": round(r.uniform(60, 200), 2),
             "ProductDescription": "A long marketing description of the product."} for k in range(1, n + 1)]


def gen_daily_sales(n: int = 120, seed: int = 6) -> List[Dict[str, Any]]:
    r = _rng(seed)
    return [{"date": f"2026-{1 + d // 28:02d}-{1 + d % 28:02d}", "store": r.choice(["A", "B"]),
             "revenue": round(1000 + 10 * d + r.uniform(-100, 100), 2)} for d in range(n)]


def gen_no_dates(n: int = 60, seed: int = 7) -> List[Dict[str, Any]]:
    r = _rng(seed)
    return [{"store": r.choice(["A", "B", "C"]), "revenue": round(r.uniform(500, 3000), 2),
             "visitors": r.randint(50, 500)} for _ in range(n)]


def gen_reviews(n: int = 50, seed: int = 8) -> List[Dict[str, Any]]:
    r = _rng(seed)
    good, bad = ["Great service, will order again", "Fast delivery and friendly staff"], \
        ["Terrible support, still waiting", "Product broke after a day"]
    return [{"review_id": i, "product": r.choice(["X1", "X2"]), "review_text": r.choice(good + bad),
             "rating": r.randint(1, 5)} for i in range(n)]


GENERATORS: Dict[str, Callable[..., List[Dict[str, Any]]]] = {
    "churn": gen_churn, "leads": gen_leads, "one_lead": gen_one_lead, "sales": gen_sales, "products": gen_products,
    "daily_sales": gen_daily_sales, "no_dates": gen_no_dates, "reviews": gen_reviews,
}


def rows(spec: Any) -> List[Dict[str, Any]]:
    """Rows from {"generate": name, ...args} or a literal list."""
    if isinstance(spec, list):
        return spec
    spec = dict(spec or {})
    fn = GENERATORS[spec.pop("generate")]
    return fn(**spec)


def _materialize_node(n: Dict[str, Any]) -> Dict[str, Any]:
    if "data" in n:
        n.setdefault("config", {})["data"] = rows(n.pop("data"))
    return n


def materialize(case: Dict[str, Any]) -> Dict[str, Any]:
    """The case with generated rows in place: sources -> manual_data_entry, canvas nodes too."""
    c = json.loads(json.dumps(case))
    c["sources"] = [dict(_materialize_node(s), recipe_id=s.get("recipe_id", "manual_data_entry"))
                    for s in c.get("sources") or []]
    if c.get("canvas"):
        c["canvas"]["nodes"] = [_materialize_node(n) for n in c["canvas"].get("nodes") or []]
    return c


# ── Running a case ──────────────────────────────────────────────────────────────────────
def run_case(case: Dict[str, Any], llm: Optional[Callable[..., Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Runs a case through all its rounds. llm replaces the live LLM (tests); None = live.
    Returns {"id", "replies": [...], "final", "seconds", "llm_calls", "error"}."""
    from unittest.mock import patch
    from backend.app.recipes.agents import llm_client
    from backend.app.recommendation.workflow_builder import build_pipeline

    c = materialize(case)
    target = llm or llm_client.call_live_llm
    calls = {"n": 0}

    def counted(*a, **kw):
        calls["n"] += 1
        return target(*a, **kw)

    replies: List[Dict[str, Any]] = []
    answers: List[Dict[str, Any]] = []
    clarification_id = None
    started = time.time()
    error = None
    with patch.object(llm_client, "call_live_llm", side_effect=counted):
        for _ in range(MAX_ROUNDS):
            try:
                out = build_pipeline(c["query"], c.get("sources") or [], mode=c.get("mode", "build"),
                                     hints=c.get("hints"), answers=answers or None, canvas=c.get("canvas"),
                                     target_node_id=c.get("target_node_id"), as_sub_workflow=bool(c.get("as_sub_workflow")),
                                     clarification_id=clarification_id)
            except Exception as e:    # a crash is a result too
                error = f"{type(e).__name__}: {e}"[:300]
                break
            replies.append(out)
            if out.get("status") != "needs_clarification":
                break
            new = _script_answers(out.get("questions") or [], c.get("answers") or [])
            if not new:
                break                 # asked something the case has no answer for: stop here
            answers = new
            clarification_id = out.get("clarification_id")
    return {"id": c["id"], "replies": replies, "final": replies[-1] if replies else {},
            "seconds": round(time.time() - started, 2), "llm_calls": calls["n"], "error": error}


def _script_answers(questions: List[Dict[str, Any]], script: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    out = []
    for q in questions:
        for a in script:
            if (a.get("field") and a["field"] == q.get("field")) or \
                    (a.get("question_contains") and a["question_contains"].lower() in q.get("question", "").lower()):
                out.append({"question": q.get("question", ""), "answer": a["answer"], "field": q.get("field") or ""})
                break
    return out


# ── Scoring ─────────────────────────────────────────────────────────────────────────────
def _recipes(final: Dict[str, Any]) -> List[str]:
    nodes = list((final.get("recommended_dag") or {}).get("nodes") or [])
    nodes += list((final.get("sub_workflow") or {}).get("nodes") or [])
    return [n.get("recipe_id") for n in nodes]


def score(case: Dict[str, Any], run: Dict[str, Any]) -> List[Dict[str, Any]]:
    """One {"check", "passed", "detail"} per expectation."""
    exp, final, replies = case.get("expect") or {}, run["final"], run["replies"]
    first = replies[0] if replies else {}
    checks: List[Dict[str, Any]] = []

    def add(name: str, ok: bool, detail: Any = "") -> None:
        checks.append({"check": name, "passed": bool(ok), "detail": str(detail)[:200]})

    if run.get("error"):
        add("no_crash", False, run["error"])
        return checks
    add("no_crash", True)
    if "status_in" in exp:
        add("status_in", final.get("status") in exp["status_in"], final.get("status"))
    if "first_asks_field" in exp:
        fields = [q.get("field") for q in first.get("questions") or []]
        add("first_asks_field", exp["first_asks_field"] in fields, fields)
    if exp.get("asks_nothing"):
        add("asks_nothing", first.get("status") != "needs_clarification", [q.get("question") for q in first.get("questions") or []])
    asked = [q for r in replies for q in r.get("questions") or []]
    if "max_questions" in exp:
        most = max((len(r.get("questions") or []) for r in replies), default=0)
        add("max_questions", most <= exp["max_questions"], most)
    if exp.get("never_asks_about"):
        bad = [q["question"] for q in asked
               if any(re.search(r"\b" + re.escape(w) + r"\b", q.get("question", ""), re.IGNORECASE)
                      for w in exp["never_asks_about"])]
        add("never_asks_about", not bad, bad)
    recipes = _recipes(final)
    for want in exp.get("recipes_include") or []:
        add(f"includes:{want}", any(r in recipes for r in want.split("|")), recipes)
    if exp.get("recipes_exclude"):
        found = [r for r in exp["recipes_exclude"] if r in recipes]
        add("recipes_exclude", not found, found)
    if "target_column" in exp:
        add("target_column", final.get("target_column") == exp["target_column"], final.get("target_column"))
    if exp.get("column_map"):
        got = (final.get("understanding") or {}).get("column_map") or {}
        add("column_map", all(got.get(k) == v for k, v in exp["column_map"].items()), got)
    if "steps_built_min" in exp:
        steps = (final.get("understanding") or {}).get("steps") or []
        share = (sum(1 for s in steps if s.get("status") == "built") / len(steps)) if steps else 0.0
        add("steps_built_min", share >= exp["steps_built_min"], f"{share:.2f} of {len(steps)} steps")
    if "dry_run_status_in" in exp:
        add("dry_run_status_in", (final.get("dry_run") or {}).get("status") in exp["dry_run_status_in"],
            (final.get("dry_run") or {}).get("status"))
    if exp.get("needs_setup_fields"):
        fields = {x.get("field") for x in final.get("needs_setup") or []}
        add("needs_setup_fields", set(exp["needs_setup_fields"]) <= fields, sorted(f for f in fields if f))
    if "sub_workflow" in exp:
        add("sub_workflow", bool(final.get("sub_workflow")) == bool(exp["sub_workflow"]), bool(final.get("sub_workflow")))
    if "suggest_mode" in exp:
        add("suggest_mode", final.get("suggest_mode") == exp["suggest_mode"], final.get("suggest_mode"))
    if exp.get("changed_fields_any"):
        changed = [c.get("field") for c in final.get("changes") or []]
        add("changed_fields_any", any(f in changed for f in exp["changed_fields_any"]), changed)
    if exp.get("config_equals"):
        cfg = final.get("config") or {}
        add("config_equals", all(cfg.get(k) == v for k, v in exp["config_equals"].items()),
            {k: cfg.get(k) for k in exp["config_equals"]})
    if "max_seconds" in exp:
        add("max_seconds", run["seconds"] <= exp["max_seconds"], run["seconds"])
    return checks


# ── Suite ───────────────────────────────────────────────────────────────────────────────
def load_cases(path: Optional[Path] = None, only: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    cases = json.loads(Path(path or CASES_FILE).read_text(encoding="utf-8"))["cases"]
    return [c for c in cases if not only or c["id"] in only]


def run_suite(cases: List[Dict[str, Any]], llm: Optional[Callable[..., Dict[str, Any]]] = None,
              repeat: int = 1, progress: Optional[Callable[[str], None]] = None) -> Dict[str, Any]:
    """Runs every case `repeat` times. Returns {"summary", "cases": [...]} (JSON-ready)."""
    results = []
    for case in cases:
        for i in range(repeat):
            run = run_case(case, llm)
            checks = score(case, run)
            final = run["final"]
            results.append({
                "id": case["id"], "mode": case.get("mode", "build"), "round": i + 1,
                "passed": all(c["passed"] for c in checks), "checks": checks,
                "final_status": final.get("status"), "questions_asked": sum(len(r.get("questions") or []) for r in run["replies"]),
                "rounds": len(run["replies"]), "repairs": final.get("repairs"), "llm_calls": run["llm_calls"],
                "seconds": run["seconds"], "provider": final.get("provider_used"),
                "dry_run": (final.get("dry_run") or {}).get("status"), "error": run["error"],
                # what was asked and warned, for diagnosing a failure without re-running it
                "questions": [q.get("question") for r in run["replies"] for q in r.get("questions") or []],
                "warnings": [str(w)[:200] for w in (final.get("warnings") or [])[:8]],
                "dry_run_reason": (final.get("dry_run") or {}).get("reason"),
            })
            if progress:
                progress(f"{case['id']} #{i + 1}: {'PASS' if results[-1]['passed'] else 'FAIL'} "
                         f"({final.get('status')}, {run['seconds']}s, {run['llm_calls']} LLM calls)")
    return {"summary": summarize(results), "cases": results}


def summarize(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(results) or 1
    by_check: Dict[str, List[bool]] = {}
    for r in results:
        for c in r["checks"]:
            by_check.setdefault(c["check"].split(":")[0], []).append(c["passed"])
    by_mode: Dict[str, List[bool]] = {}
    for r in results:
        by_mode.setdefault(r["mode"], []).append(r["passed"])
    return {
        "runs": len(results),
        "pass_rate": round(sum(r["passed"] for r in results) / n, 3),
        "pass_rate_by_mode": {m: round(sum(v) / len(v), 3) for m, v in by_mode.items()},
        "check_pass_rates": {k: round(sum(v) / len(v), 3) for k, v in sorted(by_check.items())},
        "ask_rate": round(sum(1 for r in results if r["questions_asked"]) / n, 3),
        "avg_questions": round(sum(r["questions_asked"] for r in results) / n, 2),
        "avg_seconds": round(sum(r["seconds"] for r in results) / n, 2),
        "avg_llm_calls": round(sum(r["llm_calls"] for r in results) / n, 2),
        "avg_repairs": round(sum((r["repairs"] or 0) for r in results) / n, 2),
        "crashes": sum(1 for r in results if r["error"]),
        "failed_cases": sorted({r["id"] for r in results if not r["passed"]}),
    }


def to_csv(results: List[Dict[str, Any]]) -> str:
    import csv
    import io
    buf = io.StringIO()
    cols = ["id", "mode", "round", "passed", "final_status", "questions_asked", "rounds", "repairs", "llm_calls",
            "seconds", "provider", "dry_run", "failed_checks", "questions", "warnings", "error"]
    w = csv.DictWriter(buf, fieldnames=cols)
    w.writeheader()
    for r in results:
        w.writerow({**{k: r.get(k) for k in cols if k not in ("failed_checks", "questions", "warnings")},
                    "questions": " | ".join(r.get("questions") or []), "warnings": " | ".join(r.get("warnings") or []),
                    "failed_checks": "; ".join(f"{c['check']} ({c['detail']})" for c in r["checks"] if not c["passed"])})
    return buf.getvalue()
