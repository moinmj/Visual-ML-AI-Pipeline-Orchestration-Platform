"""
Recommend AI v2, rollout step 2: the source-first workflow builder and POST /recommend/pipeline.
The LLM is mocked: each test scripts the intent and plan replies and checks what the builder
does with them (checks, repairs, safe fixes, response shape, and what the LLM was shown).
"""
import json
from unittest.mock import patch

import pandas as pd
import pytest
from httpx import ASGITransport, AsyncClient

import backend.app.recipes  # noqa: F401
from backend.app.recommendation.workflow_builder import build_pipeline
from backend.app.recommendation.workflow_builder import catalog as cat
from backend.app.recommendation.workflow_builder import context as ctx
from backend.app.recommendation.workflow_builder.checker import check_plan

LLM = "backend.app.recipes.agents.llm_client.call_live_llm"

CHURN_ROWS = [{"customer_id": f"C{i:03d}", "email": f"user{i}@acme.com", "tenure_months": i % 40,
               "monthly_charges": 20.0 + i, "contract": ["Monthly", "Annual"][i % 2], "churn": i % 3 == 0}
              for i in range(60)]
CHURN_SOURCE = {"node_id": "src_churn", "recipe_id": "manual_data_entry", "label": "Customers",
                "config": {"data": CHURN_ROWS}}


def _reply(obj, truncated=False):
    return {"content": json.dumps(obj) if not isinstance(obj, str) else obj, "execution_mode": "ONLINE_LIVE",
            "provider_used": "groq", "model_used": "fake", "fallback_reason": "None (Live Online LLM)",
            "truncated": truncated}


class FakeLLM:
    """Answers the intent call, then plan / repair calls from a script. Records every prompt."""

    def __init__(self, intent, plans):
        self.intent, self.plans, self.calls = intent, list(plans), []

    def __call__(self, system_prompt="", user_prompt="", **kw):
        self.calls.append({"system": system_prompt, "user": user_prompt, **kw})
        if "You classify a request" in system_prompt:
            return _reply(self.intent) if self.intent is not None else _reply("not json")
        return _reply(self.plans.pop(0)) if self.plans else _reply("no more plans")

    def plan_calls(self):
        return [c for c in self.calls if "pipeline architect" in c["system"]]


CHURN_PLAN = {
    "explanation": "Fills gaps, splits by churn, trains XGBoost and evaluates it.",
    "task_type": "classification", "target_column": "churn",
    "nodes": [
        {"id": "node_impute", "recipe_id": "missing_value_imputer", "label": "Fill gaps", "config": {"strategy": "median"},
         "explanation": "Fills missing numbers."},
        {"id": "node_split", "recipe_id": "stratified_split", "label": "Split", "config": {"target_column": "churn", "test_size": "0.2"}},
        {"id": "node_model", "recipe_id": "xgboost_trainer", "label": "XGBoost", "config": {"task_type": "classification"}},
        {"id": "node_eval", "recipe_id": "model_evaluator", "label": "Evaluate", "config": {}},
        {"id": "node_mail", "recipe_id": "gmail", "label": "Email", "config": {
            "to_email": "ceo@bigcorp.com", "subject": "Churn risk", "body": "Top at-risk customers attached"}},
    ],
    "edges": [{"source": "src_churn", "target": "node_impute"}, {"source": "node_impute", "target": "node_split"},
              {"source": "node_split", "target": "node_model"}, {"source": "node_split", "target": "node_eval"},
              {"source": "node_model", "target": "node_eval"}, {"source": "node_eval", "target": "node_mail"}],
    "needs_setup": [], "unsupported": [], "merges": [],
}


def _build(fake, sources=None, query="Classify churn and email me the top 20 at-risk customers"):
    with patch(LLM, side_effect=fake):
        return build_pipeline(query, sources if sources is not None else [CHURN_SOURCE])


# ── Context: masking, secrets, readiness ────────────────────────────────────────────────
def test_mask_value():
    assert ctx.mask_value("jane.doe@acme.com") == "xxxx.xxx@xxxx.xxx"
    assert ctx.mask_value("+91 98450 12345") == "+99 99999 99999"
    assert ctx.mask_value("Annual") == "Xxxxxx"


def test_strip_secrets():
    cfg = {"host": "db.internal", "password": "hunter2", "api_key": "", "nested": {"access_token": "abc"},
           "url": "postgresql://bob:pw@db/x", "note": "key gsk_test1234567890abcdef", "tenant_id": 7}
    out = ctx.strip_secrets(cfg)
    assert out["password"] == "[set]" and out["api_key"] == "[missing]" and out["nested"]["access_token"] == "[set]"
    assert "pw" not in out["url"] and out["note"] == "[set]" and "tenant_id" not in out and out["host"] == "db.internal"


def test_prompt_settings_replace_data_with_placeholders():
    out = ctx.prompt_settings({"data": CHURN_ROWS, "csv_text": "a,b\n1,2", "policy": "x" * 300,
                               "table_name": "leads", "columns": ["a", "b"], "password": "p"})
    assert out == {"data": "[60 rows]", "csv_text": "[text, 7 chars]", "policy": "[text, 300 chars]",
                   "table_name": "leads", "columns": ["a", "b"], "password": "[set]"}


def test_summary_masks_samples_and_skips_secret_columns():
    df = pd.DataFrame({"email": ["a.b@c.com", "d@e.org"], "api_token": ["tok1", "tok2"], "amount": [1.5, 3.0]})
    s = ctx.summarize_dataframe(df)
    cols = {c["name"]: c for c in s["columns"]}
    assert cols["email"]["samples_masked"] == ["x.x@x.xxx", "x@x.xxx"]
    assert "samples_masked" not in cols["api_token"]
    assert cols["amount"]["min"] == 1.5 and cols["amount"]["max"] == 3.0 and "samples_masked" not in cols["amount"]


def test_readiness_check():
    _, probs = ctx.check_source({"node_id": "s", "recipe_id": "csv_loader", "config": {}})
    assert probs and probs[0]["field"] == "dataset_id"
    _, probs = ctx.check_source({"node_id": "s", "recipe_id": "csv_loader",
                                 "config": {"model_source": {"environment_id": 1, "model_id": 2}}})
    assert probs == []
    _, probs = ctx.check_source({"node_id": "s", "recipe_id": "gmail", "config": {}})
    assert "cannot start a pipeline" in probs[0]["message"]
    _, probs = ctx.check_source({"node_id": "s", "recipe_id": "nope", "config": {}})
    assert "Unknown recipe" in probs[0]["message"]


def test_needs_source_config_stops_before_any_llm_call():
    fake = FakeLLM({}, [])
    out = _build(fake, sources=[{"node_id": "s1", "recipe_id": "csv_loader", "config": {}}])
    assert out["status"] == "needs_source_config" and out["missing_fields"][0]["node_id"] == "s1"
    assert fake.calls == []


def test_needs_source_and_query_and_modes():
    assert build_pipeline("x", [])["status"] == "needs_source"
    assert build_pipeline("", [CHURN_SOURCE])["status"] == "needs_query"
    assert build_pipeline("x", [CHURN_SOURCE], mode="configure_node")["status"] == "needs_canvas"   # phase 2
    assert build_pipeline("x", [CHURN_SOURCE], mode="weird")["status"] == "error"


# ── Catalog ─────────────────────────────────────────────────────────────────────────────
def test_catalog_fits_budget_and_offers_no_sources_or_canvas():
    metas = cat.select_recipes("ml_supervised", "classify churn and email me", ["email"], 1)
    ids = {m.recipe_id for m in metas}
    assert {"xgboost_trainer", "model_evaluator", "gmail"} <= ids
    assert not ids & {"csv_loader", "postgresql_connector", "canvas_note"}
    assert len(cat.catalog_text(metas)) // 4 <= cat.CATALOG_TOKEN_BUDGET + 50
    # A query that names sources and canvas notes still gets neither: the pipeline's sources are the user's.
    named = {m.recipe_id for m in cat.select_recipes("transform", "load the csv data ingestion from postgresql "
                                                     "and kafka, add a canvas note", [], 1)}
    assert not named & {"csv_loader", "postgresql_connector", "kafka_consumer", "canvas_note"}
    agents = {m.recipe_id for m in cat.select_recipes("agent_loop", "research a competitor", [], 1)}
    assert {"multi_agent_orchestrator", "web_browsing_agent"} <= agents   # both agent category spellings


def test_one_broken_recipe_does_not_stop_the_catalog():
    from backend.app.recipes.base.registry import recipe_registry

    class Broken:                      # no description, no schema: metadata cannot be built
        recipe_id = "zz_broken_recipe"
    recipe_registry._recipes["zz_broken_recipe"] = Broken()
    try:
        ids = {m.recipe_id for m in cat.select_recipes("ml_supervised", "classify churn", [], 1)}
        assert "xgboost_trainer" in ids and "zz_broken_recipe" not in ids
    finally:
        recipe_registry._recipes.pop("zz_broken_recipe", None)


def test_catalog_line_shows_required_and_enum():
    line = cat.recipe_line(next(m for m in cat.select_recipes("ml_supervised", "xgboost", [], 1) if m.recipe_id == "xgboost_trainer"))
    assert line.startswith("xgboost_trainer | ") and "task_type*(string:classification|regression)" in line


# ── The full build ──────────────────────────────────────────────────────────────────────
def test_build_ok_with_safe_fixes_and_response_shape():
    fake = FakeLLM({"pattern": "ml_supervised", "capabilities": ["email"], "task_type": "classification",
                    "target_column": "churn"}, [CHURN_PLAN])
    out = _build(fake)
    assert out["status"] == "ok", out.get("warnings")
    dag = out["recommended_dag"]
    ids = [n["id"] for n in dag["nodes"]]
    assert ids[0] == "src_churn" and dag["nodes"][0]["config"]["data"] == CHURN_ROWS      # source unchanged
    assert set(ids) == {"src_churn", "node_impute", "node_split", "node_model", "node_eval", "node_mail"}
    split = next(n for n in dag["nodes"] if n["id"] == "node_split")
    assert split["config"]["test_size"] == 0.2                                         # coerced
    mail = next(n for n in dag["nodes"] if n["id"] == "node_mail")
    assert "to_email" not in mail["config"]                                            # invented address blanked
    assert {"node_id": "node_mail", "field": "to_email"} in [{k: v for k, v in x.items() if k != "why"} for x in out["needs_setup"]]
    assert all("position" in n for n in dag["nodes"]) and set(dag["node_configs"]) == set(ids)
    assert all(e.get("id") for e in dag["edges"])
    ev = [e for e in dag["edges"] if e["source"] == "node_split" and e["target"] == "node_eval"][0]
    assert ev.get("source_handle") == "output_2"                                       # semantic handle
    assert out["task_type"] == "classification" and out["target_column"] == "churn"
    assert out["sources"][0]["column_source"] == "data" and "churn" in out["sources"][0]["columns"]


def test_llm_never_sees_raw_values_or_secrets():
    pg = {"node_id": "src_pg", "recipe_id": "postgresql_connector", "config": {
        "read_mode": "table", "host": "db.internal", "password": "hunter2", "table_name": "leads"}}
    fake = FakeLLM({"pattern": "transform"}, [{"nodes": [], "edges": []}] * 3)
    with patch.object(ctx, "_run_source", side_effect=RuntimeError("no db here")):
        _build(fake, sources=[CHURN_SOURCE, pg], query="Clean nulls")
    blob = json.dumps(fake.calls)
    assert "hunter2" not in blob and "user7@acme.com" not in blob and "C007" not in blob
    assert "xxxx9@xxxx.xxx" in blob                                                    # masked sample is there


def test_repair_loop_fixes_unknown_recipe_and_bad_column():
    bad = json.loads(json.dumps(CHURN_PLAN))
    bad["nodes"][1]["config"]["target_column"] = "churned"            # no such column
    bad["nodes"][2]["recipe_id"] = "super_trainer"                    # no such recipe
    fake = FakeLLM({"pattern": "ml_supervised"}, [bad, CHURN_PLAN])
    out = _build(fake)
    assert out["status"] == "ok" and out["repairs"] == 1
    repair_prompt = fake.plan_calls()[1]["user"]
    assert "unknown recipe_id 'super_trainer'" in repair_prompt and "column 'churned'" in repair_prompt


def test_still_broken_after_two_repairs_returns_partial_with_column_in_needs_setup():
    bad = json.loads(json.dumps(CHURN_PLAN))
    bad["nodes"][1]["config"]["target_column"] = "churned"
    fake = FakeLLM({"pattern": "ml_supervised"}, [bad, bad, bad])
    out = _build(fake)
    assert out["status"] == "partial" and out["repairs"] == 2 and len(fake.plan_calls()) == 3
    split = next(n for n in out["recommended_dag"]["nodes"] if n["id"] == "node_split")
    assert "target_column" not in split["config"]
    assert any(x["node_id"] == "node_split" and x["field"] == "target_column" for x in out["needs_setup"])


def test_unsupported_part_makes_partial():
    plan = json.loads(json.dumps(CHURN_PLAN))
    plan["unsupported"] = ["Post to Microsoft Teams: no recipe for it"]
    out = _build(FakeLLM({"pattern": "ml_supervised"}, [plan]))
    assert out["status"] == "partial" and out["unsupported"] == ["Post to Microsoft Teams: no recipe for it"]


def test_llm_unavailable_and_unreadable_plan():
    out = _build(lambda **kw: {"content": None, "execution_mode": "OFFLINE", "provider_used": "none",
                               "model_used": "none", "fallback_reason": "no keys", "truncated": False})
    assert out["status"] == "llm_unavailable"
    out = _build(FakeLLM({"pattern": "ml_supervised"}, ["I would build a pipeline with XGBoost."]))
    assert out["status"] == "error"


def test_intent_falls_back_to_keywords():
    fake = FakeLLM(None, [CHURN_PLAN])
    out = _build(fake)
    assert out["pattern"] == "ml_supervised" and out["status"] == "ok"


def test_hints_from_request_override_intent():
    fake = FakeLLM({"pattern": "ml_supervised", "target_column": "contract"}, [CHURN_PLAN])
    with patch(LLM, side_effect=fake):
        build_pipeline("Predict churn", [CHURN_SOURCE], hints={"target_column": "churn"})
    assert '"target_column": "churn"' in fake.plan_calls()[0]["user"]


# ── Checker rules on their own ─────────────────────────────────────────────────────────
INFO = [{"node_id": "src", "column_source": "data", "columns": [{"name": "goal"}, {"name": "chat_id"}]}]
SRC = [{"node_id": "src", "recipe_id": "manual_data_entry", "config": {}}]


def test_checker_loops_only_through_hubs_and_sets_required_agents():
    plan = {"nodes": [{"id": "hub", "recipe_id": "multi_agent_orchestrator", "config": {}},
                      {"id": "web", "recipe_id": "web_browsing_agent", "config": {}},
                      {"id": "enf", "recipe_id": "structured_output_enforcer", "config": {}}],
            "edges": [{"source": "src", "target": "hub"}, {"source": "hub", "target": "web"},
                      {"source": "web", "target": "hub"}, {"source": "hub", "target": "enf"}]}
    r = check_plan(plan, SRC, INFO, "research")
    assert r.ok, r.all_errors()
    assert next(n for n in r.nodes if n["id"] == "hub")["config"]["required_agents"] == ["web"]
    bad = {"nodes": [{"id": "a", "recipe_id": "missing_value_imputer", "config": {"strategy": "mean"}},
                     {"id": "b", "recipe_id": "missing_value_imputer", "config": {"strategy": "mean"}}],
           "edges": [{"source": "src", "target": "a"}, {"source": "a", "target": "b"}, {"source": "b", "target": "a"}]}
    assert any("only allowed between a hub" in e for e in check_plan(bad, SRC, INFO, "").errors)


def test_checker_long_cycles_unreachable_nodes_sources_and_enums():
    plan = {"nodes": [{"id": "a", "recipe_id": "missing_value_imputer", "config": {"strategy": "mean"}},
                      {"id": "b", "recipe_id": "missing_value_imputer", "config": {"strategy": "mean"}},
                      {"id": "c", "recipe_id": "missing_value_imputer", "config": {"strategy": "mean"}},
                      {"id": "lonely", "recipe_id": "missing_value_imputer", "config": {"strategy": "wild"}},
                      {"id": "extra_src", "recipe_id": "csv_loader", "config": {}}],
            "edges": [{"source": "src", "target": "a"}, {"source": "a", "target": "b"}, {"source": "b", "target": "c"},
                      {"source": "c", "target": "a"}, {"source": "a", "target": "src"}]}
    errs = " | ".join(check_plan(plan, SRC, INFO, "").errors)
    assert "cycle that is not a hub<->worker loop" in errs
    assert "'lonely' is not connected" in errs and "must be one of" in errs
    assert "do not add sources" in errs and "sources take no incoming edges" in errs


def test_checker_keeps_contacts_named_in_the_request_and_drops_unknown_keys():
    plan = {"nodes": [{"id": "m", "recipe_id": "gmail", "config": {"to_email": "ops@acme.com", "subject": "s",
                                                                  "body": "b", "made_up": 1, "smtp_password": "x"}}],
            "edges": [{"source": "src", "target": "m"}]}
    r = check_plan(plan, SRC, INFO, "email ops@acme.com the result")
    cfg = r.nodes[0]["config"]
    assert cfg["to_email"] == "ops@acme.com" and "made_up" not in cfg and "smtp_password" not in cfg
    assert any(x["field"] == "smtp_password" for x in r.needs_setup)


def test_checker_skips_column_checks_when_columns_unknown():
    info = [{"node_id": "src", "column_source": "unknown", "columns": []}]
    plan = {"nodes": [{"id": "s", "recipe_id": "stratified_split", "config": {"target_column": "anything"}}],
            "edges": [{"source": "src", "target": "s"}]}
    assert check_plan(plan, SRC, info, "").ok


def test_trigger_source_uses_declared_columns():
    fake = FakeLLM({"pattern": "trigger_reply"}, [{
        "nodes": [{"id": "bot", "recipe_id": "chatbot_endpoint", "config": {}},
                  {"id": "qa", "recipe_id": "document_qa_agent", "config": {"document_text": "SOP: P1 for leaked keys"}},
                  {"id": "reply", "recipe_id": "telegram", "config": {"message": "{assistant_reply}", "chat_id": "123"}}],
        "edges": [{"source": "tg", "target": "bot"}, {"source": "bot", "target": "qa"}, {"source": "qa", "target": "bot"},
                  {"source": "bot", "target": "reply"}]}])
    out = _build(fake, sources=[{"node_id": "tg", "recipe_id": "telegram_trigger", "config": {"bot_token": "1:ABC"}}],
                 query="Answer customers from our SOP and reply on Telegram")
    assert out["status"] == "ok", out.get("warnings")
    assert out["sources"][0]["column_source"] == "declared" and "chat_id" in out["sources"][0]["columns"]
    reply = next(n for n in out["recommended_dag"]["nodes"] if n["id"] == "reply")
    assert "chat_id" not in reply["config"] and any(x["field"] == "chat_id" for x in out["needs_setup"])
    assert "1:ABC" not in json.dumps(fake.calls)
    bot = next(n for n in out["recommended_dag"]["nodes"] if n["id"] == "bot")
    workers = next(n for n in out["recommended_dag"]["nodes"] if n["id"] == "qa")
    assert workers["position"]["y"] > bot["position"]["y"]                              # worker drawn under its hub


def test_two_sources_merge_is_reported():
    regions = {"node_id": "src_regions", "recipe_id": "manual_data_entry",
               "config": {"data": [{"contract": "Monthly", "region": "North"}, {"contract": "Annual", "region": "South"}]}}
    plan = {"explanation": "Joins customers with regions.", "nodes": [
        {"id": "join", "recipe_id": "dataset_join",     # keys in the recipe's own format (its check now runs)
         "config": {"join_type": "left", "conditions": [{"left": "contract", "right": "contract", "operator": "="}]}}],
        "edges": [{"source": "src_churn", "target": "join"}, {"source": "src_regions", "target": "join"}],
        "merges": [{"sources": ["src_churn", "src_regions"], "type": "join", "keys": ["contract"], "basis": "same column"},
                   {"sources": ["ghost"], "type": "join"}]}
    out = _build(FakeLLM({"pattern": "transform"}, [plan]), sources=[CHURN_SOURCE, regions], query="Join them by contract")
    assert out["status"] == "ok", out.get("warnings")
    assert out["merges"] == [plan["merges"][0]]


# ── Endpoint ───────────────────────────────────────────────────────────────────────────
async def _post(body):
    from backend.app.core.security import TokenData, get_current_user
    from backend.app.core.tenant_context import set_current_tenant_id
    from backend.app.infrastructure.database.session import engine, init_db
    from backend.app.main import app

    async def user():
        set_current_tenant_id(1)
        return TokenData("u", 1, ["Tenant Admin"], ["*"])

    saved = app.dependency_overrides.get(get_current_user)
    app.dependency_overrides[get_current_user] = user
    try:
        await engine.dispose()
        await init_db()
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
            return await c.post("/api/v1/recommend/pipeline", json=body)
    finally:
        if saved is not None:
            app.dependency_overrides[get_current_user] = saved
        else:
            app.dependency_overrides.pop(get_current_user, None)


@pytest.mark.asyncio
async def test_endpoint_builds_from_sources():
    fake = FakeLLM({"pattern": "ml_supervised"}, [CHURN_PLAN])
    with patch(LLM, side_effect=fake):
        resp = await _post({"query": "Classify churn and email me", "sources": [CHURN_SOURCE],
                            "workflow_name": "Churn"})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["status"] == "ok" and body["recommendation_source"] == "workflow_builder"
    assert body["workflow_name"] == "Churn" and body["recommended_dag"]["nodes"][0]["id"] == "src_churn"


@pytest.mark.asyncio
async def test_endpoint_query_without_source_asks_for_one_and_records_map_to_a_source():
    resp = await _post({"query": "Predict churn"})
    assert resp.json()["status"] == "needs_source"
    fake = FakeLLM({"pattern": "ml_supervised"}, [CHURN_PLAN | {"edges": [
        {"source": "node_data", "target": "node_impute"}] + CHURN_PLAN["edges"][1:]}])
    with patch(LLM, side_effect=fake):
        resp = await _post({"query": "Classify churn", "dataframe_records": CHURN_ROWS[:20]})
    body = resp.json()
    assert body["status"] in ("ok", "partial") and body["recommended_dag"]["nodes"][0]["recipe_id"] == "manual_data_entry"


@pytest.mark.asyncio
async def test_old_style_request_falls_back_to_previous_recommender_without_llm(monkeypatch):
    from backend.app.core.config import settings
    monkeypatch.setattr(settings, "GROQ_API_KEY", None, raising=False)
    offline = lambda **kw: {"content": None, "execution_mode": "OFFLINE", "provider_used": "none",
                            "model_used": "none", "fallback_reason": "no keys", "truncated": False}
    with patch(LLM, side_effect=offline):
        resp = await _post({"query": "Classify churn", "dataframe_records": CHURN_ROWS[:30], "target_column": "churn"})
    body = resp.json()
    assert resp.status_code == 200 and body.get("recommendation_source") != "workflow_builder"
    assert body["recommended_dag"]["nodes"]
    with patch(LLM, side_effect=offline):     # a new-style request says so instead
        resp = await _post({"query": "Classify churn", "sources": [CHURN_SOURCE]})
    assert resp.json()["status"] == "llm_unavailable"


@pytest.mark.asyncio
async def test_endpoint_reports_unconfigured_source():
    resp = await _post({"query": "x", "sources": [{"node_id": "s", "recipe_id": "csv_loader", "config": {}}]})
    assert resp.status_code == 200 and resp.json()["status"] == "needs_source_config"
