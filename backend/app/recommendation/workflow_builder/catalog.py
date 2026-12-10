"""
Which recipes the planner may use for one request, written as compact one-line entries.

There are 200+ enabled recipes; sending them all would blow the free-tier request limit (about
8,000 tokens on Groq) and invites invented recipe ids. Each request gets the recipes its pattern
needs, the ones the query names, and every destination, trimmed to a token budget.
"""
import re
from typing import Any, Dict, Iterable, List, Set

from backend.app.recipes.base.registry import recipe_registry

CATALOG_TOKEN_BUDGET = 2800
MAX_PARAMS_PER_RECIPE = 7

PATTERNS = ("ml_supervised", "ml_forecast", "ml_unsupervised", "transform", "agent_loop", "trigger_reply")

# Categories each pattern draws from, most important first (both agent category spellings on purpose).
_PATTERN_CATEGORIES: Dict[str, List[str]] = {
    "ml_supervised": ["training", "splitting", "evaluation", "governance", "preprocessing", "monitoring"],
    "ml_forecast": ["forecasting", "splitting", "evaluation", "preprocessing"],
    "ml_unsupervised": ["anomaly", "unsupervised", "evaluation", "preprocessing"],
    "transform": ["preprocessing", "nlp", "reporting", "export", "flow_control"],
    "agent_loop": ["agents", "agents & llm orchestration", "security", "flow_control"],
    "trigger_reply": ["agents", "agents & llm orchestration", "security"],
}
# Recipes always offered for a pattern (the skeleton's building blocks).
_PATTERN_EXTRAS: Dict[str, Set[str]] = {
    "ml_supervised": {"train_test_split", "stratified_split", "xgboost_trainer", "lightgbm_trainer",
                      "random_forest_trainer", "model_evaluator", "missing_value_imputer", "categorical_encoder",
                      "feature_scaler", "data_type_converter", "column_selector", "dataset_join"},
    "ml_forecast": {"prophet_forecaster", "arima_forecaster", "time_series_split", "parse_date", "aggregate",
                    "missing_value_imputer", "model_evaluator", "dataset_join"},
    "ml_unsupervised": {"isolation_forest", "feature_scaler", "missing_value_imputer", "categorical_encoder"},
    "transform": {"dataset_join", "aggregate", "missing_value_imputer", "column_selector", "duplicate_remover",
                  "sql_step", "combine", "sort"},
    "agent_loop": {"multi_agent_orchestrator", "web_browsing_agent", "llm_agent", "structured_output_enforcer"},
    "trigger_reply": {"chatbot_endpoint", "document_qa_agent", "agent_guardrail", "structured_output_enforcer"},
}
_KEY_PARAM_HINTS = ("column", "target", "task", "method", "model", "mode", "operation", "resource",
                    "prompt", "query", "recipient", "to_", "chat", "channel", "horizon", "goal")


def available_metas() -> List[Any]:
    """Metadata of every usable recipe. One recipe whose metadata cannot be built is skipped
    (and logged) instead of failing the whole request."""
    from backend.app.core.logging import logger
    out = []
    for rid in list(recipe_registry._recipes):
        try:
            meta = recipe_registry.get_metadata(rid)
        except Exception as e:
            logger.warning(f"Workflow builder: skipped recipe '{rid}' ({e})")
            continue
        if meta.enabled and meta.is_active:
            out.append(meta)
    return out


def _tokens(text: str) -> Set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", str(text).lower()) if len(t) >= 4}


def _param_entry(name: str, spec: Dict[str, Any], required: bool) -> str:
    typ = spec.get("type", "string")
    if isinstance(typ, list):
        typ = "/".join(str(t) for t in typ)
    enum = spec.get("enum")
    s = f"{name}{'*' if required else ''}({typ}"
    if isinstance(enum, list) and enum:
        opts = [str(e) for e in enum[:6]]
        s += ":" + "|".join(opts) + ("|..." if len(enum) > 6 else "")
        if spec.get("default") is not None and not required:
            s += f"={spec['default']}"          # what the node does when the setting is left out
    from backend.app.recommendation.workflow_builder.checker import item_format
    fmt = item_format(spec)
    if fmt:
        s += (" of " if typ == "array" else " ") + fmt      # what each item must look like
    return s + ")"


def recipe_line(meta: Any) -> str:
    """'recipe_id | name | roles | what it does | params: a*(string), b(integer:1|2)'."""
    schema = meta.parameters_schema or {}
    props = {k: v for k, v in (schema.get("properties") or {}).items() if k != "description" and isinstance(v, dict)}
    required = [r for r in schema.get("required") or [] if r in props]
    others = [k for k in props if k not in required]
    others.sort(key=lambda k: (not any(h in k.lower() for h in _KEY_PARAM_HINTS), not props[k].get("enum")))
    chosen = (required + others)[:MAX_PARAMS_PER_RECIPE]
    params = ", ".join(_param_entry(k, props[k], k in required) for k in chosen)
    desc = re.sub(r"\s+", " ", str(meta.description or "")).strip()[:110]
    return f"{meta.recipe_id} | {meta.name} | {'/'.join(meta.roles or [])} | {desc} | params: {params}"


def select_recipes(pattern: str, query: str, capabilities: Iterable[str] = (), n_sources: int = 1,
                   budget_tokens: int = CATALOG_TOKEN_BUDGET, extra_ids: Iterable[str] = ()) -> List[Any]:
    """Enabled, non-canvas recipes for this request, most relevant first, within the budget.
    Sources are not offered (the pipeline's sources are the user's), except extra_ids: source
    recipes the request explicitly asks to add (extend_from_node)."""
    extra_ids = set(extra_ids or ())
    cats = _PATTERN_CATEGORIES.get(pattern, [])
    weight = {c: len(cats) - i for i, c in enumerate(cats)}
    extras = set(_PATTERN_EXTRAS.get(pattern, set()))
    if n_sources > 1:
        extras.add("dataset_join")
    extras |= extra_ids
    words = _tokens(query) | _tokens(" ".join(capabilities))
    scored = []
    for meta in available_metas():
        roles = meta.roles or []
        if "canvas" in roles or (roles == ["source"] and meta.recipe_id not in extra_ids):
            continue
        hay = _tokens(f"{meta.recipe_id} {meta.name} {meta.description}")
        overlap = len(words & hay)
        pinned = meta.recipe_id in extras
        in_pattern = str(meta.category).lower() in weight
        is_destination = "destination" in roles
        if not (pinned or in_pattern or is_destination or overlap):
            continue
        score = (overlap * 3 + (10 if pinned else 0) + weight.get(str(meta.category).lower(), 0)
                 + (2 if is_destination and overlap else 0))
        scored.append((score, meta))
    scored.sort(key=lambda t: (-t[0], t[1].recipe_id))
    picked, used = [], 0
    for _, meta in scored:
        cost = len(recipe_line(meta)) // 4 + 1
        if used + cost > budget_tokens:
            continue
        picked.append(meta)
        used += cost
    return picked


def catalog_text(metas: List[Any]) -> str:
    return "\n".join(recipe_line(m) for m in metas)
