"""Problem families the recommendation agent can plan for.

Before this module the agent only knew two supervised task types (classification and
regression), so every other model recipe in the catalog (clustering, anomaly detection,
forecasting, survival analysis, recommenders, market-basket mining, graph analysis, PCA)
was invisible to it. A *family* describes, for one kind of problem:

* which registered recipes may fill the **model** role (and, for supervised problems, the
  optional **refiner** role that runs after the trainer: tuning or calibration),
* which preprocessing recipes make sense for it,
* the **shape** of the pipeline the server builds around the LLM's choices
  (``supervised``: loader -> prep -> split -> trainer [-> refiner] -> evaluator;
  ``direct``: loader -> prep -> model; ``forecast_ml``: loader -> prep -> lag features ->
  time split -> regression trainer -> evaluator),
* which dataset **column roles** the server binds into recipe configs (date column, user/item
  columns, duration/event columns ...). The LLM never sees those parameters, so it cannot pick a
  wrong column; it only chooses recipes and their hyper-parameters,
* how attempts are **scored** so the reflexive loop can rank them.

Everything here is deterministic and makes no LLM call.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from backend.app.recipes.base.registry import recipe_registry

SUPERVISED_TASK_TYPES: Tuple[str, ...] = ("classification", "regression")

# Shapes of the workflow the server assembles around the selected recipes.
SHAPE_SUPERVISED = "supervised"
SHAPE_DIRECT = "direct"
SHAPE_FORECAST_ML = "forecast_ml"


@dataclass(frozen=True)
class ProblemFamily:
    key: str
    label: str
    description: str
    # Model-role recipes. Empty for the two supervised families: their trainers are discovered
    # dynamically from the registry (every training recipe with a matching task_type enum).
    model_recipes: Tuple[str, ...] = ()
    preprocessing: Optional[Tuple[str, ...]] = None  # None = every tabular transform recipe
    refiners: Tuple[str, ...] = ()
    needs_target: bool = False
    target_must_be_numeric: bool = False
    required_roles: Tuple[str, ...] = ()
    # (metric, "max" | "min") in order of preference. An attempt is scored on the first metric
    # it reports. Attempts scored on an earlier metric always rank above later ones.
    score_metrics: Tuple[Tuple[str, str], ...] = ()
    metric_guidance: str = ""
    saves_model: bool = True
    # Identifier / date / free-text columns are dropped by the server before the model runs.
    drop_non_features: bool = False
    keywords: Tuple[str, ...] = field(default_factory=tuple)


_GENERIC_TABULAR_PREP = None  # sentinel: supervised families keep the original behaviour

FAMILIES: Dict[str, ProblemFamily] = {
    family.key: family
    for family in (
        ProblemFamily(
            key="classification",
            label="Classification",
            description="Predict a discrete label (binary or multi-class) from the other columns.",
            preprocessing=_GENERIC_TABULAR_PREP,
            refiners=("hyperparameter_tuner", "model_calibration"),
            needs_target=True,
            required_roles=("target",),
            score_metrics=(("balanced_accuracy", "max"), ("f1_score", "max"), ("accuracy", "max")),
            metric_guidance=(
                "Judge classification candidates using balanced_accuracy and F1, accounting for "
                "class imbalance; do not rely on accuracy alone."
            ),
        ),
        ProblemFamily(
            key="regression",
            label="Regression",
            description="Predict a continuous numeric value from the other columns.",
            preprocessing=_GENERIC_TABULAR_PREP,
            refiners=("hyperparameter_tuner",),
            needs_target=True,
            target_must_be_numeric=True,
            required_roles=("target",),
            score_metrics=(("r2_score", "max"), ("rmse", "min"), ("mae", "min")),
            metric_guidance=(
                "Judge regression candidates primarily by R2 (higher is better), with RMSE and MAE "
                "(lower is better) as error metrics."
            ),
        ),
        ProblemFamily(
            key="time_series_forecasting",
            label="Time-series forecasting",
            description=(
                "Forecast future values of a numeric series ordered by a date column, either with "
                "a statistical forecaster (ARIMA, Prophet) or lag features + a regression trainer."
            ),
            model_recipes=(
                "arima_forecaster",
                "prophet_forecaster",
                "lightgbm_trainer",
                "xgboost_trainer",
                "random_forest_trainer",
                "linear_trainer",
            ),
            preprocessing=(
                "missing_value_imputer",
                "outlier_handler",
                "duplicate_remover",
                "lag_feature_engineering",
            ),
            needs_target=True,
            target_must_be_numeric=True,
            required_roles=("target", "date"),
            score_metrics=(("rmse", "min"), ("mae", "min")),
            metric_guidance=(
                "Judge forecasts by out-of-sample RMSE and MAE on the chronologically held-out "
                "tail (lower is better). Statistical and lag-feature models are compared on RMSE."
            ),
        ),
        ProblemFamily(
            key="clustering",
            label="Clustering / segmentation",
            description="Group similar rows into segments without a target column.",
            model_recipes=("clustering",),
            preprocessing=(
                "missing_value_imputer",
                "categorical_encoder",
                "feature_scaler",
                "outlier_handler",
                "variance_filter",
                "correlation_filter",
                "pca",
            ),
            score_metrics=(("silhouette_score", "max"),),
            metric_guidance=(
                "Judge clusterings by silhouette_score (higher is better, > 0.5 is strong, < 0.25 "
                "is weak) and by whether cluster sizes are usable (no tiny or dominant clusters)."
            ),
            drop_non_features=True,
        ),
        ProblemFamily(
            key="anomaly_detection",
            label="Anomaly / outlier detection",
            description="Flag unusual rows without labelled examples.",
            model_recipes=("isolation_forest", "statistical_guardrail"),
            preprocessing=(
                "missing_value_imputer",
                "categorical_encoder",
                "feature_scaler",
                "duplicate_remover",
            ),
            score_metrics=(),  # no ground truth: the reviewer picks the best attempt
            metric_guidance=(
                "There is no ground-truth label, so no metric is objectively comparable. Judge by "
                "whether the flagged share is plausible for the user's goal and whether the method "
                "suits the feature distributions; name the best attempt in finish_search."
            ),
            drop_non_features=True,
        ),
        ProblemFamily(
            key="survival_analysis",
            label="Survival / time-to-event analysis",
            description=(
                "Model how long until an event happens (churn, failure, death) with censored rows."
            ),
            model_recipes=("survival_model",),
            preprocessing=("missing_value_imputer", "categorical_encoder", "duplicate_remover"),
            required_roles=("duration", "event"),
            score_metrics=(("concordance_index", "max"),),
            metric_guidance=(
                "Judge survival models by concordance_index (0.5 = random, > 0.7 good)."
            ),
        ),
        ProblemFamily(
            key="recommendation",
            label="Recommendation",
            description="Recommend items to users from a user-item interaction table.",
            model_recipes=("recommendation_engine", "next_best_offer"),
            preprocessing=("duplicate_remover", "missing_value_imputer"),
            required_roles=("user", "item"),
            score_metrics=(
                ("rmse", "min"),
                ("average_rule_lift", "max"),
                ("catalog_coverage_pct", "max"),
            ),
            metric_guidance=(
                "Judge recommenders by reconstruction RMSE when ratings exist (lower is better), "
                "and by catalog coverage; next-best-offer is judged by average rule lift."
            ),
            saves_model=False,
        ),
        ProblemFamily(
            key="market_basket",
            label="Market-basket / association rules",
            description="Find items that are frequently bought or used together.",
            model_recipes=("association_rule_mining", "next_best_offer"),
            preprocessing=("duplicate_remover", "missing_value_imputer"),
            required_roles=("item",),
            score_metrics=(
                ("avg_confidence", "max"),
                ("average_rule_lift", "max"),
                ("max_lift", "max"),
            ),
            metric_guidance=(
                "Judge rule sets by average confidence and lift; zero rules means the thresholds "
                "are too strict (lower min_support / min_confidence)."
            ),
            saves_model=False,
        ),
        ProblemFamily(
            key="graph_analysis",
            label="Graph / network analysis",
            description="Analyse an edge list: communities, centrality and influencers.",
            model_recipes=("graph_network_analysis",),
            preprocessing=("duplicate_remover", "missing_value_imputer"),
            required_roles=("source_node", "target_node"),
            score_metrics=(("modularity_score", "max"),),
            metric_guidance="Judge community structure by modularity_score (higher is better).",
            saves_model=False,
        ),
        ProblemFamily(
            key="dimensionality_reduction",
            label="Dimensionality reduction",
            description="Compress many numeric columns into a few components for analysis or plots.",
            model_recipes=("pca",),
            preprocessing=(
                "missing_value_imputer",
                "categorical_encoder",
                "feature_scaler",
                "variance_filter",
            ),
            score_metrics=(("total_explained_variance_pct", "max"),),
            metric_guidance="Judge by total explained variance with as few components as possible.",
            saves_model=False,
            drop_non_features=True,
        ),
    )
}

ALL_PROBLEM_TYPES: Tuple[str, ...] = tuple(FAMILIES)

# Recipes that only work when an optional package is installed. They are hidden from the agent
# when the package is missing, so it never plans a pipeline that is certain to fail.
_RUNTIME_DEPENDENCIES: Dict[str, str] = {
    "prophet_forecaster": "prophet",
    "arima_forecaster": "statsmodels",
    "survival_model": "lifelines",
    "graph_network_analysis": "networkx",
    "hyperparameter_tuner": "optuna",
    "catboost_trainer": "catboost",
    "xgboost_trainer": "xgboost",
    "lightgbm_trainer": "lightgbm",
}


def recipe_runtime_available(recipe_id: str) -> bool:
    if recipe_registry.get(recipe_id) is None:
        return False
    module = _RUNTIME_DEPENDENCIES.get(recipe_id)
    return module is None or importlib.util.find_spec(module) is not None


def get_family(problem_type: str) -> ProblemFamily:
    try:
        return FAMILIES[problem_type]
    except KeyError as exc:
        raise KeyError(f"Unknown problem type '{problem_type}'.") from exc


def is_supervised(problem_type: Optional[str]) -> bool:
    return problem_type in SUPERVISED_TASK_TYPES


def is_supervised_trainer(recipe_id: str) -> bool:
    """A recipe that fits on split partitions and supports classification or regression."""
    recipe = recipe_registry.get(recipe_id)
    if recipe is None or recipe.category != "training":
        return False
    if "train_data" not in recipe.input_types or "model" in recipe.input_types:
        return False
    enum = recipe.get_schema().get("properties", {}).get("task_type", {}).get("enum")
    return isinstance(enum, list) and any(task in enum for task in SUPERVISED_TASK_TYPES)


def family_model_recipes(problem_type: str) -> List[str]:
    """Model-role recipes that are registered and runnable for this family."""
    family = get_family(problem_type)
    if family.key in SUPERVISED_TASK_TYPES:
        return []  # supervised trainers are discovered dynamically by agent_service
    return [recipe_id for recipe_id in family.model_recipes if recipe_runtime_available(recipe_id)]


def family_refiners(problem_type: str) -> List[str]:
    family = get_family(problem_type)
    return [recipe_id for recipe_id in family.refiners if recipe_runtime_available(recipe_id)]


def family_preprocessing(problem_type: str) -> Optional[List[str]]:
    family = get_family(problem_type)
    if family.preprocessing is None:
        return None
    return [recipe_id for recipe_id in family.preprocessing if recipe_registry.get(recipe_id)]


def available_problem_types() -> List[str]:
    """Families with at least one runnable model recipe."""
    available = []
    for key, family in FAMILIES.items():
        if key in SUPERVISED_TASK_TYPES or family_model_recipes(key):
            available.append(key)
    return available


def pipeline_shape(problem_type: str, model_recipe_id: Optional[str]) -> str:
    if problem_type in SUPERVISED_TASK_TYPES:
        return SHAPE_SUPERVISED
    if problem_type == "time_series_forecasting" and model_recipe_id and is_supervised_trainer(
        model_recipe_id
    ):
        return SHAPE_FORECAST_ML
    return SHAPE_DIRECT


# ---------------------------------------------------------------------------------------------
# Column-role binding: the server, not the LLM, fills dataset column parameters.
# ---------------------------------------------------------------------------------------------

# recipe_id -> {config parameter: column role}
ROLE_PARAMS: Dict[str, Dict[str, str]] = {
    "arima_forecaster": {"date_column": "date", "target_column": "target", "group_by_column": "group"},
    "prophet_forecaster": {"date_column": "date", "target_column": "target", "group_by_column": "group"},
    "lag_feature_engineering": {
        "date_column": "date",
        "target_column": "target",
        "group_by_column": "group",
    },
    "time_series_split": {"date_column": "date", "target_column": "target"},
    "survival_model": {"duration_col": "duration", "event_col": "event", "strata_col": "strata"},
    "recommendation_engine": {"user_col": "user", "item_col": "item", "rating_col": "rating"},
    "next_best_offer": {"customer_col": "customer", "product_col": "item"},
    "association_rule_mining": {
        "item_column": "item",
        "transaction_id_column": "transaction",
        "input_format": "input_format",
    },
    "graph_network_analysis": {
        "source_col": "source_node",
        "target_col": "target_node",
        "weight_col": "weight",
    },
    "clustering": {"columns": "feature_columns"},
    "pca": {"columns": "feature_columns"},
    "statistical_guardrail": {"columns": "feature_columns"},
}

# Parameters that must be an empty string (not omitted) when the optional role is missing.
_EMPTY_STRING_WHEN_MISSING = {"strata_col", "rating_col", "weight_col"}


def hidden_params(recipe_id: str) -> List[str]:
    return list(ROLE_PARAMS.get(recipe_id, {}))


def bind_role_config(
    recipe_id: str,
    problem_type: str,
    roles: Dict[str, Any],
    previous_steps: Sequence[Tuple[str, Dict[str, Any]]] = (),
) -> Dict[str, Any]:
    """Config values the server injects for a recipe from the detected column roles."""
    mapping = ROLE_PARAMS.get(recipe_id)
    if not mapping:
        return {}
    bound: Dict[str, Any] = {}
    for param, role in mapping.items():
        value: Any = None
        if role == "customer":
            value = roles.get("transaction") if problem_type == "market_basket" else None
            value = value or roles.get("user") or roles.get("transaction")
        elif role == "item" and recipe_id == "association_rule_mining":
            value = roles.get("item") or roles.get("item_list")
        elif role == "input_format":
            if roles.get("item_list") and not (roles.get("transaction") and roles.get("item")):
                value = "Delimited Item String"
            elif roles.get("transaction") and roles.get("item"):
                value = "Grouped (TransactionID + Item)"
        elif role == "feature_columns":
            value = _feature_columns_for(recipe_id, roles, previous_steps)
        else:
            value = roles.get(role)

        if value is None or value == [] or value == "":
            if param in _EMPTY_STRING_WHEN_MISSING:
                bound[param] = ""
            continue
        bound[param] = value
    return bound


def _feature_columns_for(
    recipe_id: str,
    roles: Dict[str, Any],
    previous_steps: Sequence[Tuple[str, Dict[str, Any]]],
) -> Optional[List[str]]:
    previous_ids = [step_id for step_id, _ in previous_steps]
    if recipe_id == "clustering":
        for step_id, config in previous_steps:
            if step_id == "pca":
                prefix = config.get("prefix") or "PCA_"
                n_components = int(config.get("n_components") or 2)
                return [f"{prefix}{index + 1}" for index in range(n_components)]
    # After one-hot/label encoding the encoded columns are new, so the fixed list would hide
    # them. Leave the list empty: the recipe then uses every numeric column, and identifier
    # columns were already dropped by the server.
    if "categorical_encoder" in previous_ids:
        return None
    columns = roles.get("feature_columns")
    return list(columns) if columns else None


# ---------------------------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------------------------


def score_metrics_for(problem_type: str) -> Tuple[Tuple[str, str], ...]:
    return get_family(problem_type).score_metrics


def score_attempt(
    metrics: Dict[str, float],
    problem_type: str,
) -> Tuple[Optional[float], Optional[str], Optional[float], Optional[int]]:
    """(signed score, metric name, raw value, metric rank). Higher signed score is better.

    The metric rank is the index of the metric in the family's preference list. When two
    attempts report different metrics (e.g. a Prophet run vs. a lag-feature regressor), the one
    scored on the more preferred metric ranks first; values are compared only within a metric.
    """
    if problem_type == "market_basket":
        if metrics.get("rules_count") == 0 or metrics.get("discovered_rules_count") == 0:
            return None, None, None, None
    for rank, (metric, direction) in enumerate(score_metrics_for(problem_type)):
        if metric in metrics:
            value = metrics[metric]
            return (value if direction == "max" else -value), metric, value, rank
    return None, None, None, None


def rank_key(candidate: Dict[str, Any]) -> Tuple[float, float, float]:
    """Sort key for scored attempts: preferred metric first, then score, then earlier attempt."""
    return (
        -float(candidate.get("metric_rank") or 0),
        float(candidate["score"]),
        -float(candidate.get("attempt") or 0),
    )


# ---------------------------------------------------------------------------------------------
# User-set target score (stop as soon as one attempt reaches it)
# ---------------------------------------------------------------------------------------------

# Metrics the evaluators report beyond the ranking metrics above, per supervised family.
_EXTRA_TARGET_METRICS: Dict[str, Tuple[str, ...]] = {
    "classification": ("accuracy", "balanced_accuracy", "f1_score", "precision", "recall", "roc_auc"),
    "regression": ("r2_score", "rmse", "mae", "mse", "mape"),
}
# Metrics that live between 0 and 1, so a target typed as 80 means 0.80.
FRACTION_METRICS = frozenset(
    {
        "accuracy", "balanced_accuracy", "f1_score", "precision", "recall", "roc_auc",
        "r2_score", "silhouette_score", "concordance_index", "modularity_score",
    }
)
_LOWER_IS_BETTER_HINTS = ("rmse", "mae", "mse", "mape", "error", "loss")


def valid_target_metrics(problem_type: str) -> List[str]:
    """Metric names a target score can be set on for this family."""
    names = [metric for metric, _ in score_metrics_for(problem_type)]
    for metric in _EXTRA_TARGET_METRICS.get(problem_type, ()):
        if metric not in names:
            names.append(metric)
    return names


def known_target_metrics() -> List[str]:
    known: List[str] = []
    for key in FAMILIES:
        for metric in valid_target_metrics(key):
            if metric not in known:
                known.append(metric)
    return known


def default_target_metric(problem_type: str) -> Optional[str]:
    """The metric a bare target score applies to: accuracy for classification, else the family's first."""
    if problem_type == "classification":
        return "accuracy"
    metrics = score_metrics_for(problem_type)
    return metrics[0][0] if metrics else None


def target_direction(problem_type: str, metric: str) -> str:
    """'max' when higher is better, 'min' when lower is better."""
    known = metric_direction(problem_type, metric)
    if known:
        return known
    return "min" if any(hint in metric.lower() for hint in _LOWER_IS_BETTER_HINTS) else "max"


def normalize_target_score(metric: str, value: float) -> float:
    """A fraction metric given as a percentage (80) becomes 0.80; anything else is unchanged."""
    if metric in FRACTION_METRICS:
        if 1 < value <= 100:
            return value / 100.0
        if value > 100:
            raise ValueError(f"A target for '{metric}' must be at most 1 (or 100 as a percentage); got {value}.")
    return float(value)


def metric_direction(problem_type: str, metric: Optional[str]) -> Optional[str]:
    for name, direction in score_metrics_for(problem_type):
        if name == metric:
            return direction
    return None


AUTO_DETECT = "auto_detect"


def _auto_detect_entry() -> Dict[str, Any]:
    """The catalog's "let the agent decide" choice: same schema as a family, with nothing filled in."""
    return {
        "problem_type": AUTO_DETECT,
        "label": "Auto detect",
        "description": "Let the agent detect the problem type from the dataset and the request.",
        "available": True,
        "model_recipes": [],
        "refiner_recipes": [],
        "preprocessing_recipes": [],
        "required_column_roles": [],
        "score_metrics": [],
    }


def describe_families(problem_types: Optional[Iterable[str]] = None) -> List[Dict[str, Any]]:
    """Catalog of families for the API: what each one is and which recipes it can use."""
    from backend.app.recommendation.agent_service import supervised_trainers  # local: avoids cycle

    keys = list(problem_types) if problem_types is not None else list(FAMILIES)
    # The full catalog starts with "auto_detect"; a caller asking for specific families does not get it.
    described = [_auto_detect_entry()] if problem_types is None else []
    for key in keys:
        family = FAMILIES[key]
        if key in SUPERVISED_TASK_TYPES:
            models = supervised_trainers(key)
        else:
            models = family_model_recipes(key)
        described.append(
            {
                "problem_type": key,
                "label": family.label,
                "description": family.description,
                "available": key in available_problem_types(),
                "model_recipes": models,
                "refiner_recipes": family_refiners(key),
                "preprocessing_recipes": family_preprocessing(key) or "all tabular transforms",
                "required_column_roles": list(family.required_roles),
                "score_metrics": [
                    {"metric": metric, "better": "higher" if direction == "max" else "lower"}
                    for metric, direction in family.score_metrics
                ],
            }
        )
    return described