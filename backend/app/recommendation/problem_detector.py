"""Deterministic problem-type detection for an uploaded dataset.

Given a dataset (and optionally the user's request text, a chosen target column and a chosen
problem type) this module works out, without any LLM call:

* ``problem_type``: the most likely problem family (see ``pipeline_families.FAMILIES``),
  with a confidence, an ``ambiguous`` flag and every candidate family scored with the evidence
  behind its score, so the decision can be explained and audited;
* ``target_column``: the column to predict, when the problem needs one;
* ``column_roles``: which column plays which part (date, user, item, duration, event, ...).
  The server binds these into recipe configs, so the LLM never chooses columns for them;
* ``dataset_traits``: aggregate facts that justify recipe choices (small data, missing values,
  class imbalance, skew, high-cardinality categoricals, ...);
* ``issues``: blocking conflicts between the user's choices and the data (e.g. classification
  on a continuous target), each with a suggested fix.

Only column names and aggregate statistics leave this module; no row values or category
values are ever put in its output, matching the planner's privacy rule.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from backend.app.recommendation.pipeline_families import (
    FAMILIES,
    SUPERVISED_TASK_TYPES,
    available_problem_types,
)

AMBIGUITY_MARGIN = 0.12

# ------------------------------------------------------------------------------ name hints
_ID_TOKENS = {"id", "uuid", "guid", "key", "idx", "index", "pk"}
_DATE_TOKENS = {"date", "datetime", "timestamp", "time", "ds", "day", "week", "month", "period", "dt"}
_STRONG_TARGET_TOKENS = {
    "target", "label", "class", "y", "outcome", "churn", "churned", "purchased", "fraud",
    "default", "survived", "converted", "response", "attrition", "approved", "clicked",
    "is_fraud", "subscribed", "diagnosis",
}
_NUMERIC_TARGET_TOKENS = {
    "price", "sales", "revenue", "amount", "cost", "value", "demand", "salary", "income",
    "profit", "quantity", "units", "spend", "charges", "rent", "temperature", "score",
}
_DURATION_TOKENS = {"tenure", "duration", "lifetime", "survival", "stay", "days", "months", "weeks", "years", "length"}
_DURATION_PHRASES = ("time_to", "time_until", "days_to", "months_to", "time_on")
_EVENT_TOKENS = {
    "event", "churn", "churned", "died", "death", "dead", "deceased", "failure", "failed",
    "observed", "censor", "censored", "status", "default", "exited", "attrition",
}
_USER_TOKENS = {"user", "customer", "client", "member", "buyer", "account", "visitor", "uid", "viewer", "reader", "player"}
_ITEM_TOKENS = {"item", "product", "sku", "movie", "book", "article", "offer", "song", "track", "content", "film", "show", "game", "iid"}
_RATING_TOKENS = {"rating", "ratings", "stars", "score", "rank", "plays", "clicks", "views", "interaction"}
_TRANSACTION_TOKENS = {"transaction", "order", "basket", "invoice", "receipt", "txn", "cart", "bill", "trip"}
_SOURCE_TOKENS = {"source", "from", "src", "sender", "follower", "caller", "origin", "node1", "parent"}
_DEST_TOKENS = {"target", "to", "dst", "dest", "destination", "receiver", "followee", "callee", "node2", "child"}
_WEIGHT_TOKENS = {"weight", "strength", "count", "amount", "value", "capacity", "calls", "messages"}
_GROUP_TOKENS = {"store", "region", "sku", "entity", "location", "branch", "shop", "series", "site", "country", "city"}
_LIST_SEPARATORS = (",", ";", "|")

# ------------------------------------------------------------------------- request keywords
_REQUEST_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "classification": ("classif", "predict whether", "predict if", "churn", "fraud", "yes/no", "binary", "multi-class", "multiclass", "category", "categorise", "categorize", "spam", "approve"),
    "regression": ("regress", "predict the price", "predict price", "how much", "estimate", "continuous", "predict the value", "predict salary", "predict sales amount"),
    "time_series_forecasting": ("forecast", "future", "next month", "next week", "next year", "next quarter", "time series", "time-series", "demand planning", "horizon", "upcoming", "trend"),
    "clustering": ("cluster", "segment", "group similar", "persona", "cohort", "kmeans", "k-means"),
    "anomaly_detection": ("anomal", "outlier", "unusual", "abnormal", "suspicious", "novelty", "rare event"),
    "survival_analysis": ("survival", "time to event", "time-to-event", "how long until", "how long before", "hazard", "kaplan", "cox"),
    # "recommend a pipeline" is how users phrase every request, so bare "recommend" is not used.
    "recommendation": ("recommender", "recommendation engine", "recommendation system", "recommend product", "recommend item", "recommend movie", "recommend content", "recommend to user", "suggest items", "collaborative filtering", "personaliz", "personalis", "next best", "similar items"),
    "market_basket": ("basket", "bought together", "association", "frequently together", "cross-sell", "cross sell", "apriori", "fp-growth"),
    "graph_analysis": ("network", "graph", "communit", "centrality", "influencer", "pagerank", "connections"),
    "dimensionality_reduction": ("pca", "dimensionality", "reduce dimension", "embedding", "2d plot", "compress features", "principal component"),
}


def _tokens(name: str) -> List[str]:
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(name))
    return [token for token in re.split(r"[^A-Za-z0-9]+", spaced.lower()) if token]


def _name_matches(name: str, vocabulary: Set[str]) -> bool:
    tokens = _tokens(name)
    joined = "_".join(tokens)
    return any(token in vocabulary for token in tokens) or joined in vocabulary


def _is_id_name(name: str) -> bool:
    tokens = _tokens(name)
    return bool(tokens) and (tokens[-1] in _ID_TOKENS or tokens[0] in _ID_TOKENS and len(tokens) == 1)


@dataclass
class ColumnInfo:
    name: str
    kind: str  # numeric | boolean | datetime | categorical | text | list
    unique_count: int = 0
    unique_ratio: float = 0.0
    null_pct: float = 0.0
    integer_valued: bool = False
    is_binary: bool = False
    id_like: bool = False
    min_value: Optional[float] = None
    skew: Optional[float] = None
    outlier_pct: Optional[float] = None
    minority_share: Optional[float] = None
    majority_share: Optional[float] = None
    list_items_mean: Optional[float] = None
    value_set: Optional[Set[str]] = field(default=None, repr=False)  # internal only, never output

    def public(self) -> Dict[str, Any]:
        data = {
            "kind": self.kind,
            "unique_count": self.unique_count,
            "unique_ratio": round(self.unique_ratio, 4),
            "null_pct": round(self.null_pct, 2),
            "id_like": self.id_like,
        }
        if self.kind == "numeric":
            data["integer_valued"] = self.integer_valued
        if self.is_binary:
            data["binary"] = True
        return data


# ------------------------------------------------------------------------- column analysis


def _analyze_series(name: str, series: pd.Series, n_rows: int) -> ColumnInfo:
    non_null = series.dropna()
    unique_count = int(non_null.nunique())
    info = ColumnInfo(
        name=name,
        kind="categorical",
        unique_count=unique_count,
        unique_ratio=(unique_count / max(len(non_null), 1)),
        null_pct=float(series.isna().mean() * 100.0) if n_rows else 0.0,
    )

    if pd.api.types.is_bool_dtype(series):
        info.kind = "boolean"
    elif pd.api.types.is_datetime64_any_dtype(series):
        info.kind = "datetime"
    elif pd.api.types.is_numeric_dtype(series):
        info.kind = "numeric"
        values = pd.to_numeric(non_null, errors="coerce").dropna().astype(float)
        if not values.empty:
            info.integer_valued = bool(np.all(np.isclose(values, np.round(values))))
            info.min_value = float(values.min())
            if len(values) > 2 and values.std() > 0:
                info.skew = float(values.skew())
            q1, q3 = values.quantile(0.25), values.quantile(0.75)
            iqr = q3 - q1
            if iqr > 0:
                outside = ((values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)).mean()
                info.outlier_pct = float(outside * 100.0)
    else:
        text = non_null.astype(str)
        sample = text.head(200)
        if _looks_like_dates(name, sample):
            info.kind = "datetime"
        elif _looks_like_lists(sample):
            info.kind = "list"
            info.list_items_mean = float(
                sample.map(lambda value: len([p for p in re.split(r"[,;|]", value) if p.strip()])).mean()
            )
        elif info.unique_ratio > 0.5 and text.str.len().mean() > 30:
            info.kind = "text"
        else:
            info.kind = "categorical"
        info.value_set = set(text.unique()[:5000])

    info.is_binary = unique_count == 2
    if info.kind in {"categorical", "boolean"} or info.is_binary:
        shares = non_null.value_counts(normalize=True)
        if not shares.empty:
            info.minority_share = float(shares.min())
            info.majority_share = float(shares.max())
    if info.kind == "numeric" and info.integer_valued and info.value_set is None:
        info.value_set = set(map(str, non_null.astype("int64").unique()[:5000]))

    info.id_like = _is_id_name(name) or (
        info.kind in {"categorical", "numeric", "text"}
        and info.unique_ratio >= 0.98
        and n_rows >= 20
        and (info.kind != "numeric" or info.integer_valued)
        and not _name_matches(name, _NUMERIC_TARGET_TOKENS | _DURATION_TOKENS)
        and _is_monotonic_or_string(series, info.kind)
    )
    return info


def _is_monotonic_or_string(series: pd.Series, kind: str) -> bool:
    if kind != "numeric":
        return True
    non_null = series.dropna()
    return bool(non_null.is_monotonic_increasing or non_null.is_monotonic_decreasing)


def _looks_like_dates(name: str, sample: pd.Series) -> bool:
    if sample.empty:
        return False
    if not (_name_matches(name, _DATE_TOKENS) or sample.str.contains(r"\d{2,4}[-/]\d{1,2}", regex=True).mean() > 0.8):
        return False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(sample, errors="coerce")
    return parsed.notna().mean() >= 0.9


def _looks_like_lists(sample: pd.Series) -> bool:
    if sample.empty:
        return False
    for separator in _LIST_SEPARATORS:
        has_sep = sample.str.contains(re.escape(separator), regex=True)
        if has_sep.mean() >= 0.5 and sample.str.len().mean() < 200:
            pieces = sample[has_sep].str.split(re.escape(separator), regex=True).map(len)
            if pieces.mean() >= 2:
                return True
    return False


def _analyze_profile_column(name: str, meta: Dict[str, Any], n_rows: int) -> ColumnInfo:
    """Fallback when only the stored profile is available (no row data)."""
    inferred = (meta or {}).get("inferred_type") or "categorical"
    dtype = str((meta or {}).get("dtype") or (meta or {}).get("raw_dtype") or "")
    unique_count = int((meta or {}).get("unique_count") or 0)
    kind = {"numeric": "numeric", "boolean": "boolean", "datetime": "datetime", "text": "text"}.get(
        inferred, "categorical"
    )
    info = ColumnInfo(
        name=name,
        kind=kind,
        unique_count=unique_count,
        unique_ratio=unique_count / max(n_rows, 1),
        null_pct=float((meta or {}).get("null_percentage") or 0.0),
        integer_valued=kind == "numeric" and "int" in dtype,
    )
    info.is_binary = unique_count == 2
    info.id_like = _is_id_name(name) or (
        kind in {"categorical", "text"} and info.unique_ratio >= 0.98 and n_rows >= 20
    )
    return info


def analyze_columns(
    dataframe: Optional[pd.DataFrame],
    dataset_context: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, ColumnInfo], int]:
    if dataframe is not None:
        n_rows = int(len(dataframe))
        return (
            {str(col): _analyze_series(str(col), dataframe[col], n_rows) for col in dataframe.columns},
            n_rows,
        )
    context = dataset_context or {}
    n_rows = int(context.get("row_count") or 0)
    columns = context.get("columns") or {}
    return ({name: _analyze_profile_column(name, meta, n_rows) for name, meta in columns.items()}, n_rows)


# ------------------------------------------------------------------------ helper predicates


def is_discrete_target(info: ColumnInfo, n_rows: int) -> bool:
    """A target that reads as class labels rather than a continuous quantity."""
    if info.kind in {"boolean"} or info.is_binary:
        return True
    if info.kind == "categorical":
        return info.unique_count <= max(50, int(0.05 * n_rows))
    if info.kind == "numeric" and info.integer_valued:
        return info.unique_count <= 10 and info.unique_count <= max(2, 0.5 * n_rows)
    return False


def is_continuous_numeric(info: ColumnInfo, n_rows: int) -> bool:
    return info.kind == "numeric" and not is_discrete_target(info, n_rows)


def _first(columns: Dict[str, ColumnInfo], predicate, exclude: Sequence[str] = ()) -> Optional[str]:
    for name, info in columns.items():
        if name in exclude:
            continue
        if predicate(name, info):
            return name
    return None


def _value_overlap(left: ColumnInfo, right: ColumnInfo) -> float:
    if not left.value_set or not right.value_set:
        return 0.0
    smaller = min(len(left.value_set), len(right.value_set)) or 1
    return len(left.value_set & right.value_set) / smaller


# ----------------------------------------------------------------------------- the detector


def infer_column_roles(
    columns: Dict[str, ColumnInfo],
    n_rows: int,
    target_column: Optional[str],
    overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    roles: Dict[str, Any] = {}

    date = _first(columns, lambda n, i: i.kind == "datetime" and _name_matches(n, _DATE_TOKENS))
    date = date or _first(columns, lambda n, i: i.kind == "datetime")
    if date:
        roles["date"] = date

    roles["id_columns"] = [n for n, i in columns.items() if i.id_like and n != target_column]

    categorical_like = lambda i: i.kind in {"categorical", "numeric"} and (i.kind != "numeric" or i.integer_valued)  # noqa: E731
    user = _first(columns, lambda n, i: categorical_like(i) and _name_matches(n, _USER_TOKENS), exclude=[target_column or ""])
    item = _first(columns, lambda n, i: categorical_like(i) and _name_matches(n, _ITEM_TOKENS), exclude=[user or "", target_column or ""])
    transaction = _first(columns, lambda n, i: categorical_like(i) and _name_matches(n, _TRANSACTION_TOKENS), exclude=[user or "", item or ""])
    item_list = _first(columns, lambda n, i: i.kind == "list")
    rating = _first(
        columns,
        lambda n, i: i.kind == "numeric" and _name_matches(n, _RATING_TOKENS) and not i.id_like,
        exclude=[user or "", item or "", transaction or ""],
    )
    if user:
        roles["user"] = user
    if item:
        roles["item"] = item
    if transaction:
        roles["transaction"] = transaction
    if item_list:
        roles["item_list"] = item_list
    if rating and (user or item):
        roles["rating"] = rating

    event = _first(
        columns,
        lambda n, i: i.is_binary and _name_matches(n, _EVENT_TOKENS),
    )
    duration = _first(
        columns,
        lambda n, i: i.kind == "numeric"
        and (i.min_value is None or i.min_value >= 0)
        and (_name_matches(n, _DURATION_TOKENS) or any(p in "_".join(_tokens(n)) for p in _DURATION_PHRASES))
        and not i.id_like,
        exclude=[event or ""],
    )
    if event:
        roles["event"] = event
    if duration:
        roles["duration"] = duration

    source = _first(columns, lambda n, i: i.kind in {"categorical", "numeric"} and _name_matches(n, _SOURCE_TOKENS))
    dest = _first(
        columns,
        lambda n, i: i.kind in {"categorical", "numeric"} and _name_matches(n, _DEST_TOKENS),
        exclude=[source or ""],
    )
    if source and dest:
        roles["source_node"] = source
        roles["target_node"] = dest
        weight = _first(
            columns,
            lambda n, i: i.kind == "numeric" and _name_matches(n, _WEIGHT_TOKENS),
            exclude=[source, dest],
        )
        if weight:
            roles["weight"] = weight

    group = _first(
        columns,
        lambda n, i: i.kind == "categorical" and _name_matches(n, _GROUP_TOKENS) and i.unique_count < max(2, 0.5 * n_rows),
        exclude=[target_column or "", date or ""],
    )
    if group and date:
        roles["group"] = group

    if target_column:
        roles["target"] = target_column

    excluded = set(roles.get("id_columns", [])) | {date} if date else set(roles.get("id_columns", []))
    roles["feature_columns"] = [
        n for n, i in columns.items()
        if i.kind == "numeric" and n not in excluded and n != target_column
    ]
    roles["non_feature_columns"] = [
        n for n, i in columns.items()
        if n in excluded or i.kind in {"datetime", "text", "list"}
    ]

    for key, value in (overrides or {}).items():
        if value in (None, ""):
            roles.pop(key, None)
        else:
            roles[key] = value
    return roles


def infer_target(
    columns: Dict[str, ColumnInfo],
    n_rows: int,
    exclude: Sequence[str] = (),
) -> Tuple[Optional[str], str]:
    """(column, strength) where strength is 'strong' (name says it), 'weak' (last column) or ''."""
    candidates = [
        (n, i) for n, i in columns.items()
        if not i.id_like and i.kind not in {"datetime", "text", "list"} and n not in exclude
    ]
    for name, info in candidates:
        if "_".join(_tokens(name)) in _STRONG_TARGET_TOKENS or _tokens(name)[-1:] in (["target"], ["label"]):
            return name, "strong"
    for name, info in candidates:
        if _name_matches(name, _STRONG_TARGET_TOKENS):
            return name, "strong"
    for name, info in candidates:
        # "price", "sales", "income"... are often the target but just as often a feature, so
        # they are a "named" (medium) signal that an explicit request can override.
        if info.kind == "numeric" and "_".join(_tokens(name)) in _NUMERIC_TARGET_TOKENS:
            return name, "named"
    if candidates:
        name, info = candidates[-1]  # common convention: label in the last column
        if is_discrete_target(info, n_rows) or info.kind == "numeric":
            return name, "weak"
    return None, ""


def _keyword_hits(request: str) -> Dict[str, List[str]]:
    text = (request or "").lower()
    return {
        family: [kw for kw in keywords if kw in text]
        for family, keywords in _REQUEST_KEYWORDS.items()
    }


def _score_families(
    columns: Dict[str, ColumnInfo],
    n_rows: int,
    target: Optional[str],
    target_strength: str,
    roles: Dict[str, Any],
    request: str,
    target_from_user: bool,
) -> Dict[str, Dict[str, Any]]:
    scores: Dict[str, Dict[str, Any]] = {key: {"score": 0.0, "evidence": []} for key in FAMILIES}

    def add(family: str, amount: float, reason: str) -> None:
        scores[family]["score"] += amount
        scores[family]["evidence"].append(reason)

    hits = _keyword_hits(request)
    for family, words in hits.items():
        if words:
            add(family, 0.4 + 0.05 * (len(words) - 1), f"request mentions {', '.join(repr(w) for w in words[:3])}")

    numeric_features = [n for n in roles.get("feature_columns", [])]
    if target and target_strength in {"weak", "named"} and target not in numeric_features:
        if columns.get(target) is not None and columns[target].kind == "numeric":
            numeric_features.append(target)  # an inferred target may just be another feature
    target_info = columns.get(target) if target else None
    # A target found only because it is the last column is weak evidence, weaker still when it
    # is a continuous number (a label column is usually discrete).
    weak_discrete = {"weak": 0.75, "named": 0.85}.get(target_strength, 1.0)
    weak_continuous = {"weak": 0.55, "named": 0.85}.get(target_strength, 1.0)

    # Supervised
    if target_info is not None:
        label = "chosen by the user" if target_from_user else {
            "strong": "named like a label",
            "named": "named like a typical numeric target",
        }.get(target_strength, "last non-identifier column")
        if is_discrete_target(target_info, n_rows):
            add(
                "classification",
                0.75 * weak_discrete,
                f"target '{target}' ({label}) is discrete with {target_info.unique_count} distinct values",
            )
            if target_info.kind == "numeric" and target_info.unique_count >= 3:
                add("regression", 0.3 * weak_discrete, f"target '{target}' is numeric with ordered values; regression is an alternative")
        elif target_info.kind == "numeric":
            add(
                "regression",
                0.75 * weak_continuous,
                f"target '{target}' ({label}) is numeric with {target_info.unique_count} distinct values "
                f"in {n_rows} rows ({target_info.unique_ratio:.0%} unique): a continuous quantity",
            )
            add("classification", 0.05, f"a numeric target with {target_info.unique_count} distinct values is a poor class label")

    # Forecasting
    date = roles.get("date")
    if date:
        numeric_target = target_info is not None and target_info.kind == "numeric"
        other_features = [
            n for n in columns
            if n not in {date, target, roles.get("group")} and not columns[n].id_like
        ]
        if numeric_target and not is_discrete_target(target_info, n_rows):
            add("time_series_forecasting", 0.35, f"date column '{date}' with numeric series '{target}'")
            if len(other_features) <= 1:
                add("time_series_forecasting", 0.35, "the table is essentially date + value: a univariate series")
        elif numeric_target:
            add("time_series_forecasting", 0.15, f"date column '{date}' present but target '{target}' looks discrete")
        else:
            add("time_series_forecasting", 0.1, f"date column '{date}' present")
        date_info = columns[date]
        if date_info.unique_ratio >= 0.5 or roles.get("group"):
            add("time_series_forecasting", 0.05, "dates are unique per row or per entity")

    # Survival
    if roles.get("duration") and roles.get("event"):
        add(
            "survival_analysis",
            0.6,
            f"duration-like column '{roles['duration']}' with binary event column '{roles['event']}'",
        )

    # Recommendation / market basket
    if roles.get("user") and roles.get("item"):
        user_info = columns[roles["user"]]
        repeated = user_info.unique_count < n_rows
        add(
            "recommendation",
            0.6 if repeated else 0.35,
            f"user column '{roles['user']}' and item column '{roles['item']}'"
            + (" with repeated users (an interaction log)" if repeated else ""),
        )
        if roles.get("rating"):
            add("recommendation", 0.15, f"rating column '{roles['rating']}'")
    if roles.get("item_list"):
        add("market_basket", 0.8, f"column '{roles['item_list']}' holds delimited item lists (baskets)")
    if roles.get("transaction") and roles.get("item"):
        tx_info = columns[roles["transaction"]]
        if tx_info.unique_count < n_rows:
            add(
                "market_basket",
                0.7,
                f"transaction column '{roles['transaction']}' groups several '{roles['item']}' rows per basket",
            )

    # Graph
    if roles.get("source_node") and roles.get("target_node"):
        overlap = _value_overlap(columns[roles["source_node"]], columns[roles["target_node"]])
        if overlap >= 0.3:
            add(
                "graph_analysis",
                0.8,
                f"'{roles['source_node']}' and '{roles['target_node']}' share {overlap:.0%} of their values: an edge list",
            )
        else:
            add("graph_analysis", 0.35, f"columns named like an edge list ('{roles['source_node']}', '{roles['target_node']}')")

    # Unsupervised tabular
    has_target_signal = target_info is not None and (target_from_user or target_strength == "strong")
    if len(numeric_features) >= 2:
        if not has_target_signal:
            add("clustering", 0.45, f"no label column and {len(numeric_features)} numeric feature columns")
            add("anomaly_detection", 0.3, "no label column: anomalies can only be found unsupervised")
            add("dimensionality_reduction", 0.2 + (0.1 if len(numeric_features) >= 10 else 0.0), f"{len(numeric_features)} numeric columns")
        else:
            add("clustering", 0.05, "numeric features exist, but a label column suggests supervised learning")
    if target_info is not None and target_info.is_binary and (target_info.minority_share or 1) < 0.05:
        add("anomaly_detection", 0.15, f"target '{target}' is a rare (<5%) event")

    return scores


def detect_problem(
    *,
    dataframe: Optional[pd.DataFrame] = None,
    dataset_context: Optional[Dict[str, Any]] = None,
    user_request: str = "",
    requested_target: Optional[str] = None,
    requested_problem_type: Optional[str] = None,
    column_role_overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    columns, n_rows = analyze_columns(dataframe, dataset_context)
    if requested_target and requested_target not in columns:
        raise ValueError(f"Target column '{requested_target}' is not present in the dataset.")

    if requested_target:
        target, strength = requested_target, "user"
    else:
        # Columns that play a structural role (an edge list's endpoints, user/item/basket keys)
        # are not labels, even when one is literally called "target".
        structural = infer_column_roles(columns, n_rows, None, column_role_overrides)
        exclude = [
            structural[role]
            for role in ("source_node", "target_node", "weight", "user", "item", "rating", "transaction", "item_list")
            if structural.get(role)
        ]
        target, strength = infer_target(columns, n_rows, exclude)
    roles = infer_column_roles(columns, n_rows, target, column_role_overrides)

    scores = _score_families(
        columns, n_rows, target, strength, roles, user_request, target_from_user=bool(requested_target)
    )
    available = set(available_problem_types())
    candidates = sorted(
        (
            {
                "problem_type": key,
                "label": FAMILIES[key].label,
                "score": round(min(value["score"], 1.0), 3),
                "evidence": value["evidence"],
                "available": key in available,
            }
            for key, value in scores.items()
            if value["score"] > 0
        ),
        key=lambda item: (item["available"], item["score"]),
        reverse=True,
    )
    if not candidates:
        candidates = [
            {
                "problem_type": "clustering",
                "label": FAMILIES["clustering"].label,
                "score": 0.1,
                "evidence": ["no strong signal for any family; clustering is the safest exploratory default"],
                "available": "clustering" in available,
            }
        ]

    detected = candidates[0]["problem_type"]
    top = candidates[0]["score"]
    runner_up = candidates[1]["score"] if len(candidates) > 1 else 0.0
    ambiguous = len(candidates) > 1 and (top - runner_up) < AMBIGUITY_MARGIN

    chosen = requested_problem_type or detected
    family = FAMILIES.get(chosen)
    if family is not None and not family.needs_target and chosen not in SUPERVISED_TASK_TYPES:
        chosen_target = requested_target if chosen == "time_series_forecasting" else None
    else:
        chosen_target = target
    if chosen == "time_series_forecasting" and target is not None:
        chosen_target = target
    if chosen_target == target:
        roles_for_choice = dict(roles)
    else:
        # The chosen family uses a different target (or none): recompute the roles so a column
        # that was only guessed as a label goes back into the feature columns.
        roles_for_choice = infer_column_roles(columns, n_rows, chosen_target, column_role_overrides)
    if chosen_target:
        roles_for_choice["target"] = chosen_target
    else:
        roles_for_choice.pop("target", None)

    traits = dataset_traits(columns, n_rows, chosen_target, chosen)
    issues = validate_problem_choice(chosen, chosen_target, columns, n_rows, roles_for_choice)

    return {
        "problem_type": chosen,
        "detected_problem_type": detected,
        "problem_type_source": "user" if requested_problem_type else "detected",
        "confidence": round(top, 3),
        "ambiguous": ambiguous and not requested_problem_type,
        "candidates": candidates,
        "target_column": chosen_target,
        "target_source": (
            "user" if requested_target else ("inferred" if chosen_target else None)
        ),
        "target_strength": strength if chosen_target else None,
        "column_roles": {k: v for k, v in roles_for_choice.items() if v not in (None, [], "")},
        "dataset_traits": traits,
        "issues": issues,
        "row_count": n_rows,
        "column_profile": {name: info.public() for name, info in columns.items()},
    }


def dataset_traits(
    columns: Dict[str, ColumnInfo],
    n_rows: int,
    target: Optional[str],
    problem_type: Optional[str],
) -> List[Dict[str, str]]:
    """Aggregate facts the planner must take into account (and that justify its choices)."""
    traits: List[Dict[str, str]] = []

    def trait(key: str, detail: str) -> None:
        traits.append({"trait": key, "detail": detail})

    features = {n: i for n, i in columns.items() if n != target}
    if n_rows < 50:
        trait("tiny_dataset", f"only {n_rows} rows: validation scores are very noisy; prefer simple, regularized models and avoid heavy tuning")
    elif n_rows < 500:
        trait("small_dataset", f"{n_rows} rows: prefer simpler or regularized models; boosted trees may overfit")
    elif n_rows > 100_000:
        trait("large_dataset", f"{n_rows} rows: prefer fast learners (LightGBM, linear) over slow ones")

    if len(features) > 50 or (n_rows and len(features) > n_rows / 5):
        trait("wide_dataset", f"{len(features)} feature columns for {n_rows} rows: consider feature selection or regularization")

    missing = [n for n, i in columns.items() if i.null_pct > 0]
    if missing:
        worst = max(columns[n].null_pct for n in missing)
        trait("missing_values", f"{len(missing)} column(s) have missing values (worst {worst:.1f}%): an imputer is needed unless the model handles NaN")

    categoricals = [n for n, i in features.items() if i.kind in {"categorical", "boolean"} and not i.id_like]
    if categoricals:
        trait("categorical_features", f"{len(categoricals)} categorical feature column(s): they must be encoded, or use CatBoost/LightGBM")
        high = [n for n in categoricals if columns[n].unique_count > 50]
        if high:
            trait("high_cardinality_categoricals", f"{len(high)} categorical column(s) with more than 50 levels: one-hot would explode; prefer frequency/ordinal encoding or CatBoost")
    texts = [n for n, i in features.items() if i.kind == "text"]
    if texts:
        trait("free_text", f"{len(texts)} free-text column(s): vectorize them or drop them")
    ids = [n for n, i in columns.items() if i.id_like]
    if ids:
        trait("identifier_columns", f"identifier column(s) {ids[:5]} carry no signal and are excluded from features")
    dates = [n for n, i in columns.items() if i.kind == "datetime"]
    if dates and problem_type != "time_series_forecasting":
        trait("datetime_columns", f"date column(s) {dates[:3]}: parse them into features or use a chronological split")

    numeric = [i for n, i in features.items() if i.kind == "numeric" and not i.id_like]
    outlier_cols = [i.name for i in numeric if (i.outlier_pct or 0) > 5]
    if outlier_cols:
        trait("outliers", f"{len(outlier_cols)} numeric column(s) with more than 5% IQR outliers: robust scaling or an outlier handler may help")
    if len(numeric) >= 2:
        scales = [abs(i.min_value or 0) for i in numeric]
        if max(scales or [0]) > 1000 * (min(scales or [0]) + 1):
            trait("mixed_scales", "numeric features are on very different scales: scale them for distance-based or linear models")

    target_info = columns.get(target) if target else None
    if target_info is not None and problem_type == "classification":
        if target_info.minority_share is not None and target_info.majority_share is not None:
            trait(
                "class_balance",
                f"{target_info.unique_count} classes; majority share {target_info.majority_share:.0%}, minority share {target_info.minority_share:.0%}",
            )
            if target_info.minority_share < 0.2:
                trait("class_imbalance", "minority class below 20%: use balanced class weights or a resampler and judge by balanced accuracy / F1")
    if target_info is not None and problem_type in {"regression", "time_series_forecasting"}:
        if target_info.skew is not None and abs(target_info.skew) > 1:
            trait("skewed_target", f"target '{target}' is skewed (skew {target_info.skew:.2f}): tree models are robust; linear models may need a transform")
    return traits


def validate_problem_choice(
    problem_type: str,
    target: Optional[str],
    columns: Dict[str, ColumnInfo],
    n_rows: int,
    roles: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Blocking conflicts between the chosen problem type and the data, with a suggested fix."""
    issues: List[Dict[str, Any]] = []
    family = FAMILIES.get(problem_type)
    if family is None:
        return [{"question": f"Problem type '{problem_type}' is not supported. Which problem should be solved?", "reason": "Unknown problem type.", "suggested_problem_type": None}]
    if problem_type not in available_problem_types():
        issues.append({
            "question": f"'{family.label}' is not available on this server (its recipe or package is missing). Use a different problem type?",
            "reason": "No runnable model recipe for this family.",
            "suggested_problem_type": None,
        })

    info = columns.get(target) if target else None
    if family.needs_target and info is None:
        issues.append({
            "question": "Which column should be predicted?",
            "reason": f"{family.label} requires a target column and none could be identified.",
            "suggested_problem_type": None,
        })
    if info is not None and family.needs_target:
        if info.unique_count < 2:
            issues.append({
                "question": f"'{target}' has fewer than two distinct values. Which target column should be used?",
                "reason": "A target must contain at least two distinct values.",
                "suggested_problem_type": None,
            })
        elif problem_type == "classification" and is_continuous_numeric(info, n_rows) and (
            info.unique_count > 20 or info.unique_ratio > 0.5
        ):
            issues.append({
                "question": (
                    f"The target column '{target}' is numeric with {info.unique_count} unique values in "
                    f"{n_rows} rows, which is a continuous quantity. Switch to regression, or did you mean "
                    "a different target column?"
                ),
                "reason": "Classification needs a limited set of class labels.",
                "suggested_problem_type": "regression",
            })
        elif family.target_must_be_numeric and info.kind != "numeric":
            issues.append({
                "question": f"'{target}' is not numeric. Switch to classification, or choose a numeric target?",
                "reason": f"{family.label} requires a numeric target column.",
                "suggested_problem_type": "classification" if problem_type == "regression" else None,
            })
        elif problem_type == "regression" and info.is_binary:
            issues.append({
                "question": f"'{target}' has only two values (a yes/no outcome). Switch to classification?",
                "reason": "Regression on a binary outcome predicts meaningless in-between values.",
                "suggested_problem_type": "classification",
            })

    role_labels = {
        "date": "a date/time column",
        "duration": "a duration column (time until event or censoring)",
        "event": "a binary event column (1 = event happened, 0 = censored)",
        "user": "a user/customer column",
        "item": "an item/product column",
        "source_node": "a source-node column",
        "target_node": "a target-node column",
    }
    for role in family.required_roles:
        if role == "target":
            continue
        if role == "item" and problem_type == "market_basket" and roles.get("item_list"):
            continue
        if not roles.get(role):
            issues.append({
                "question": f"Which column is {role_labels.get(role, role)}? Pass it in column_roles.{role}.",
                "reason": f"{family.label} needs {role_labels.get(role, role)} and none was detected.",
                "suggested_problem_type": None,
                "missing_role": role,
            })
    if problem_type == "market_basket" and not (roles.get("item_list") or (roles.get("item") and (roles.get("transaction") or roles.get("user")))):
        issues.append({
            "question": "Which column identifies the basket/transaction and which holds the item? (column_roles.transaction / column_roles.item)",
            "reason": "Association mining needs baskets: a transaction id + item column, or a column of delimited item lists.",
            "suggested_problem_type": None,
            "missing_role": "transaction",
        })
    if problem_type in {"clustering", "anomaly_detection", "dimensionality_reduction"}:
        usable = [n for n, i in columns.items() if not i.id_like and i.kind in {"numeric", "categorical", "boolean"}]
        if not usable:
            issues.append({
                "question": "No usable feature columns were found. Which columns should be analysed?",
                "reason": f"{family.label} needs numeric or categorical feature columns.",
                "suggested_problem_type": None,
            })
    return issues