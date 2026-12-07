import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from backend.app.recipes.base.recipe import BaseRecipe
from backend.app.recipes.training.encoder_utils import find_date_column, extract_test_dates_from_column


class TrainTestSplitRecipe(BaseRecipe):
    recipe_id = "train_test_split"
    name = "Train / Test Splitter"
    version = "1.1.0"
    category = "splitting"
    description = "Splits a dataset into training and testing subsets. Supports random split for tabular data and chronological split for time-series data to prevent future data leakage."
    input_types = ["dataframe"]
    output_types = ["train_data", "test_data"]

    def get_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "target_column": {
                    "type": "string",
                    "title": "Target Variable (Y)",
                    "input_type": "column_select",
                    "description": "The column to predict."
                },
                "test_size": {
                    "type": "number",
                    "title": "Test Split Ratio",
                    "input_type": "slider",
                    "default": 0.2,
                    "minimum": 0.05,
                    "maximum": 0.5,
                    "description": 'Fraction of the dataset reserved for test evaluation (e.g. 0.2 for 20%).'
                },
                "random_state": {
                    "type": "integer",
                    "title": "Random Seed",
                    "input_type": "number",
                    "default": 42,
                    "description": 'Random seed used for reproducible shuffling and train/test partitioning.'
                },
                "stratify": {
                    "type": "boolean",
                    "title": "Stratified Split",
                    "input_type": "checkbox",
                    "default": False,
                    "description": "Preserve target class distribution in splits (classification only)."
                },
                "time_series_mode": {
                    "type": "boolean",
                    "title": "Time-Series Mode (Chronological Split)",
                    "input_type": "checkbox",
                    "default": False,
                    "description": (
                        "When enabled, sorts data by the time column and uses the chronologically latest "
                        "test_size fraction as the test set. Prevents data leakage from future observations "
                        "into the training set — required for any dataset with temporal features (year, date, period)."
                    )
                },
                "time_column": {
                    "type": "string",
                    "title": "Time / Date Column (for Time-Series Mode)",
                    "input_type": "column_select",
                    "description": (
                        "Column to sort by for chronological splitting. Auto-detected if not specified "
                        "(searches for 'year', 'date', 'time', 'period', 'timestamp' in column names)."
                    )
                }
            },
            "required": ["target_column"]
        }

    def validate_config(self, config: Dict[str, Any]) -> List[str]:
        errors = []
        target_col = config.get("target_column")
        if not target_col or not str(target_col).strip() or str(target_col).strip() in ["-- Select Column --", "(None)"]:
            errors.append("Target variable 'target_column' (Y) is required for Train / Test Split and cannot be empty.")
        return errors

    def execute(self, inputs: Dict[str, Any], config: Dict[str, Any], context: Optional[Any] = None) -> Dict[str, Any]:
        df: pd.DataFrame = inputs.get("dataframe")
        if df is None:
            raise ValueError("TrainTestSplit expects 'dataframe' in inputs.")

        target_col = config.get("target_column")
        target_col = str(target_col).strip() if target_col else ""
        if not target_col or target_col not in df.columns:
            matching = [c for c in df.columns if target_col and c.lower() == target_col.lower()]
            if matching:
                target_col = matching[0]
            else:
                candidates = [c for c in df.columns if any(k in c.lower() for k in ["sales", "weekly_sales", "price", "amount", "revenue", "demand", "target", "churn", "label", "class", "y"])]
                if candidates:
                    target_col = candidates[0]
                else:
                    num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if not any(d in c.lower() for d in ["year", "date", "month", "day", "week"])]
                    target_col = num_cols[-1] if num_cols else df.columns[-1]

        test_size        = float(config.get("test_size", 0.2))
        random_state     = int(config.get("random_state", 42))
        from backend.app.recipes.splitting.split_guard import check_split_rows
        check_split_rows(len(df), test_size)
        stratify_flag    = bool(config.get("stratify", False))
        ts_mode_cfg      = config.get("time_series_mode", False)
        ts_mode          = bool(ts_mode_cfg) and str(ts_mode_cfg).lower() not in ("false", "0")
        if stratify_flag:
            # Stratified split requires grouping and random sampling across classes; cannot be chronological
            ts_mode = False
        time_col_cfg     = config.get("time_column", "") or ""

        X = df.drop(columns=[target_col])
        y = df[target_col]

        # ─────────────────────────────────────────────────────────
        # TIME-SERIES CHRONOLOGICAL SPLIT (no random shuffle)
        # Only active if explicitly enabled by user via time_series_mode.
        # Sort the full dataframe by the time column, then take the
        # chronologically last `test_size` fraction as test.
        # ─────────────────────────────────────────────────────────
        if ts_mode:
            # Resolve time column
            time_col = None
            if time_col_cfg.strip() and time_col_cfg.strip() in df.columns:
                time_col = time_col_cfg.strip()
            else:
                # Find genuine date or year column using robust datetime validation
                time_col = find_date_column(X, exclude_cols=[target_col])
                if not time_col:
                    for c in X.columns:
                        if pd.api.types.is_datetime64_any_dtype(df[c]):
                            time_col = c
                            break

            if time_col and time_col in df.columns:
                # Try numeric sort (year integers) then datetime
                try:
                    sort_series = pd.to_numeric(df[time_col], errors="coerce")
                    if sort_series.isna().mean() > 0.5:
                        sort_series = pd.to_datetime(df[time_col], errors="coerce")
                    sort_order = sort_series.argsort()
                    df_sorted = df.iloc[sort_order.values].reset_index(drop=True)
                except Exception:
                    df_sorted = df.copy()
            else:
                df_sorted = df.copy()

            n_total  = len(df_sorted)
            n_test   = max(1, int(n_total * test_size))
            n_train  = n_total - n_test

            train_df = df_sorted.iloc[:n_train]
            test_df  = df_sorted.iloc[n_train:]

            X_train = train_df.drop(columns=[target_col])
            y_train = train_df[target_col]
            X_test  = test_df.drop(columns=[target_col])
            y_test  = test_df[target_col]

            # Encode target labels if needed
            target_classes  = None
            target_encoder  = None
            if not pd.api.types.is_numeric_dtype(y_train):
                le = LabelEncoder()
                le.fit(pd.concat([y_train, y_test]).astype(str))
                y_train = pd.Series(le.transform(y_train.astype(str)), index=y_train.index, name=target_col)
                y_test  = pd.Series(le.transform(y_test.astype(str)),  index=y_test.index,  name=target_col)
                target_classes = [str(c) for c in le.classes_]
                target_encoder = le
            elif pd.api.types.is_float_dtype(y_train) and y_train.nunique() <= 10:
                y_train = y_train.astype(int)
                y_test  = y_test.astype(int)

            res = {
                "dataframe":       df_sorted,
                "dataframe_train": train_df,
                "dataframe_test":  test_df,
                "X_train":         X_train,
                "X_test":          X_test,
                "y_train":         y_train,
                "y_test":          y_test,
                "feature_names":   list(X_train.columns),
                "target_column":   target_col,
                "split_mode":      "chronological",
                "is_temporal":     True,
                "time_column":     time_col or "auto"
            }
            if target_classes:
                res["target_classes"] = target_classes
                res["target_encoder"] = target_encoder

            # ── Thread date sidecar to evaluator ─────────────────────────────
            # extract_test_dates_from_column validates via _is_valid_calendar_datetime_series
            # which REJECTS integer columns (Date_year 2010..2025 < 1e8) → no 1970-01-01.
            _test_dates = None
            _date_col_used = None

            if time_col and time_col in test_df.columns:
                _test_dates = extract_test_dates_from_column(test_df[time_col].reset_index(drop=True))
                if _test_dates is not None:
                    _date_col_used = time_col

            if _test_dates is None:
                # time_col might be an integer sort column — re-scan for real date column
                _real_date_col = find_date_column(test_df, exclude_cols=[target_col])
                if _real_date_col:
                    _test_dates = extract_test_dates_from_column(test_df[_real_date_col].reset_index(drop=True))
                    if _test_dates is not None:
                        _date_col_used = _real_date_col

            if _test_dates is not None:
                res["test_dates"] = _test_dates
                res["date_column_name"] = _date_col_used

            return res


        # ─────────────────────────────────────────────────────────
        # STANDARD RANDOM SPLIT (non-temporal tabular data)
        # ─────────────────────────────────────────────────────────
        # If y is categorical / string or continuous float in classification, cast or encode
        target_classes = None
        target_encoder = None
        if not pd.api.types.is_numeric_dtype(y):
            le = LabelEncoder()
            y = pd.Series(le.fit_transform(y.astype(str)), index=y.index, name=target_col)
            target_classes = [str(c) for c in le.classes_]
            target_encoder = le
        elif pd.api.types.is_float_dtype(y) and y.nunique() <= 10:
            # Discrete float classes like 0.0, 1.0 -> cast to integer
            y = y.astype(int)

        strat = y if (stratify_flag and y.nunique() > 1 and y.value_counts().min() > 1) else None

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=strat
        )

        # ── Thread date sidecar for random split (non-temporal) ───────────────
        # Use find_date_column + extract_test_dates_from_column to safely extract
        # real date strings. Integer-only columns like Date_year will be rejected.
        res = {
            "dataframe":       df,
            "dataframe_train": df.loc[X_train.index],
            "dataframe_test":  df.loc[X_test.index],
            "X_train":         X_train,
            "X_test":          X_test,
            "y_train":         y_train,
            "y_test":          y_test,
            "feature_names":   list(X.columns),
            "target_column":   target_col,
            "split_mode":      "stratified" if strat is not None else "random",
            "is_temporal":     False
        }
        if target_classes:
            res["target_classes"] = target_classes
            res["target_encoder"] = target_encoder

        _real_date_col = find_date_column(X, exclude_cols=[])
        if _real_date_col and _real_date_col in X_test.columns:
            _test_dates = extract_test_dates_from_column(X_test[_real_date_col].reset_index(drop=True))
            if _test_dates is not None:
                res["test_dates"] = _test_dates
                res["date_column_name"] = _real_date_col

        return res
