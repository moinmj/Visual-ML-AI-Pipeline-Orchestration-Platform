import pytest
import pandas as pd
import numpy as np

from backend.app.profiling.profiler import DataProfiler


def test_profiler_basic_stats():
    df = pd.DataFrame({
        "age": [20, 30, 40, np.nan],
        "category": ["A", "B", "A", "B"],
        "is_active": [True, False, True, True]
    })

    profile = DataProfiler.profile_dataframe(df)

    assert profile["row_count"] == 4
    assert profile["column_count"] == 3
    assert profile["total_missing_cells"] == 1
    assert profile["columns"]["age"]["inferred_type"] == "numeric"
    assert profile["columns"]["age"]["null_count"] == 1
    assert profile["columns"]["category"]["inferred_type"] == "categorical"
    assert profile["columns"]["is_active"]["inferred_type"] == "boolean"
    assert 0 <= profile["quality_score"] <= 100


def test_profiler_empty_dataframe():
    df = pd.DataFrame()
    profile = DataProfiler.profile_dataframe(df)
    assert profile["row_count"] == 0
    assert profile["quality_score"] == 100.0


def test_profile_single_date_column_dataframe():
    df = pd.DataFrame({"Date": ["2020-01-01", "2020-01-02", "2020-01-03"]})
    prof = DataProfiler.profile_dataframe(df)
    assert prof["row_count"] == 3
    assert prof["column_count"] == 1
    assert prof["inferred_target_column"] == "Date"
    assert prof["columns"]["Date"]["inferred_type"] == "datetime"


def test_profile_all_temporal_and_numeric_column_names():
    df_temporal = pd.DataFrame({"OrderDate": ["2020-01-01", "2020-01-02"], "Year": [2020, 2021]})
    prof_t = DataProfiler.profile_dataframe(df_temporal)
    assert prof_t["inferred_target_column"] == "Year"

    df_num_header = pd.DataFrame({0: ["a", "b"], 1: [10, 20]})
    prof_n = DataProfiler.profile_dataframe(df_num_header)
    assert prof_n["column_count"] == 2
    assert prof_n["inferred_target_column"] in (0, 1)

    df_no_cols = pd.DataFrame(index=[0, 1])
    prof_empty_cols = DataProfiler.profile_dataframe(df_no_cols)
    assert prof_empty_cols["inferred_target_column"] is None
