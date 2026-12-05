import base64
import json
from unittest.mock import MagicMock, patch

import pandas as pd

from backend.app.recipes import recipe_registry
from backend.app.recipes.integrations.dataforseo_connector import DataForSEOConnectorRecipe


def _dfs_resp(task_result: dict, status_code: int = 200, api_status: int = 20000, cost: float = 0.002):
    r = MagicMock()
    r.status_code = status_code
    r.text = json.dumps({"status_code": api_status, "cost": cost, "tasks": [{"status_code": api_status, "result": [task_result]}]})
    r.content = r.text.encode("utf-8")
    r.json.return_value = json.loads(r.text)
    return r


def test_dataforseo_registered_in_registry():
    recipe = recipe_registry.get("dataforseo_connector")
    assert recipe is not None
    assert recipe.recipe_id == "dataforseo_connector"


def test_dataforseo_missing_credentials_returns_no_credentials(monkeypatch):
    monkeypatch.delenv("DATAFORSEO_LOGIN", raising=False)
    monkeypatch.delenv("DATAFORSEO_PASSWORD", raising=False)
    monkeypatch.delenv("DATAFORSEO_AUTH", raising=False)
    res = DataForSEOConnectorRecipe().execute(
        {"input": pd.DataFrame([{"query": "best digital work instructions software"}])},
        {},
    )
    df = res["output"]
    assert df["fetch_status"].iloc[0] == "no_credentials"
    assert df["cost_usd"].iloc[0] == 0.0


def test_dataforseo_google_serp_aggregate_and_excluded_domains():
    task_res = {
        "items": [
            {"type": "organic", "rank_group": 1, "domain": "www.youtube.com", "url": "https://www.youtube.com/watch?v=1", "title": "YT Video", "description": "video"},
            {"type": "organic", "rank_group": 2, "domain": "www.reddit.com", "url": "https://www.reddit.com/r/mfg/1", "title": "Reddit", "description": "thread"},
            {"type": "organic", "rank_group": 3, "domain": "blog.example.com", "url": "https://blog.example.com/top-10-tools", "title": "Top 10 Tools", "description": "Listicle of tools"},
        ]
    }
    with patch("httpx.post", return_value=_dfs_resp(task_res)) as post:
        res = DataForSEOConnectorRecipe().execute(
            {"input": pd.DataFrame([{"query": "top digital work instructions tools"}])},
            {
                "operation": "google_serp_organic",
                "api_login": "user@example.com",
                "api_password": "secret",
                "excluded_domains": "youtube.com, reddit.com",
                "output_mode": "aggregate_per_row",
            },
        )
    expected_auth = "Basic " + base64.b64encode(b"user@example.com:secret").decode("ascii")
    assert post.call_args.kwargs["headers"]["Authorization"] == expected_auth
    df = res["output"]
    assert df["fetch_status"].iloc[0] == "200_OK"
    assert int(df["result_count"].iloc[0]) == 1
    visited = [s["url"] for s in json.loads(df["sources_visited"].iloc[0])]
    assert visited == ["https://blog.example.com/top-10-tools"]


def test_dataforseo_google_serp_expand_rows():
    task_res = {
        "items": [
            {"type": "organic", "rank_group": 1, "domain": "a.com", "url": "https://a.com/list1", "title": "List 1", "description": "Desc 1"},
            {"type": "organic", "rank_group": 2, "domain": "b.com", "url": "https://b.com/list2", "title": "List 2", "description": "Desc 2"},
        ]
    }
    with patch("httpx.post", return_value=_dfs_resp(task_res)):
        res = DataForSEOConnectorRecipe().execute(
            {"input": pd.DataFrame([{"angle": "mes", "query": "best mes software"}])},
            {
                "operation": "google_serp_organic",
                "api_login": "u",
                "api_password": "p",
                "output_mode": "expand_rows",
            },
        )
    df = res["output"]
    assert len(df) == 2
    assert list(df["domain"]) == ["a.com", "b.com"]
    assert list(df["angle"]) == ["mes", "mes"]


def test_dataforseo_backlinks_summary():
    task_res = {
        "target": "example.com",
        "rank": 540,
        "backlinks": 12000,
        "referring_domains": 430,
        "referring_ips": 390,
        "broken_backlinks": 5,
        "backlinks_spam_score": 3,
    }
    with patch("httpx.post", return_value=_dfs_resp(task_res)):
        res = DataForSEOConnectorRecipe().execute(
            {"input": pd.DataFrame([{"domain": "https://example.com/blog"}])},
            {"operation": "backlinks_summary", "api_login": "u", "api_password": "p"},
        )
    df = res["output"]
    assert df["target"].iloc[0] == "example.com"
    assert int(df["domain_rank"].iloc[0]) == 540
    assert int(df["referring_domains"].iloc[0]) == 430


def test_dataforseo_keywords_search_volume():
    task_res = {"keyword": "digital work instructions", "search_volume": 1900, "competition": "MEDIUM", "cpc": 8.45}
    with patch("httpx.post", return_value=_dfs_resp(task_res)):
        res = DataForSEOConnectorRecipe().execute(
            {"input": pd.DataFrame([{"keyword": "digital work instructions"}])},
            {"operation": "keywords_search_volume", "api_login": "u", "api_password": "p"},
        )
    df = res["output"]
    assert int(df["search_volume"].iloc[0]) == 1900
    assert float(df["cpc"].iloc[0]) == 8.45
