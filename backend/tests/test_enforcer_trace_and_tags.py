"""Structured-Output Enforcer: a "[Live LLM (provider/model)]: " tag or other square brackets in front
of the JSON are not parsed as the JSON; the agent's reasoning trace (thought_process) is never the
column read; errors say which column and what the text started with. The builder never sets the
trace column as the source."""
import pandas as pd
import pytest

from backend.app.core.exceptions import ValidationException
from backend.app.recipes.agents.structured_output_enforcer import StructuredOutputEnforcerRecipe, TRACE_COLUMNS

SCHEMA = {"type": "object", "properties": {"lead_score": {"type": "integer"}, "tier": {"type": "string"}},
          "required": ["lead_score", "tier"]}
TAGGED = '[Live LLM (gemini/gemini-2.5-flash)]: {"lead_score": 80, "tier": "hot"}'


def _run(df, **cfg):
    config = {"expected_schema": SCHEMA, "handle_malformed": "raise_error", **cfg}
    return StructuredOutputEnforcerRecipe().execute({"dataframe": df}, config)


def test_the_reported_error_tagged_reply_now_parses():
    out = _run(pd.DataFrame({"reply": [TAGGED]}), source_column="reply")
    df = out["dataframe"]
    assert df.loc[0, "lead_score"] == 80 and df.loc[0, "tier"] == "hot" and bool(df.loc[0, "schema_valid"])


@pytest.mark.parametrize("text,expected", [
    (TAGGED, {"lead_score": 80, "tier": "hot"}),
    ('Action 1: lookup({"q": 1})\nObservation 1: done\n[Live LLM (groq/llama)]: {"lead_score": 5, "tier": "cold"}\n'
     '[Reply was cut off at max tokens; continued 1x]', {"lead_score": 5, "tier": "cold"}),
    ('See [1] for the source: {"lead_score": 7, "tier": "warm"}', {"lead_score": 7, "tier": "warm"}),
    ('[{"lead_score": 1, "tier": "a"}, {"lead_score": 2, "tier": "b"}]', {"lead_score": 1, "tier": "a"}),
    ('{"lead_score": 3, "tier": "x", "tags": ["a", "b"]}', {"lead_score": 3, "tier": "x"}),
    ('```json\n{"lead_score": 4, "tier": "y"}\n```', {"lead_score": 4, "tier": "y"}),
    ("[Live LLM (g/m)]: {'lead_score': 9, 'tier': \"it's\"}", {"lead_score": 9, "tier": "it's"}),
    ('[Live LLM (g/m)]: {"lead_score": 6, "tier": "z"', {"lead_score": 6, "tier": "z"}),      # cut off: braces balanced
    ('[Live LLM (g/m)]: {"lead_score": 8, "tier": "q"\n[Reply was cut off at max tokens; continued 2x, still incomplete]',
     {"lead_score": 8, "tier": "q"}),
    ('[Tool lookup]: {"query": "acme"}\n[Live LLM (g/m)]: {"lead_score": 2, "tier": "k"}', {"lead_score": 2, "tier": "k"}),
    ('{"lead_score": 3, "tier": "x", "items": [{"x": 1}]}', {"lead_score": 3, "tier": "x"}),        # outer object wins
])
def test_json_after_tags_and_brackets_is_found(text, expected):
    df = _run(pd.DataFrame({"reply": [text]}), source_column="reply")["dataframe"]
    assert {k: df.loc[0, k] for k in expected} == expected and bool(df.loc[0, "is_valid_json"])


def test_text_without_json_still_fails_and_says_where_and_what():
    with pytest.raises(ValidationException) as e:
        _run(pd.DataFrame({"reply": ["[LLM unavailable] I could not answer this one."]}), source_column="reply")
    msg = str(e.value)
    assert "row 0 of column 'reply'" in msg and "'[LLM unavailable] I could not answer" in msg
    assert "regex_extraction" in msg and "Expecting value" in msg
    long = "x" * 500
    with pytest.raises(ValidationException) as e:
        _run(pd.DataFrame({"reply": [long]}), source_column="reply")
    assert "x" * 81 not in str(e.value)                                   # only the start is shown


def test_trace_column_is_redirected_to_the_answer_column():
    df = pd.DataFrame({"agent_answer": ['{"lead_score": 70, "tier": "warm"}'],
                       "thought_process": ['Action 1: lookup({"x": 1})\n[Live LLM (g/m)]: not json']})
    out = _run(df, source_column="thought_process")
    assert out["dataframe"].loc[0, "lead_score"] == 70
    assert out["metrics"]["source_column_used"] == "agent_answer"
    assert "reasoning trace" in out["metrics"]["source_column_note"]
    # no answer column present: the trace is read (and its tag handled)
    out = _run(pd.DataFrame({"thought_process": [TAGGED]}), source_column="thought_process")
    assert out["metrics"]["source_column_used"] == "thought_process" and "source_column_note" not in out["metrics"]
    assert out["dataframe"].loc[0, "tier"] == "hot"
    # an ordinary column is never redirected
    out = _run(pd.DataFrame({"reply": [TAGGED], "agent_answer": ["{}"]}), source_column="reply")
    assert out["metrics"]["source_column_used"] == "reply" and "source_column_note" not in out["metrics"]
    assert set(TRACE_COLUMNS) >= {"thought_process"}


def test_auto_detect_picks_the_answer_not_the_trace():
    df = pd.DataFrame({"thought_process": [TAGGED], "agent_answer": ['{"lead_score": 1, "tier": "a"}']})
    out = _run(df)
    assert out["metrics"]["source_column_used"] == "agent_answer"


def test_builder_never_sets_the_trace_column_as_source():
    from backend.app.recommendation.workflow_builder.checker import CheckResult, check_settings
    from backend.app.recommendation.workflow_builder import catalog
    meta = next(m for m in catalog.available_metas() if m.recipe_id == "structured_output_enforcer")
    props = (meta.parameters_schema or {}).get("properties") or {}
    r = CheckResult()
    cfg = check_settings("enf", "structured_output_enforcer", props, set(),
                         {"source_column": "thought_process", "handle_malformed": "raise_error"}, "", r)
    assert "source_column" not in cfg and cfg["handle_malformed"] == "raise_error"
    assert any("reasoning trace" in w for w in r.warnings) and not r.errors
    r = CheckResult()
    assert check_settings("enf", "structured_output_enforcer", props, set(), {"source_column": "agent_answer"}, "", r) \
        ["source_column"] == "agent_answer" and not r.warnings
    r = CheckResult()      # another recipe with a column called thought_process is left alone
    assert check_settings("x", "sort", {"source_column": {"type": "string"}}, set(),
                          {"source_column": "thought_process"}, "", r)["source_column"] == "thought_process"
