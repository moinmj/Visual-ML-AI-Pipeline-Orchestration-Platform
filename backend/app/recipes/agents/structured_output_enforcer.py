"""
Structured-Output Enforcer Recipe.
Group: Agents & LLM Orchestration
Sub-group: Prompt & Memory Management
Category: agents

Enforces, parses, validates, and auto-repairs raw LLM generation into strict
tabular JSON structures, unpacking top-level keys into tabular feature columns.
"""
import ast
import re
import json
import logging
from typing import Dict, Any, List, Optional, Union
import pandas as pd
import numpy as np

from backend.app.recipes.base.recipe import BaseRecipe, RecipePort
from backend.app.core.exceptions import ValidationException

logger = logging.getLogger(__name__)


JSON_TYPES = ("string", "number", "integer", "boolean", "array", "object")


def normalize_schema(raw: Any) -> Dict[str, Any]:
    """The Target JSON Schema in the form execute() uses: {"properties": {...}, "required": [...]}.

    Accepts, besides a full schema:
      * JSON text of a schema (some editors save the field as a string);
      * a flat key list from a key/value editor, e.g. {"competitor": "string", "score": "number"}
        or {"competitor": ""}: every key becomes a required property (type "string" unless the
        value names a JSON type).
    A value saved as "[object Object]" (a UI that stringified a nested object) is reported
    instead of being silently treated as "no schema".
    """
    if raw is None or raw == "" or raw == {}:
        return {}
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except Exception:
            raise ValidationException(
                "Target JSON Schema is not valid JSON. Enter a schema like "
                '{"properties": {"competitor": {"type": "string"}}, "required": ["competitor"]} '
                "or a key list (competitor = string)."
            )
    if not isinstance(raw, dict):
        raise ValidationException("Target JSON Schema must be an object (a schema or a key list).")
    if "properties" in raw or "required" in raw:
        props, req = raw.get("properties") or {}, raw.get("required") or []
        if isinstance(props, str):
            try:
                props = json.loads(props)
            except Exception:
                raise ValidationException(
                    f"Target JSON Schema 'properties' was saved as text ({props[:40]!r}), not an object. "
                    "Re-enter the keys, e.g. as a key list: competitor = string."
                )
        if isinstance(req, str):
            req = [r.strip() for r in req.split(",") if r.strip()]
        return {"properties": props if isinstance(props, dict) else {}, "required": list(req)}
    props: Dict[str, Any] = {}
    for key, val in raw.items():
        name = str(key).strip()
        if not name:
            continue
        if isinstance(val, dict):
            props[name] = val
            continue
        text = str(val or "").strip()
        if text == "[object Object]":
            raise ValidationException(
                f"Target JSON Schema key '{name}' was saved as '[object Object]' by the editor. "
                f"Re-enter it as a key list: {name} = string."
            )
        props[name] = {"type": text.lower() if text.lower() in JSON_TYPES else "string"}
    return {"properties": props, "required": list(props)}


# Answer columns written by the agent recipes, most specific first. Used only when the node's
# source column is left empty; a configured column that is missing is always an error.
KNOWN_LLM_OUTPUT_COLUMNS = (
    "llm_output", "synthesized_response", "final_synthesis", "agent_answer", "research_summary",
    "document_answer", "visual_analysis", "response", "answer", "completion",
)
# Reasoning traces written next to the answer (llm_agent's thought_process starts with
# "[Live LLM (provider/model)]: " and may hold tool output). Never the column to parse: when one is
# set and an answer column is present, the answer column is read instead.
TRACE_COLUMNS = ("thought_process", "agent_trajectory", "trajectory")
# A tag line such as "[Live LLM (gemini/gemini-2.5-flash)]: " in front of the reply.
_LEADING_TAG_RE = re.compile(r"(?:^|\n)\[[^\[\]\n]{1,200}\]:[ \t]*")
# A note line after the reply, such as "[Reply was cut off at max tokens; continued 1x]".
_TRAILING_NOTE_RE = re.compile(r"(?:\n\[[^\[\]\n]{1,200}\][ \t]*)+$")


class StructuredOutputEnforcerRecipe(BaseRecipe):
    recipe_id = "structured_output_enforcer"
    name = "Structured-Output Enforcer"
    version = "1.0.0"
    category = "agents"
    group = "Agents & LLM Orchestration"
    subgroup = "Prompt & Memory Management"
    description = "Enforces, validates, auto-repairs, and unpacks raw LLM generation into strict tabular JSON schemas and typed feature columns."
    input_types = ["dataframe"]
    output_types = ["dataframe"]

    inputs = [
        RecipePort(
            id="input",
            label="Input Table",
            type="dataframe",
            required=True,
            max_connections=1,
            description="Dataset containing raw LLM generated text or completion strings"
        )
    ]

    outputs = [
        RecipePort(
            id="dataframe",
            label="Structured Table",
            type="dataframe",
            description="Dataset augmented with validated, parsed, and unpacked JSON schema feature columns"
        )
    ]

    def get_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "source_column": {
                    "type": "string",
                    "title": "Raw LLM Output Column",
                    "input_type": "column_select",
                    "default": "",
                    "description": "Column containing the raw text response or JSON completion generated by an LLM. Empty: the answer column of the upstream agent (llm_output, synthesized_response, agent_answer, research_summary, ...). A column that is set but missing fails the node."
                },
                "expected_schema": {
                    "type": "object",
                    "title": "Target JSON Schema / Keys",
                    "input_type": "json_editor",
                    "default": {},
                    "description": "Target JSON Schema specifying properties, default values, and required fields to extract and validate. Either a full schema {\"properties\": {...}, \"required\": [...]} or a simple key list such as competitor = string (every key listed is required). Empty: no key check, only JSON validity."
                },
                "extraction_mode": {
                    "type": "string",
                    "title": "Unpacking Mode",
                    "input_type": "dropdown",
                    "enum": ["unpack_columns", "clean_json_string", "keep_both"],
                    "default": "keep_both",
                    "description": "'unpack_columns' expands JSON keys into separate tabular columns; 'clean_json_string' produces a normalized JSON string column; 'keep_both' outputs both."
                },
                "auto_repair": {
                    "type": "boolean",
                    "title": "Enable Automatic JSON Repair",
                    "input_type": "checkbox",
                    "default": True,
                    "description": "Automatically strips markdown code fences (```json ... ```), fixes trailing commas, corrects single quotes, and balances truncated braces."
                },
                "handle_malformed": {
                    "type": "string",
                    "title": "Malformed Response Policy",
                    "input_type": "dropdown",
                    "enum": ["fallback_defaults", "regex_extraction", "raise_error"],
                    "default": "regex_extraction",
                    "description": "How to handle non-JSON or corrupted responses: 'fallback_defaults' fills schema defaults; 'regex_extraction' attempts key-value regex recovery before fallback; 'raise_error' halts execution."
                },
                "fail_on_schema_invalid": {
                    "type": "boolean",
                    "title": "Fail When Schema Not Met",
                    "input_type": "checkbox",
                    "default": False,
                    "description": "Fail the node (and stop the steps after it, e.g. an email) when any row is not valid JSON matching the schema. Use with Malformed Response Policy = 'raise_error' to also stop on text that is not JSON at all."
                },
                "audit_columns": {
                    "type": "boolean",
                    "title": "Include Audit & Diagnostics Columns",
                    "input_type": "checkbox",
                    "default": True,
                    "description": "Appends 'is_valid_json', 'schema_valid', and 'parsing_error' diagnostic columns to the output table."
                }
            },
            "required": []
        }

    def _strip_markdown_blocks(self, text: str) -> str:
        """Strips markdown code fences (```json ... ``` or ``` ... ```)."""
        if not text:
            return ""
        t = text.strip()
        # Regex to strip ```json ... ``` or ``` ... ```
        m = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", t, re.IGNORECASE)
        if m:
            return m.group(1).strip()
        # Drop "[tag]: " prefixes (the reply follows the last one) and "[note]" lines after it, so the
        # tag's "[" is not taken for the start of a JSON array.
        tags = list(_LEADING_TAG_RE.finditer(t))
        if tags and re.search(r"[\{\[]", t[tags[-1].end():]):
            t = t[tags[-1].end():].strip()
        t = _TRAILING_NOTE_RE.sub("", t).strip()
        # Find first { or [ and last } or ]. When both exist, the slice that parses into an object
        # (or a list of objects) wins: "See [1]: {...}" is the object, "[{...}]" is the list.
        first_brace = t.find("{")
        first_bracket = t.find("[")
        if first_brace != -1 and first_bracket != -1:
            obj = self._slice(t, "{", "}")
            arr = self._slice(t, "[", "]")
            for cand in sorted(filter(None, (obj, arr)), key=lambda c: t.find(c)):
                if self._is_object_json(cand):
                    return cand
        start_idx = -1
        if first_brace != -1 and (first_bracket == -1 or first_brace < first_bracket):
            start_idx = first_brace
            end_idx = t.rfind("}")
            if end_idx != -1 and end_idx >= start_idx:
                return t[start_idx : end_idx + 1].strip()
        elif first_bracket != -1:
            start_idx = first_bracket
            end_idx = t.rfind("]")
            if end_idx != -1 and end_idx >= start_idx:
                return t[start_idx : end_idx + 1].strip()
        return t

    @staticmethod
    def _slice(t: str, open_ch: str, close_ch: str) -> str:
        start, end = t.find(open_ch), t.rfind(close_ch)
        return t[start:end + 1].strip() if start != -1 and end >= start else ""

    @staticmethod
    def _is_object_json(text: str) -> bool:
        """True when text parses (JSON, or a Python literal) into an object or a list of objects."""
        for loader in (json.loads, ast.literal_eval):
            try:
                v = loader(text)
            except Exception:
                continue
            if isinstance(v, dict) or (isinstance(v, list) and v and isinstance(v[0], dict)):
                return True
        return False

    def _column_parses(self, series: "pd.Series", auto_repair: bool) -> bool:
        """True when the column's first non-empty value parses into a JSON object."""
        vals = [str(v) for v in series.tolist() if v is not None and str(v).strip() and str(v) != "nan"]
        if not vals:
            return False
        text = self._strip_markdown_blocks(vals[0])
        attempts = [text]
        if auto_repair:
            try:
                attempts.append(self._repair_json_string(text))
            except Exception:
                pass
        for cand in attempts:
            for loader in (json.loads, ast.literal_eval):
                try:
                    if isinstance(loader(cand), dict):
                        return True
                except Exception:
                    continue
        return False

    def _repair_json_string(self, text: str) -> str:
        """Applies heuristic repairs for common LLM JSON syntax errors."""
        cleaned = self._strip_markdown_blocks(text)
        if not cleaned:
            return "{}"

        # Replace python literals
        cleaned = re.sub(r"\bTrue\b", "true", cleaned)
        cleaned = re.sub(r"\bFalse\b", "false", cleaned)
        cleaned = re.sub(r"\bNone\b", "null", cleaned)

        # Replace single-quoted keys with double quotes: 'key': -> "key":
        cleaned = re.sub(r"'(?P<k>[a-zA-Z0-9_\-]+)'\s*:", r'"\g<k>":', cleaned)
        # Replace single-quoted string values: : 'val' -> : "val"
        cleaned = re.sub(r":\s*'(?P<v>[^'\n]*)'", r': "\g<v>"', cleaned)

        # Remove trailing commas before closing braces/brackets
        cleaned = re.sub(r",\s*([\}\]])", r"\1", cleaned)

        # Balance missing closing braces
        open_braces = cleaned.count("{") - cleaned.count("}")
        if open_braces > 0:
            cleaned += "}" * open_braces
        open_brackets = cleaned.count("[") - cleaned.count("]")
        if open_brackets > 0:
            cleaned += "]" * open_brackets

        return cleaned

    def _coerce_types(self, parsed: Dict[str, Any], properties: Dict[str, Any]) -> Dict[str, Any]:
        """Fit parsed values to the declared types: a list or object where the schema says string
        becomes readable text ("a; b" / JSON) instead of failing downstream nodes."""
        out = dict(parsed)
        for p_name, p_spec in properties.items():
            val = out.get(p_name)
            if val is None or not isinstance(p_spec, dict):
                continue
            if p_spec.get("type", "string") == "string":
                if isinstance(val, list):
                    out[p_name] = "; ".join(
                        json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else str(v) for v in val
                    )
                elif isinstance(val, dict):
                    out[p_name] = json.dumps(val, ensure_ascii=False)
        return out

    def _regex_fallback_extract(self, text: str, properties: Dict[str, Any]) -> Dict[str, Any]:
        """Recovers field values using targeted regex patterns when JSON parsing fails."""
        recovered = {}
        for prop, prop_spec in properties.items():
            expected_type = prop_spec.get("type", "string")
            # First try quoted value: prop: "value" or 'value'
            quoted_match = re.search(rf'["\']?{re.escape(prop)}["\']?\s*[:=]\s*["\']([^"\']+)["\']', text, re.IGNORECASE)
            if quoted_match:
                raw_val = quoted_match.group(1).strip()
            else:
                # Unquoted: match word or number token until comma, space, or newline
                unquoted_match = re.search(rf'["\']?{re.escape(prop)}["\']?\s*[:=]\s*([a-zA-Z0-9_\-\.\$]+)', text, re.IGNORECASE)
                raw_val = unquoted_match.group(1).strip() if unquoted_match else ""

            if raw_val:
                if expected_type in ["number", "integer"]:
                    try:
                        recovered[prop] = float(raw_val) if expected_type == "number" else int(raw_val)
                    except ValueError:
                        recovered[prop] = prop_spec.get("default", None)
                elif expected_type == "boolean":
                    recovered[prop] = raw_val.lower() in ["true", "1", "yes"]
                else:
                    recovered[prop] = raw_val
            else:
                recovered[prop] = prop_spec.get("default", None)
        return recovered

    def execute(self, inputs: Dict[str, Any], config: Dict[str, Any], context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        df = inputs.get("dataframe") if "dataframe" in inputs else inputs.get("input")
        if df is None:
            df = inputs.get("df")
        if df is None:
            raise ValidationException("StructuredOutputEnforcer requires a valid tabular dataset on 'input'.")

        configured_col = str(config.get("source_column") or "").strip()
        source_col = configured_col or "llm_output"
        expected_schema = normalize_schema(config.get("expected_schema"))
        extraction_mode = config.get("extraction_mode", "keep_both")
        auto_repair = config.get("auto_repair", True)
        handle_malformed = config.get("handle_malformed", "regex_extraction")
        audit_cols = config.get("audit_columns", True)

        # Extract schema properties and required fields
        properties = expected_schema.get("properties", {})
        required_fields = expected_schema.get("required", [])

        # Validate source column. No silent fallback: parsing some other text column (e.g. the
        # goal) "succeeds" with all-default values and hides the misconfiguration.
        if source_col not in df.columns and not configured_col:
            # Not set on the node: take the answer column of a known upstream agent (never an
            # arbitrary text column such as the goal).
            known = [c for c in KNOWN_LLM_OUTPUT_COLUMNS if c in df.columns]
            # Prefer a column whose text really parses as a JSON object: a hub's
            # synthesized_response can be a routing instruction ("Please fetch ...") or broken
            # JSON while agent_answer holds a valid briefing. Then any column with a "{",
            # then the first known column (which will report the parse error).
            parses = [c for c in known if self._column_parses(df[c], auto_repair)]
            with_json = [c for c in known if df[c].astype(str).str.contains(r"[\{\[]", regex=True).any()]
            if parses or with_json or known:
                source_col = (parses or with_json or known)[0]
                logger.info(f"Source column not set. Using upstream agent output column '{source_col}'.")
        if source_col not in df.columns:
            raise ValidationException(
                f"Source column '{source_col}' not found in input table. Set 'Raw LLM Output Column' to one of: "
                f"{', '.join(str(c) for c in df.columns)}."
            )
        source_note = ""
        if source_col in TRACE_COLUMNS:
            answer = next((c for c in KNOWN_LLM_OUTPUT_COLUMNS if c in df.columns), None)
            if answer:
                source_note = (f"'{source_col}' is the agent's reasoning trace, not its reply; "
                               f"read '{answer}' instead. Set 'Raw LLM Output Column' to '{answer}' or leave it empty.")
                logger.warning(f"StructuredOutputEnforcer: {source_note}")
                source_col = answer
        has_schema = bool(properties or required_fields)

        result_df = df.copy()

        # Handle empty dataframe edge case
        if len(result_df) == 0:
            if extraction_mode in ["unpack_columns", "keep_both"]:
                for prop in properties.keys():
                    result_df[prop] = pd.Series(dtype=object)
            if extraction_mode in ["clean_json_string", "keep_both"]:
                result_df["clean_json"] = pd.Series(dtype=object)
            if audit_cols:
                result_df["is_valid_json"] = pd.Series(dtype=bool)
                result_df["schema_valid"] = pd.Series(dtype=bool)
                result_df["parsing_error"] = pd.Series(dtype=object)
            return {"dataframe": result_df}

        parsed_records = []
        clean_json_strings = []
        is_valid_list = []
        schema_valid_list = []
        error_list = []

        for idx, row in result_df.iterrows():
            raw_text = str(row[source_col]) if pd.notna(row[source_col]) else ""
            parsed_dict = None
            is_valid = False
            schema_valid = False
            err_msg = ""

            candidate_text = self._repair_json_string(raw_text) if auto_repair else raw_text.strip()

            try:
                try:
                    parsed_val = json.loads(candidate_text)
                except Exception as json_ex:
                    # Python-style dicts (single quotes, apostrophes inside values, True/None)
                    # that the regex repairs cannot fix.
                    try:
                        parsed_val = ast.literal_eval(self._strip_markdown_blocks(raw_text))
                    except Exception:
                        raise json_ex
                if isinstance(parsed_val, dict):
                    parsed_dict = parsed_val
                    is_valid = True
                elif isinstance(parsed_val, list) and len(parsed_val) > 0 and isinstance(parsed_val[0], dict):
                    parsed_dict = parsed_val[0]
                    is_valid = True
                else:
                    err_msg = "Root JSON is not an object or object list"
            except Exception as ex:
                err_msg = f"JSONDecodeError: {str(ex)}"

            # Malformed recovery
            if not is_valid:
                if handle_malformed == "raise_error":
                    start = re.sub(r"\s+", " ", raw_text.strip())[:80]
                    raise ValidationException(
                        f"Failed to parse LLM structured output on row {idx} of column '{source_col}' "
                        f"(text starts: {start!r}): {err_msg}. The column must hold a JSON object; "
                        f"set 'Malformed Response Policy' to 'regex_extraction' to recover fields instead of stopping.")
                elif handle_malformed == "regex_extraction":
                    parsed_dict = self._regex_fallback_extract(raw_text, properties)
                else:  # fallback_defaults
                    parsed_dict = {k: v.get("default", None) for k, v in properties.items()}

            # Validate schema compliance. Values recovered by regex or filled from defaults never
            # count as schema-valid: only output that actually parsed can comply. With no schema
            # configured there is nothing to check, so schema_valid is None.
            if parsed_dict is not None:
                parsed_dict = self._coerce_types(parsed_dict, properties)
                missing_reqs = [rf for rf in required_fields if rf not in parsed_dict or parsed_dict[rf] is None]
                if not has_schema:
                    schema_valid = None
                elif is_valid and not missing_reqs:
                    schema_valid = True
                else:
                    schema_valid = False
                    if missing_reqs and not err_msg:
                        err_msg = f"Missing required fields: {', '.join(missing_reqs)}"

                # Fill default values for missing property keys
                for p_name, p_spec in properties.items():
                    if p_name not in parsed_dict or parsed_dict[p_name] is None:
                        parsed_dict[p_name] = p_spec.get("default", None)
            else:
                parsed_dict = {k: v.get("default", None) for k, v in properties.items()}
                schema_valid = False if has_schema else None

            clean_json_strings.append(json.dumps(parsed_dict))
            parsed_records.append(parsed_dict)
            is_valid_list.append(is_valid)
            schema_valid_list.append(schema_valid)
            error_list.append(err_msg if err_msg else "")

        # Augment dataframe based on extraction mode
        if extraction_mode in ["unpack_columns", "keep_both"]:
            # If properties were provided, unpack those explicitly; otherwise unpack all discovered keys
            keys_to_unpack = list(properties.keys()) if properties else sorted({k for d in parsed_records for k in d.keys()})
            for k in keys_to_unpack:
                result_df[k] = [d.get(k, None) for d in parsed_records]

        if extraction_mode in ["clean_json_string", "keep_both"]:
            result_df["clean_json"] = clean_json_strings

        if audit_cols:
            result_df["is_valid_json"] = is_valid_list
            result_df["schema_valid"] = schema_valid_list
            result_df["parsing_error"] = error_list

        valid_count = sum(is_valid_list)
        schema_valid_count = sum(1 for v in schema_valid_list if v is True)

        if config.get("fail_on_schema_invalid") and len(df) > 0:
            bad = [i for i, (ok, sv) in enumerate(zip(is_valid_list, schema_valid_list))
                   if not ok or sv is False]
            if bad:
                first = bad[0]
                raise ValidationException(
                    f"Structured Output Enforcer: {len(bad)} of {len(df)} row(s) from '{source_col}' are not valid JSON "
                    f"matching the schema (first: row {first + 1}: {error_list[first] or 'schema not met'})."
                )

        return {
            "dataframe": result_df,
            "metrics": {
                "total_rows_processed": len(result_df),
                "valid_json_count": valid_count,
                "valid_json_pct": round(valid_count / len(result_df) * 100, 2),
                "schema_compliant_count": schema_valid_count,
                "schema_compliant_pct": round(schema_valid_count / len(result_df) * 100, 2),
                "auto_repair_enabled": auto_repair,
                "source_column_used": source_col,
                **({"source_column_note": source_note} if source_note else {}),
            }
        }

    def infer_output_schema(self, input_schemas: Dict[str, Any], config: Dict[str, Any]) -> Dict[str, Any]:
        schema = dict(input_schemas.get("input", {}))
        try:
            expected_schema = normalize_schema(config.get("expected_schema"))
        except ValidationException:
            expected_schema = {}
        properties = expected_schema.get("properties", {})
        extraction_mode = config.get("extraction_mode", "keep_both")
        audit_cols = config.get("audit_columns", True)

        if extraction_mode in ["unpack_columns", "keep_both"]:
            for prop, p_spec in properties.items():
                p_type = p_spec.get("type", "string")
                schema[prop] = p_type

        if extraction_mode in ["clean_json_string", "keep_both"]:
            schema["clean_json"] = "string"

        if audit_cols:
            schema["is_valid_json"] = "boolean"
            schema["schema_valid"] = "boolean"
            schema["parsing_error"] = "string"

        return schema
