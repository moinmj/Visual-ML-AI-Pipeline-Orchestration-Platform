"""
Deterministic checks on a planned pipeline, with the fixes that are always safe.

Errors (strings written for the LLM) go back to the planner for repair. Safe fixes are applied
here and reported as warnings: unknown setting keys dropped, numbers/booleans coerced, invented
credentials or contact details blanked and moved to needs_setup, required_agents filled on hubs.
"""
import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple

from backend.app.recipes.base.registry import recipe_registry
from backend.app.recommendation.workflow_builder.context import _SECRET_KEY_RE
from backend.app.recommendation.workflow_builder.planner import HUB_RECIPES

_CONTACT_KEY_RE = re.compile(
    r"(^to$|to_email|email_to|recipient|^cc$|^bcc$|from_email|sender|phone|chat_id|channel(_id)?$|"
    r"webhook_url|bot_token|smtp_user|smtp_host|username)", re.IGNORECASE)
_COLUMN_KEY_RE = re.compile(
    r"(^|_)(column|columns|col|cols)$|^(target_column|date_column|time_column|group_by|id_column|label_column|"
    r"text_column|feature_columns|left_on|right_on|on|key_column|value_column)$", re.IGNORECASE)
_CREATES_COLUMN_RE = re.compile(r"(output_column|new_column|output_col|result_column|new_col|output_field|"
                                r"rename_to|alias|output_prefix|prefix)$", re.IGNORECASE)
# Settings with a column-like name that name the column a step writes, not one it reads
# (formula_calculator's target_column is where the result goes, e.g. 'revenue').
OUTPUT_COLUMN_SETTINGS: Dict[str, Set[str]] = {
    "formula_calculator": {"target_column"},
    "regex_replace_extract": {"target_column"},
    "json_xml_flattener_nester": {"target_column"},
    "cost_aware_model_router": {"routing_column"},
}


class CheckResult:
    def __init__(self) -> None:
        self.nodes: List[Dict[str, Any]] = []
        self.edges: List[Dict[str, Any]] = []
        self.errors: List[str] = []
        self.column_errors: List[Tuple[str, str, str]] = []   # (node_id, field, column)
        self.needs_setup: List[Dict[str, str]] = []
        self.warnings: List[str] = []
        self.new_sources: List[str] = []    # extend_from_node: sources the request asked to add

    @property
    def ok(self) -> bool:
        return not self.errors and not self.column_errors

    def all_errors(self) -> List[str]:
        return self.errors + [f"Node '{n}': setting '{f}' uses column '{c}', which no source or earlier step has."
                              for n, f, c in self.column_errors]


try:
    from backend.app.recipes.agents.structured_output_enforcer import TRACE_COLUMNS as _TRACE_COLUMNS
except Exception:    # the recipe is optional for the checker
    _TRACE_COLUMNS = ("thought_process", "agent_trajectory", "trajectory")


def match_enum(value: Any, enum: List[Any]) -> Optional[Any]:
    """The allowed value meant by `value`, when exactly one fits: case ('Daily'), the code before a
    label ('D' -> 'D (Daily)') or the label itself ('daily' -> 'D (Daily)')."""
    v = str(value).strip().lower()
    if not v:
        return None
    for test in (
        lambda o: str(o).strip().lower() == v,
        lambda o: re.split(r"[\s(]", str(o).strip(), 1)[0].lower() == v,
        lambda o: (re.search(r"\(([^)]*)\)", str(o)) or [None, ""])[1].strip().lower() == v,
    ):
        hits = [o for o in enum if test(o)]
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            return None
    return None


def item_format(spec: Dict[str, Any]) -> str:
    """'{column*, func*:sum|mean|...}' for a list (or object) setting whose items have fields."""
    items = spec.get("items") if spec.get("type") == "array" else spec
    if not isinstance(items, dict) or not isinstance(items.get("properties"), dict) or not items["properties"]:
        return ""
    req = set(items.get("required") or [])
    parts = []
    for k, p in list(items["properties"].items())[:8]:
        p = p if isinstance(p, dict) else {}
        enum = p.get("enum")
        opts = (":" + "|".join(str(e) for e in enum[:8]) + ("|..." if len(enum) > 8 else "")) \
            if isinstance(enum, list) and enum else ""
        parts.append(f"{k}{'*' if k in req else ''}{opts}")
    return "{" + ", ".join(parts) + "}"


# Errors of a recipe's own check that concern something only the user can give: never "repaired" by
# the LLM (it would invent them); they stay in needs_setup.
_USER_ONLY_RE = re.compile(r"(credential|password|api[ _-]?key|token|secret|webhook|recipient|e-?mail address|"
                           r"phone|chat[ _]?id|bucket|connection string|host)", re.IGNORECASE)


def recipe_errors(nid: str, rid: str, cfg: Dict[str, Any], props: Dict[str, Any],
                  setup_fields: Set[str]) -> List[str]:
    """What the recipe's own validate_config() (the check /validate runs) says about these settings,
    worded for the planner, with the item format when a list setting is wrong."""
    try:
        recipe = recipe_registry.get(rid)
        found = recipe.validate_config(dict(cfg)) or []
    except Exception:
        return []
    out = []
    for err in found:
        text = re.sub(r"\s+", " ", str(err)).strip()
        if not text or text.startswith(("⚠️", "💡")):
            continue
        low = text.lower()
        if _USER_ONLY_RE.search(text) or any(f.lower() in low or f.lower().replace("_", " ") in low
                                              for f in setup_fields):
            continue
        hint = ""
        for key, spec in props.items():
            fmt = item_format(spec) if isinstance(spec, dict) else ""
            if fmt and (key.lower() in low or key.lower().replace("_", " ") in low):
                hint = f" Each item of '{key}' must be {fmt}."
                break
        out.append(f"Node '{nid}' ({rid}): {text}{hint}")
    return out


def _filled(v: Any) -> bool:
    return v not in (None, "", [], {})


def _coerce(value: Any, spec: Dict[str, Any]) -> Any:
    typ = spec.get("type")
    try:
        if typ == "integer" and isinstance(value, str) and re.fullmatch(r"-?\d+", value.strip()):
            return int(value)
        if typ == "number" and isinstance(value, str) and re.fullmatch(r"-?\d+(\.\d+)?", value.strip()):
            return float(value)
        if typ == "boolean" and isinstance(value, str) and value.strip().lower() in ("true", "false"):
            return value.strip().lower() == "true"
    except Exception:
        pass
    return value


def _column_names(value: Any) -> List[str]:
    if isinstance(value, str):
        return [p.strip() for p in value.split(",") if p.strip()]
    if isinstance(value, list):
        out: List[str] = []
        for v in value:
            if isinstance(v, str):
                out.append(v.strip())
            elif isinstance(v, dict):
                for k in ("column", "name", "left", "right"):
                    if isinstance(v.get(k), str):
                        out.append(v[k].strip())
        return [c for c in out if c]
    return []


def _mentioned(value: Any, haystack: str) -> bool:
    text = str(value).strip().lower()
    return bool(text) and text in haystack


# Placeholders the prompts show instead of real values (context.prompt_settings); never a real setting.
_PLACEHOLDER_RE = re.compile(r"^\[(set|\d+ rows|text, \d+ chars)\]$")


# Encoders that replace the columns they encode (one-hot, binary): later steps cannot use those names.
_REPLACING_ENCODINGS = {"categorical_encoder": ("method", "one_hot", {"one_hot", "binary"})}
_HINT_WORDS = {"identifier": "a name or id (different for every person or row)",
               "free_text": "free text (sentences that differ from row to row)"}


def check_settings(nid: str, rid: str, props: Dict[str, Any], required: Set[str], cfg_in: Dict[str, Any],
                   haystack: str, r: CheckResult, base: Optional[Dict[str, Any]] = None,
                   required_to_setup: bool = False) -> Dict[str, Any]:
    """One node's settings from the LLM. Unknown keys dropped, values coerced, invented credentials
    and contacts moved to needs_setup, enums checked; then required settings on the result.
    base: the node's current settings (configure mode); cfg_in then holds only the changes, and the
    returned config is base with the accepted changes."""
    cfg: Dict[str, Any] = dict(base or {})
    for key, value in cfg_in.items():
        spec = props.get(key)
        if spec is None:
            r.warnings.append(f"Node '{nid}': dropped unknown setting '{key}'.")
            continue
        if isinstance(value, str) and _PLACEHOLDER_RE.match(value.strip()):
            continue   # the LLM echoed a placeholder: keep what is there
        value = _coerce(value, spec)
        if _SECRET_KEY_RE.search(key) and _filled(value):
            r.needs_setup.append({"node_id": nid, "field": key, "why": "Credential: enter it in the node settings."})
            continue
        if _CONTACT_KEY_RE.search(key) and _filled(value) and not _mentioned(value, haystack):
            r.needs_setup.append({"node_id": nid, "field": key, "why": "Not given in the request; enter it in the node settings."})
            continue
        if rid == "structured_output_enforcer" and key == "source_column" and str(value).strip() in _TRACE_COLUMNS:
            r.warnings.append(f"Node '{nid}': '{value}' is the agent's reasoning trace, not its reply; "
                              "'Raw LLM Output Column' left empty so the node reads the agent's answer.")
            continue
        enum = spec.get("enum")
        if isinstance(enum, list) and enum and _filled(value) and not isinstance(value, (list, dict)) and value not in enum:
            meant = match_enum(value, enum)
            if meant is None:
                r.errors.append(f"Node '{nid}': setting '{key}' must be one of {enum[:12]}, not '{value}'.")
                continue
            value = meant          # 'D' -> 'D (Daily)': no repair round needed
        cfg[key] = value
    for key in required:
        if _filled(cfg.get(key)) or _filled((props.get(key) or {}).get("default")):
            continue
        if _SECRET_KEY_RE.search(key) or _CONTACT_KEY_RE.search(key) or required_to_setup:
            if not any(n["node_id"] == nid and n["field"] == key for n in r.needs_setup):
                r.needs_setup.append({"node_id": nid, "field": key, "why": "Required; enter it in the node settings."})
        else:
            title = (props.get(key) or {}).get("title") or key
            r.errors.append(f"Node '{nid}': required setting '{key}' ({title}) is empty.")
    return cfg


def column_errors(nid: str, config: Dict[str, Any], allowed: Set[str], keys: Optional[Set[str]] = None,
                  recipe_id: str = "") -> List[Tuple[str, str, str]]:
    """(node, setting, column) for every column a setting names that is not in allowed."""
    out = []
    writes = OUTPUT_COLUMN_SETTINGS.get(recipe_id, set())
    for key, value in config.items():
        if keys is not None and key not in keys:
            continue
        if _COLUMN_KEY_RE.search(key) and not _CREATES_COLUMN_RE.search(key) and key not in writes:
            for col in _column_names(value):
                if col not in allowed and col != "*":
                    out.append((nid, key, col))
    return out


def sql_output_columns(sql: Any) -> Set[str]:
    """Column names a SELECT produces: its 'AS' names and plainly selected columns (a.b -> b).
    '*' and expressions without a name add nothing. Best effort; never raises."""
    text = str(sql or "")
    m = re.search(r"\bselect\b(.*?)\bfrom\b", text, re.IGNORECASE | re.DOTALL)
    if not m:
        return set()
    items, depth, cur = [], 0, ""
    for ch in m.group(1):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            items.append(cur)
            cur = ""
        else:
            cur += ch
    items.append(cur)
    out: Set[str] = set()
    for item in items:
        item = re.sub(r"^\s*distinct\s+", "", item.strip(), flags=re.IGNORECASE)
        alias = re.search(r"\bas\s+[\"`\[]?([A-Za-z_][A-Za-z0-9_ ]*?)[\"`\]]?\s*$", item, re.IGNORECASE)
        if alias:
            out.add(alias.group(1).strip())
        elif re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)?", item):
            out.add(item.split(".")[-1])
    return out


def created_columns(config: Dict[str, Any], recipe_id: str = "") -> Set[str]:
    """Columns a step's settings say it creates, including what its SQL query selects."""
    writes = OUTPUT_COLUMN_SETTINGS.get(recipe_id, set())
    out = {v.strip() for k, v in config.items()
           if (_CREATES_COLUMN_RE.search(k) or k in writes) and isinstance(v, str) and v.strip()}
    if "target_column" in writes and isinstance(config.get("formulas"), list):     # batch formulas
        out |= {str(f["target_column"]).strip() for f in config["formulas"]
                if isinstance(f, dict) and str(f.get("target_column") or "").strip()}
    for key in ("query", "sql", "sql_query"):
        if isinstance(config.get(key), str):
            out |= sql_output_columns(config[key])
    return out


def check_plan(plan: Dict[str, Any], sources: List[Dict[str, Any]], source_info: List[Dict[str, Any]],
               query: str, reserved_ids: Set[str] = frozenset(), new_source_recipes: Set[str] = frozenset(),
               targets_ok: Set[str] = frozenset()) -> CheckResult:
    """reserved_ids: ids of other nodes already on the canvas (extend mode); new nodes may not reuse
    them or connect to them. new_source_recipes: source recipes the request asks to add (extend
    mode); such nodes start the pipeline too, and their empty required settings go to needs_setup.
    A plan node may carry "_columns" (set by the caller when it copied a known source).
    targets_ok: targets the user chose themselves, allowed even when they look like ids."""
    r = CheckResult()
    source_ids = [str(s["node_id"]) for s in sources]
    source_set = set(source_ids)
    haystack = (str(query) + " " + str([s.get("config") for s in sources])).lower()

    # Known columns: from sources whose columns are known; None = some source unknown -> skip checks.
    known_cols: Optional[Set[str]] = set()
    for info in source_info:
        if info.get("column_source") == "unknown":
            known_cols = None
            break
        known_cols.update(str(c.get("name")) for c in info.get("columns") or [] if c.get("name"))
    if known_cols is not None and any(info.get("more_columns") for info in source_info):
        known_cols = None   # summary was cut; the full column list is not in hand

    # ── nodes ──
    seen: Set[str] = set()
    raw_nodes = plan.get("nodes") if isinstance(plan.get("nodes"), list) else []
    if not raw_nodes:
        r.errors.append("The plan has no nodes. Add the steps after the sources.")
    for raw in raw_nodes:
        if not isinstance(raw, dict):
            continue
        nid = str(raw.get("id") or "").strip()
        rid = str(raw.get("recipe_id") or "").strip()
        if not nid:
            r.errors.append(f"A '{rid}' node has no id.")
            continue
        if nid in source_set:
            continue  # the planner re-declared a source: the user's source is kept as sent
        if nid in seen:
            r.errors.append(f"Node id '{nid}' is used twice.")
            continue
        if nid in reserved_ids:
            r.errors.append(f"Node id '{nid}' is already used on the canvas; give the new node another id. "
                            "Do not change or connect to existing nodes.")
            continue
        seen.add(nid)
        if not recipe_registry.has(rid):
            r.errors.append(f"Node '{nid}': unknown recipe_id '{rid}'. Use one from the catalog.")
            continue
        meta = recipe_registry.get_metadata(rid)
        if not meta.enabled or "canvas" in (meta.roles or []):
            r.errors.append(f"Node '{nid}': '{rid}' cannot be used in a pipeline.")
            continue
        new_source = meta.roles == ["source"] and rid in new_source_recipes
        if meta.roles == ["source"] and not new_source:
            r.errors.append(f"Node '{nid}': do not add sources ('{rid}'); use the given source node ids.")
            continue
        props = (meta.parameters_schema or {}).get("properties") or {}
        required = set((meta.parameters_schema or {}).get("required") or [])
        cfg_in = raw.get("config") if isinstance(raw.get("config"), dict) else {}
        cfg = check_settings(nid, rid, props, required, cfg_in, haystack, r, required_to_setup=new_source)
        if rid == "export_writer" and cfg.get("destination") == "custom_path" and not _filled(cfg.get("custom_file_path")):
            # No path was given: write to the platform's export store instead of leaving an empty path.
            cfg["destination"] = "export_store"
            cfg.pop("custom_file_path", None)
            r.warnings.append(f"Node '{nid}': no file path was given, so it writes to the export store.")
        if not new_source and not any(e.startswith(f"Node '{nid}'") for e in r.errors):
            setup = {x["field"] for x in r.needs_setup if x["node_id"] == nid}
            r.errors.extend(recipe_errors(nid, rid, cfg, props, setup))
        if new_source:
            r.new_sources.append(nid)
            cols = raw.get("_columns")
            if isinstance(cols, list) and known_cols is not None:
                known_cols.update(str(c) for c in cols)
            elif not isinstance(cols, list):
                known_cols = None     # a new source of unknown shape: column checks are skipped
        r.nodes.append({
            "id": nid, "recipe_id": rid, "label": str(raw.get("label") or meta.name)[:60],
            "config": cfg, "explanation": str(raw.get("explanation") or "")[:300],
        })

    node_ids = source_set | {n["id"] for n in r.nodes}

    # ── columns ──
    if known_cols is not None:
        created: Set[str] = set()
        for n in r.nodes:
            created |= created_columns(n["config"], n["recipe_id"])
        allowed = known_cols | created
        for n in r.nodes:
            r.column_errors.extend(column_errors(n["id"], n["config"], allowed, recipe_id=n["recipe_id"]))

    # ── edges ──
    pairs: Set[Tuple[str, str]] = set()
    for e in plan.get("edges") if isinstance(plan.get("edges"), list) else []:
        if not isinstance(e, dict):
            continue
        src, tgt = str(e.get("source") or ""), str(e.get("target") or "")
        if src in reserved_ids or tgt in reserved_ids:
            r.errors.append(f"Edge {src} -> {tgt}: connect only new nodes and the node you continue from; "
                            "existing canvas nodes cannot be wired to.")
            continue
        if src not in node_ids or tgt not in node_ids:
            r.errors.append(f"Edge {src} -> {tgt} points to a node that does not exist.")
            continue
        if src == tgt or (src, tgt) in pairs:
            continue
        if tgt in source_set or tgt in r.new_sources:
            r.errors.append(f"Edge {src} -> {tgt}: sources take no incoming edges.")
            continue
        pairs.add((src, tgt))
        edge = {"source": src, "target": tgt}
        for k in ("source_handle", "target_handle"):
            if e.get(k):
                edge[k] = str(e[k])
        r.edges.append(edge)

    # ── reachability ──
    out_adj: Dict[str, List[str]] = defaultdict(list)
    for s, t in pairs:
        out_adj[s].append(t)
    starts = list(source_ids) + list(r.new_sources)
    reach, stack = set(starts), list(starts)
    while stack:
        for nxt in out_adj[stack.pop()]:
            if nxt not in reach:
                reach.add(nxt)
                stack.append(nxt)
    for n in r.nodes:
        if n["id"] not in reach:
            r.errors.append(f"Node '{n['id']}' is not connected to any source.")

    # ── data fitness: what columns are, and what earlier steps did to them ──
    if known_cols is not None:
        _check_data_fitness(r, pairs, source_info, targets_ok)

    # ── loops: only hub <-> worker ──
    recipe_of = {n["id"]: n["recipe_id"] for n in r.nodes}
    for s, t in pairs:
        if (t, s) in pairs:
            hubs = [x for x in (s, t) if recipe_of.get(x) in HUB_RECIPES]
            if not hubs:
                r.errors.append(f"Loop {s} <-> {t}: loops are only allowed between a hub "
                                f"({', '.join(HUB_RECIPES)}) and its workers.")
    for cycle_node in _nodes_in_long_cycles(pairs):
        r.errors.append(f"Node '{cycle_node}' is in a cycle that is not a hub<->worker loop.")
    for n in r.nodes:
        if n["recipe_id"] not in HUB_RECIPES:
            continue
        workers = sorted(t for s, t in pairs if s == n["id"] and (t, n["id"]) in pairs)
        props = (recipe_registry.get_metadata(n["recipe_id"]).parameters_schema or {}).get("properties") or {}
        if workers and "required_agents" in props and not _filled(n["config"].get("required_agents")):
            n["config"]["required_agents"] = workers
            r.warnings.append(f"Hub '{n['id']}': required agents set to {workers}.")

    # ── needs_setup / unsupported from the plan ──
    for item in plan.get("needs_setup") or []:
        if isinstance(item, dict) and str(item.get("node_id")) in node_ids and item.get("field"):
            entry = {"node_id": str(item["node_id"]), "field": str(item["field"]), "why": str(item.get("why") or "")[:200]}
            if not any(x["node_id"] == entry["node_id"] and x["field"] == entry["field"] for x in r.needs_setup):
                r.needs_setup.append(entry)
    return r


def _descendants(start: str, pairs: Set[Tuple[str, str]]) -> Set[str]:
    out_adj: Dict[str, List[str]] = defaultdict(list)
    for s, t in pairs:
        out_adj[s].append(t)
    seen: Set[str] = set()
    stack = list(out_adj[start])
    while stack:
        n = stack.pop()
        if n not in seen and n != start:
            seen.add(n)
            stack.extend(out_adj[n])
    return seen


def _model_step(rid: str) -> bool:
    try:
        meta = recipe_registry.get_metadata(rid)
    except Exception:
        return False
    return meta.group == "Modeling" or meta.subgroup == "Splitting"


def _check_data_fitness(r: CheckResult, pairs: Set[Tuple[str, str]], source_info: List[Dict[str, Any]],
                        targets_ok: Set[str]) -> None:
    """Errors (sent back to the planner) for steps that cannot work on this data:
      - a model or split whose target is an id, a name or free text;
      - an encoder that one-hot encodes free text or ids (one column per sentence or person), or
        that has no columns set while such columns exist (it would encode them all);
      - a step that uses a column an earlier encoder has already replaced (e.g. the target)."""
    info = {str(c.get("name")): c for i in source_info for c in i.get("columns") or [] if c.get("name")}
    bad = {n: c["hint"] for n, c in info.items() if c.get("hint") in _HINT_WORDS}
    for n in r.nodes:
        cfg = n["config"]
        target = cfg.get("target_column")
        if isinstance(target, str) and target in bad and target not in targets_ok and _model_step(n["recipe_id"]):
            r.errors.append(f"Node '{n['id']}': '{target}' is {_HINT_WORDS[bad[target]]}, so a model cannot learn "
                            "to predict it. Use another target column, one with a few repeating values or a number.")
        rule = _REPLACING_ENCODINGS.get(n["recipe_id"])
        if not rule:
            continue
        key, default, replacing = rule
        named = _column_names(cfg.get("columns"))
        own_target = cfg.get("target_column")
        picked = named or [c for c, ci in info.items() if ci.get("type") not in ("numeric", "datetime", "boolean")
                           and c != own_target]
        for col in picked:
            if col in bad:
                how = "Leave it out of" if named else "Set"
                r.errors.append(f"Node '{n['id']}': '{col}' is {_HINT_WORDS[bad[col]]}; encoding it makes a column per "
                                f"value. {how} 'columns' {'' if named else 'to only the short categorical columns '}"
                                "(free text belongs in text steps such as sentiment or an LLM agent).")
        if str(cfg.get("method") or default) not in replacing:
            continue
        gone = set(picked)
        for d in _descendants(n["id"], pairs):
            node = next((x for x in r.nodes if x["id"] == d), None)
            if node is None:
                continue
            for field, value in node["config"].items():
                if _COLUMN_KEY_RE.search(field) and not _CREATES_COLUMN_RE.search(field):
                    for col in _column_names(value):
                        if col in gone:
                            r.errors.append(f"Node '{d}': setting '{field}' uses '{col}', but node '{n['id']}' before it "
                                            f"already encodes '{col}' into new columns. Leave '{col}' out of "
                                            f"'{n['id']}' columns.")


def _nodes_in_long_cycles(pairs: Set[Tuple[str, str]]) -> List[str]:
    """Nodes on a directed cycle of length 3+ (2-cycles are the hub<->worker case, checked above)."""
    adj: Dict[str, Set[str]] = defaultdict(set)
    for s, t in pairs:
        if (t, s) not in pairs:          # ignore the two-way hub<->worker edges
            adj[s].add(t)
    bad: Set[str] = set()
    WHITE, GREY, BLACK = 0, 1, 2
    color: Dict[str, int] = defaultdict(int)
    path: List[str] = []

    def visit(u: str) -> None:
        color[u] = GREY
        path.append(u)
        for v in adj[u]:
            if color[v] == GREY:
                bad.update(path[path.index(v):])
            elif color[v] == WHITE:
                visit(v)
        path.pop()
        color[u] = BLACK

    for node in list(adj):
        if color[node] == WHITE:
            visit(node)
    return sorted(bad)
