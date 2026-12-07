"""
Shared routing helpers for agents that drive cyclic (hub-and-spoke) workflows.

The executor (engine/execution/executor.py) gives every node in a cyclic workflow:
  context["available_agents"]  connected nodes this node may ROUTE to (forward edges only;
                               the edge back to the hub that called it is not listed)
  context["return_agents"]     the hub(s) this node returns to when it is done
  context["agent_observations"] what every step so far produced (oldest first)
  context["hub_instruction"]   the instruction the calling hub wrote for THIS node, if any

A routing node answers by putting "next_node_id" in its outputs: a connected node id, or
"FINISH". FINISH means "I am done": the executor then returns to the calling hub (if any)
and otherwise leaves the loop through the node's exit edges.
"""
import json
import re
from typing import Any, Dict, List, Optional, Tuple

FINISH_WORDS = ("FINISH", "DONE", "NONE", "")

_JSON_OBJ = re.compile(r"\{.*\}", re.S)


def _ctx(context: Any) -> Dict[str, Any]:
    return context if isinstance(context, dict) else {}


def routable_agents(context: Any) -> List[Dict[str, Any]]:
    return [a for a in (_ctx(context).get("available_agents") or []) if isinstance(a, dict) and a.get("node_id")]


def prior_observations(context: Any) -> List[Dict[str, Any]]:
    return [o for o in (_ctx(context).get("agent_observations") or []) if isinstance(o, dict)]


def hub_instruction(context: Any) -> str:
    """The hub's instruction for this node, without the sources-only tag (which is a rule for
    the LLM, not part of the task or of a search query)."""
    return str(_ctx(context).get("hub_instruction") or "").replace(SOURCES_TAG, "").strip()


def can_route(context: Any) -> bool:
    """True when this node is a hub with somewhere to send work.

    One connected agent on the very first step is a plain pipeline edge, not a choice,
    so routing starts only once something has been observed."""
    if is_final_turn(context):
        return False
    agents = routable_agents(context)
    return len(agents) > 1 or (len(agents) == 1 and len(prior_observations(context)) > 0)


def is_final_turn(context: Any) -> bool:
    """The engine set this hub's last turn: answer now, no more delegation."""
    return bool(_ctx(context).get("force_finish"))


def final_turn_note(context: Any) -> str:
    if not is_final_turn(context):
        return ""
    return ("\nFINAL TURN: the agent loop has ended. Do not delegate. Write the complete final answer "
            "for the goal now, using only the agent observations above. Say plainly what is missing.")


def _norm(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "").replace(SOURCES_TAG, "")).strip().lower()


def delegations(context: Any, hub_id: Optional[str] = None) -> List[Dict[str, str]]:
    hist = [d for d in (_ctx(context).get("delegation_history") or []) if isinstance(d, dict)]
    return [d for d in hist if hub_id is None or d.get("hub") == hub_id]


def is_repeat_delegation(context: Any, target: Optional[str], instruction: Any) -> bool:
    """True when this hub already sent this exact instruction to this agent (and got its answer)."""
    if not target or str(target).upper() in FINISH_WORDS:
        return False
    hub_id = _ctx(context).get("current_node_id")
    want = _norm(instruction)
    return any(d.get("target") == target and _norm(d.get("instruction")) == want
               for d in delegations(context, hub_id))


def visited_ids(context: Any) -> List[str]:
    return list(dict.fromkeys(str(o.get("node_id")) for o in prior_observations(context) if o.get("node_id")))


# What a hub (or a worker) sees of earlier agents' results. 600 / 1,500 characters used to cut
# a web summary after its pricing table, so later agents never saw the features below it.
OBS_ITEM_LIMIT = 3000      # characters of one agent's result
OBS_BUDGET = 8000          # characters of all results together (newest kept first)


def observation_budget(config: Any) -> int:
    """The node's 'Observation Budget' setting, within sane bounds."""
    try:
        val = int((config or {}).get("observation_budget") or OBS_BUDGET)
    except (TypeError, ValueError):
        val = OBS_BUDGET
    return max(1000, min(val, 30000))


def format_observations(context: Any, budget: int = OBS_BUDGET, item_limit: int = OBS_ITEM_LIMIT) -> str:
    """The MOST RECENT observations that fit the budget, oldest of those first. Each result is
    cut to item_limit characters (marked "[cut]") so one long result cannot crowd out the rest."""
    picked: List[str] = []
    used = 0
    for obs in reversed(prior_observations(context)):
        text = str(obs.get("observation") or "")
        if len(text) > item_limit:
            obs = {**obs, "observation": text[:item_limit] + " ...[cut]"}
        item = json.dumps(obs, default=str, ensure_ascii=False)
        if used + len(item) + 2 > budget:
            break
        picked.append(item)
        used += len(item) + 2
    if not picked:
        return ""
    dropped = len(prior_observations(context)) - len(picked)
    head = f"(+{dropped} earlier observations omitted) " if dropped else ""
    return f"\nPrior Agent Observations: {head}[{', '.join(reversed(picked))}]"


def routing_instructions(context: Any) -> str:
    agents = routable_agents(context)
    if not agents:
        return ""
    desc = ", ".join(
        f"{a['node_id']} ({a.get('recipe_id')}: {a.get('description') or a.get('label') or a.get('recipe_id')})"
        for a in agents
    )
    seen = visited_ids(context)
    seen_line = (
        f"\nAlready Visited Agents: [{', '.join(seen)}] - do not route to an agent again unless its result was missing or failed."
        if seen else ""
    )
    sent = delegations(context, _ctx(context).get("current_node_id"))
    if sent:
        seen_line += "\nInstructions you already sent (sending one again is refused; ask for something new or FINISH):\n" + "\n".join(
            f"- {d.get('target')}: {str(d.get('instruction'))[:160]}" for d in sent[-6:]
        )
    return (
        f"\nConnected Downstream Agents: [{desc}]{seen_line}\n"
        'To delegate a sub-task reply strictly in JSON: {"next_node_id": "<node_id>", "answer": "<instruction for that agent>"}.\n'
        'When you have enough to answer reply strictly in JSON: {"next_node_id": "FINISH", "answer": "<final answer>"}.'
    )


def parse_json_object(content: Optional[str]) -> Optional[Dict[str, Any]]:
    """The JSON object in an LLM reply: bare, inside ```json fences, or inside prose. None if absent."""
    if not content:
        return None
    text = str(content).strip()
    candidates = [text.strip("`").removeprefix("json").strip()]
    m = _JSON_OBJ.search(text)
    if m:
        candidates.append(m.group(0))
    for cand in candidates:
        try:
            parsed = json.loads(cand)
        except Exception:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


SOURCES_ONLY_RULE = (
    "\nSOURCES ONLY: every fact, number, price, name and claim must come from the agent observations, "
    "tool results, fetched web content or the input row - never from your own memory. "
    "Analysis is allowed and expected: you may compare, summarise, judge what the sourced facts mean, "
    "and give recommendations, as long as they build only on those facts and are worded as "
    "recommendations or conclusions, not as new facts. "
    "Write \"not found in sources\" only for a fact the sources do not contain, not for analysis or advice."
)
SOURCES_TAG = ("[Sources only: facts must come from fetched content or the data given, never from memory; "
               "analysis and recommendations based on those facts are fine; write \"not found in sources\" "
               "only for missing facts.]")


def with_sources_rule(instruction: str, on: bool) -> str:
    """The hub's instruction, carrying the sources-only rule to the worker when it is on."""
    if not on or not instruction or SOURCES_TAG in instruction:
        return instruction
    return f"{instruction}\n{SOURCES_TAG}"


def sources_only_requested(context: Any) -> bool:
    """True when the hub that called this node asked for sources-only answers."""
    return SOURCES_TAG in str(_ctx(context).get("hub_instruction") or "")


def json_error(content: Optional[str]) -> Optional[str]:
    """Why a reply that tries to be a JSON object does not parse, or None (it parses, or it is
    plain prose with no "{" at all)."""
    if not content or "{" not in str(content) or parse_json_object(content) is not None:
        return None
    text = str(content)
    start, end = text.find("{"), text.rfind("}")
    cand = text[start:end + 1] if end > start else text[start:]
    try:
        json.loads(cand)
    except Exception as ex:
        return f"{type(ex).__name__}: {ex}"
    return "no JSON object found"


def is_empty_value(value: Any) -> bool:
    """None, "", {}, [], "{}", "[]", "N/A", "none", "pending" and the like: a placeholder, not content."""
    if value is None:
        return True
    if isinstance(value, (dict, list)):
        return len(value) == 0
    return str(value).strip().lower() in ("", "{}", "[]", "n/a", "na", "none", "null", "-", "pending", "tbd")


def answer_text(value: Any) -> str:
    """An LLM's "answer" as text. Objects and lists become JSON (double quotes), never Python's
    str() form, so downstream nodes (e.g. Structured Output Enforcer) can parse them."""
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def plan_step_text(step: Any) -> str:
    """One plan step as "Role: what they do", whether the LLM wrote a string or an object."""
    if isinstance(step, dict):
        role = step.get("role") or step.get("agent") or step.get("worker")
        task = step.get("task") or step.get("step") or step.get("action") or step.get("description")
        if role and task:
            return f"{role}: {task}"
        if len(step) == 1:
            (k, v), = step.items()
            return f"{k}: {answer_text(v)}"
        return "; ".join(f"{k}: {answer_text(v)}" for k, v in step.items())
    return answer_text(step)


def parse_route(content: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    """(next_node_id, answer) from an LLM reply. Accepts bare JSON, ```json fences, or JSON
    inside prose. Returns (None, None) when the reply carries no routing decision."""
    parsed = parse_json_object(content)
    if isinstance(parsed, dict) and "next_node_id" in parsed:
        nxt = str(parsed.get("next_node_id") or "").strip() or "FINISH"
        ans = parsed.get("answer")
        return nxt, (answer_text(ans) if ans is not None else None)
    return None, None

def worker_findings(context: Any) -> List[Dict[str, Any]]:
    """Latest observation from each agent this node can route to (its workers), oldest first.
    Ignores the node itself and anything upstream of the loop (e.g. the data-entry node)."""
    ctx = _ctx(context)
    me = ctx.get("current_node_id")
    workers = {a["node_id"] for a in routable_agents(context)}
    latest: Dict[str, Dict[str, Any]] = {}
    for obs in prior_observations(context):
        nid = obs.get("node_id")
        if nid and nid != me and nid in workers and str(obs.get("observation") or "").strip():
            latest.pop(nid, None)
            latest[nid] = obs
    return list(latest.values())


def required_agent_ids(context: Any, required: Any) -> List[str]:
    """Connected agents named in a node's "Required Agents" setting, matched by node id, label or
    recipe id (case-insensitive). Accepts a list or a comma-separated string."""
    if not required:
        return []
    names = [str(r).strip().lower() for r in (required if isinstance(required, list) else str(required).split(",")) if str(r).strip()]
    out: List[str] = []
    for a in routable_agents(context):
        keys = {str(a.get("node_id") or "").lower(), str(a.get("label") or "").lower(), str(a.get("recipe_id") or "").lower()}
        if keys & set(names) and a["node_id"] not in out:
            out.append(a["node_id"])
    return out


def enforce_required(context: Any, required: Any, next_node_id: Optional[str]) -> Tuple[Optional[str], bool]:
    """If the hub wants to FINISH while a required agent has not run yet, send it there instead.
    Returns (next_node_id, overridden)."""
    if next_node_id is None or str(next_node_id).upper() not in FINISH_WORDS:
        return next_node_id, False
    seen = set(visited_ids(context))
    for nid in required_agent_ids(context, required):
        if nid not in seen:
            return nid, True
    return next_node_id, False


def offline_next(context: Any) -> str:
    """Deterministic choice when no LLM answered: next unvisited connected agent, else FINISH."""
    seen = set(visited_ids(context))
    for a in routable_agents(context):
        if a.get("is_cycle_spoke", True) and a["node_id"] not in seen:
            return a["node_id"]
    return "FINISH"


def decide_route(
    context: Any,
    goal: str,
    own_result: str,
    role: str,
    provider: str = "auto",
    model: Optional[str] = None,
    fallback: Optional[str] = None,
) -> Tuple[str, str, str]:
    """
    One routing decision for a recipe whose main job is not routing (RAG, chatbot,
    handoff router) but which sits at the hub of a loop.
    Returns (next_node_id, instruction, route_source). route_source is "llm" when the LLM
    returned a valid decision, "llm_unparseable" when it answered without one (e.g. a reply
    cut off at max_tokens), and "offline_fallback" when no LLM answered. In the last two cases
    the route comes from `fallback` if given, else offline_next().
    """
    from backend.app.recipes.agents.llm_client import call_live_llm

    res = call_live_llm(
        system_prompt=f"You are the {role} at the hub of a multi-agent workflow.{routing_instructions(context)}",
        user_prompt=(
            f"Goal: {goal}\nYour own result so far: {str(own_result)[:800]}"
            f"{format_observations(context)}\nDecide the next step."
        ),
        provider=provider,
        model=model,
        temperature=0.0,
        max_tokens=768,
    )
    nxt, ans = parse_route(res.get("content"))
    source = "llm"
    if nxt is None:
        source = "llm_unparseable" if res.get("content") else "offline_fallback"
        nxt = fallback if fallback is not None else offline_next(context)
        ans = own_result if nxt.upper() in FINISH_WORDS else f"{goal}"
    return nxt, (ans or own_result or goal), source


def attach_route(
    payload: Dict[str, Any], next_node_id: Optional[str], instruction: str, source: Optional[str] = None
) -> Dict[str, Any]:
    """Adds the routing keys the executor reads to a recipe's output dict."""
    if next_node_id is None:
        return payload
    payload["next_node_id"] = next_node_id
    if source:
        payload["route_source"] = source
    if next_node_id.upper() not in FINISH_WORDS:
        payload["hub_instruction"] = instruction
    df = payload.get("dataframe")
    try:
        if df is not None and len(df) > 0:
            df["next_node_id"] = next_node_id
    except Exception:
        pass
    summary = payload.get("summary")
    if isinstance(summary, dict):
        summary["next_node_id"] = next_node_id
    return payload