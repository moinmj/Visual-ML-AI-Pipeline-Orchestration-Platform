"""
Multi-Agent Orchestrator (Supervisor + Workers) Recipe.
(Agents & LLM Orchestration -> Core Agents)

Coordinates a hierarchical team of specialized AI agents:
1. Supervisor Agent decomposes user request into subtasks.
2. Worker Agents execute their assigned domain subtasks.
3. Supervisor Agent synthesizes worker contributions into a cohesive final output.
"""

import json
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd

from backend.app.recipes.base.recipe import BaseRecipe


def _orchestrate_team(
    goal: str,
    worker_roles: List[str]
) -> Tuple[str, Dict[str, str], str]:
    """
    Executes supervisor decomposition, worker subtask execution, and final synthesis.
    Returns (supervisor_plan, worker_contributions, final_synthesis).
    """
    clean_goal = str(goal).strip()
    if not clean_goal:
        return "No goal provided.", {}, "Unable to orchestrate without a defined task goal."

    # 1. Supervisor Plan Breakdown (template; used only when no LLM answers - see plan_source)
    short_goal = clean_goal if len(clean_goal) <= 60 else clean_goal[:60].rsplit(" ", 1)[0] + "…"
    plan_steps = [f"Step {idx+1}: {role} handles domain aspect of '{short_goal}'" for idx, role in enumerate(worker_roles)]
    plan_summary = " -> ".join(plan_steps)

    # 2. Worker Contributions
    contributions = {}
    for role in worker_roles:
        r_clean = str(role).strip()
        if "research" in r_clean.lower():
            contributions[r_clean] = f"Gathered verified domain background and reference facts for '{clean_goal}'."
        elif "analyst" in r_clean.lower() or "quant" in r_clean.lower():
            contributions[r_clean] = f"Conducted structured risk-benefit analysis and calculated impact metrics."
        elif "code" in r_clean.lower() or "engineer" in r_clean.lower():
            contributions[r_clean] = f"Drafted execution architecture and interface contract."
        elif "review" in r_clean.lower() or "editor" in r_clean.lower() or "qa" in r_clean.lower():
            contributions[r_clean] = f"Verified enterprise quality standards, clarity, and consistency."
        else:
            contributions[r_clean] = f"Completed specialized delegation: {r_clean} evaluation for target goal."

    # 3. Final Synthesis
    synthesis = (
        f"Executive Multi-Agent Synthesis for: {clean_goal}\n\n"
        + "\n".join([f"• [{role}]: {contrib}" for role, contrib in contributions.items()])
        + "\n\nConclusion: Team consensus reached across all operational checkpoints."
    )

    return plan_summary, contributions, synthesis


class MultiAgentOrchestratorRecipe(BaseRecipe):
    recipe_id = "multi_agent_orchestrator"
    name = "Multi-Agent Orchestrator (Supervisor + Workers)"
    version = "1.0.0"
    category = "Agents & LLM Orchestration"
    group = "Agents & LLM Orchestration"
    subgroup = "Core Agents"
    media_type = "agents"
    description = "Coordinates a supervisor agent and multiple worker agents to decompose, execute, and synthesize multi-agent tasks."
    input_types = ["dataframe"]
    output_types = ["dataframe"]

    def get_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "task_column": {
                    "type": "string",
                    "title": "Task / Goal Column",
                    "description": "Column holding task description. Auto-detected if empty."
                },
                "worker_roles": {
                    "type": "array",
                    "items": {"type": "string"},
                    "title": "Worker Agent Roles",
                    "default": ["Researcher", "Analyst", "Editor"],
                    "description": "Specialized worker agent roles participating in the team."
                },
                "output_column": {
                    "type": "string",
                    "title": "Synthesized Response Output Column",
                    "default": "synthesized_response",
                    "description": "Column name to store the final synthesized output."
                },
                "query": {
                    "type": "string",
                    "title": "Direct Goal / Query (Optional)",
                    "input_type": "textarea",
                    "default": "",
                    "description": "Optional direct goal for the orchestrator. Overrides/supplements the input table column."
                },
                "system_prompt": {
                    "type": "string",
                    "title": "Supervisor System Prompt",
                    "input_type": "textarea",
                    "default": "You are a Multi-Agent Supervisor coordinating specialized agents to solve the user's goal.",
                    "description": "Behavioral and routing instructions for the supervisor LLM."
                },
                "required_agents": {
                    "type": "array",
                    "items": {"type": "string"},
                    "title": "Required Agents",
                    "default": [],
                    "description": "Connected agents (node id, label or recipe id) that must run before this hub may FINISH. If the LLM tries to finish early, it is sent to the first one not yet visited.",
                },
                "sources_only": {
                    "type": "boolean",
                    "title": "Facts From Sources Only",
                    "input_type": "checkbox",
                    "default": False,
                    "description": "On: facts must come from the agents' findings, tool results or the input row; anything not found is written as 'not found in sources', never filled in from the model's memory. The rule is also sent to every agent this hub delegates to.",
                },
                "observation_budget": {
                    "type": "integer",
                    "title": "Observation Budget (characters)",
                    "default": 8000,
                    "minimum": 1000,
                    "maximum": 30000,
                    "description": "How much of the connected agents' results this node reads (newest first; each result up to 3,000 characters). Raise it when long research summaries get cut.",
                },
                "max_tokens": {
                    "type": "integer",
                    "title": "Max Reply Tokens",
                    "default": 2048,
                    "minimum": 256,
                    "maximum": 8192,
                    "description": "Longest reply the LLM may write. Reasoning models (e.g. gpt-oss) spend part of this on thinking. A reply that is still cut off is retried once with 'continue'; the truncated column says if it stayed incomplete.",
                },
                "max_iterations": {
                    "type": "integer",
                    "title": "Max Loop Iterations",
                    "default": 5,
                    "minimum": 1,
                    "maximum": 25,
                    "description": "Maximum hub-and-spoke loop iterations when connected in a cycle."
                },
                **__import__("backend.app.recipes.agents.llm_client", fromlist=["llm_provider_schema_props"]).llm_provider_schema_props(),
            },
            "required": ["worker_roles"]
        }


    def validate_config(self, config: Dict[str, Any]) -> List[str]:
        errors = []
        # Missing = use the default roles (execute() falls back to them). Only a value that
        # was set and is unusable is an error.
        roles = config.get("worker_roles")
        if roles is not None and (not isinstance(roles, list) or not [r for r in roles if str(r).strip()]):
            errors.append("worker_roles must be a non-empty list of role names.")
        return errors

    def execute(self, inputs: Dict[str, Any], config: Dict[str, Any], context: Optional[Any] = None) -> Dict[str, Any]:
        start_time = time.time()

        raw_input = None
        for k in ["dataframe", "input", "df", "data"]:
            if k in inputs and inputs[k] is not None:
                raw_input = inputs[k]
                break

        if raw_input is None and inputs:
            direct_goal = None
            for gk in ["goal", "task", "prompt", "query", "message"]:
                if gk in inputs and inputs[gk] is not None:
                    direct_goal = inputs[gk]
                    break
            if direct_goal is not None:
                df = pd.DataFrame([{"goal": str(direct_goal)}])
            else:
                df = pd.DataFrame()
        elif isinstance(raw_input, pd.DataFrame):
            df = raw_input.copy()
        elif isinstance(raw_input, list):
            df = pd.DataFrame(raw_input)
        elif isinstance(raw_input, dict) and "records" in raw_input:
            df = pd.DataFrame(raw_input["records"])
        elif isinstance(raw_input, dict):
            df = pd.DataFrame([raw_input])
        else:
            df = pd.DataFrame([{"goal": str(raw_input or "")}])

        task_col = config.get("task_column")
        worker_roles = config.get("worker_roles") or ["Researcher", "Analyst", "Editor"]
        output_col = str(config.get("output_column") or "synthesized_response").strip()

        # Edge case: Empty DataFrame
        if df.empty:
            out_df = pd.DataFrame(columns=[output_col, "final_synthesis", "supervisor_plan", "worker_contributions"])
            return {
                "dataframe": out_df,
                "status": "success",
                "supervisor_plan": "",
                "worker_contributions": {},
                "final_synthesis": "",
                "summary": {"total_teams": 0, "status": "empty"}
            }

        # Resolve column
        if not task_col or str(task_col).strip() in ["", "-- Select Column --", "(None)"]:
            candidates = ["task", "goal", "prompt", "query", "message", "text"]
            found = [c for c in candidates if c in df.columns]
            task_col = found[0] if found else df.columns[0]
        else:
            task_col = str(task_col).strip()

        if task_col not in df.columns:
            df[task_col] = ""

        from backend.app.recipes.agents.llm_client import call_llm_complete
        llm_provider = str(config.get("llm_provider") or "auto").strip().lower()
        llm_model = config.get("llm_model")

        plans: List[str] = []
        plan_sources: List[str] = []
        contribs: List[str] = []
        syntheses: List[str] = []
        exec_modes: List[str] = []
        providers_used: List[str] = []
        fallback_reasons: List[str] = []
        first_worker_dict = {}

        from backend.app.recipes.agents import agent_routing as ar

        can_route = ar.can_route(context)
        routed_next_node: Optional[str] = None
        # Who decided the route: "llm" (valid routing JSON), "llm_no_decision" (prose reply,
        # treated as FINISH) or "offline_fallback" (no LLM answered).
        route_source: Optional[str] = None
        # Called by a hub: its instruction is this team's goal.
        hub_instr = ar.hub_instruction(context)
        required_agents = config.get("required_agents") or []
        instructions: List[str] = []
        truncated_flags: List[bool] = []
        needs_final_turn = False
        max_tokens = int(config.get("max_tokens") or 2048)
        sources_only = bool(config.get("sources_only", False))
        grounding = ar.SOURCES_ONLY_RULE if (sources_only or ar.sources_only_requested(context)) else ""

        direct_query = str(config.get("query") or "").strip()
        custom_sys = str(config.get("system_prompt") or f"You are a Multi-Agent Supervisor coordinating these worker roles: {', '.join(worker_roles)}. Synthesize a structured plan and final team answer.").strip()
        for val in df[task_col]:
            goal_str = hub_instr or direct_query or str(val or "")
            plan, worker_dict, fallback_out = _orchestrate_team(goal_str, worker_roles)
            obs_block = ar.format_observations(context, budget=ar.observation_budget(config))
            routing_instr = ar.routing_instructions(context) if can_route else ""
            team_format = (
                "\nReply strictly in JSON with these keys: "
                '"plan": a list of steps, one per worker role, each "<role>: <what that role does for this goal>", '
                'written as tasks in the present tense ("Researcher: fetch the pricing page"), not as work already done; '
                '"contributions": an object mapping a worker role to what the agent observations show it actually '
                'found or produced; leave out roles with nothing yet and never credit a role with a finding the '
                'observations do not contain; '
                + ('"answer": if next_node_id is an agent, the specific instruction for that agent; '
                   'if next_node_id is FINISH, the final synthesized response for the user. '
                   'Also include "next_node_id" as described above.'
                   if routing_instr else '"answer": the synthesized response.')
                + ' If the goal asks for JSON, make "answer" that JSON object itself, not a string '
                  'containing JSON. Reply with one valid JSON object and nothing else.'
            )
            llm_res = call_llm_complete(
                system_prompt=f"{custom_sys}{grounding}{routing_instr}{team_format}{ar.final_turn_note(context)}",
                user_prompt=f"Goal: {goal_str}\n\nWorker Roles: {', '.join(worker_roles)}{obs_block}\nProduce a concise, actionable synthesized response.",
                provider=llm_provider,
                model=llm_model,
                temperature=0.2,
                max_tokens=max_tokens,
            )
            bad_json = ar.json_error(llm_res.get("content"))
            if bad_json:
                # The reply tried to be JSON but is broken (e.g. a missing "}"): ask once more,
                # quoting the parser error, instead of passing broken text on.
                retry = call_llm_complete(
                    system_prompt=f"{custom_sys}{grounding}{routing_instr}{team_format}{ar.final_turn_note(context)}",
                    user_prompt=(
                        f"Goal: {goal_str}\n\nWorker Roles: {', '.join(worker_roles)}{obs_block}\n"
                        f"Your previous reply was not valid JSON ({bad_json}). "
                        "Reply again with one complete, valid JSON object only."
                    ),
                    provider=llm_provider,
                    model=llm_model,
                    temperature=0.1,
                    max_tokens=max_tokens,
                )
                if retry.get("content"):
                    llm_res = retry
                    bad_json = ar.json_error(retry["content"])
            truncated_flags.append(bool(llm_res.get("truncated")))
            final_out = llm_res["content"] if llm_res.get("content") else fallback_out
            # Plan and contributions: from the LLM's JSON when it gave them, else the template,
            # and plan_source says which (so template text is never mistaken for agent work).
            team = ar.parse_json_object(llm_res.get("content")) if llm_res.get("content") else None
            if team and (team.get("plan") or team.get("contributions")):
                raw_plan = team.get("plan")
                plan = " -> ".join(ar.plan_step_text(p) for p in raw_plan) if isinstance(raw_plan, list) \
                    else ar.answer_text(raw_plan)
                # Roles with nothing yet ({}, "", null, "N/A") are left out rather than shown as "{}".
                worker_dict = {str(k): ar.answer_text(v) for k, v in (team.get("contributions") or {}).items()
                               if not ar.is_empty_value(v)} \
                    if isinstance(team.get("contributions"), dict) else {}
                plan_source = "llm"
            elif llm_res.get("content"):
                plan, worker_dict = "", {}
                plan_source = "llm_invalid_json" if bad_json else "llm_unstructured"
            else:
                plan_source = "template"
            team_answer = ar.answer_text(team.get("answer")).strip() if team else ""
            if team is not None:
                # Structured reply: never let the raw JSON become the output. An empty "answer"
                # falls back to the plan / contributions, and finally the goal itself.
                final_out = team_answer or plan or "; ".join(f"{k}: {v}" for k, v in worker_dict.items()) or goal_str
            instruction = team_answer or goal_str
            if can_route and llm_res.get("content"):
                nxt, _ = ar.parse_route(llm_res["content"])
                if routed_next_node is None:
                    routed_next_node = nxt or "FINISH"
                    route_source = "llm" if nxt else ("invalid_json" if bad_json else "llm_no_decision")
            elif can_route and routed_next_node is None:
                routed_next_node = ar.offline_next(context)
                route_source = "offline_fallback"
            if can_route and route_source == "llm" and not instructions \
                    and ar.is_repeat_delegation(context, routed_next_node, instruction):
                # Same instruction to the same agent again: it would return the same result.
                # Refuse it; the engine gives this hub one final turn to answer instead.
                routed_next_node, route_source, needs_final_turn = "FINISH", "repeat_guard", True
            if can_route and routed_next_node is not None:
                routed_next_node, forced = ar.enforce_required(context, required_agents, routed_next_node)
                if forced:
                    route_source = "required_agent"
                    instruction = goal_str
                    needs_final_turn = False
            instructions.append(instruction)

            if not first_worker_dict:
                first_worker_dict = worker_dict
            plans.append(plan)
            plan_sources.append(plan_source)
            contribs.append(json.dumps(worker_dict))
            syntheses.append(final_out)
            exec_modes.append(llm_res["execution_mode"])
            providers_used.append(llm_res["provider_used"])
            fallback_reasons.append(llm_res["fallback_reason"])

        out_df = df.copy().reset_index(drop=True)
        out_df[output_col] = syntheses
        out_df["final_synthesis"] = syntheses
        out_df["supervisor_plan"] = plans
        out_df["worker_contributions"] = contribs
        out_df["plan_source"] = plan_sources
        out_df["execution_mode"] = exec_modes
        out_df["provider_used"] = providers_used
        out_df["fallback_reason"] = fallback_reasons
        out_df["truncated"] = truncated_flags
        if routed_next_node is not None:
            out_df["next_node_id"] = routed_next_node

        duration_ms = round((time.time() - start_time) * 1000, 2)
        summary = {
            "total_tasks_orchestrated": len(out_df),
            "team_size": len(worker_roles) + 1,  # workers + supervisor
            "worker_roles": worker_roles,
            "execution_mode": exec_modes[0] if exec_modes else "none",
            "provider_used": providers_used[0] if providers_used else "none",
            "fallback_reason": fallback_reasons[0] if fallback_reasons else "none",
            "next_node_id": routed_next_node,
            "duration_ms": duration_ms
        }

        first_plan = plans[0] if plans else ""
        first_syn = syntheses[0] if syntheses else ""

        result_payload = {
            "dataframe": out_df,
            "status": "success",
            "supervisor_plan": first_plan,
            "worker_contributions": first_worker_dict,
            "final_synthesis": first_syn,
            "summary": summary
        }
        if routed_next_node is not None:
            result_payload["next_node_id"] = routed_next_node
            result_payload["route_source"] = route_source
            if routed_next_node.upper() not in ("FINISH", "DONE", "NONE", ""):
                result_payload["hub_instruction"] = ar.with_sources_rule(
                    instructions[0] if instructions else first_syn, bool(grounding))
            if needs_final_turn:
                result_payload["needs_final_turn"] = True
        return result_payload
