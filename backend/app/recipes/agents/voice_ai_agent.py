"""
Voice AI Agent (Vapi / Bland / Retell) Recipe.
(Agents & LLM Orchestration -> Core Agents)

Initiates live two-way conversational AI phone calls via Vapi, Bland AI, or Retell AI.

- A call that can't be placed fails the node (and the run), unless Demo Mode is on or the
  'simulation' provider is chosen; simulated calls are labelled as such and never "answered".
- A placed call is "queued": whether it was answered is only known when it ends. Bland and Vapi
  then post the transcript to /api/v1/voice/callback/{token} (backend/app/voice), where it is
  stored in call_transcripts.
- At most "Max Calls per Run" calls per run; a number is never dialled twice in one run, including
  when the node runs again inside an agent loop.
"""

import os
import json
import time
from typing import Any, Dict, List, Optional

import httpx
import pandas as pd

from backend.app.recipes.base.recipe import BaseRecipe
from backend.app.core.tenant_context import get_current_tenant_id
from backend.app.voice.callbacks import callback_url, make_callback_token
from backend.app.recipes.agents.llm_client import (
    _get_env_or_setting,
    _classify_http_error,
    _classify_exception,
    worker_description_prop,
)


def normalise_phone(raw: Any, default: str = "") -> str:
    """A phone number in E.164 form (+ and 8-15 digits), or "" when it can't be one.
    Accepts "+1(501)613-3988", "+1 501 613 3988", "0044 20 7946 0000", "15016133988", 15016133988.0."""
    text = str(raw if raw is not None else "").strip()
    if text in ("", "nan", "None"):
        text = str(default or "").strip()
    if text.lower().startswith("tel:"):
        text = text[4:]
    if text.endswith(".0") and text[:-2].replace("+", "").isdigit():
        text = text[:-2]
    plus = text.startswith("+")
    digits = "".join(ch for ch in text if ch.isdigit())
    if not plus and digits.startswith("00"):
        digits, plus = digits[2:], True       # international prefix 00 = +
    if not 8 <= len(digits) <= 15:
        return ""
    return f"+{digits}"


class VoiceAiAgentRecipe(BaseRecipe):
    recipe_id = "voice_ai_agent"
    name = "Voice AI Agent (Vapi / Bland / Retell)"
    version = "1.0.0"
    category = "Agents & LLM Orchestration"
    group = "Agents & LLM Orchestration"
    subgroup = "Core Agents"
    media_type = "agents"
    description = "Places two-way conversational AI phone calls via Vapi, Bland AI, or Retell AI; transcripts arrive when each call ends (Bland, Vapi)."
    input_types = ["dataframe"]
    output_types = ["dataframe"]

    def get_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "provider": {
                    "type": "string",
                    "title": "Voice AI Provider",
                    "input_type": "dropdown",
                    "enum": ["vapi", "bland", "retell", "simulation"],
                    "default": "vapi",
                    "description": "External Voice AI provider ('vapi', 'bland', 'retell') or 'simulation' for offline demo."
                },
                "api_key": {
                    "type": "string",
                    "title": "API Key (Optional if set in .env)",
                    "input_type": "password",
                    "default": "",
                    "description": "Provider API key. Falls back to VAPI_API_KEY, BLAND_API_KEY, or RETELL_API_KEY in .env.",
                    "visible_when": {"field": "provider", "not_equals": "simulation"},
                },
                "assistant_id": {
                    "type": "string",
                    "title": "Assistant / Agent ID (Vapi / Retell)",
                    "default": "",
                    "description": "Assistant ID (Vapi) or Agent ID (Retell). Not used for Bland AI.",
                    "visible_when": {"field": "provider", "not_equals": "bland"},
                },
                "phone_number_id": {
                    "type": "string",
                    "title": "Caller Phone / Phone Number ID",
                    "default": "",
                    "description": "Outbound caller number (optional for Bland) or Vapi phoneNumberId.",
                    "visible_when": {"field": "provider", "not_equals": "simulation"},
                },
                "phone_column": {
                    "type": "string",
                    "title": "Lead Phone Column",
                    "default": "phone",
                    "description": "Column with the lead's phone number, country code included. Brackets, spaces and dashes are removed before dialling (+1(501)613-3988 becomes +15016133988).",
                    "visible_when": {"field": "provider", "not_equals": "simulation"},
                },
                "default_phone": {
                    "type": "string",
                    "title": "Fallback Phone Number",
                    "default": "",
                    "description": "Used if phone_column is absent from input.",
                    "visible_when": {"field": "provider", "not_equals": "simulation"},
                },
                "task_column": {
                    "type": "string",
                    "title": "Call Script / Instruction Column",
                    "default": "",
                    "description": "Optional column holding per-lead call instructions.",
                    "visible_when": {"field": "provider", "not_equals": "simulation"},
                },
                "system_prompt": {
                    "type": "string",
                    "title": "Voice Agent Prompt / Goal",
                    "input_type": "textarea",
                    "default": "You are a friendly sales qualification agent. Confirm budget, timeline, and offer to book a viewing.",
                    "description": "The voice agent's script: persona, company, goal, any notices (e.g. that the call is recorded). A hub's instruction in an agent loop, or the Call Script column, is added to it as the task for that call.",
                    "visible_when": {"field": "provider", "not_equals": "simulation"},
                },
                "first_message": {
                    "type": "string",
                    "title": "Opening Greeting",
                    "default": "Hi! Calling to follow up on your inquiry. Do you have a quick minute?",
                    "description": "First sentence spoken when the lead answers.",
                    "visible_when": {"field": "provider", "not_equals": "simulation"},
                },
                "language": {
                    "type": "string",
                    "title": "Language",
                    "default": "en",
                    "description": "Spoken language code (e.g. en, ar, es).",
                    "visible_when": {"field": "provider", "not_equals": "simulation"},
                },
                "max_calls_per_run": {
                    "type": "integer",
                    "title": "Max Calls per Run",
                    "default": 5,
                    "minimum": 1,
                    "maximum": 500,
                    "description": "Real, paid calls placed per run at most. Rows beyond it are skipped (call_status = skipped_limit).",
                },
                "save_transcripts": {
                    "type": "boolean",
                    "title": "Save Transcripts",
                    "default": True,
                    "description": "Bland and Vapi send the transcript, summary and duration to this server when each call ends; they are stored per tenant (GET /api/v1/voice/calls).",
                },
                "record_calls": {
                    "type": "boolean",
                    "title": "Record Calls (Bland)",
                    "default": False,
                    "description": "Ask Bland to record the call and include a recording link. Tell the person they are being recorded where the law requires it.",
                },
                "demo_mode": {
                    "type": "boolean",
                    "title": "Demo Mode (simulate failed calls)",
                    "default": False,
                    "description": "Off: a call that can't be placed (no key, no credit, blocked country) fails the node. On: it is replaced by a clearly labelled simulated call.",
                },
                **worker_description_prop("Calls leads via Voice AI (Vapi/Bland/Retell) to qualify them; the transcript is stored when each call ends."),
            },
            "required": ["provider"]
        }

    def validate_config(self, config: Dict[str, Any]) -> List[str]:
        prov = str(config.get("provider", "vapi")).strip().lower()
        if prov not in ("vapi", "bland", "retell", "simulation"):
            return [f"Unsupported Voice AI provider '{prov}'. Must be 'vapi', 'bland', 'retell', or 'simulation'."]
        return []

    def _resolve_api_key(self, provider: str, config: Dict[str, Any]) -> str:
        explicit = str(config.get("api_key") or "").strip()
        if explicit and not (set(explicit) <= {"•", "*"}):
            return explicit
        env_map = {
            "vapi": "VAPI_API_KEY",
            "bland": "BLAND_API_KEY",
            "retell": "RETELL_API_KEY",
        }
        return _get_env_or_setting(env_map.get(provider, ""))

    def _dispatch_call(
        self,
        provider: str,
        api_key: str,
        to_number: str,
        prompt: str,
        first_message: str,
        assistant_id: str,
        phone_number_id: str,
        language: str,
        callback: Optional[str] = None,
        record: bool = False,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if provider == "simulation":
            return {"ok": False, "reason": "Offline simulation mode explicitly selected"}
        if not api_key:
            return {"ok": False, "reason": f"Missing {provider.upper()}_API_KEY in .env or node config"}
        if not to_number:
            return {"ok": False, "reason": "Missing destination phone number"}

        try:
            if provider == "vapi":
                payload: Dict[str, Any] = {
                    "customer": {"number": to_number},
                }
                if phone_number_id:
                    payload["phoneNumberId"] = phone_number_id
                server = {"server": {"url": callback}, "serverMessages": ["end-of-call-report"]} if callback else {}
                if assistant_id:
                    payload["assistantId"] = assistant_id
                    if server:
                        payload["assistantOverrides"] = server
                else:
                    payload["assistant"] = {
                        "firstMessage": first_message,
                        "model": {"provider": "openai", "model": "gpt-4o-mini", "messages": [{"role": "system", "content": prompt}]},
                        **server,
                    }
                resp = httpx.post(
                    "https://api.vapi.ai/call",
                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                    json=payload,
                    timeout=15.0,
                )
                if resp.status_code in (200, 201):
                    data = resp.json()
                    return {"ok": True, "call_id": data.get("id", ""), "call_status": data.get("status", "queued"), "raw": data}
                return {"ok": False, "reason": f"Vapi: {_classify_http_error(resp.status_code, resp.text)}"}

            if provider == "bland":
                payload = {
                    "phone_number": to_number,
                    "task": prompt,
                    "first_sentence": first_message,
                    "language": language,
                }
                if phone_number_id:
                    payload["from"] = phone_number_id
                if callback:
                    payload["webhook"] = callback
                if metadata:
                    payload["metadata"] = metadata
                if record:
                    payload["record"] = True
                resp = httpx.post(
                    "https://api.bland.ai/v1/calls",
                    headers={"authorization": api_key, "Content-Type": "application/json"},
                    json=payload,
                    timeout=15.0,
                )
                if resp.status_code in (200, 201):
                    data = resp.json()
                    # Bland answers {"status": "success"} meaning "request accepted", not a finished call.
                    return {"ok": True, "call_id": data.get("call_id", ""), "call_status": "queued", "raw": data}
                detail = resp.text[:180].strip() if resp.status_code == 400 else ""
                err_msg = _classify_http_error(resp.status_code, resp.text)
                return {"ok": False, "reason": f"Bland: {err_msg}" + (f" ({detail})" if detail else "")}

            if provider == "retell":
                payload = {
                    "to_number": to_number,
                    "from_number": phone_number_id,
                    "override_agent_id": assistant_id or None,
                    "retell_llm_dynamic_variables": {"task": prompt, "first_message": first_message},
                }
                payload = {k: v for k, v in payload.items() if v is not None and v != ""}
                resp = httpx.post(
                    "https://api.retellai.com/v2/create-phone-call",
                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                    json=payload,
                    timeout=15.0,
                )
                if resp.status_code in (200, 201):
                    data = resp.json()
                    return {"ok": True, "call_id": data.get("call_id", ""), "call_status": data.get("call_status", "registered"), "raw": data}
                return {"ok": False, "reason": f"Retell: {_classify_http_error(resp.status_code, resp.text)}"}

        except Exception as exc:
            return {"ok": False, "reason": f"{provider.capitalize()}: {_classify_exception(exc)}"}

        return {"ok": False, "reason": f"Unsupported provider: {provider}"}

    def execute(self, inputs: Dict[str, Any], config: Dict[str, Any], context: Optional[Any] = None) -> Dict[str, Any]:
        start_time = time.time()
        raw_input = next((inputs[k] for k in ("dataframe", "input", "df", "data") if k in inputs and inputs[k] is not None), None)

        if isinstance(raw_input, pd.DataFrame):
            df = raw_input.copy()
        elif isinstance(raw_input, list):
            df = pd.DataFrame(raw_input)
        elif isinstance(raw_input, dict) and "records" in raw_input:
            df = pd.DataFrame(raw_input["records"])
        elif isinstance(raw_input, dict):
            df = pd.DataFrame([raw_input])
        else:
            df = pd.DataFrame([{"phone": config.get("default_phone") or "+14155550100", "name": "Demo Lead"}])

        if df.empty:
            out_df = pd.DataFrame(columns=["call_id", "call_status", "call_answered", "call_summary", "execution_mode", "provider_used", "fallback_reason"])
            return {"dataframe": out_df, "status": "success", "summary": {"total_calls": 0}}

        provider = str(config.get("provider") or "vapi").strip().lower()
        api_key = self._resolve_api_key(provider, config)
        assistant_id = str(config.get("assistant_id") or "").strip()
        phone_number_id = str(config.get("phone_number_id") or "").strip()
        phone_col = str(config.get("phone_column") or "phone").strip()
        default_phone = str(config.get("default_phone") or "").strip()
        task_col = str(config.get("task_column") or "").strip()
        base_prompt = str(config.get("system_prompt") or "Qualify lead budget and timeline.").strip()
        first_message = str(config.get("first_message") or "Hi! Calling to follow up on your inquiry.").strip()
        language = str(config.get("language") or "en").strip()
        from backend.app.recipes.agents import agent_routing as _ar
        hub_instr = _ar.hub_instruction(context) if isinstance(context, dict) else ""  # without the sources-only tag

        demo_mode = bool(config.get("demo_mode", False)) or provider == "simulation"
        try:
            max_calls = max(1, min(500, int(config.get("max_calls_per_run", 5))))
        except (TypeError, ValueError):
            max_calls = 5
        ctx = context if isinstance(context, dict) else {}
        node_id = str(ctx.get("current_node_id") or "voice_ai_agent")
        # Numbers this node already dialled in this run (kept in the run's shared context, so a hub
        # routing back to this node in an agent loop doesn't call the same people again).
        dialled: List[str] = ctx.setdefault("voice_dialled", {}).setdefault(node_id, []) if isinstance(context, dict) else []

        callback = None
        transcript_status = "not_requested"
        if bool(config.get("save_transcripts", True)) and not demo_mode:
            if provider in ("bland", "vapi"):
                token = make_callback_token(get_current_tenant_id(), ctx.get("workflow_id"), ctx.get("execution_id"), node_id, provider)
                callback = callback_url(token)
                transcript_status = "pending" if callback else "no_public_https_url"
            else:
                transcript_status = "unsupported_provider"
        record = bool(config.get("record_calls", False))

        call_ids, statuses, summaries, modes, providers_used, reasons, tr_status = [], [], [], [], [], [], []
        failures: List[str] = []
        placed: List[str] = []

        def _row(call_id, status, summary, mode, prov, reason, tstat):
            call_ids.append(call_id)
            statuses.append(status)
            summaries.append(summary)
            modes.append(mode)
            providers_used.append(prov)
            reasons.append(reason)
            tr_status.append(tstat)

        for idx, row in df.iterrows():
            raw_num = row.get(phone_col) if phone_col in df.columns else default_phone
            to_num = normalise_phone(raw_num, default_phone)
            row_prompt = str(row.get(task_col) or "").strip() if (task_col and task_col in df.columns) else ""
            # Your prompt stays the script (persona, company, notices); a hub's instruction or the
            # row's own instruction is added as the task for this particular call.
            task = hub_instr or row_prompt
            active_prompt = f"{base_prompt}\n\nTask for this call: {task}" if task else base_prompt

            if not to_num:
                raw_txt = str(raw_num if raw_num is not None else "").strip()
                if raw_txt and raw_txt not in ("nan", "None"):
                    _row("", "skipped_invalid_number", f"'{raw_txt}' is not a valid phone number.", "SKIPPED", provider,
                         "Invalid phone number", "none")
                else:
                    _row("", "skipped_no_number", "No phone number in this row.", "SKIPPED", provider, "No phone number", "none")
                continue
            if to_num in dialled:
                _row("", "skipped_already_called", f"{to_num} was already called in this run.", "SKIPPED", provider,
                     "Already called in this run", "none")
                continue
            if len(placed) >= max_calls:
                _row("", "skipped_limit", f"Max Calls per Run ({max_calls}) reached; {to_num} not called.", "SKIPPED",
                     provider, f"Max Calls per Run = {max_calls}", "none")
                continue

            res = self._dispatch_call(
                provider=provider,
                api_key=api_key,
                to_number=to_num,
                prompt=active_prompt,
                first_message=first_message,
                assistant_id=assistant_id,
                phone_number_id=phone_number_id,
                language=language,
                callback=callback,
                record=record,
                metadata={"workflow_id": ctx.get("workflow_id"), "execution_id": ctx.get("execution_id"), "node_id": node_id},
            )
            if res.get("ok"):
                placed.append(res["call_id"])
                dialled.append(to_num)
                _row(res["call_id"], res.get("call_status") or "queued",
                     f"Placed live {provider} call {res['call_id']} to {to_num}; outcome and transcript arrive when the call ends.",
                     "ONLINE_LIVE", provider, "None (Live Voice AI)", transcript_status)
            elif demo_mode:
                _row(f"sim_{provider}_{idx + 1}", "simulated",
                     f"[Simulated - no real call] {provider} call to {to_num}. Prompt: {active_prompt[:120]}",
                     "OFFLINE_FALLBACK", "offline_simulation", res.get("reason", "Demo Mode"), "none")
            else:
                failures.append(f"{to_num}: {res.get('reason', 'unknown error')}")
                _row("", "failed", f"Call to {to_num} could not be placed: {res.get('reason')}", "FAILED", provider,
                     res.get("reason", "unknown error"), "none")

        if failures:
            already = f" {len(placed)} call(s) WERE placed: {', '.join(placed)}." if placed else ""
            raise RuntimeError(
                f"Voice AI: {len(failures)} call(s) could not be placed. First: {failures[0]}.{already} "
                "Fix the provider setup, or turn on Demo Mode to simulate."
            )

        out_df = df.copy().reset_index(drop=True)
        out_df["call_id"] = call_ids
        out_df["call_status"] = statuses
        # Unknown until the call ends: the provider's end-of-call report says whether a person answered.
        out_df["call_answered"] = [None] * len(out_df)
        out_df["call_summary"] = summaries
        out_df["execution_mode"] = modes
        out_df["provider_used"] = providers_used
        out_df["fallback_reason"] = reasons
        out_df["transcript_status"] = tr_status

        duration_ms = round((time.time() - start_time) * 1000, 2)
        skipped = sum(1 for st in statuses if st.startswith("skipped"))
        return {
            "dataframe": out_df,
            "status": "success",
            "answer": summaries[0] if summaries else "",
            "summary": {
                "total_calls": len(out_df),
                "calls_placed": len(placed),
                "calls_simulated": statuses.count("simulated"),
                "calls_skipped": skipped,
                "transcripts": transcript_status,
                "execution_mode": modes[0] if modes else "none",
                "provider_used": providers_used[0] if providers_used else "none",
                "fallback_reason": reasons[0] if reasons else "none",
                "duration_ms": duration_ms,
            },
        }
