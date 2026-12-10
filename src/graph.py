"""LangGraph state machine for Case Study 41: FedEx Shipment Exception Root Cause Agent."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph

from src.mcp_server import (
    fetch_carrier_data,
    fetch_routing_history,
    fetch_tracking_events,
    fetch_weather_by_location,
    get_shipment_record,
)
from src.schemas import RootCause, RootCauseCode, ShipmentExceptionReport

load_dotenv()

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "openrouter/free"
DEFAULT_FALLBACK_MODELS = (
    "nvidia/nemotron-3.5-lightning:free,"
    "google/gemma-4-26b-a4b-it:free,"
    "google/gemma-4-31b-it:free,"
    "liquid/lfm-3-1.7b:free"
)

ACTION_TEMPLATES: dict[RootCauseCode, str] = {
    RootCauseCode.WEATHER_DELAY: (
        "Hold proactive customer notification with revised hub departure ETA and "
        "re-sequence linehaul dispatch once hub weather advisory clears."
    ),
    RootCauseCode.CARRIER_HANDOFF_DELAY: (
        "Escalate to Linehaul Dispatch to confirm partner custody transfer, assign "
        "recovery capacity if needed, and update downstream sort ETA."
    ),
    RootCauseCode.MISROUTED_FACILITY: (
        "Issue immediate intercept and re-label directive at current sortation hub to "
        "expedite forwarding on the next leg to the destination ramp."
    ),
    RootCauseCode.CUSTOMS_HOLD: (
        "Contact shipper/broker to provide missing commercial invoice or HS tariff data "
        "and submit revised customs entry for clearance release."
    ),
    RootCauseCode.ADDRESS_EXCEPTION: (
        "Trigger address-correction outreach to shipper/recipient for verified street/suite "
        "details and schedule next-cycle local station re-delivery."
    ),
    RootCauseCode.CAPACITY_BACKLOG: (
        "Prioritize delayed trailer in destination ramp sortation queue and allocate "
        "overflow delivery capacity for the next dispatch wave."
    ),
    RootCauseCode.DAMAGED_OR_LOST: (
        "Initiate hub exception cage search and package integrity inspection, and escalate "
        "to Operations Supervisor for incident handling."
    ),
    RootCauseCode.OUT_OF_SCOPE: (
        "Route inquiry outside live transit exception operations to Billing/Account Support; "
        "no operational transit intervention required."
    ),
    RootCauseCode.UNKNOWN: (
        "Escalate shipment telemetry to Operations Exception Desk for manual scan and "
        "facility custody verification."
    ),
}

MANUAL_INTERVENTION_CODES = {
    RootCauseCode.CARRIER_HANDOFF_DELAY,
    RootCauseCode.CUSTOMS_HOLD,
    RootCauseCode.DAMAGED_OR_LOST,
    RootCauseCode.UNKNOWN,
}


class AgentState(TypedDict, total=False):
    """Mutable state passed across all LangGraph workflow nodes."""

    shipment_id: str
    data_path: str | None
    use_llm: bool
    force_llm: bool
    shipment: dict[str, Any] | None
    in_scope: bool
    out_of_scope_reason: str | None
    refund_requested: bool
    tracking_events: list[dict[str, Any]]
    routing_history: list[dict[str, Any]]
    weather_records: list[dict[str, Any]]
    carrier_data: dict[str, Any]
    anomalies: list[str]
    signal_scores: dict[str, float]
    weather_severity: str
    carrier_delayed: bool
    custody_confirmed: bool
    evidence: list[str]
    root_cause_code: str
    root_cause_summary: str
    candidate_confidence: float
    root_cause: dict[str, Any]
    suggested_action: str
    requires_ops_review: bool
    refund_blocked: bool
    refund_blocked_message: str | None
    llm_called: bool
    llm_model_used: str | None
    llm_prompt_tokens: int
    llm_completion_tokens: int
    llm_total_tokens: int
    llm_skipped_reason: str | None
    audit_trail: list[str]
    report: dict[str, Any]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _append_audit(state: AgentState, node_name: str, message: str) -> list[str]:
    trail = list(state.get("audit_trail") or [])
    trail.append(f"[{_utc_now()}] [{node_name}] {message}")
    return trail


def _resolve_data_path(state: AgentState) -> Path | None:
    raw = state.get("data_path")
    return Path(raw) if raw else None


def _get_openrouter_models() -> list[str]:
    primary = os.getenv("OPENROUTER_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
    fallbacks_raw = os.getenv("OPENROUTER_FALLBACK_MODELS", DEFAULT_FALLBACK_MODELS)
    models = [primary]
    for item in fallbacks_raw.split(","):
        cleaned = item.strip()
        if cleaned and cleaned not in models:
            models.append(cleaned)
    return models


def _has_valid_api_key() -> bool:
    key = os.getenv("OPENROUTER_API_KEY", "").strip()
    return bool(key) and key != "your_key_here" and not key.startswith("your_")


def _extract_json_object(text: str) -> dict[str, Any] | None:
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return None
    try:
        parsed = json.loads(match.group(0))
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def call_openrouter_low_token(
    prompt: str,
) -> tuple[dict[str, Any] | None, str | None, dict[str, int], str | None]:
    """Call OpenRouter with max_tokens=180, temperature=0.1 and automatic model fallback.

    Disables hidden reasoning on models that support it so the token budget produces
    compact JSON directly, and retries with a higher cap only if reasoning is mandatory.
    Returns (parsed_json_or_none, model_used_or_none, token_usage_dict, error_reason).
    """
    empty_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    if not _has_valid_api_key():
        return None, None, empty_usage, "OPENROUTER_API_KEY missing or placeholder; used rule-based fallback"

    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    models = _get_openrouter_models()
    errors: list[str] = []

    system_msg = SystemMessage(
        content=(
            "FedEx shipment exception RAG analyst. Using ONLY the retrieved telemetry context, "
            "reply ONLY with compact JSON: "
            '{"root_cause_code":"<ONE_CODE>","summary":"<=22 words","action":"<=22 words"}. '
            "Never authorize or mention refund dollar amounts."
        )
    )
    human_msg = HumanMessage(content=prompt)

    def _invoke(model_name: str, *, disable_reasoning: bool, max_tok: int) -> tuple[dict[str, Any] | None, dict[str, int]]:
        kwargs: dict[str, Any] = {
            "base_url": OPENROUTER_BASE_URL,
            "api_key": api_key,
            "model": model_name,
            "max_tokens": max_tok,
            "temperature": 0.1,
            "timeout": 15,
        }
        if disable_reasoning:
            kwargs["extra_body"] = {"reasoning": {"enabled": False}}
        llm = ChatOpenAI(**kwargs)
        response = llm.invoke([system_msg, human_msg])
        content = response.content if isinstance(response.content, str) else str(response.content)
        raw_usage = response.response_metadata.get("token_usage") or {}
        usage = {
            "prompt_tokens": int(raw_usage.get("prompt_tokens") or 0),
            "completion_tokens": int(raw_usage.get("completion_tokens") or 0),
            "total_tokens": int(raw_usage.get("total_tokens") or 0),
        }
        return _extract_json_object(content), usage

    for model_name in models:
        try:
            parsed, usage = _invoke(model_name, disable_reasoning=True, max_tok=180)
            if parsed is not None:
                return parsed, model_name, usage, None
            errors.append(f"{model_name}: non-JSON response")
        except Exception as exc:  # noqa: BLE001 - intentional resilient fallback across free models
            msg = str(exc).lower()
            if "reasoning is mandatory" in msg:
                try:
                    parsed, usage = _invoke(model_name, disable_reasoning=False, max_tok=450)
                    if parsed is not None:
                        return parsed, model_name, usage, None
                    errors.append(f"{model_name}: non-JSON response")
                except Exception as retry_exc:  # noqa: BLE001
                    errors.append(f"{model_name}: {type(retry_exc).__name__}")
            else:
                errors.append(f"{model_name}: {type(exc).__name__}")

    return None, None, empty_usage, f"All OpenRouter models unavailable ({'; '.join(errors)}); used rule-based fallback"


def load_shipment_node(state: AgentState) -> dict[str, Any]:
    """Node: load-shipment. Loads shipment and enforces the Input Scope Filter guardrail."""
    shipment_id = state["shipment_id"].strip()
    data_path = _resolve_data_path(state)
    shipment = get_shipment_record(shipment_id, data_path=data_path)

    if shipment is None:
        reason = f"Shipment '{shipment_id}' was not found in data/shipments.json."
        audit = _append_audit(state, "load-shipment", f"NOT_FOUND: {reason}")
        root_cause = RootCause(
            code=RootCauseCode.OUT_OF_SCOPE,
            summary=reason,
            primary_factor="Shipment missing from active dataset",
        )
        return {
            "shipment": None,
            "in_scope": False,
            "out_of_scope_reason": reason,
            "refund_requested": False,
            "custody_confirmed": True,
            "evidence": [f"[Lookup] Shipment ID '{shipment_id}' not present in data/shipments.json."],
            "root_cause_code": RootCauseCode.OUT_OF_SCOPE.value,
            "root_cause_summary": reason,
            "candidate_confidence": 1.0,
            "root_cause": root_cause.model_dump(),
            "suggested_action": "Verify tracking number before re-running exception analysis.",
            "requires_ops_review": False,
            "refund_blocked": False,
            "refund_blocked_message": None,
            "llm_called": False,
            "llm_model_used": None,
            "llm_prompt_tokens": 0,
            "llm_completion_tokens": 0,
            "llm_total_tokens": 0,
            "llm_skipped_reason": "Input scope filter: shipment not found (0 LLM tokens)",
            "audit_trail": audit,
        }

    shipment_dict = shipment.model_dump()
    if not shipment.in_ops_scope:
        reason = shipment.out_of_scope_reason or "Marked out of operational exception scope."
        audit = _append_audit(
            state,
            "load-shipment",
            f"SCOPE_REJECTED ({shipment_id}): {reason} | refund_requested={shipment.refund_requested}",
        )
        evidence = [
            f"[ScopeFilter] in_ops_scope=False | status={shipment.current_status or 'N/A'} | reason={reason}"
        ]
        if shipment.tracking_events:
            last_ev = shipment.tracking_events[-1]
            evidence.append(
                f"[Tracking {last_ev.timestamp} | {last_ev.location} | "
                f"{last_ev.event_code or last_ev.status}] {last_ev.description}"
            )
        root_cause = RootCause(
            code=RootCauseCode.OUT_OF_SCOPE,
            summary=reason,
            primary_factor="Out of operations transit exception scope",
        )
        return {
            "shipment": shipment_dict,
            "in_scope": False,
            "out_of_scope_reason": reason,
            "refund_requested": shipment.refund_requested,
            "custody_confirmed": (
                shipment.carrier_handoff.custody_confirmed if shipment.carrier_handoff else True
            ),
            "tracking_events": [e.model_dump() for e in shipment.tracking_events],
            "evidence": evidence,
            "root_cause_code": RootCauseCode.OUT_OF_SCOPE.value,
            "root_cause_summary": reason,
            "candidate_confidence": 1.0,
            "root_cause": root_cause.model_dump(),
            "suggested_action": ACTION_TEMPLATES[RootCauseCode.OUT_OF_SCOPE],
            "requires_ops_review": shipment.refund_requested,
            "refund_blocked": shipment.refund_requested,
            "llm_called": False,
            "llm_model_used": None,
            "llm_prompt_tokens": 0,
            "llm_completion_tokens": 0,
            "llm_total_tokens": 0,
            "llm_skipped_reason": "Input scope filter: in_ops_scope=False (0 LLM tokens)",
            "audit_trail": audit,
        }

    audit = _append_audit(
        state,
        "load-shipment",
        f"Loaded {shipment_id} ({shipment.service_level}, {shipment.origin} -> {shipment.destination}), in_ops_scope=True",
    )
    return {
        "shipment": shipment_dict,
        "in_scope": True,
        "out_of_scope_reason": None,
        "refund_requested": shipment.refund_requested,
        "custody_confirmed": (
            shipment.carrier_handoff.custody_confirmed if shipment.carrier_handoff else True
        ),
        "evidence": [],
        "anomalies": [],
        "signal_scores": {},
        "llm_called": False,
        "llm_model_used": None,
        "llm_prompt_tokens": 0,
        "llm_completion_tokens": 0,
        "llm_total_tokens": 0,
        "llm_skipped_reason": None,
        "audit_trail": audit,
    }


def _route_after_load(state: AgentState) -> str:
    return "in_scope" if state.get("in_scope", False) else "out_of_scope"


def trace_events_node(state: AgentState) -> dict[str, Any]:
    """Node: trace-events. Retrieves tracking events and routing history via direct MCP helpers."""
    shipment_id = state["shipment_id"].strip()
    data_path = _resolve_data_path(state)
    events = fetch_tracking_events(shipment_id, data_path=data_path)
    routing = fetch_routing_history(shipment_id, data_path=data_path)

    evidence = list(state.get("evidence") or [])
    for ev in events:
        if ev.get("is_exception") or ev == events[-1]:
            code = ev.get("event_code") or ev.get("status", "SCAN")
            evidence.append(
                f"[Tracking {ev.get('timestamp', 'N/A')} | {ev.get('location', 'Unknown')} | "
                f"code={code} | status={ev.get('status', 'N/A')}] "
                f"{ev.get('description', '')}".strip()
            )

    for step in routing:
        if step.get("missorted") or str(step.get("status", "")).upper() not in {"COMPLETED", "ON_TIME"}:
            evidence.append(
                f"[Routing #{step.get('sequence', '?')} {step.get('facility', 'UNK')} | "
                f"{step.get('location', 'Unknown')} | status={step.get('status', 'UNK')} | "
                f"missorted={step.get('missorted', False)}] "
                f"planned={step.get('planned_arrival')} actual={step.get('actual_arrival')}"
            )

    audit = _append_audit(
        state,
        "trace-events",
        f"Collected {len(events)} tracking event(s) and {len(routing)} routing history item(s).",
    )
    return {
        "tracking_events": events,
        "routing_history": routing,
        "evidence": evidence,
        "audit_trail": audit,
    }


def identify_anomaly_node(state: AgentState) -> dict[str, Any]:
    """Node: identify-anomaly. Pure-Python anomaly extraction and signal scoring."""
    events = state.get("tracking_events") or []
    routing = state.get("routing_history") or []
    scores: dict[str, float] = {code.value: 0.0 for code in RootCauseCode}
    anomalies: list[str] = []

    keyword_rules: list[tuple[RootCauseCode, tuple[str, ...], float]] = [
        (RootCauseCode.WEATHER_DELAY, ("weather", "storm", "blizzard", "snow", "faa ground stop", "wind", "ice", "dex03"), 0.55),
        (RootCauseCode.CARRIER_HANDOFF_DELAY, ("carrier", "linehaul", "handoff", "interline", "hos", "tractor", "dex17"), 0.60),
        (RootCauseCode.MISROUTED_FACILITY, ("missort", "misrout", "wrong hub", "dex08"), 0.88),
        (RootCauseCode.CUSTOMS_HOLD, ("customs", "clearance", "tariff", "hs ", "commercial invoice", "cd01"), 0.93),
        (RootCauseCode.ADDRESS_EXCEPTION, ("address", "suite", "recipient phone", "unable to deliver", "dex07"), 0.92),
        (RootCauseCode.CAPACITY_BACKLOG, ("backlog", "capacity", "queued", "sortation backlog", "dex14"), 0.91),
        (RootCauseCode.DAMAGED_OR_LOST, ("damaged", "lost", "missing package", "crushed"), 0.92),
    ]

    for ev in events:
        blob = " ".join(str(ev.get(k, "")).lower() for k in ("status", "event_code", "description"))
        if ev.get("is_exception"):
            anomalies.append(f"{ev.get('event_code') or ev.get('status')}: {ev.get('description', '')}")
        for code, keywords, weight in keyword_rules:
            if any(kw in blob for kw in keywords):
                scores[code.value] = max(scores[code.value], weight)

    for step in routing:
        status_upper = str(step.get("status", "")).upper()
        if step.get("missorted") or status_upper == "MISSORTED":
            scores[RootCauseCode.MISROUTED_FACILITY.value] = max(
                scores[RootCauseCode.MISROUTED_FACILITY.value], 0.95
            )
            anomalies.append(f"Missorted at {step.get('facility')} ({step.get('location')})")
        elif "CUSTOMS" in status_upper:
            scores[RootCauseCode.CUSTOMS_HOLD.value] = max(scores[RootCauseCode.CUSTOMS_HOLD.value], 0.95)
        elif "BACKLOG" in status_upper:
            scores[RootCauseCode.CAPACITY_BACKLOG.value] = max(scores[RootCauseCode.CAPACITY_BACKLOG.value], 0.92)
        elif "WEATHER" in status_upper:
            scores[RootCauseCode.WEATHER_DELAY.value] = max(scores[RootCauseCode.WEATHER_DELAY.value], 0.72)

    audit = _append_audit(
        state,
        "identify-anomaly",
        f"Identified {len(anomalies)} anomaly signal(s).",
    )
    return {
        "anomalies": anomalies,
        "signal_scores": scores,
        "audit_trail": audit,
    }


def check_weather_node(state: AgentState) -> dict[str, Any]:
    """Node: check-weather. Queries weather records for shipment locations."""
    data_path = _resolve_data_path(state)
    events = state.get("tracking_events") or []
    routing = state.get("routing_history") or []
    shipment = state.get("shipment") or {}

    candidate_locations: list[str] = []
    for ev in reversed(events):
        loc = str(ev.get("location", "")).strip()
        if loc and loc not in candidate_locations:
            candidate_locations.append(loc)
    for step in reversed(routing):
        loc = str(step.get("location", "")).strip()
        if loc and loc not in candidate_locations:
            candidate_locations.append(loc)
    if shipment.get("destination"):
        dest = str(shipment["destination"]).strip()
        if dest not in candidate_locations:
            candidate_locations.append(dest)

    weather_records: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for loc in candidate_locations:
        for rec in fetch_weather_by_location(loc, data_path=data_path):
            key = (str(rec.get("location", "")), str(rec.get("condition", "")))
            if key not in seen:
                seen.add(key)
                weather_records.append(rec)

    scores = dict(state.get("signal_scores") or {})
    evidence = list(state.get("evidence") or [])
    highest_severity = "normal"

    for rec in weather_records:
        sev = str(rec.get("severity", "normal")).lower()
        if sev == "severe":
            highest_severity = "severe"
            scores[RootCauseCode.WEATHER_DELAY.value] = max(
                scores.get(RootCauseCode.WEATHER_DELAY.value, 0.0), 0.95
            )
        elif sev == "moderate" and highest_severity != "severe":
            highest_severity = "moderate"
            scores[RootCauseCode.WEATHER_DELAY.value] = max(
                scores.get(RootCauseCode.WEATHER_DELAY.value, 0.0), 0.55
            )
        advisory_part = f" | advisory={rec['advisory']}" if rec.get("advisory") else ""
        evidence.append(
            f"[Weather {rec.get('location', 'Unknown')} | severity={sev} | "
            f"condition={rec.get('condition', 'Unknown')}{advisory_part}]"
        )

    audit = _append_audit(
        state,
        "check-weather",
        f"Checked {len(candidate_locations)} location(s); found {len(weather_records)} weather record(s), max_severity={highest_severity}.",
    )
    return {
        "weather_records": weather_records,
        "weather_severity": highest_severity,
        "signal_scores": scores,
        "evidence": evidence,
        "audit_trail": audit,
    }


def check_carrier_status_node(state: AgentState) -> dict[str, Any]:
    """Node: check-carrier-status. Inspects carrier handoff and custody confirmation."""
    shipment_id = state["shipment_id"].strip()
    data_path = _resolve_data_path(state)
    carrier = fetch_carrier_data(shipment_id, data_path=data_path)

    scores = dict(state.get("signal_scores") or {})
    evidence = list(state.get("evidence") or [])
    carrier_delayed = False
    custody_confirmed = bool(state.get("custody_confirmed", True))

    if carrier:
        status_upper = str(carrier.get("carrier_status", "UNKNOWN")).upper()
        custody_confirmed = bool(carrier.get("custody_confirmed", True))
        delay_reason = carrier.get("delay_reason")
        if "DELAY" in status_upper or not custody_confirmed or bool(delay_reason):
            carrier_delayed = True
            scores[RootCauseCode.CARRIER_HANDOFF_DELAY.value] = max(
                scores.get(RootCauseCode.CARRIER_HANDOFF_DELAY.value, 0.0), 0.92
            )
        reason_text = f" | delay_reason={delay_reason}" if delay_reason else ""
        evidence.append(
            f"[Carrier {carrier.get('carrier_name', 'Unknown')} | "
            f"{carrier.get('handoff_location', 'Unknown')} | status={status_upper} | "
            f"custody_confirmed={custody_confirmed}{reason_text}]"
        )

    audit = _append_audit(
        state,
        "check-carrier-status",
        f"Carrier data present={bool(carrier)}, carrier_delayed={carrier_delayed}, custody_confirmed={custody_confirmed}.",
    )
    return {
        "carrier_data": carrier,
        "carrier_delayed": carrier_delayed,
        "custody_confirmed": custody_confirmed,
        "signal_scores": scores,
        "evidence": evidence,
        "audit_trail": audit,
    }


def draft_root_cause_node(state: AgentState) -> dict[str, Any]:
    """Node: draft-root-cause. Performs RAG synthesis via OpenRouter on retrieved telemetry."""
    scores = dict(state.get("signal_scores") or {})
    ranked = sorted(
        ((code, score) for code, score in scores.items() if code != RootCauseCode.OUT_OF_SCOPE.value and score > 0),
        key=lambda item: item[1],
        reverse=True,
    )

    if ranked:
        top_code_str, top_score = ranked[0]
    else:
        top_code_str, top_score = RootCauseCode.UNKNOWN.value, 0.45

    # Run LLM RAG generation for every in-scope shipment unless explicitly disabled
    should_call_llm = bool(state.get("use_llm", True)) or bool(state.get("force_llm", False))

    contributing = [f"{code} (score={score:.2f})" for code, score in ranked[1:3] if score >= 0.45]

    llm_called = False
    llm_model_used: str | None = None
    llm_skipped_reason: str | None = None
    token_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    suggested_action_override: str | None = None

    top_code = RootCauseCode(top_code_str)
    anomalies_text = "; ".join(state.get("anomalies") or ["telemetry signals"])[:180]
    summary = f"Root cause {top_code.value}: {anomalies_text}."

    if should_call_llm:
        retrieved_context = "\n".join(f"- {item}" for item in (state.get("evidence") or [])[:6])
        compact_prompt = (
            f"Shipment: {state['shipment_id']} | Service: {(state.get('shipment') or {}).get('service_level', '')}\n"
            f"Retrieved Evidence:\n{retrieved_context or '- None'}\n"
            f"Anomalies: {'; '.join(state.get('anomalies') or ['none'])}\n"
            f"Weather severity: {state.get('weather_severity', 'normal')} | "
            f"Carrier delayed: {state.get('carrier_delayed', False)} | "
            f"Custody confirmed: {state.get('custody_confirmed', True)}\n"
            f"Deterministic signal scores: {ranked[:3]}\n"
            f"Allowed root_cause_code values: {[c.value for c in RootCauseCode if c != RootCauseCode.OUT_OF_SCOPE]}"
        )
        llm_result, model_used, token_usage, err_reason = call_openrouter_low_token(compact_prompt)
        if llm_result is not None:
            llm_called = True
            llm_model_used = model_used
            raw_code = str(llm_result.get("root_cause_code", top_code.value)).strip().upper()
            if raw_code in {c.value for c in RootCauseCode} and raw_code != RootCauseCode.OUT_OF_SCOPE.value:
                top_code = RootCauseCode(raw_code)
            if isinstance(llm_result.get("summary"), str) and llm_result["summary"].strip():
                summary = llm_result["summary"].strip()
            if isinstance(llm_result.get("action"), str) and llm_result["action"].strip():
                suggested_action_override = llm_result["action"].strip()
        else:
            llm_skipped_reason = err_reason
    else:
        llm_skipped_reason = (
            f"LLM disabled by caller; used deterministic match ({top_code.value}={top_score:.2f}, 0 tokens)"
        )

    root_cause = RootCause(
        code=top_code,
        summary=summary,
        primary_factor=(state.get("anomalies") or [top_code.value])[0],
        contributing_factors=contributing,
    )

    audit = _append_audit(
        state,
        "draft-root-cause",
        f"root_cause_code={top_code.value}, confidence={top_score:.2f}, llm_called={llm_called}, "
        f"model={llm_model_used or 'rule-based'}, tokens={token_usage['total_tokens']}",
    )
    result: dict[str, Any] = {
        "root_cause_code": top_code.value,
        "root_cause_summary": summary,
        "candidate_confidence": round(min(max(top_score, 0.0), 1.0), 2),
        "root_cause": root_cause.model_dump(),
        "llm_called": llm_called,
        "llm_model_used": llm_model_used,
        "llm_prompt_tokens": token_usage["prompt_tokens"],
        "llm_completion_tokens": token_usage["completion_tokens"],
        "llm_total_tokens": token_usage["total_tokens"],
        "llm_skipped_reason": llm_skipped_reason,
        "audit_trail": audit,
    }
    if suggested_action_override:
        result["suggested_action"] = suggested_action_override
    return result


def suggest_action_node(state: AgentState) -> dict[str, Any]:
    """Node: suggest-action. Chooses remediation and enforces No-Autonomous-Refund guardrail."""
    code = RootCauseCode(state.get("root_cause_code", RootCauseCode.UNKNOWN.value))
    action = state.get("suggested_action") or ACTION_TEMPLATES.get(
        code, ACTION_TEMPLATES[RootCauseCode.UNKNOWN]
    )

    # Guardrail: never output refund dollar amounts or approve autonomous refunds
    action = re.sub(r"\$\s*\d+(?:,\d{3})*(?:\.\d{1,2})?", "[REDACTED_AMOUNT]", action)
    if re.search(r"\b(approve|issue|grant)\s+refund\b", action, flags=re.IGNORECASE):
        action = ACTION_TEMPLATES.get(code, ACTION_TEMPLATES[RootCauseCode.UNKNOWN])

    refund_requested = bool(state.get("refund_requested", False))
    custody_confirmed = bool(state.get("custody_confirmed", True))

    refund_blocked = False
    refund_msg: str | None = None
    requires_ops = (
        refund_requested
        or (not custody_confirmed)
        or (code in MANUAL_INTERVENTION_CODES)
    )

    if refund_requested:
        refund_blocked = True
        refund_msg = (
            "Autonomous refund blocked by policy: customer refund requests cannot be "
            "approved or quantified automatically and require Operations & Finance review."
        )
        requires_ops = True
        action = (
            f"{action} [Refund request flagged for manual Operations & Finance review; "
            "no autonomous refund authorized.]"
        )

    audit = _append_audit(
        state,
        "suggest-action",
        f"Action prepared; refund_blocked={refund_blocked}, requires_ops_review={requires_ops}.",
    )
    return {
        "suggested_action": action,
        "refund_blocked": refund_blocked,
        "refund_blocked_message": refund_msg,
        "requires_ops_review": requires_ops,
        "audit_trail": audit,
    }


def ops_review_node(state: AgentState) -> dict[str, Any]:
    """Node: ops-review. Enforces all final guardrails and builds ShipmentExceptionReport."""
    shipment_id = state["shipment_id"].strip()
    in_scope = bool(state.get("in_scope", False))
    refund_requested = bool(state.get("refund_requested", False))
    custody_confirmed = bool(state.get("custody_confirmed", True))

    code_str = state.get(
        "root_cause_code",
        RootCauseCode.OUT_OF_SCOPE.value if not in_scope else RootCauseCode.UNKNOWN.value,
    )
    code = RootCauseCode(code_str)
    summary = state.get("root_cause_summary") or state.get("out_of_scope_reason") or "Unable to determine root cause."

    refund_blocked = bool(state.get("refund_blocked", False)) or refund_requested
    refund_msg = state.get("refund_blocked_message")
    requires_ops = bool(state.get("requires_ops_review", False))

    if refund_requested:
        refund_blocked = True
        if not refund_msg:
            refund_msg = (
                "Autonomous refund blocked by policy: customer refund requests cannot be "
                "approved or quantified automatically and require Operations & Finance review."
            )
        requires_ops = True

    if in_scope and ((not custody_confirmed) or (code in MANUAL_INTERVENTION_CODES)):
        requires_ops = True

    evidence = list(state.get("evidence") or [])
    if not evidence:
        evidence = [f"[System] Inspected shipment '{shipment_id}' with no external exception telemetry."]

    suggested_action = state.get("suggested_action") or ACTION_TEMPLATES[RootCauseCode.UNKNOWN]
    confidence = float(state.get("candidate_confidence", 0.5))

    audit = _append_audit(
        state,
        "ops-review",
        f"Finalized report for {shipment_id}: in_scope={in_scope}, "
        f"root_cause_code={code.value}, requires_ops_review={requires_ops}, "
        f"refund_blocked={refund_blocked}, citations={len(evidence)}",
    )

    report = ShipmentExceptionReport(
        shipment_id=shipment_id,
        in_scope=in_scope,
        root_cause_code=code.value,
        root_cause_summary=summary,
        evidence=evidence,
        suggested_action=suggested_action,
        requires_ops_review=requires_ops,
        refund_blocked=refund_blocked,
        refund_blocked_message=refund_msg,
        confidence=confidence,
        audit_trail=audit,
    )

    return {
        "refund_blocked": refund_blocked,
        "refund_blocked_message": refund_msg,
        "requires_ops_review": requires_ops,
        "audit_trail": audit,
        "report": report.model_dump(),
    }


def build_exception_graph():
    """Compile the FedEx Exception Root Cause LangGraph state machine."""
    builder = StateGraph(AgentState)

    builder.add_node("load-shipment", load_shipment_node)
    builder.add_node("trace-events", trace_events_node)
    builder.add_node("identify-anomaly", identify_anomaly_node)
    builder.add_node("check-weather", check_weather_node)
    builder.add_node("check-carrier-status", check_carrier_status_node)
    builder.add_node("draft-root-cause", draft_root_cause_node)
    builder.add_node("suggest-action", suggest_action_node)
    builder.add_node("ops-review", ops_review_node)

    builder.add_edge(START, "load-shipment")
    builder.add_conditional_edges(
        "load-shipment",
        _route_after_load,
        {
            "in_scope": "trace-events",
            "out_of_scope": "ops-review",
        },
    )
    builder.add_edge("trace-events", "identify-anomaly")
    builder.add_edge("identify-anomaly", "check-weather")
    builder.add_edge("check-weather", "check-carrier-status")
    builder.add_edge("check-carrier-status", "draft-root-cause")
    builder.add_edge("draft-root-cause", "suggest-action")
    builder.add_edge("suggest-action", "ops-review")
    builder.add_edge("ops-review", END)

    return builder.compile()


EXCEPTION_GRAPH = build_exception_graph()


def run_exception_agent(
    shipment_id: str,
    *,
    data_path: Path | None = None,
    use_llm: bool = True,
    force_llm: bool = False,
) -> tuple[ShipmentExceptionReport, AgentState]:
    """Execute the LangGraph workflow for a shipment and return (report, final_state)."""
    initial_state: AgentState = {
        "shipment_id": shipment_id,
        "data_path": str(data_path) if data_path else None,
        "use_llm": use_llm,
        "force_llm": force_llm,
        "audit_trail": [],
    }
    final_state: AgentState = EXCEPTION_GRAPH.invoke(initial_state)
    report = ShipmentExceptionReport.model_validate(final_state["report"])
    return report, final_state
