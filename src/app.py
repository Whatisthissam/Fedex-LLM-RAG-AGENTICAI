"""Streamlit UI for Case Study 41: FedEx Shipment Exception Root Cause Agent."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_SHIPMENT_IDS = [f"FDX-{idx}" for idx in range(1001, 1011)]

st.set_page_config(
    page_title="FedEx Exception Root Cause Agent",
    page_icon=":material/local_shipping:",
    layout="wide",
)

try:
    from src.evaluate import DEFAULT_RESULTS_PATH, run_evaluation
    from src.graph import run_exception_agent
    from src.mcp_server import (
        fetch_carrier_data,
        fetch_routing_history,
        fetch_tracking_events,
        fetch_weather_by_location,
        get_shipment_record,
        list_shipment_ids,
    )
    from src.schemas import ShipmentExceptionReport
except ModuleNotFoundError as exc:
    st.title("FedEx shipment exception root cause agent")
    st.error(
        f"Missing dependency (`{exc.name}`) in the active Python environment (`{sys.executable}`).\n\n"
        "You launched Streamlit using the global Python interpreter instead of the project's virtual environment (`venv`)."
    )
    st.code(
        f"cd {PROJECT_ROOT}\nsource venv/bin/activate\nstreamlit run src/app.py",
        language="bash",
    )
    st.info(
        "Alternatively, run directly without activating:\n\n"
        f"`{PROJECT_ROOT / 'venv/bin/streamlit'} run src/app.py`"
    )
    st.stop()

st.session_state.setdefault("last_report", None)
st.session_state.setdefault("last_state", {})

st.title("FedEx shipment exception root cause agent")
st.caption(
    "Case Study 41 • LangGraph + FastMCP + Pydantic v2 + Guardrails + Low-Token OpenRouter Fallback"
)

main_tab_agent, main_tab_eval = st.tabs(
    ["Shipment exception investigation", "Evaluation browser"]
)

with main_tab_agent:
    try:
        loaded_ids = list_shipment_ids()
    except Exception as exc:  # noqa: BLE001
        loaded_ids = []
        st.error(f"Failed to load data/shipments.json: {exc}")

    selector_options = loaded_ids if loaded_ids else DEFAULT_SHIPMENT_IDS
    if not loaded_ids:
        st.info(
            "data/shipments.json currently has an empty 'shipments' list. "
            "Paste your shipment dataset into data/shipments.json and refresh."
        )

    col_select, col_manual, col_opts = st.columns(
        [2, 2, 1.5], vertical_alignment="bottom"
    )
    with col_select:
        selected_id = st.selectbox(
            "Select shipment ID",
            options=selector_options,
            index=0,
            key="selected_shipment_id",
        )
    with col_manual:
        manual_id = st.text_input(
            "Or enter shipment ID manually",
            value="",
            placeholder="e.g. FDX-1001",
            key="manual_shipment_id",
        )
    with col_opts:
        use_llm = st.checkbox(
            "Use OpenRouter LLM (RAG)",
            value=True,
            key="use_llm_checkbox",
            help="Calls OpenRouter LLM with retrieved telemetry for in-scope shipments (out-of-scope always uses 0 tokens).",
        )

    active_shipment_id = manual_id.strip() or selected_id

    if active_shipment_id:
        shipment = get_shipment_record(active_shipment_id)
        if shipment is None:
            st.warning(f"Shipment '{active_shipment_id}' not found in data/shipments.json.")
        else:
            meta_cols = st.columns(5)
            meta_cols[0].metric("Service level", shipment.service_level or "N/A")
            meta_cols[1].metric("Origin -> Dest", f"{shipment.origin} -> {shipment.destination}")
            meta_cols[2].metric("In ops scope", "Yes" if shipment.in_ops_scope else "No")
            meta_cols[3].metric("Refund requested", "Yes" if shipment.refund_requested else "No")
            meta_cols[4].metric("Status", shipment.current_status or "Unknown")

            st.subheader("Raw telemetry (via MCP data helpers)")
            tab_track, tab_carrier, tab_weather, tab_routing = st.tabs(
                ["Tracking", "Carrier", "Weather", "Routing"]
            )

            with tab_track:
                tracking_rows = fetch_tracking_events(active_shipment_id)
                if tracking_rows:
                    st.dataframe(
                        tracking_rows,
                        width="stretch",
                        hide_index=True,
                        alt=f"Tracking events for shipment {active_shipment_id}",
                    )
                else:
                    st.info("No tracking events recorded.")

            with tab_carrier:
                carrier_row = fetch_carrier_data(active_shipment_id)
                if carrier_row:
                    st.json(carrier_row)
                else:
                    st.info("No carrier handoff record for this shipment.")

            with tab_weather:
                locations: list[str] = []
                for ev in shipment.tracking_events:
                    if ev.location and ev.location not in locations:
                        locations.append(ev.location)
                if shipment.destination and shipment.destination not in locations:
                    locations.append(shipment.destination)
                weather_rows: list[dict] = []
                seen_weather: set[tuple[str, str, str]] = set()
                for loc in locations:
                    for rec in fetch_weather_by_location(loc):
                        dedup_key = (
                            str(rec.get("location", "")),
                            str(rec.get("timestamp", "")),
                            str(rec.get("condition", "")),
                        )
                        if dedup_key not in seen_weather:
                            seen_weather.add(dedup_key)
                            weather_rows.append(rec)
                if weather_rows:
                    st.dataframe(
                        weather_rows,
                        width="stretch",
                        hide_index=True,
                        alt=f"Weather records for shipment {active_shipment_id} locations",
                    )
                else:
                    st.info("No weather observations matched shipment locations.")

            with tab_routing:
                routing_rows = fetch_routing_history(active_shipment_id)
                if routing_rows:
                    st.dataframe(
                        routing_rows,
                        width="stretch",
                        hide_index=True,
                        alt=f"Facility routing history for shipment {active_shipment_id}",
                    )
                else:
                    st.info("No routing history recorded.")

        st.divider()
        if st.button(
            "Run Root Cause Agent",
            type="primary",
            icon=":material/play_arrow:",
            key="run_agent_btn",
        ):
            try:
                with st.spinner("Running LangGraph exception investigation..."):
                    report, final_state = run_exception_agent(
                        active_shipment_id,
                        use_llm=use_llm,
                    )
                st.session_state["last_report"] = report.model_dump()
                st.session_state["last_state"] = {
                    "llm_called": final_state.get("llm_called", False),
                    "llm_model_used": final_state.get("llm_model_used"),
                    "llm_prompt_tokens": final_state.get("llm_prompt_tokens", 0),
                    "llm_completion_tokens": final_state.get("llm_completion_tokens", 0),
                    "llm_total_tokens": final_state.get("llm_total_tokens", 0),
                    "llm_skipped_reason": final_state.get("llm_skipped_reason"),
                }
            except Exception as exc:  # noqa: BLE001
                st.error(f"Agent execution failed: {exc}")

        last_report = st.session_state.get("last_report")
        if isinstance(last_report, dict) and last_report.get("shipment_id") == active_shipment_id:
            report = ShipmentExceptionReport.model_validate(last_report)
            llm_meta = st.session_state.get("last_state", {})

            st.subheader("Structured ShipmentExceptionReport")
            kpi1, kpi2, kpi3, kpi4 = st.columns(4)
            kpi1.metric("Root cause code", report.root_cause_code)
            kpi2.metric("Confidence", f"{report.confidence:.2f}")
            kpi3.metric("In ops scope", "Yes" if report.in_scope else "No")
            kpi4.metric("Requires ops review", "Yes" if report.requires_ops_review else "No")

            st.markdown(f"**Root cause summary:** {report.root_cause_summary}")
            st.info(report.suggested_action, title="Suggested action")

            st.subheader("Guardrails & refund status")
            g1, g2, g3, g4 = st.columns(4)
            with g1:
                if report.in_scope:
                    st.success("Input scope filter: PASSED")
                else:
                    st.warning("Input scope filter: OUT_OF_SCOPE (0 LLM tokens)")
            with g2:
                if report.refund_blocked:
                    st.warning("Refund guardrail: BLOCKED")
                else:
                    st.success("Refund guardrail: Not triggered")
            with g3:
                if report.evidence:
                    st.success(f"Citation enforcement: {len(report.evidence)} cited")
                else:
                    st.error("Citation enforcement: MISSING")
            with g4:
                if llm_meta.get("llm_called"):
                    tok_total = llm_meta.get("llm_total_tokens", 0)
                    st.info(f"LLM: {llm_meta.get('llm_model_used')} ({tok_total} tokens)")
                else:
                    st.success("LLM skipped (0 tokens)")

            if report.refund_blocked_message:
                st.error(report.refund_blocked_message)
            if llm_meta.get("llm_called"):
                st.caption(
                    f"OpenRouter token usage — Prompt: {llm_meta.get('llm_prompt_tokens', 0)} | "
                    f"Completion: {llm_meta.get('llm_completion_tokens', 0)} | "
                    f"Total: {llm_meta.get('llm_total_tokens', 0)}"
                )
            elif llm_meta.get("llm_skipped_reason"):
                st.caption(f"Token optimization: {llm_meta['llm_skipped_reason']}")

            col_ev, col_audit = st.columns(2)
            with col_ev:
                st.subheader("Cited evidence")
                for idx, item in enumerate(report.evidence, start=1):
                    st.markdown(f"{idx}. `{item}`")

            with col_audit:
                st.subheader("Audit trail")
                for entry in report.audit_trail:
                    st.text(entry)

            with st.expander("Raw JSON ShipmentExceptionReport"):
                st.json(report.model_dump())

with main_tab_eval:
    st.subheader("10-case evaluation & ground-truth comparison")
    if st.button(
        "Run 10-Case Evaluation Suite",
        type="primary",
        icon=":material/fact_check:",
        key="run_eval_btn",
    ):
        try:
            with st.spinner("Running 10-case evaluation suite..."):
                eval_payload = run_evaluation()
            if eval_payload.get("total_cases", 0) == 0:
                st.warning(
                    "data/eval_10_cases.json has 0 cases. Paste your 10 cases into data/eval_10_cases.json first."
                )
            else:
                st.success(
                    f"Evaluation complete: {eval_payload['passed_cases']}/{eval_payload['total_cases']} passed."
                )
        except Exception as exc:  # noqa: BLE001
            st.error(f"Evaluation failed: {exc}")

    if DEFAULT_RESULTS_PATH.exists():
        eval_data = None
        try:
            with DEFAULT_RESULTS_PATH.open("r", encoding="utf-8") as handle:
                eval_data = json.load(handle)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Failed to read {DEFAULT_RESULTS_PATH.name}: {exc}")

        rows = eval_data.get("results", []) if isinstance(eval_data, dict) else []
        if rows:
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric(
                "Cases passed",
                f"{eval_data.get('passed_cases', 0)}/{eval_data.get('total_cases', 0)}",
            )
            m2.metric("Overall accuracy", f"{eval_data.get('overall_accuracy', 0) * 100:.1f}%")
            m3.metric("Root cause accuracy", f"{eval_data.get('root_cause_accuracy', 0) * 100:.1f}%")
            m4.metric(
                "LLM calls used",
                f"{eval_data.get('llm_calls', 0)}/{eval_data.get('total_cases', 0)}",
            )
            m5.metric("Total LLM tokens", str(eval_data.get("total_llm_tokens", 0)))

            table_rows = [
                {
                    "Case ID": r["case_id"],
                    "Shipment": r["shipment_id"],
                    "Expected Scope": r["expected_in_scope"],
                    "Predicted Scope": r["predicted_in_scope"],
                    "Expected Root Cause": r["expected_root_cause"],
                    "Predicted Root Cause": r["predicted_root_cause"],
                    "Ops Review": r["predicted_requires_ops_review"],
                    "Refund Blocked": r["predicted_refund_blocked"],
                    "Citations": r["citation_count"],
                    "LLM Used": r["llm_called"],
                    "Tokens": r.get("llm_total_tokens", 0),
                    "Passed": r["passed"],
                }
                for r in rows
            ]
            st.dataframe(
                table_rows,
                width="stretch",
                hide_index=True,
                alt="10-case evaluation comparison against ground truth",
            )

            selected_case_id = st.selectbox(
                "Inspect case report details",
                options=[r["case_id"] for r in rows],
                key="eval_case_inspect_select",
            )
            matching = next((r for r in rows if r["case_id"] == selected_case_id), None)
            if matching:
                st.json(matching["report"])
        elif eval_data is not None:
            st.info(
                "Evaluation results file is empty. Paste cases into data/eval_10_cases.json and click 'Run 10-Case Evaluation Suite'."
            )
    else:
        st.info(
            "No evaluation results found yet. Paste your datasets into data/shipments.json and "
            "data/eval_10_cases.json, then click 'Run 10-Case Evaluation Suite' or run `python -m src.evaluate`."
        )
