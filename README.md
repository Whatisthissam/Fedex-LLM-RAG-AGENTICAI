# FedEx Shipment Exception Root Cause Agent (Case Study 41)

A token-efficient, guardrail-enforced **Shipment Exception Root Cause Agent** built with **Python**, **Pydantic v2**, **LangChain**, **LangGraph**, **FastMCP**, and **Streamlit**.

Deterministic telemetry inspection, anomaly scoring, scope filtering, citation assembly, refund blocking, and evaluation all run in pure Python—calling free OpenRouter models only when needed with concise prompts (`max_tokens=180`, `temperature=0.1`) and automatic rule-based fallback.

---

## Architecture (LangGraph + FastMCP + Guardrails)

```text
                       +-----------------------+
                       |   data/shipments.json |
                       +-----------+-----------+
                                   |
                       +-----------v-----------+
                       |  src/mcp_server.py    |
                       |  FastMCP Tools &      |
                       |  Direct Py Helpers    |
                       +-----------+-----------+
                                   |
                                   v
+-------------------------------------------------------------------------+
|                        LangGraph State Machine                          |
|                                                                         |
|  [START] --> [load-shipment]                                            |
|                   |                                                     |
|                   +---(in_ops_scope == False)------------------------+  |
|                   |   [Guardrail 1: Input Scope Filter, 0 LLM]       |  |
|                   v                                                  |  |
|             [trace-events]                                           |  |
|                   |                                                  |  |
|                   v                                                  |  |
|           [identify-anomaly]   (Pure Python keyword & routing rules) |  |
|                   |                                                  |  |
|                   v                                                  |  |
|             [check-weather]    (MCP weather lookup + severity score) |  |
|                   |                                                  |  |
|                   v                                                  |  |
|         [check-carrier-status] (MCP carrier handoff + custody check) |  |
|                   |                                                  |  |
|                   v                                                  |  |
|           [draft-root-cause]   (Calls OpenRouter ONLY if ambiguous;  |  |
|                   |             max_tokens=180 + model fallback)     |  |
|                   v                                                  |  |
|            [suggest-action]    [Guardrail 2: No Autonomous Refunds]  |  |
|                   |            [Guardrail 3: Ops Review Escalation]  |  |
|                   v                                                  |  |
|             [ops-review] <-------------------------------------------+  |
|                   |            [Guardrail 4: Citation Enforcement]      |
|                   |            [Guardrail 5: Stepwise Audit Trail]    |
|                   v                                                     |
|     ShipmentExceptionReport (Pydantic v2)                               |
+-------------------------------------------------------------------------+
```

---

## Project Structure

```text
fedex-exception-agent/
├── .env.example
├── requirements.txt
├── README.md
├── data/
│   ├── shipments.json
│   └── eval_10_cases.json
└── src/
    ├── __init__.py
    ├── schemas.py              # Pydantic v2 models
    ├── mcp_server.py           # FastMCP tools + direct Python helpers
    ├── graph.py                # 8-node LangGraph workflow + guardrails + OpenRouter fallback
    ├── evaluate.py             # 10-case evaluation runner -> data/eval_results.json
    └── app.py                  # Streamlit investigation & evaluation browser UI
```

---

## Setup Steps

1. **Create and activate a virtual environment** (or activate the existing `venv/`):

   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

2. **Install dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

3. **Configure OpenRouter credentials** (optional—deterministic rule-based fallback works cleanly even without an API key):

   ```bash
   cp .env.example .env
   # Edit .env and set OPENROUTER_API_KEY=your_actual_key
   ```

4. **Paste your datasets**:
   - Paste your shipment list into `data/shipments.json` under `"shipments": [...]`.
   - Paste your 10 ground-truth cases into `data/eval_10_cases.json` under `"cases": [...]`.

5. **Run the 10-case evaluation**:

   ```bash
   python -m src.evaluate
   ```

6. **Launch the Streamlit UI**:

   ```bash
   streamlit run src/app.py
   ```

7. **Run the FastMCP server (optional, for external MCP clients)**:
   ```bash
   python -m src.mcp_server
   ```

---

## Data Model Summary (`src/schemas.py`)

- `TrackingEvent`: `timestamp`, `location`, `status`, `event_code`, `description`, `is_exception`.
- `CarrierHandoff`: `carrier_name`, `handoff_location`, `handoff_timestamp`, `carrier_status`, `delay_reason`, `custody_confirmed`.
- `WeatherRecord`: `location`, `timestamp`, `condition`, `severity`, `temperature_c`, `advisory`.
- `RoutingHistoryItem`: `sequence`, `facility`, `location`, `planned_arrival`, `actual_arrival`, `status`, `missorted`.
- `Shipment`: Aggregate record with `in_ops_scope`, `out_of_scope_reason`, `refund_requested`, `declared_value_usd`, and telemetry lists.
- `RootCause`: Structured classification (`code`, `summary`, `primary_factor`, `contributing_factors`).
- `EvalCase`: Ground-truth evaluation record (`case_id`, `shipment_id`, `description`, `expected_in_scope`, `expected_root_cause`, `expected_requires_ops_review`, `expected_refund_blocked`).
- `ShipmentExceptionReport`: Final guarded report with `shipment_id`, `in_scope`, `root_cause_code`, `root_cause_summary`, `evidence`, `suggested_action`, `requires_ops_review`, `refund_blocked`, `refund_blocked_message`, `confidence`, and `audit_trail`.

---

## Case Study 41 Mapping

| Case Study 41 Deliverable                                 | Implementation                                                                                                                                                                  |
| --------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Typed domain, eval, & report schemas                      | `src/schemas.py` (`TrackingEvent`, `CarrierHandoff`, `WeatherRecord`, `RoutingHistoryItem`, `Shipment`, `RootCause`, `EvalCase`, `ShipmentExceptionReport`)                     |
| MCP tool layer for shipment telemetry                     | `src/mcp_server.py` (`get_tracking_events`, `get_carrier_data`, `get_weather_by_location`, `get_routing_history`) via `FastMCP` + direct Python helpers                         |
| Stateful root-cause investigation graph                   | `src/graph.py` (`load-shipment` -> `trace-events` -> `identify-anomaly` -> `check-weather` -> `check-carrier-status` -> `draft-root-cause` -> `suggest-action` -> `ops-review`) |
| Guardrails (Scope, Refunds, Ops Review, Citations, Audit) | Enforced in `load_shipment_node`, `suggest_action_node`, `ops_review_node`, and `_append_audit` across every node                                                               |
| Low-token OpenRouter integration                          | `call_openrouter_low_token` in `src/graph.py` (`max_tokens=180`, `temperature=0.1`, fallback across `OPENROUTER_FALLBACK_MODELS` + rule-based fallback)                         |
| 10-case benchmark & ground-truth check                    | `src/evaluate.py` + `data/eval_10_cases.json` -> `data/eval_results.json`                                                                                                       |
| Interactive Operations & Eval UI                          | `src/app.py` (Streamlit shipment selector `FDX-1001`–`FDX-1010`, raw telemetry tabs, report/guardrails/audit view, and Evaluation Browser)                                      |
