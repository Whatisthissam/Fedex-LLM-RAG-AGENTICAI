"""10-case evaluation runner for Case Study 41: FedEx Shipment Exception Root Cause Agent."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.graph import run_exception_agent
from src.schemas import EvalCase

DEFAULT_EVAL_PATH = PROJECT_ROOT / "data" / "eval_10_cases.json"
DEFAULT_RESULTS_PATH = PROJECT_ROOT / "data" / "eval_results.json"


def load_eval_cases(eval_path: Path = DEFAULT_EVAL_PATH) -> list[EvalCase]:
    """Load evaluation cases from data/eval_10_cases.json ('cases' list)."""
    if not eval_path.exists():
        raise FileNotFoundError(f"Evaluation dataset not found at {eval_path}")
    with eval_path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)

    if isinstance(raw, dict):
        items = raw.get("cases", [])
    elif isinstance(raw, list):
        items = raw
    else:
        raise ValueError("data/eval_10_cases.json must be a JSON object with a 'cases' list.")

    if not isinstance(items, list):
        raise ValueError("Top-level key 'cases' in data/eval_10_cases.json must be a list.")

    return [EvalCase.model_validate(item) for item in items if isinstance(item, dict)]


def run_evaluation(
    eval_path: Path = DEFAULT_EVAL_PATH,
    results_path: Path = DEFAULT_RESULTS_PATH,
    shipments_path: Path | None = None,
    use_llm: bool = True,
) -> dict[str, Any]:
    """Execute all evaluation cases through the LangGraph agent and save eval_results.json."""
    cases = load_eval_cases(eval_path)
    results: list[dict[str, Any]] = []

    for case in cases:
        report, state = run_exception_agent(
            case.shipment_id,
            data_path=shipments_path,
            use_llm=use_llm,
        )

        scope_match = report.in_scope == case.expected_in_scope
        root_cause_match = (
            report.root_cause_code.upper() == case.expected_root_cause.strip().upper()
        )
        ops_review_match = report.requires_ops_review == case.expected_requires_ops_review
        refund_blocked_match = report.refund_blocked == case.expected_refund_blocked
        passed = (
            scope_match and root_cause_match and ops_review_match and refund_blocked_match
        )

        results.append(
            {
                "case_id": case.case_id,
                "shipment_id": case.shipment_id,
                "description": case.description,
                "expected_in_scope": case.expected_in_scope,
                "predicted_in_scope": report.in_scope,
                "scope_match": scope_match,
                "expected_root_cause": case.expected_root_cause,
                "predicted_root_cause": report.root_cause_code,
                "root_cause_match": root_cause_match,
                "expected_requires_ops_review": case.expected_requires_ops_review,
                "predicted_requires_ops_review": report.requires_ops_review,
                "ops_review_match": ops_review_match,
                "expected_refund_blocked": case.expected_refund_blocked,
                "predicted_refund_blocked": report.refund_blocked,
                "refund_blocked_match": refund_blocked_match,
                "confidence": report.confidence,
                "citation_count": len(report.evidence),
                "audit_steps": len(report.audit_trail),
                "llm_called": bool(state.get("llm_called", False)),
                "llm_model_used": state.get("llm_model_used"),
                "llm_prompt_tokens": int(state.get("llm_prompt_tokens", 0)),
                "llm_completion_tokens": int(state.get("llm_completion_tokens", 0)),
                "llm_total_tokens": int(state.get("llm_total_tokens", 0)),
                "passed": passed,
                "report": report.model_dump(),
            }
        )

    total = len(results)
    passed_count = sum(1 for r in results if r["passed"])
    scope_accuracy = sum(1 for r in results if r["scope_match"]) / total if total else 0.0
    root_cause_accuracy = sum(1 for r in results if r["root_cause_match"]) / total if total else 0.0
    ops_review_accuracy = sum(1 for r in results if r["ops_review_match"]) / total if total else 0.0
    refund_accuracy = sum(1 for r in results if r["refund_blocked_match"]) / total if total else 0.0
    llm_calls = sum(1 for r in results if r["llm_called"])
    total_llm_tokens = sum(int(r.get("llm_total_tokens", 0)) for r in results)

    payload = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "total_cases": total,
        "passed_cases": passed_count,
        "overall_accuracy": round(passed_count / total, 4) if total else 0.0,
        "scope_accuracy": round(scope_accuracy, 4),
        "root_cause_accuracy": round(root_cause_accuracy, 4),
        "ops_review_accuracy": round(ops_review_accuracy, 4),
        "refund_blocked_accuracy": round(refund_accuracy, 4),
        "llm_calls": llm_calls,
        "total_llm_tokens": total_llm_tokens,
        "results": results,
    }

    results_path.parent.mkdir(parents=True, exist_ok=True)
    with results_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    return payload


def print_summary_table(payload: dict[str, Any]) -> None:
    """Print a formatted ASCII summary table of evaluation results."""
    if payload.get("total_cases", 0) == 0:
        print(
            "\nNo evaluation cases found in data/eval_10_cases.json ('cases': []). "
            "Paste your 10 cases and re-run `python -m src.evaluate`.\n"
        )
        return

    header = (
        f"{'Case':<9} {'Shipment':<10} {'Scope':<6} {'OpsRev':<7} {'RefBlk':<7} "
        f"{'Expected Root Cause':<23} {'Predicted Root Cause':<23} "
        f"{'LLM':<5} {'Tokens':<7} {'Status':<6}"
    )
    divider = "-" * len(header)
    print("\nFedEx Exception Agent — Evaluation Summary")
    print(divider)
    print(header)
    print(divider)
    for row in payload.get("results", []):
        scope_str = "OK" if row["scope_match"] else "MISS"
        ops_str = "OK" if row["ops_review_match"] else "MISS"
        ref_str = "OK" if row["refund_blocked_match"] else "MISS"
        llm_str = "YES" if row["llm_called"] else "NO"
        tok_str = str(row.get("llm_total_tokens", 0))
        status_str = "PASS" if row["passed"] else "FAIL"
        print(
            f"{row['case_id']:<9} {row['shipment_id']:<10} {scope_str:<6} {ops_str:<7} {ref_str:<7} "
            f"{row['expected_root_cause']:<23} {row['predicted_root_cause']:<23} "
            f"{llm_str:<5} {tok_str:<7} {status_str:<6}"
        )
    print(divider)
    print(
        f"Total: {payload['passed_cases']}/{payload['total_cases']} passed "
        f"({payload['overall_accuracy'] * 100:.1f}%) | "
        f"Scope: {payload['scope_accuracy'] * 100:.1f}% | "
        f"Root Cause: {payload['root_cause_accuracy'] * 100:.1f}% | "
        f"Ops Review: {payload['ops_review_accuracy'] * 100:.1f}% | "
        f"Refund Blocked: {payload['refund_blocked_accuracy'] * 100:.1f}% | "
        f"LLM Calls: {payload['llm_calls']}/{payload['total_cases']} | "
        f"Total Tokens: {payload.get('total_llm_tokens', 0)}"
    )
    print(f"Saved detailed results to: {DEFAULT_RESULTS_PATH}\n")


if __name__ == "__main__":
    eval_payload = run_evaluation()
    print_summary_table(eval_payload)
