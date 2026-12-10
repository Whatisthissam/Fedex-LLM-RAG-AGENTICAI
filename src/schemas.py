"""Pydantic v2 data models for Case Study 41: FedEx Shipment Exception Root Cause Agent."""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class RootCauseCode(str, Enum):
    """Canonical root-cause codes for shipment exception classification."""

    WEATHER_DELAY = "WEATHER_DELAY"
    CARRIER_HANDOFF_DELAY = "CARRIER_HANDOFF_DELAY"
    MISROUTED_FACILITY = "MISROUTED_FACILITY"
    CUSTOMS_HOLD = "CUSTOMS_HOLD"
    ADDRESS_EXCEPTION = "ADDRESS_EXCEPTION"
    CAPACITY_BACKLOG = "CAPACITY_BACKLOG"
    DAMAGED_OR_LOST = "DAMAGED_OR_LOST"
    OUT_OF_SCOPE = "OUT_OF_SCOPE"
    UNKNOWN = "UNKNOWN"


class TrackingEvent(BaseModel):
    """Single scan or status event in a shipment's tracking timeline."""

    model_config = ConfigDict(extra="allow")

    timestamp: str
    location: str
    status: str
    event_code: str = ""
    description: str = ""
    is_exception: bool = False


class CarrierHandoff(BaseModel):
    """Carrier custody transfer and linehaul handoff telemetry."""

    model_config = ConfigDict(extra="allow")

    carrier_name: str
    handoff_location: str
    handoff_timestamp: str = ""
    carrier_status: str = "UNKNOWN"
    delay_reason: Optional[str] = None
    custody_confirmed: bool = True


class WeatherRecord(BaseModel):
    """Weather observation or advisory for a hub or transit location."""

    model_config = ConfigDict(extra="allow")

    location: str
    timestamp: Optional[str] = None
    condition: str = "Unknown"
    severity: str = "normal"
    temperature_c: Optional[float] = None
    advisory: Optional[str] = None


class RoutingHistoryItem(BaseModel):
    """Planned vs actual facility routing leg."""

    model_config = ConfigDict(extra="allow")

    sequence: int = 1
    facility: str
    location: str
    planned_arrival: Optional[str] = None
    actual_arrival: Optional[str] = None
    status: str = "UNKNOWN"
    missorted: bool = False


class Shipment(BaseModel):
    """Complete shipment record matching data/shipments.json."""

    model_config = ConfigDict(extra="allow")

    shipment_id: str
    service_level: str = ""
    origin: str = ""
    destination: str = ""
    current_status: str = ""
    in_ops_scope: bool = True
    out_of_scope_reason: Optional[str] = None
    refund_requested: bool = False
    declared_value_usd: Optional[float] = None
    tracking_events: list[TrackingEvent] = Field(default_factory=list)
    carrier_handoff: Optional[CarrierHandoff] = None
    weather: list[WeatherRecord] = Field(default_factory=list)
    routing_history: list[RoutingHistoryItem] = Field(default_factory=list)


class RootCause(BaseModel):
    """Structured root-cause classification and explanation."""

    code: RootCauseCode
    summary: str
    primary_factor: str = ""
    contributing_factors: list[str] = Field(default_factory=list)


class EvalCase(BaseModel):
    """Ground-truth evaluation case matching data/eval_10_cases.json."""

    model_config = ConfigDict(extra="allow")

    case_id: str
    shipment_id: str
    description: str = ""
    expected_in_scope: bool
    expected_root_cause: str
    expected_requires_ops_review: bool
    expected_refund_blocked: bool


class ShipmentExceptionReport(BaseModel):
    """Final guarded output produced by the LangGraph exception agent."""

    shipment_id: str
    in_scope: bool
    root_cause_code: str
    root_cause_summary: str
    evidence: list[str] = Field(default_factory=list)
    suggested_action: str
    requires_ops_review: bool
    refund_blocked: bool = False
    refund_blocked_message: Optional[str] = None
    confidence: float = Field(ge=0.0, le=1.0)
    audit_trail: list[str] = Field(default_factory=list)

    @field_validator("confidence")
    @classmethod
    def _round_confidence(cls, value: float) -> float:
        return round(float(value), 2)
