"""FastMCP server and direct Python data helpers reading from data/shipments.json."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

try:
    from mcp.server.mcpserver import MCPServer as FastMCP
except ImportError:
    from mcp.server.fastmcp import FastMCP

from src.schemas import Shipment

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SHIPMENTS_PATH = PROJECT_ROOT / "data" / "shipments.json"

mcp = FastMCP("fedex-exception-agent")


def _resolve_shipments_path(data_path: Path | None = None) -> Path:
    if data_path is not None:
        return data_path
    env_path = os.getenv("SHIPMENTS_DATA_PATH")
    return Path(env_path) if env_path else DEFAULT_SHIPMENTS_PATH


def _load_raw_json(data_path: Path | None = None) -> dict[str, Any]:
    path = _resolve_shipments_path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Shipments dataset not found at {path}")
    with path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    if isinstance(raw, list):
        return {"shipments": raw}
    if isinstance(raw, dict):
        return raw
    raise ValueError("data/shipments.json must be a JSON object with a 'shipments' list.")


def load_shipments_dataset(data_path: Path | None = None) -> dict[str, Shipment]:
    """Load data/shipments.json ('shipments' list) into a dict keyed by shipment_id."""
    raw = _load_raw_json(data_path)
    records = raw.get("shipments", [])
    if not isinstance(records, list):
        raise ValueError("Top-level key 'shipments' in data/shipments.json must be a list.")

    shipments: dict[str, Shipment] = {}
    for record in records:
        if isinstance(record, dict):
            shipment = Shipment.model_validate(record)
            shipments[shipment.shipment_id] = shipment
    return shipments


def list_shipment_ids(data_path: Path | None = None) -> list[str]:
    """Return all available shipment IDs from data/shipments.json."""
    return list(load_shipments_dataset(data_path).keys())


def get_shipment_record(shipment_id: str, data_path: Path | None = None) -> Shipment | None:
    """Return a validated Shipment model by ID, or None if not found."""
    shipments = load_shipments_dataset(data_path)
    return shipments.get(shipment_id.strip())


def fetch_tracking_events(shipment_id: str, data_path: Path | None = None) -> list[dict[str, Any]]:
    """Direct Python helper: return tracking events for a shipment."""
    shipment = get_shipment_record(shipment_id, data_path)
    if shipment is None:
        return []
    return [event.model_dump() for event in shipment.tracking_events]


def fetch_carrier_data(shipment_id: str, data_path: Path | None = None) -> dict[str, Any]:
    """Direct Python helper: return carrier handoff data for a shipment (empty dict if null)."""
    shipment = get_shipment_record(shipment_id, data_path)
    if shipment is None or shipment.carrier_handoff is None:
        return {}
    return shipment.carrier_handoff.model_dump()


def fetch_weather_by_location(location: str, data_path: Path | None = None) -> list[dict[str, Any]]:
    """Direct Python helper: return weather records matching a location."""
    target = location.strip().lower()
    if not target:
        return []

    matches: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()

    for shipment in load_shipments_dataset(data_path).values():
        for w in shipment.weather:
            loc_lower = w.location.lower()
            if target in loc_lower or loc_lower in target:
                dedup_key = (w.location, w.timestamp or "", w.condition)
                if dedup_key not in seen:
                    seen.add(dedup_key)
                    matches.append(w.model_dump())

    return matches


def fetch_routing_history(shipment_id: str, data_path: Path | None = None) -> list[dict[str, Any]]:
    """Direct Python helper: return facility routing history for a shipment."""
    shipment = get_shipment_record(shipment_id, data_path)
    if shipment is None:
        return []
    return [step.model_dump() for step in shipment.routing_history]


@mcp.tool()
def get_tracking_events(shipment_id: str) -> list[dict[str, Any]]:
    """Fetch chronological tracking scan events for a FedEx shipment ID."""
    return fetch_tracking_events(shipment_id)


@mcp.tool()
def get_carrier_data(shipment_id: str) -> dict[str, Any]:
    """Fetch carrier handoff and linehaul custody status for a FedEx shipment ID."""
    return fetch_carrier_data(shipment_id)


@mcp.tool()
def get_weather_by_location(location: str) -> list[dict[str, Any]]:
    """Fetch weather observations and advisories for a city, hub, or facility location."""
    return fetch_weather_by_location(location)


@mcp.tool()
def get_routing_history(shipment_id: str) -> list[dict[str, Any]]:
    """Fetch planned vs actual routing facility steps for a FedEx shipment ID."""
    return fetch_routing_history(shipment_id)


if __name__ == "__main__":
    mcp.run()
