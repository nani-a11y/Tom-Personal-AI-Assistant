"""Lazy-loaded CLI commands for Tom's offline personal navigation (Phase 11)."""

from __future__ import annotations

import json
import math
import sys
from typing import Optional

import click


def _make_service():
    from openjarvis.navigation.offline_provider import OfflineNavigationProvider
    from openjarvis.navigation.service import NavigationService

    provider = OfflineNavigationProvider()
    return NavigationService(provider=provider)


def _handle_error(exc: Exception) -> None:
    click.echo(f"Error: {exc}", err=True)
    sys.exit(1)


def _parse_coords(raw: str) -> tuple[float, float]:
    parts = [p.strip() for p in (raw or "").split(",")]
    if len(parts) != 2:
        raise ValueError("Invalid coordinate pair. Expected format 'lat,lon'.")
    lat = float(parts[0])
    lon = float(parts[1])
    if not (math.isfinite(lat) and math.isfinite(lon)):
        raise ValueError("Coordinates must be finite numbers.")
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        raise ValueError(
            "Coordinates out of range (latitude -90..90, longitude -180..180)."
        )
    return lat, lon


@click.group(help="Offline-first local personal navigation and route status.")
def navigation() -> None:
    """Check offline map dataset readiness and request local routes."""


@navigation.command("status", help="Show offline navigation and dataset readiness.")
@click.option("--json", "as_json", is_flag=True, help="Output JSON status.")
def status_cmd(as_json: bool) -> None:
    try:
        svc = _make_service()
        primary = svc.primary_provider
        payload = {
            "provider_id": primary.provider_id,
            "provider_name": primary.provider_name,
            "available": bool(primary.is_available),
            "is_mock": bool(primary.is_mock),
            "supported_modes": sorted(m.value for m in svc.supported_travel_modes),
            "cloud_fallback": False,
        }
    except Exception as exc:
        _handle_error(exc)
        return

    if as_json:
        click.echo(json.dumps(payload, indent=2))
        return
    click.echo(
        f"Provider:        {payload['provider_name']} ({payload['provider_id']})"
    )
    click.echo(f"Dataset ready:   {'yes' if payload['available'] else 'no'}")
    click.echo(f"Travel modes:    {', '.join(payload['supported_modes']) or 'none'}")
    click.echo("Cloud fallback:  disabled")
    if not payload["available"]:
        click.echo(
            "Note:            No offline map dataset or local routing daemon is "
            "configured (set OPENJARVIS_MAP_DATASET_PATH or OPENJARVIS_ROUTING_URL)."
        )


@navigation.command("route", help="Request an offline route between coordinates.")
@click.argument("origin", type=str)
@click.argument("destination", type=str)
@click.option(
    "--mode",
    default="driving",
    show_default=True,
    type=click.Choice(["driving", "walking", "cycling"]),
)
@click.option("--json", "as_json", is_flag=True, help="Output JSON route result.")
def route_cmd(
    origin: str,
    destination: str,
    mode: str,
    as_json: bool,
    _service: Optional[object] = None,
) -> None:
    try:
        from openjarvis.navigation.models import Location, RouteRequest, TravelMode

        olat, olon = _parse_coords(origin)
        dlat, dlon = _parse_coords(destination)
        svc = _service or _make_service()
        req = RouteRequest(
            origin=Location(
                display_name="origin", latitude=olat, longitude=olon, source="manual"
            ),
            destination=Location(
                display_name="destination",
                latitude=dlat,
                longitude=dlon,
                source="manual",
            ),
            travel_mode=TravelMode(mode),
        )
        res = svc.calculate_route(req)
    except Exception as exc:
        _handle_error(exc)
        return

    payload = {
        "distance_meters": res.total_distance_meters,
        "duration_seconds": res.total_duration_seconds,
        "travel_mode": str(getattr(res.travel_mode, "value", res.travel_mode)),
        "summary": res.summary,
    }
    if as_json:
        click.echo(json.dumps(payload, indent=2))
        return
    click.echo(f"Mode:     {payload['travel_mode']}")
    click.echo(f"Distance: {payload['distance_meters']} m")
    click.echo(f"Duration: {payload['duration_seconds']} s")
    click.echo(f"Summary:  {payload['summary']}")


__all__ = ["navigation"]
