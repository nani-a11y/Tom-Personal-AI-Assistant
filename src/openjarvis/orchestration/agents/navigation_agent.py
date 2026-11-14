"""Specialist subagent for personal navigation, destination resolution, and offline route planning.

Adheres strictly to Tom persona guidelines:
1. Always addresses the user as 'boss'.
2. Never fabricates coordinates, distances, or directions.
3. Clearly identifies simulated routes (is_simulated=True).
4. Reports when real offline navigation datasets/engines are missing.
5. Does not access user's current location without verified permission.
6. Does not claim navigation has started when only a route was calculated.
7. Supports cooperative cancellation and clean error handling.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple, Union

from openjarvis.agents._stubs import AgentResult
from openjarvis.automation.permissions import HumanInteractiveToken, PermissionManager
from openjarvis.engine._stubs import InferenceEngine
from openjarvis.navigation.models import (
    Destination,
    DestinationNotFoundError,
    InvalidLocationError,
    InvalidRouteRequestError,
    Location,
    LocationPermissionDeniedError,
    LocationPermissionRequiredError,
    NavigationError,
    NavigationStatus,
    ProviderUnavailableError,
    RouteResult,
    RoutingNotAvailableError,
    TravelMode,
    UnsupportedTravelModeError,
)
from openjarvis.navigation.service import NavigationService
from openjarvis.orchestration.agents.base_specialist import TomSpecialistBase
from openjarvis.security.root_check import ensure_non_root
from openjarvis.speech.interruption import CancellationToken

logger = logging.getLogger(__name__)

NAVIGATION_SYSTEM_PROMPT = """You are Tom's Personal Navigation & Route Planning Specialist.
Your mission is to understand destinations, evaluate routes, and assist the user ('boss') with travel planning.

Strict behavioral guidelines:
1. Never fabricate travel times, distances, or directions.
2. If using simulated routes, clearly state that results are simulated.
3. If offline map datasets are not installed, clearly state that real navigation is unavailable.
4. Never assume or invent the user's current location.
5. Address the user as 'boss' in every response.
6. Clearly distinguish route calculation from active navigation guidance."""


@dataclass
class NavigationActionResult:
    """Outcome of a navigation query or route calculation task."""

    success: bool
    query_type: str  # "route", "distance", "destination", "error", "cancelled"
    message: str
    route: Optional[RouteResult] = None
    is_simulated: bool = False
    error: Optional[str] = None


class TomNavigationAgent(TomSpecialistBase):
    """Specialist subagent for personal navigation and route planning."""

    agent_name: str = "navigation"
    role_description: str = "Personal Navigation & Route Planning Specialist"
    default_max_turns: int = 3
    default_max_tokens: int = 512
    default_temperature: float = 0.1

    def __init__(
        self,
        engine: Optional[InferenceEngine] = None,
        model: str = "qwen2.5:3b",
        *,
        navigation_service: Optional[NavigationService] = None,
        permission_manager: Optional[PermissionManager] = None,
        system_prompt: Optional[str] = None,
        max_turns: Optional[int] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> None:
        ensure_non_root("TomNavigationAgent")
        super().__init__(
            engine=engine,
            model=model,
            system_prompt=system_prompt or NAVIGATION_SYSTEM_PROMPT,
            max_turns=max_turns or self.default_max_turns,
            temperature=temperature or self.default_temperature,
            max_tokens=max_tokens or self.default_max_tokens,
            permission_mgr=permission_manager,
        )
        self.service = navigation_service or NavigationService(
            permission_manager=permission_manager
        )

    @staticmethod
    def parse_navigation_intent(query: str) -> Optional[Dict[str, Any]]:
        """Parse natural language query to extract navigation intent and parameters.

        Returns:
            Dict containing query_type ("distance" or "route"), origin, destination, travel_mode,
            or None if query is not navigation-related.
        """
        low = query.strip().lower()

        # Extract travel mode
        mode = TravelMode.DRIVING
        if re.search(r"\b(?:walking|walk|on\s+foot)\b", low):
            mode = TravelMode.WALKING
        elif re.search(r"\b(?:cycling|cycle|bicycle|bike)\b", low):
            mode = TravelMode.CYCLING
        elif re.search(r"\b(?:transit|bus|train|metro|public\s+transport)\b", low):
            mode = TravelMode.PUBLIC_TRANSPORT

        def _clean_place(text: str) -> str:
            t = text.strip().rstrip("?.,")
            t = re.sub(
                r"\s+(?:by|via|in|on)\s+(?:foot|walking|walk|car|driving|drive|bike|bicycle|cycling|cycle|transit|bus|train|metro)$",
                "",
                t,
                flags=re.IGNORECASE,
            )
            return t.strip()

        # 1. Distance queries: "how far is X from Y", "distance between X and Y"
        dist_m = re.search(
            r"\bhow\s+far\s+is\s+(.+?)\s+from\s+(.+?)(?:\s+(?:by|via|in|on)\s+[a-z\s]+)?(?:\?|$)",
            low,
        )
        if dist_m:
            target = _clean_place(dist_m.group(1))
            origin = _clean_place(dist_m.group(2))
            return {
                "query_type": "distance",
                "origin": origin,
                "destination": target,
                "travel_mode": mode,
            }

        between_m = re.search(
            r"\b(?:distance\s+between|distance\s+from)\s+(.+?)\s+(?:and|to)\s+(.+?)(?:\s+(?:by|via|in|on)\s+[a-z\s]+)?(?:\?|$)",
            low,
        )
        if between_m:
            origin = _clean_place(between_m.group(1))
            target = _clean_place(between_m.group(2))
            return {
                "query_type": "distance",
                "origin": origin,
                "destination": target,
                "travel_mode": mode,
            }

        # 2. Route queries with explicit origin: "plan a route from X to Y", "directions from X to Y", "directions between X and Y"
        between_dir_m = re.search(
            r"\b(?:directions|route)\s+(?:between|from)\s+(.+?)\s+(?:and|to)\s+(.+?)(?:\s+(?:by|via|in|on)\s+[a-z\s]+)?(?:\?|$)",
            low,
        )
        if between_dir_m:
            origin = _clean_place(between_dir_m.group(1))
            dest = _clean_place(between_dir_m.group(2))
            return {
                "query_type": "route",
                "origin": origin,
                "destination": dest,
                "travel_mode": mode,
            }

        from_to_m = re.search(
            r"\b(?:find|plan|show|get|calculate)\s+(?:me\s+)?(?:a\s+)?(?:route|directions)\s+(?:from\s+|between\s+)(.+?)\s+(?:to\s+|and\s+)(.+?)(?:\s+(?:by|via|in|on)\s+[a-z\s]+)?(?:\?|$)",
            low,
        )
        if from_to_m:
            origin = _clean_place(from_to_m.group(1))
            dest = _clean_place(from_to_m.group(2))
            return {
                "query_type": "route",
                "origin": origin,
                "destination": dest,
                "travel_mode": mode,
            }

        # 3. Route queries with destination only: "find a route to X", "directions to X"
        to_m = re.search(
            r"\b(?:find|plan|show|get|calculate)\s+(?:me\s+)?(?:a\s+)?route\s+to\s+(.+?)(?:\s+(?:by|via|in|on)\s+[a-z\s]+)?(?:\?|$)",
            low,
        )
        if to_m:
            dest = _clean_place(to_m.group(1))
            return {
                "query_type": "route",
                "origin": None,
                "destination": dest,
                "travel_mode": mode,
            }

        direct_m = re.search(
            r"\b(?:directions\s+to|navigate\s+to|how\s+to\s+get\s+to)\s+(.+?)(?:\s+(?:by|via|in|on)\s+[a-z\s]+)?(?:\?|$)",
            low,
        )
        if direct_m:
            dest = _clean_place(direct_m.group(1))
            return {
                "query_type": "route",
                "origin": None,
                "destination": dest,
                "travel_mode": mode,
            }

        # Generic navigation intent fallback
        if re.search(r"\b(?:route|navigate|navigation|directions)\b", low):
            return {
                "query_type": "route",
                "origin": None,
                "destination": None,
                "travel_mode": mode,
            }

        return None

    def execute_pipeline(
        self,
        query: str,
        confirm_callback: Optional[Callable[..., Any]] = None,
        interactive_token: Optional[HumanInteractiveToken] = None,
        cancellation_token: Optional[CancellationToken] = None,
        **kwargs: Any,
    ) -> NavigationActionResult:
        """Execute navigation query following privacy checks, validation, and persona rules."""
        ensure_non_root("TomNavigationAgent")

        # 1. Cancellation check
        if cancellation_token and cancellation_token.is_cancelled:
            return NavigationActionResult(
                success=False,
                query_type="cancelled",
                message="Route planning cancelled, boss.",
                error="cancelled",
            )

        # 2. Intent extraction
        intent = self.parse_navigation_intent(query)
        if intent is None:
            return NavigationActionResult(
                success=False,
                query_type="unknown",
                message="I couldn't determine your navigation request, boss. Where would you like to travel?",
                error="unknown_navigation_intent",
            )

        query_type = intent["query_type"]
        raw_origin = intent.get("origin")
        raw_dest = intent.get("destination")
        travel_mode = intent.get("travel_mode", TravelMode.DRIVING)

        # 3. Destination presence check
        if not raw_dest or not str(raw_dest).strip():
            return NavigationActionResult(
                success=False,
                query_type=query_type,
                message="Where would you like to plan a route to, boss?",
                error="missing_destination",
            )

        # 4. Handle "my destination" reference if origin is asking "from my destination"
        if raw_dest in ("my destination", "the destination") and raw_origin:
            # Swap or clarify
            raw_dest = raw_origin
            raw_origin = None

        # 5. Origin resolution and privacy checks
        auth_token = interactive_token

        # Check if origin is current location (explicitly or implicitly)
        is_current_loc_origin = False
        if raw_origin:
            orig_low = raw_origin.strip().lower()
            if orig_low in (
                "my current location",
                "current location",
                "my location",
                "here",
                "current",
            ):
                is_current_loc_origin = True
        else:
            # If no origin specified, check if service has current location
            if self.service.has_current_location():
                is_current_loc_origin = True
            else:
                return NavigationActionResult(
                    success=False,
                    query_type=query_type,
                    message="Where are you starting from, boss? Please provide a starting location or address.",
                    error="missing_origin",
                )

        if is_current_loc_origin:
            # Check location authorization
            if not self.service.location_gate.is_location_authorized(token=auth_token):
                if confirm_callback is not None:
                    perm_result = confirm_callback("Access current device location for route planning")
                    if isinstance(perm_result, HumanInteractiveToken):
                        auth_token = perm_result
                    elif perm_result is True:
                        self.service.location_gate.grant_location_access()
                    else:
                        return NavigationActionResult(
                            success=False,
                            query_type=query_type,
                            message=(
                                "I cannot access your current location without authorization, boss. "
                                "Please specify a starting location."
                            ),
                            error="location_permission_denied",
                        )
                else:
                    return NavigationActionResult(
                        success=False,
                        query_type=query_type,
                        message=(
                            "Accessing your current location requires permission, boss. "
                            "Please grant location permission or specify your starting location."
                        ),
                        error="location_permission_required",
                    )

            if not self.service.has_current_location():
                return NavigationActionResult(
                    success=False,
                    query_type=query_type,
                    message=(
                        "I don't have your current location set, boss. "
                        "Where are you starting from?"
                    ),
                    error="current_location_not_set",
                )

            effective_origin = "current_location"
        else:
            effective_origin = raw_origin

        # 6. Execute route planning through NavigationService
        try:
            route = self.service.plan_route(
                origin=effective_origin,
                destination=raw_dest,
                travel_mode=travel_mode,
                auth_token=auth_token,
            )

            # Format response
            if query_type == "distance":
                msg = (
                    f"{route.destination.display_name} is approximately {route.formatted_distance} "
                    f"from {route.origin.display_name}, boss (about {route.formatted_duration} by {travel_mode.value})."
                )
                if route.is_simulated:
                    msg += " Note: this distance is simulated as offline road network datasets are not yet installed."
            else:
                # Route planning response
                if route.is_simulated:
                    msg = (
                        f"Here is a simulated route from {route.origin.display_name} to {route.destination.display_name}, "
                        f"boss: {route.formatted_distance}, approx {route.formatted_duration} ({travel_mode.value}).\n"
                        f"Note: this is a test simulation as local offline map datasets are not yet installed.\n"
                        f"Route calculated successfully; turn-by-turn guidance has not been started."
                    )
                else:
                    msg = (
                        f"Route planned from {route.origin.display_name} to {route.destination.display_name}, "
                        f"boss: {route.formatted_distance}, approx {route.formatted_duration} ({travel_mode.value}).\n"
                        f"Route calculated successfully; turn-by-turn guidance has not been started."
                    )

            return NavigationActionResult(
                success=True,
                query_type=query_type,
                message=msg,
                route=route,
                is_simulated=route.is_simulated,
            )

        except RoutingNotAvailableError as rna_err:
            return NavigationActionResult(
                success=False,
                query_type=query_type,
                message=f"Real offline navigation is currently unavailable, boss: {rna_err}",
                error="RoutingNotAvailableError",
            )
        except DestinationNotFoundError as dnf_err:
            return NavigationActionResult(
                success=False,
                query_type=query_type,
                message=f"I couldn't resolve that location, boss: {dnf_err}",
                error="DestinationNotFoundError",
            )
        except UnsupportedTravelModeError as utm_err:
            return NavigationActionResult(
                success=False,
                query_type=query_type,
                message=f"The travel mode '{travel_mode.value}' is not supported by the navigation provider, boss: {utm_err}",
                error="UnsupportedTravelModeError",
            )
        except ProviderUnavailableError as pu_err:
            return NavigationActionResult(
                success=False,
                query_type=query_type,
                message=f"The navigation provider is currently unavailable, boss: {pu_err}",
                error="ProviderUnavailableError",
            )
        except LocationPermissionRequiredError as lpr_err:
            return NavigationActionResult(
                success=False,
                query_type=query_type,
                message=f"Location permission is required to use your current location, boss: {lpr_err}",
                error="LocationPermissionRequiredError",
            )
        except Exception as exc:
            logger.error("Navigation planning error: %s", exc)
            return NavigationActionResult(
                success=False,
                query_type=query_type,
                message=f"I couldn't calculate the route, boss: {exc}",
                error=str(exc),
            )

    def execute_navigation_task(
        self,
        query: str,
        confirm_callback: Optional[Callable[..., Any]] = None,
        interactive_token: Optional[HumanInteractiveToken] = None,
        cancellation_token: Optional[CancellationToken] = None,
        **kwargs: Any,
    ) -> str:
        """Top-level task execution invoked by TomOrchestrator."""
        res = self.execute_pipeline(
            query=query,
            confirm_callback=confirm_callback,
            interactive_token=interactive_token,
            cancellation_token=cancellation_token,
            **kwargs,
        )
        return res.message


__all__ = [
    "NAVIGATION_SYSTEM_PROMPT",
    "NavigationActionResult",
    "TomNavigationAgent",
]
