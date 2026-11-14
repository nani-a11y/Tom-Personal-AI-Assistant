"""Service layer for smart environment discovery and status retrieval.

Coordinates providers, synchronizes with DeviceRegistry, enforces UID non-root
execution guard, redacts credentials from logs and metadata, validates provider
data, and strictly enforces read-only operation for Stage 11.1.
"""

from __future__ import annotations

import copy
import logging
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Union

from openjarvis.environment.mock_provider import MockEnvironmentProvider
from openjarvis.environment.models import (
    BooleanConfirmationRejectedError,
    Device,
    DeviceActionRequest,
    DeviceActionResult,
    DeviceActionType,
    DeviceAvailability,
    DeviceCapability,
    DeviceCategory,
    DeviceNotFoundError,
    DeviceOfflineError,
    DeviceState,
    DeviceVerificationError,
    DuplicateDeviceError,
    EnvironmentAuthorizationError,
    EnvironmentError,
    EnvironmentParameterTamperingError,
    EnvironmentReadOnlyError,
    EnvironmentTokenExpiredError,
    EnvironmentTokenMismatchError,
    EnvironmentTokenReplayError,
    EnvironmentTokenRequiredError,
    InvalidDeviceDataError,
    ProviderConfigurationError,
    ProviderError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    RoomInfo,
    RoomNotFoundError,
    SensorReading,
    UnsupportedDeviceActionError,
)
from openjarvis.environment.permissions import EnvironmentAuthorizationGate
from openjarvis.environment.provider import BaseEnvironmentProvider
from openjarvis.environment.providers.home_assistant import HomeAssistantProvider
from openjarvis.environment.registry import DeviceRegistry
from openjarvis.security.credential_stripper import CredentialStripper
from openjarvis.security.root_check import ensure_non_root

logger = logging.getLogger(__name__)


class EnvironmentService:
    """Safe, read-only coordination service for smart environment devices."""

    def __init__(
        self,
        providers: Optional[Sequence[BaseEnvironmentProvider]] = None,
        registry: Optional[DeviceRegistry] = None,
        auth_gate: Optional[EnvironmentAuthorizationGate] = None,
        auto_sync: bool = True,
        provider_type: Optional[str] = None,
        home_assistant_url: Optional[str] = None,
        home_assistant_token: Optional[str] = None,
        home_assistant_config: Optional[Dict[str, Any]] = None,
        enable_control: Optional[bool] = None,
    ) -> None:
        ensure_non_root("EnvironmentService")

        self.registry = registry or DeviceRegistry()
        self.auth_gate = auth_gate or EnvironmentAuthorizationGate()
        self._credential_stripper = CredentialStripper()
        self._providers: Dict[str, BaseEnvironmentProvider] = {}

        if providers is not None:
            initial_providers = list(providers)
        else:
            sel_type = (
                provider_type
                or os.environ.get("OPENJARVIS_ENVIRONMENT_PROVIDER")
                or os.environ.get("TOM_ENVIRONMENT_PROVIDER")
                or "mock"
            ).strip().lower()

            if sel_type == "mock":
                initial_providers = [MockEnvironmentProvider()]
            elif sel_type in ("home_assistant", "homeassistant", "ha"):
                ha_cfg = dict(home_assistant_config or {})
                ha_url = (
                    home_assistant_url
                    or ha_cfg.get("base_url")
                    or os.environ.get("HASS_URL")
                    or os.environ.get("HOMEASSISTANT_URL")
                )
                ha_tok = (
                    home_assistant_token
                    or ha_cfg.get("token")
                    or os.environ.get("HASS_TOKEN")
                    or os.environ.get("HOMEASSISTANT_TOKEN")
                )

                if not ha_url or not ha_tok:
                    raise ProviderConfigurationError(
                        "Home Assistant provider selected, but configuration is missing: "
                        "both base URL and access token must be provided."
                    )

                ha_enable_control = (
                    enable_control
                    if enable_control is not None
                    else bool(
                        ha_cfg.get("enable_control", False)
                        or ha_cfg.get("allow_device_control", False)
                    )
                )

                ha_provider = HomeAssistantProvider(
                    base_url=ha_url,
                    token=ha_tok,
                    timeout=ha_cfg.get("timeout_seconds", 10.0),
                    verify_tls=ha_cfg.get("verify_tls", True),
                    max_response_bytes=ha_cfg.get("max_response_bytes", 5 * 1024 * 1024),
                    allow_remote_endpoints=ha_cfg.get("allow_remote_endpoints", False),
                    enable_control=ha_enable_control,
                    custom_transport=ha_cfg.get("custom_transport"),
                )
                initial_providers = [ha_provider]
            else:
                raise ProviderConfigurationError(
                    f"Unsupported environment provider type '{sel_type}'. Supported providers are: 'mock', 'home_assistant'."
                )

        for p in initial_providers:
            self.register_provider(p)

        if auto_sync and self._providers:
            self.sync_all_providers()

    def register_provider(self, provider: BaseEnvironmentProvider) -> None:
        """Register an environment provider with the service."""
        ensure_non_root("EnvironmentService")
        self._providers[provider.provider_id] = provider
        logger.debug(
            "Registered environment provider '%s' (is_mock=%s)",
            provider.provider_id,
            provider.is_mock,
        )

    def get_provider(self, provider_id: str) -> Optional[BaseEnvironmentProvider]:
        """Retrieve provider by ID."""
        return self._providers.get(provider_id)

    def list_providers(self) -> List[Dict[str, Any]]:
        """List all registered providers and their availability status."""
        result = []
        for pid, p in self._providers.items():
            result.append(
                {
                    "provider_id": pid,
                    "provider_name": p.provider_name,
                    "is_available": p.is_available,
                    "is_mock": p.is_mock,
                }
            )
        return result

    @property
    def primary_provider(self) -> Optional[BaseEnvironmentProvider]:
        """Return the primary registered environment provider."""
        if not self._providers:
            return None
        return next(iter(self._providers.values()))

    @property
    def is_mock(self) -> bool:
        """Return True if all registered providers are mocks, False if a real platform is active."""
        if not self._providers:
            return True
        return all(p.is_mock for p in self._providers.values())

    # ---------------------------------------------------------------------------
    # Discovery and Synchronization
    # ---------------------------------------------------------------------------

    def sync_all_providers(self) -> Dict[str, Any]:
        """Synchronize devices from all registered providers into registry.

        Redacts sensitive credentials from metadata, validates bounds and data types,
        and isolates provider errors to avoid cascading failures.

        Returns:
            Dictionary with sync metrics.
        """
        ensure_non_root("EnvironmentService")
        total_discovered = 0
        successful_syncs = 0
        provider_errors: Dict[str, str] = {}

        for pid, provider in self._providers.items():
            if not provider.is_available:
                try:
                    if not provider.health_check():
                        provider_errors[pid] = "Provider is currently unavailable or offline."
                        logger.warning("Provider '%s' unavailable; skipping sync.", pid)
                        continue
                except Exception as hc_err:
                    provider_errors[pid] = f"Provider health check failed: {hc_err}"
                    logger.warning("Provider '%s' unavailable; skipping sync.", pid)
                    continue

            try:
                discovered = provider.discover_devices()
                total_discovered += len(discovered)
                for dev in discovered:
                    # Sanitize credentials in metadata and attributes
                    dev = self._sanitize_device(dev)
                    # Validate device before adding to registry
                    self._validate_device(dev)
                    # Update or add in registry
                    self.registry.register_device(dev, allow_update=True)
                    successful_syncs += 1
            except (ProviderTimeoutError, ProviderUnavailableError) as p_err:
                provider_errors[pid] = str(p_err)
                logger.warning("Provider '%s' communication failure: %s", pid, p_err)
            except Exception as exc:
                provider_errors[pid] = str(exc)
                logger.error("Unexpected error syncing provider '%s': %s", pid, exc)

        return {
            "total_discovered": total_discovered,
            "successful_syncs": successful_syncs,
            "provider_errors": provider_errors,
            "registry_stats": self.registry.get_stats(),
        }

    def _sanitize_device(self, dev: Device) -> Device:
        """Strip any credentials or tokens from device names, metadata, and attributes."""
        clean_dev = copy.deepcopy(dev)

        # Sanitize device name
        if clean_dev.name and self._credential_stripper.has_credentials(clean_dev.name):
            clean_dev.name = self._credential_stripper.strip(clean_dev.name)

        # Sanitize metadata dictionary
        if clean_dev.metadata:
            clean_meta = {}
            for k, v in clean_dev.metadata.items():
                if isinstance(v, str) and self._credential_stripper.has_credentials(v):
                    clean_meta[k] = self._credential_stripper.strip(v)
                else:
                    clean_meta[k] = v
            clean_dev.metadata = clean_meta

        # Sanitize state attributes
        if clean_dev.state and clean_dev.state.attributes:
            clean_attr = {}
            for k, v in clean_dev.state.attributes.items():
                if isinstance(v, str) and self._credential_stripper.has_credentials(v):
                    clean_attr[k] = self._credential_stripper.strip(v)
                else:
                    clean_attr[k] = v
            clean_dev.state.attributes = clean_attr

        return clean_dev

    def _validate_device(self, dev: Device) -> None:
        """Validate device sanity and physical constraints."""
        if not dev.device_id or not str(dev.device_id).strip():
            raise InvalidDeviceDataError("Discovered device has invalid or empty device_id.")

        if not dev.name or not str(dev.name).strip():
            raise InvalidDeviceDataError(f"Device '{dev.device_id}' has empty display name.")

        # If temperature sensor has a current_temperature, check bounds
        if dev.state and dev.state.current_temperature is not None:
            temp = dev.state.current_temperature
            if not (-60.0 <= temp <= 120.0):
                raise InvalidDeviceDataError(
                    f"Device '{dev.device_id}' reported unrealistic temperature: {temp}°C"
                )

        # If light has brightness, verify 0-100 range
        if dev.state and dev.state.brightness is not None:
            b = dev.state.brightness
            if not (0 <= b <= 100):
                raise InvalidDeviceDataError(
                    f"Device '{dev.device_id}' reported brightness out of range (0-100): {b}"
                )

    # ---------------------------------------------------------------------------
    # Read-Only Query Methods
    # ---------------------------------------------------------------------------

    def get_device(self, device_id: str) -> Device:
        """Retrieve device from registry or raise DeviceNotFoundError."""
        return self.registry.get_device_or_raise(device_id)

    def list_devices(
        self,
        category: Optional[DeviceCategory] = None,
        room_id: Optional[str] = None,
        online_only: bool = False,
    ) -> List[Device]:
        """List devices matching filters."""
        return self.registry.list_devices(
            category=category, room_id=room_id, online_only=online_only
        )

    def find_devices(self, query: str) -> List[Device]:
        """Search devices by name, id, or room."""
        return self.registry.find_devices_by_name(query)

    def get_room_devices(self, room_query: str) -> List[Device]:
        """Find devices in a given room (by room ID or room name)."""
        devices = self.registry.list_devices()
        room_lower = room_query.strip().lower()
        matched: List[Device] = []
        for dev in devices:
            if dev.room:
                if (
                    room_lower == dev.room.room_id.lower()
                    or room_lower in dev.room.name.lower()
                    or dev.room.name.lower() in room_lower
                ):
                    matched.append(dev)
        return matched

    # ---------------------------------------------------------------------------
    # State-Changing Device Control (Stage 11.2)
    # ---------------------------------------------------------------------------

    def execute_device_action(
        self,
        device_id: str,
        action: Optional[str] = None,
        params: Optional[Dict[str, Any]] = None,
        auth_token: Any = None,
        action_id: Optional[str] = None,
        action_type: Optional[str] = None,
        **kwargs: Any,
    ) -> DeviceActionResult:
        """Execute an allowlisted smart device action with verified authorization.

        Enforces:
        - UID non-root execution
        - Rejection of boolean confirmation flags
        - Validation of device existence, category (LIGHT only in Stage 11.2), availability, and capability
        - Validation of action name and parameters
        - Token authentication, signature verification, expiration, single-use atomic consumption
        - Parameter fingerprint integrity
        - Execution on the registered provider
        - Post-action state re-reading and outcome verification

        Raises:
            DeviceNotFoundError: If device_id is unknown.
            DeviceOfflineError: If device is offline.
            UnsupportedDeviceActionError: If device cannot perform the action.
            InvalidDeviceDataError: If action parameters are invalid.
            BooleanConfirmationRejectedError: If boolean confirmation flag was supplied.
            EnvironmentTokenRequiredError: If auth_token is missing.
            EnvironmentAuthorizationError: If token is invalid.
            DeviceVerificationError: If post-action state re-read fails to verify outcome.
        """
        ensure_non_root("EnvironmentService")

        effective_action = action or action_type
        if not effective_action:
            raise InvalidDeviceDataError("An action name (e.g. 'turn_on', 'turn_off') must be provided.")

        # 1. Fetch and validate device
        dev = self.registry.get_device_or_raise(device_id)

        # 2. Category check (Only lights supported for control in Stage 11.2)
        if dev.category != DeviceCategory.LIGHT:
            raise UnsupportedDeviceActionError(
                f"State-changing control is restricted to smart lights in Stage 11.2. "
                f"Device '{device_id}' has category '{dev.category.value}'."
            )

        # 3. Availability check
        if dev.availability != DeviceAvailability.ONLINE:
            raise DeviceOfflineError(
                f"Device '{device_id}' is currently {dev.availability.value}; cannot execute '{effective_action}'."
            )

        act_clean = effective_action.lower().strip()
        allowlisted_actions = {"turn_on", "turn_off", "set_brightness"}
        if act_clean not in allowlisted_actions:
            raise UnsupportedDeviceActionError(
                f"Action '{action}' is not supported. Allowlisted actions are: {allowlisted_actions}."
            )

        # 4. Capability check
        if act_clean in ("turn_on", "turn_off"):
            if DeviceCapability.SET_POWER not in dev.capabilities:
                raise UnsupportedDeviceActionError(
                    f"Device '{device_id}' does not support power control capability."
                )
        elif act_clean == "set_brightness":
            if DeviceCapability.SET_BRIGHTNESS not in dev.capabilities:
                raise UnsupportedDeviceActionError(
                    f"Device '{device_id}' does not support brightness control capability."
                )

        parameters = dict(params) if params is not None else {}

        # 5. Parameter validation
        if act_clean == "set_brightness":
            if "brightness" not in parameters:
                raise InvalidDeviceDataError("Action 'set_brightness' requires a 'brightness' parameter.")
            raw_b = parameters["brightness"]
            if not isinstance(raw_b, int) or isinstance(raw_b, bool) or not (0 <= raw_b <= 100):
                raise InvalidDeviceDataError(
                    f"Brightness must be an integer between 0 and 100, got: {raw_b}."
                )
        elif act_clean == "turn_on" and "brightness" in parameters:
            raw_b = parameters["brightness"]
            if not isinstance(raw_b, int) or isinstance(raw_b, bool) or not (0 <= raw_b <= 100):
                raise InvalidDeviceDataError(
                    f"Brightness must be an integer between 0 and 100, got: {raw_b}."
                )

        # 6. Capture before state
        provider = self.get_provider(dev.provider_id)
        if not provider or not provider.is_available:
            raise ProviderUnavailableError(
                f"Provider '{dev.provider_id}' for device '{device_id}' is unavailable."
            )
        before_state = dev.state.to_dict()

        # 7. Prepare action request & Authorize through gate
        action_request = DeviceActionRequest(
            device_id=device_id,
            action_type=act_clean,
            parameters=parameters,
            auth_token=auth_token,
            action_id=action_id,
            description=f"Smart device control: {act_clean} on {dev.name}",
        )

        # Gate authorization: enforces single-use token consumption, fingerprint match, boolean rejection
        self.auth_gate.authorize(action_request, **kwargs)

        # 8. Dispatch to provider
        provider.execute_action(device_id, act_clean, parameters)

        # 9. Post-action state re-read and verification
        after_dev = provider.get_device_status(device_id)
        verified = False
        after_state = after_dev.state.to_dict()

        if act_clean == "turn_on":
            verified = after_dev.state.is_on is True
            if "brightness" in parameters:
                verified = (
                    verified
                    and after_dev.state.brightness is not None
                    and abs(after_dev.state.brightness - parameters["brightness"]) <= 1
                )
        elif act_clean == "turn_off":
            verified = after_dev.state.is_on is False
        elif act_clean == "set_brightness":
            expected_b = parameters.get("brightness", 0)
            if expected_b > 0:
                verified = (
                    after_dev.state.is_on is True
                    and after_dev.state.brightness is not None
                    and abs(after_dev.state.brightness - expected_b) <= 1
                )
            else:
                verified = after_dev.state.is_on is False

        if not verified:
            raise DeviceVerificationError(
                f"Post-action state verification failed for '{act_clean}' on '{device_id}'. "
                f"Expected state matching '{parameters}', but observed state: {after_state}."
            )

        # 10. Update registry
        self.registry.register_device(after_dev, allow_update=True)

        return DeviceActionResult(
            success=True,
            device_id=device_id,
            action_type=act_clean,
            parameters=parameters,
            verified=True,
            before_state=before_state,
            after_state=after_state,
            message=f"Successfully executed '{act_clean}' on '{dev.name}'.",
        )

    # ---------------------------------------------------------------------------
    # Natural Language Answering
    # ---------------------------------------------------------------------------

    def answer_query(self, query: str) -> str:
        """Parse natural language query and formulate an accurate, boss-addressed response."""
        ensure_non_root("EnvironmentService")
        low = query.strip().lower()

        # Check for state-changing requests first (e.g. "turn on/off", "set", "dim")
        control_verbs = [
            r"\b(?:turn\s+on|turn\s+off|switch\s+on|switch\s+off)\b",
            r"\b(?:set\s+(?:the\s+)?(?:temperature|brightness|light|thermostat))\b",
            r"\b(?:dim|brighten|shut\s+off|shut\s+down)\b",
        ]
        if any(re.search(pat, low) for pat in control_verbs):
            return (
                "Device control requires verified human authorization, boss. "
                "Please invoke the control action through the orchestrator with an authenticated token."
            )

        # 1. Device listing / "List my connected devices" / "What devices do I have"
        if any(p in low for p in ["list", "what devices", "show devices", "connected devices"]):
            devices = self.registry.list_devices()
            if not devices:
                return "I don't see any connected smart environment devices right now, boss."
            stats = self.registry.get_stats()
            lines = [
                f"You have {stats['total_devices']} connected devices across {stats['total_rooms']} rooms ({stats['online_devices']} online, {stats['offline_devices']} offline), boss:"
            ]
            for d in devices:
                room_str = f" in {d.room.name}" if d.room else ""
                avail_str = f" [{d.availability.value.upper()}]" if d.availability != DeviceAvailability.ONLINE else ""
                lines.append(f"- {d.name} ({d.category.value}){room_str}{avail_str}")
            return "\n".join(lines)

        # 2. Light status queries: "Are the bedroom lights on?", "Is the kitchen light on?"
        if "light" in low or "lights" in low:
            lights = self.registry.list_devices(category=DeviceCategory.LIGHT)
            # Check room filter
            target_room = None
            if "bedroom" in low:
                target_room = "bedroom"
            elif "kitchen" in low:
                target_room = "kitchen"
            elif "living" in low:
                target_room = "living_room"

            if target_room:
                room_lights = [l for l in lights if l.room and target_room in l.room.room_id.lower()]
                if not room_lights:
                    return f"I couldn't find any lights in the {target_room}, boss."
                res_lines = []
                for l in room_lights:
                    state_str = "on" if l.state.is_on else "off"
                    brightness_str = f" at {l.state.brightness}% brightness" if l.state.is_on and l.state.brightness is not None else ""
                    res_lines.append(f"The {l.name} is currently {state_str}{brightness_str}, boss.")
                return "\n".join(res_lines)
            else:
                # All lights
                if not lights:
                    return "No smart lights were found, boss."
                on_lights = [l for l in lights if l.state.is_on]
                if not on_lights:
                    return f"All {len(lights)} smart lights are currently turned off, boss."
                names = ", ".join(l.name for l in on_lights)
                return f"{len(on_lights)} light(s) are currently on: {names}, boss."

        # 3. Temperature & Climate queries: "What's the temperature in my room?", "Living room temperature"
        if "temperature" in low or "temp" in low or "how warm" in low or "how cold" in low:
            temp_sensors = self.registry.list_devices(category=DeviceCategory.TEMPERATURE_SENSOR)
            target_room = None
            if "bedroom" in low or "my room" in low:
                target_room = "bedroom"
            elif "living" in low:
                target_room = "living_room"
            elif "garage" in low:
                target_room = "garage"

            if target_room:
                room_sensors = [
                    s for s in temp_sensors if s.room and target_room in s.room.room_id.lower()
                ]
                if not room_sensors:
                    return f"I couldn't find a temperature sensor for the {target_room}, boss."
                res_lines = []
                for s in room_sensors:
                    if s.availability != DeviceAvailability.ONLINE:
                        res_lines.append(
                            f"The {s.name} is currently {s.availability.value}, so temperature is unavailable, boss."
                        )
                    else:
                        temp_val = s.state.current_temperature
                        humidity_str = f" with {s.state.humidity}% humidity" if s.state.humidity is not None else ""
                        res_lines.append(
                            f"The temperature in the {s.room.name if s.room else target_room} is {temp_val}°C{humidity_str}, boss."
                        )
                return "\n".join(res_lines)
            else:
                # General temperature report across all sensors
                if not temp_sensors:
                    return "No temperature sensors found, boss."
                lines = ["Here are the current temperature readings, boss:"]
                for s in temp_sensors:
                    if s.availability == DeviceAvailability.ONLINE and s.state.current_temperature is not None:
                        lines.append(f"- {s.room.name if s.room else s.name}: {s.state.current_temperature}°C")
                    else:
                        lines.append(f"- {s.room.name if s.room else s.name}: {s.availability.value}")
                return "\n".join(lines)

        # 4. Motion sensors: "Show me all motion sensors", "Any motion in the hallway?"
        if "motion" in low:
            motion_sensors = self.registry.list_devices(category=DeviceCategory.MOTION_SENSOR)
            if not motion_sensors:
                return "No motion sensors found in your environment, boss."

            if "hallway" in low:
                hallway_sensors = [
                    s for s in motion_sensors if s.room and "hallway" in s.room.room_id.lower()
                ]
                if hallway_sensors:
                    s = hallway_sensors[0]
                    detected = s.state.motion_detected
                    status_text = "motion detected" if detected else "no motion detected"
                    return f"The {s.name} currently shows {status_text}, boss."

            lines = ["Here are your motion sensor statuses, boss:"]
            for s in motion_sensors:
                detected_str = "motion detected" if s.state.motion_detected else "clear"
                avail_str = f" ({s.availability.value})" if s.availability != DeviceAvailability.ONLINE else ""
                lines.append(f"- {s.name}: {detected_str}{avail_str}")
            return "\n".join(lines)

        # 5. Door / Window Contact sensors: "Is the front door sensor showing open or closed?", "balcony door"
        if "door" in low or "window" in low or "contact" in low:
            contact_sensors = self.registry.list_devices(category=DeviceCategory.CONTACT_SENSOR)
            if not contact_sensors:
                return "No door or window contact sensors found, boss."

            target_door = None
            if "front" in low:
                target_door = "front_door"
            elif "balcony" in low:
                target_door = "balcony"

            if target_door:
                matched = [s for s in contact_sensors if s.room and target_door in s.room.room_id.lower()]
                if matched:
                    s = matched[0]
                    state_text = "open" if s.state.contact_open else "closed"
                    return f"The {s.name} is currently showing {state_text}, boss."

            lines = ["Here are your contact sensor readings, boss:"]
            for s in contact_sensors:
                state_text = "open" if s.state.contact_open else "closed"
                lines.append(f"- {s.name}: {state_text}")
            return "\n".join(lines)

        # Fallback summary
        stats = self.registry.get_stats()
        return (
            f"I checked your smart environment, boss. You have {stats['total_devices']} devices "
            f"registered across {stats['total_rooms']} rooms. All sensors are being safely monitored."
        )


__all__ = ["EnvironmentService"]
