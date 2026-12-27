"""Home Assistant integration provider for Tom's smart environment subsystem.

Connects to a user-configured local Home Assistant instance via its REST API:
- Validates local / private endpoint schemes and URLs.
- Long-Lived Access Token authentication with strict credential redaction.
- Discovers supported entities: lights, temperature, humidity, motion, contact sensors.
- Maps Home Assistant entity states and attributes into typed openjarvis models.
- Performs unit conversions (e.g. °F -> °C) and brightness percentage scaling (0-255 -> 0-100).
- Honors unavailable and unknown states without misrepresenting them as online.
- Fails closed on state-changing actions (read-only for Stage 11.3).
"""

from __future__ import annotations

import ipaddress
import json
import logging
import os
import ssl
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Tuple

from openjarvis.environment.models import (
    Device,
    DeviceAvailability,
    DeviceCapability,
    DeviceCategory,
    DeviceNotFoundError,
    DeviceOfflineError,
    DeviceState,
    EnvironmentReadOnlyError,
    InvalidDeviceDataError,
    ProviderConfigurationError,
    ProviderError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    RoomInfo,
    SensorReading,
    UnsupportedDeviceActionError,
)
from openjarvis.environment.provider import BaseEnvironmentProvider
from openjarvis.security.credential_stripper import CredentialStripper
from openjarvis.security.root_check import ensure_non_root

logger = logging.getLogger(__name__)


def is_local_or_private_host(hostname: str) -> bool:
    """Check if hostname is a local or private network endpoint.

    Permits:
    - localhost, homeassistant, hass
    - hostnames ending in .local, .lan, .home, .internal, .homeassistant
    - private IP addresses (10.0.0.0/8, 172.16.0.0/12, 192.168.0.0/16)
    - loopback addresses (127.0.0.0/8, ::1)

    Explicitly rejects link-local addresses (169.254.0.0/16, fe80::/10) to
    prevent SSRF against cloud metadata services.
    """
    if not hostname:
        return False
    h = hostname.lower().strip("[]").strip()
    if h in ("localhost", "homeassistant", "hass"):
        return True
    if any(
        h.endswith(suffix)
        for suffix in (".local", ".lan", ".home", ".internal", ".homeassistant")
    ):
        return True
    try:
        ip = ipaddress.ip_address(h)
        if ip.is_link_local:
            return False
        return ip.is_private or ip.is_loopback
    except ValueError:
        return False


def validate_home_assistant_endpoint(
    url: str, allow_remote_endpoints: bool = False
) -> str:
    """Validate and normalize a Home Assistant endpoint URL.

    Args:
        url: URL string to validate.
        allow_remote_endpoints: If True, permits public or external hostnames.

    Returns:
        Cleaned base URL without trailing slash.

    Raises:
        ProviderConfigurationError: If URL is empty, has an unsupported scheme, or violates safety rules.
    """
    if not url or not str(url).strip():
        raise ProviderConfigurationError("Home Assistant base URL cannot be empty.")

    cleaned = str(url).strip()
    try:
        parsed = urllib.parse.urlparse(cleaned)
    except Exception as exc:
        raise ProviderConfigurationError(
            f"Malformed Home Assistant URL: {exc}"
        ) from exc

    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise ProviderConfigurationError(
            f"Invalid Home Assistant URL scheme '{scheme}': only 'http' and 'https' are allowed."
        )

    if not parsed.hostname:
        raise ProviderConfigurationError(
            "Invalid Home Assistant URL: missing hostname."
        )

    if not allow_remote_endpoints:
        if not is_local_or_private_host(parsed.hostname):
            raise ProviderConfigurationError(
                f"Remote or public Home Assistant endpoint '{parsed.hostname}' was rejected for security. "
                "Only local/private endpoints (.local, 192.168.x.x, 10.x.x.x, 172.16-31.x.x, localhost) "
                "are permitted by default. Set allow_remote_endpoints=True to allow external connections."
            )

    # Return base URL without trailing slash
    port_str = f":{parsed.port}" if parsed.port else ""
    return f"{scheme}://{parsed.hostname}{port_str}".rstrip("/")


class HomeAssistantProvider(BaseEnvironmentProvider):
    """Production Home Assistant REST API provider adhering to BaseEnvironmentProvider."""

    def __init__(
        self,
        base_url: str,
        token: Optional[str] = None,
        *,
        timeout: float = 10.0,
        verify_tls: bool = True,
        max_response_bytes: int = 5 * 1024 * 1024,
        allow_remote_endpoints: bool = False,
        enable_control: bool = False,
        custom_transport: Optional[Callable[..., Tuple[int, bytes]]] = None,
    ) -> None:
        """Initialize Home Assistant provider with strict security boundaries.

        Args:
            base_url: Base URL of Home Assistant (e.g. 'http://homeassistant.local:8123').
            token: Long-Lived Access Token. If None, resolved from environment/credentials.
            timeout: Connection and response timeout in seconds (default: 10.0s).
            verify_tls: Whether to enforce TLS certificate verification (default: True).
            max_response_bytes: Maximum allowed response size (default: 5 MB).
            allow_remote_endpoints: If True, permits non-private endpoints.
            enable_control: Whether state-changing device control is enabled (default: False, read-only).
            custom_transport: Optional hook for test isolation without network access.
        """
        ensure_non_root("HomeAssistantProvider")

        self._base_url = validate_home_assistant_endpoint(
            base_url, allow_remote_endpoints=allow_remote_endpoints
        )

        resolved_token = token
        if not resolved_token:
            resolved_token = os.environ.get("HASS_TOKEN") or os.environ.get(
                "HOMEASSISTANT_TOKEN"
            )

        if not resolved_token or not resolved_token.strip():
            raise ProviderConfigurationError(
                "Home Assistant access token is missing or empty. Provide an authenticated Long-Lived Access Token."
            )

        self._token = resolved_token.strip()
        self._timeout = max(0.5, float(timeout))
        self._verify_tls = bool(verify_tls)
        self._max_response_bytes = max(1024, int(max_response_bytes))
        self._allow_remote_endpoints = bool(allow_remote_endpoints)
        self._enable_control = bool(enable_control)
        self._custom_transport = custom_transport

        self._credential_stripper = CredentialStripper()
        self._area_cache: Dict[str, str] = {}
        self._is_available: bool = False

    @property
    def provider_id(self) -> str:
        return "home_assistant"

    @property
    def provider_name(self) -> str:
        return "Home Assistant"

    @property
    def is_available(self) -> bool:
        return self._is_available

    @property
    def is_mock(self) -> bool:
        """Explicitly reports False: this is a real platform integration."""
        return False

    @property
    def enable_control(self) -> bool:
        """Whether state-changing device control is enabled."""
        return self._enable_control

    @property
    def base_url(self) -> str:
        return self._base_url

    def __repr__(self) -> str:
        # Never leak token in string representation
        return (
            f"HomeAssistantProvider(base_url='{self._base_url}', "
            f"is_available={self._is_available}, enable_control={self._enable_control})"
        )

    def __str__(self) -> str:
        return f"HomeAssistantProvider({self._base_url})"

    # ---------------------------------------------------------------------------
    # HTTP Transport
    # ---------------------------------------------------------------------------

    def _redact_token(self, text: str) -> str:
        """Scrub token from any error message or string."""
        if not text:
            return ""
        scrubbed = text.replace(self._token, "***REDACTED***")
        return self._credential_stripper.strip(scrubbed)

    def _request(
        self,
        endpoint: str,
        method: str = "GET",
        payload: Optional[Dict[str, Any]] = None,
    ) -> Any:
        """Execute HTTP request against Home Assistant REST API.

        Raises:
            ProviderUnavailableError: On authentication failure or connection drop.
            ProviderTimeoutError: If request times out (state changes are not retried).
            DeviceNotFoundError: If endpoint returns 404.
            InvalidDeviceDataError: If returned data is not valid JSON.
            ProviderError: On response size limit or protocol errors.
        """
        path = endpoint if endpoint.startswith("/") else f"/{endpoint}"
        full_url = f"{self._base_url}{path}"
        headers = {
            "Authorization": f"Bearer {self._token}",
            "Content-Type": "application/json",
            "User-Agent": "OpenJarvis-Tom/1.0",
        }

        payload_bytes: Optional[bytes] = None
        if payload is not None:
            payload_bytes = json.dumps(payload).encode("utf-8")

        # 1. Custom transport hook for unit testing without network
        if self._custom_transport is not None:
            try:
                try:
                    status_code, body_bytes = self._custom_transport(
                        method, full_url, headers, payload_bytes
                    )
                except TypeError:
                    status_code, body_bytes = self._custom_transport(
                        method, full_url, headers
                    )
            except Exception as tr_exc:
                safe_err = self._redact_token(str(tr_exc))
                if "timeout" in safe_err.lower():
                    if method.upper() == "POST":
                        raise ProviderTimeoutError(
                            f"State-changing request to Home Assistant timed out: {safe_err}; "
                            "not retrying to avoid duplicate execution."
                        ) from tr_exc
                    raise ProviderTimeoutError(
                        f"Home Assistant request timed out: {safe_err}"
                    ) from tr_exc
                raise ProviderUnavailableError(
                    f"Home Assistant transport error: {safe_err}"
                ) from tr_exc

            if status_code in (401, 403):
                raise ProviderUnavailableError(
                    "Authentication failed: invalid or unauthorized Home Assistant token."
                )
            if status_code == 404:
                raise DeviceNotFoundError(
                    f"Requested entity or service was not found: {endpoint}"
                )
            if not (200 <= status_code < 300):
                raise ProviderError(
                    f"Home Assistant returned HTTP status {status_code}."
                )

            if len(body_bytes) > self._max_response_bytes:
                raise ProviderError(
                    f"Home Assistant response size ({len(body_bytes)} bytes) exceeded limit of {self._max_response_bytes} bytes."
                )

            if not body_bytes or not body_bytes.strip():
                return []

            try:
                return json.loads(body_bytes.decode("utf-8"))
            except Exception as j_exc:
                raise InvalidDeviceDataError(
                    f"Home Assistant returned invalid JSON: {j_exc}"
                ) from j_exc

        # 2. Standard urllib.request network execution
        ssl_ctx: Optional[ssl.SSLContext] = None
        if self._base_url.startswith("https"):
            ssl_ctx = ssl.create_default_context()
            if not self._verify_tls:
                logger.warning(
                    "TLS verification disabled for Home Assistant connection."
                )
                ssl_ctx.check_hostname = False
                ssl_ctx.verify_mode = ssl.CERT_NONE

        req = urllib.request.Request(
            full_url, data=payload_bytes, headers=headers, method=method
        )
        # Always bypass ambient HTTP(S)_PROXY env vars so bearer tokens cannot
        # be intercepted by an external proxy.
        handlers: list[urllib.request.BaseHandler] = [urllib.request.ProxyHandler({})]
        if ssl_ctx is not None:
            handlers.append(urllib.request.HTTPSHandler(context=ssl_ctx))
        opener = urllib.request.build_opener(*handlers)
        try:
            with opener.open(req, timeout=self._timeout) as resp:
                status_code = resp.status
                raw_bytes = resp.read(self._max_response_bytes + 1)
                if len(raw_bytes) > self._max_response_bytes:
                    raise ProviderError(
                        f"Home Assistant response size exceeded limit of {self._max_response_bytes} bytes."
                    )
                if not raw_bytes or not raw_bytes.strip():
                    return []
                return json.loads(raw_bytes.decode("utf-8"))

        except urllib.error.HTTPError as he:
            if he.code in (401, 403):
                raise ProviderUnavailableError(
                    "Authentication failed: invalid or unauthorized Home Assistant token."
                )
            if he.code == 404:
                raise DeviceNotFoundError(
                    f"Requested entity or service was not found: {endpoint}"
                )
            raise ProviderError(
                f"Home Assistant request failed with HTTP status {he.code}."
            )

        except urllib.error.URLError as ue:
            safe_msg = self._redact_token(str(ue.reason))
            if "timed out" in safe_msg.lower():
                if method.upper() == "POST":
                    raise ProviderTimeoutError(
                        f"State-changing request to Home Assistant timed out after {self._timeout}s: {safe_msg}; "
                        "not retrying to avoid duplicate execution."
                    )
                raise ProviderTimeoutError(
                    f"Connection to Home Assistant timed out after {self._timeout}s: {safe_msg}"
                )
            raise ProviderUnavailableError(
                f"Failed to connect to Home Assistant at {self._base_url}: {safe_msg}"
            )

        except TimeoutError as te:
            if method.upper() == "POST":
                raise ProviderTimeoutError(
                    f"State-changing request to Home Assistant timed out after {self._timeout}s; "
                    "not retrying to avoid duplicate execution."
                ) from te
            raise ProviderTimeoutError(
                f"Connection to Home Assistant timed out after {self._timeout}s."
            ) from te

        except json.JSONDecodeError as jde:
            raise InvalidDeviceDataError(
                f"Home Assistant returned invalid JSON data: {jde}"
            )

        except Exception as exc:
            safe_exc = self._redact_token(str(exc))
            raise ProviderError(
                f"Home Assistant communication error: {safe_exc}"
            ) from exc

    # ---------------------------------------------------------------------------
    # Health Check and Metadata
    # ---------------------------------------------------------------------------

    def health_check(self) -> bool:
        """Perform health check to verify backend connectivity and authentication."""
        try:
            data = self._request("/api/")
            if isinstance(data, dict) and data.get("message") == "API running.":
                self._is_available = True
                return True
            self._is_available = False
            return False
        except Exception as exc:
            logger.debug(
                "Home Assistant health check failed: %s", self._redact_token(str(exc))
            )
            self._is_available = False
            return False

    def _sync_areas(self) -> None:
        """Retrieve and cache area names from area registry if accessible."""
        try:
            areas = self._request("/api/config/area_registry/list")
            if isinstance(areas, list):
                for a in areas:
                    if isinstance(a, dict) and "area_id" in a and "name" in a:
                        self._area_cache[a["area_id"]] = a["name"]
        except Exception as exc:
            logger.debug("Area registry synchronization not available: %s", exc)

    def _clean_attributes(self, attrs: Dict[str, Any]) -> Dict[str, Any]:
        """Strip sensitive credentials and token fragments from entity attributes."""
        cleaned: Dict[str, Any] = {}
        for k, v in attrs.items():
            if any(
                secret_word in k.lower()
                for secret_word in ("token", "secret", "password", "key", "auth")
            ):
                continue
            if isinstance(v, str):
                cleaned[k] = self._credential_stripper.strip(v)
            elif isinstance(v, (int, float, bool, list, dict)) or v is None:
                cleaned[k] = v
        return cleaned

    # ---------------------------------------------------------------------------
    # Entity to Device Mapping
    # ---------------------------------------------------------------------------

    def _map_entity_to_device(self, entity_data: Dict[str, Any]) -> Optional[Device]:
        """Map Home Assistant entity state object into a typed Device model."""
        if not isinstance(entity_data, dict):
            return None

        entity_id = entity_data.get("entity_id", "")
        if not entity_id or "." not in entity_id:
            return None

        domain, _, object_id = entity_id.partition(".")
        raw_state_str = str(entity_data.get("state", "")).strip()
        state_low = raw_state_str.lower()
        attributes = dict(entity_data.get("attributes") or {})

        # 1. Availability check: honor unavailable and unknown states
        if state_low in ("unavailable", "offline"):
            availability = DeviceAvailability.UNAVAILABLE
        elif state_low in ("unknown", ""):
            availability = DeviceAvailability.OFFLINE
        else:
            availability = DeviceAvailability.ONLINE

        category: Optional[DeviceCategory] = None
        capabilities: List[DeviceCapability] = []
        dev_state: Optional[DeviceState] = None

        # 2. Domain-specific mapping
        if domain == "light":
            category = DeviceCategory.LIGHT
            is_on = (
                (state_low == "on")
                if availability == DeviceAvailability.ONLINE
                else False
            )
            raw_b = attributes.get("brightness")
            brightness_pct: Optional[int] = None
            if is_on and raw_b is not None:
                try:
                    brightness_pct = max(0, min(100, round(float(raw_b) / 255.0 * 100)))
                except (ValueError, TypeError):
                    brightness_pct = None
            elif not is_on:
                brightness_pct = 0

            capabilities = [DeviceCapability.READ_STATUS, DeviceCapability.SET_POWER]
            if "brightness" in attributes or "supported_color_modes" in attributes:
                capabilities.append(DeviceCapability.SET_BRIGHTNESS)

            dev_state = DeviceState(
                is_on=is_on,
                brightness=brightness_pct,
                attributes=self._clean_attributes(attributes),
            )

        elif domain == "sensor":
            dev_class = str(attributes.get("device_class", "")).lower()
            unit = str(attributes.get("unit_of_measurement", "")).strip()

            if (
                dev_class == "temperature"
                or unit in ("°C", "°F", "C", "F", "K")
                or "temp" in entity_id.lower()
            ):
                category = DeviceCategory.TEMPERATURE_SENSOR
                temp_c: Optional[float] = None
                if availability == DeviceAvailability.ONLINE:
                    try:
                        raw_val = float(raw_state_str)
                        if unit in ("°F", "F"):
                            temp_c = round((raw_val - 32.0) * 5.0 / 9.0, 1)
                        elif unit == "K":
                            temp_c = round(raw_val - 273.15, 1)
                        else:
                            temp_c = round(raw_val, 1)
                        if not (-60.0 <= temp_c <= 120.0):
                            temp_c = None
                    except (ValueError, TypeError):
                        temp_c = None

                capabilities = [
                    DeviceCapability.READ_STATUS,
                    DeviceCapability.READ_SENSOR,
                ]
                dev_state = DeviceState(
                    current_temperature=temp_c,
                    attributes=self._clean_attributes(attributes),
                )

            elif dev_class == "humidity" or (
                unit == "%" and "humid" in entity_id.lower()
            ):
                category = DeviceCategory.HUMIDITY_SENSOR
                hum_val: Optional[float] = None
                if availability == DeviceAvailability.ONLINE:
                    try:
                        raw_val = float(raw_state_str)
                        if 0.0 <= raw_val <= 100.0:
                            hum_val = round(raw_val, 1)
                    except (ValueError, TypeError):
                        hum_val = None

                capabilities = [
                    DeviceCapability.READ_STATUS,
                    DeviceCapability.READ_SENSOR,
                ]
                dev_state = DeviceState(
                    humidity=hum_val,
                    attributes=self._clean_attributes(attributes),
                )
            else:
                # Unsupported sensor class (e.g. battery, power, energy, signal_strength)
                return None

        elif domain == "binary_sensor":
            dev_class = str(attributes.get("device_class", "")).lower()

            if (
                dev_class in ("motion", "occupancy", "presence")
                or "motion" in entity_id.lower()
            ):
                category = DeviceCategory.MOTION_SENSOR
                motion = (
                    (state_low == "on")
                    if availability == DeviceAvailability.ONLINE
                    else False
                )
                capabilities = [
                    DeviceCapability.READ_STATUS,
                    DeviceCapability.READ_SENSOR,
                ]
                dev_state = DeviceState(
                    motion_detected=motion,
                    attributes=self._clean_attributes(attributes),
                )

            elif dev_class in ("door", "window", "opening", "garage_door") or any(
                k in entity_id.lower() for k in ("door", "window", "contact")
            ):
                category = DeviceCategory.CONTACT_SENSOR
                # In Home Assistant binary_sensor: 'on' means open, 'off' means closed
                contact_open = (
                    (state_low == "on")
                    if availability == DeviceAvailability.ONLINE
                    else False
                )
                capabilities = [
                    DeviceCapability.READ_STATUS,
                    DeviceCapability.READ_SENSOR,
                ]
                dev_state = DeviceState(
                    contact_open=contact_open,
                    attributes=self._clean_attributes(attributes),
                )
            else:
                # Unsupported binary sensor (e.g. connectivity, smoke, moisture)
                return None
        else:
            # Unsupported domains (e.g. switch, automation, script, camera, climate)
            return None

        # 3. Room mapping (area_id or area_cache)
        room: Optional[RoomInfo] = None
        area_id = attributes.get("area_id") or attributes.get("room")
        if area_id:
            if not self._area_cache:
                self._sync_areas()
            area_id_clean = str(area_id).strip()
            area_name = self._area_cache.get(
                area_id_clean, area_id_clean.replace("_", " ").title()
            )
            room = RoomInfo(room_id=area_id_clean, name=area_name)

        # 4. Friendly name
        name = attributes.get("friendly_name") or entity_id

        return Device(
            device_id=entity_id,
            name=name,
            category=category,
            capabilities=capabilities,
            state=dev_state,
            room=room,
            availability=availability,
            provider_id=self.provider_id,
            metadata={"domain": domain, "entity_id": entity_id},
        )

    # ---------------------------------------------------------------------------
    # Discovery and Status Methods
    # ---------------------------------------------------------------------------

    def discover_devices(self) -> List[Device]:
        """Discover and return all supported smart environment entities from Home Assistant."""
        ensure_non_root("HomeAssistantProvider")

        # Sync area registry if not populated
        if not self._area_cache:
            self._sync_areas()

        states = self._request("/api/states")
        if not isinstance(states, list):
            raise InvalidDeviceDataError(
                "Home Assistant /api/states returned invalid non-list payload."
            )

        discovered: List[Device] = []
        for state_obj in states:
            dev = self._map_entity_to_device(state_obj)
            if dev is not None:
                discovered.append(dev)

        self._is_available = True
        logger.info(
            "Home Assistant discovered %d supported devices at %s",
            len(discovered),
            self._base_url,
        )
        return discovered

    def get_device_status(self, device_id: str) -> Device:
        """Retrieve latest state and metadata for a specific entity."""
        ensure_non_root("HomeAssistantProvider")

        state_obj = self._request(f"/api/states/{device_id}")
        dev = self._map_entity_to_device(state_obj)
        if dev is None:
            raise DeviceNotFoundError(
                f"Entity '{device_id}' does not correspond to a supported smart environment device."
            )
        self._is_available = True
        return dev

    def get_sensor_reading(self, device_id: str, sensor_type: str) -> SensorReading:
        """Retrieve sensor reading for a specific device and sensor type."""
        ensure_non_root("HomeAssistantProvider")

        dev = self.get_device_status(device_id)
        if dev.availability != DeviceAvailability.ONLINE:
            raise ProviderUnavailableError(
                f"Device '{device_id}' is currently {dev.availability.value}; sensor reading unavailable."
            )

        st_clean = sensor_type.lower().strip()
        if st_clean == "temperature":
            if (
                dev.category != DeviceCategory.TEMPERATURE_SENSOR
                or dev.state.current_temperature is None
            ):
                raise InvalidDeviceDataError(
                    f"Device '{device_id}' does not have a valid temperature reading."
                )
            return SensorReading(
                sensor_type="temperature",
                value=dev.state.current_temperature,
                unit="°C",
            )

        elif st_clean == "humidity":
            if (
                dev.category != DeviceCategory.HUMIDITY_SENSOR
                or dev.state.humidity is None
            ):
                raise InvalidDeviceDataError(
                    f"Device '{device_id}' does not have a valid humidity reading."
                )
            return SensorReading(
                sensor_type="humidity",
                value=dev.state.humidity,
                unit="%",
            )

        elif st_clean == "motion":
            if dev.category != DeviceCategory.MOTION_SENSOR:
                raise InvalidDeviceDataError(
                    f"Device '{device_id}' is not a motion sensor."
                )
            return SensorReading(
                sensor_type="motion",
                value=bool(dev.state.motion_detected),
                unit="boolean",
            )

        elif st_clean == "contact":
            if dev.category != DeviceCategory.CONTACT_SENSOR:
                raise InvalidDeviceDataError(
                    f"Device '{device_id}' is not a contact sensor."
                )
            return SensorReading(
                sensor_type="contact",
                value=bool(dev.state.contact_open),
                unit="boolean",
            )

        else:
            raise InvalidDeviceDataError(
                f"Unsupported sensor type '{sensor_type}' for device '{device_id}'."
            )

    # ---------------------------------------------------------------------------
    # State-Changing Operations (Authorized Light Control - Stage 11.4)
    # ---------------------------------------------------------------------------

    def execute_action(
        self, device_id: str, action: str, params: Optional[Dict[str, Any]] = None
    ) -> DeviceState:
        """Execute an authorized smart-device control action against Home Assistant.

        Restricted strictly to light power ('turn_on', 'turn_off') and brightness ('set_brightness').
        Enforces read-only protection unless enable_control=True is configured.
        """
        ensure_non_root("HomeAssistantProvider")

        # 1. Read-only guard: preserve Stage 11.3 behavior by default
        if not self._enable_control:
            raise EnvironmentReadOnlyError(
                f"State-changing action '{action}' on device '{device_id}' was rejected: "
                "Home Assistant provider is currently in read-only mode (control is not enabled)."
            )

        # 2. Strict entity domain validation: only lights are supported
        if not device_id.startswith("light."):
            raise UnsupportedDeviceActionError(
                f"Home Assistant device control is strictly restricted to lights ('light.*'). "
                f"Entity '{device_id}' is not a light."
            )

        # 3. Action allowlist validation
        act_clean = action.lower().strip()
        allowlisted = {"turn_on", "turn_off", "set_brightness"}
        if act_clean not in allowlisted:
            raise UnsupportedDeviceActionError(
                f"Action '{action}' is not supported for Home Assistant devices. "
                f"Allowlisted actions are: {sorted(allowlisted)}."
            )

        # 4. Check current device availability before dispatch
        current_dev = self.get_device_status(device_id)
        if current_dev.category != DeviceCategory.LIGHT:
            raise UnsupportedDeviceActionError(
                f"Device '{device_id}' has category '{current_dev.category.value}'; only lights can be controlled."
            )
        if current_dev.availability != DeviceAvailability.ONLINE:
            raise DeviceOfflineError(
                f"Device '{device_id}' is currently {current_dev.availability.value}; cannot execute '{action}'."
            )

        parameters = dict(params or {})

        # 5. Map action to validated REST service endpoint and payload
        endpoint: str
        payload: Dict[str, Any] = {"entity_id": device_id}

        if act_clean == "turn_on":
            endpoint = "/api/services/light/turn_on"
            if "brightness" in parameters:
                raw_b = parameters["brightness"]
                if (
                    not isinstance(raw_b, int)
                    or isinstance(raw_b, bool)
                    or not (0 <= raw_b <= 100)
                ):
                    raise InvalidDeviceDataError(
                        f"Brightness percentage must be an integer between 0 and 100, got: {raw_b}."
                    )
                # Convert 0-100% to Home Assistant 0-255 scale
                payload["brightness"] = max(
                    0, min(255, round(float(raw_b) / 100.0 * 255))
                )

        elif act_clean == "turn_off":
            endpoint = "/api/services/light/turn_off"

        elif act_clean == "set_brightness":
            if "brightness" not in parameters:
                raise InvalidDeviceDataError(
                    "Action 'set_brightness' requires a 'brightness' parameter."
                )
            raw_b = parameters["brightness"]
            if (
                not isinstance(raw_b, int)
                or isinstance(raw_b, bool)
                or not (0 <= raw_b <= 100)
            ):
                raise InvalidDeviceDataError(
                    f"Brightness percentage must be an integer between 0 and 100, got: {raw_b}."
                )

            if raw_b == 0:
                # Setting brightness to 0 turns off the light in Home Assistant
                endpoint = "/api/services/light/turn_off"
            else:
                endpoint = "/api/services/light/turn_on"
                payload["brightness"] = max(
                    1, min(255, round(float(raw_b) / 100.0 * 255))
                )

        # 6. Dispatch service call (POST) without retries on timeout
        try:
            self._request(endpoint, method="POST", payload=payload)
        except ProviderTimeoutError:
            # Re-raise without retrying (fail closed on ambiguous timeout)
            raise
        except Exception as exc:
            safe_exc = self._redact_token(str(exc))
            raise ProviderError(
                f"Home Assistant service call failed: {safe_exc}"
            ) from exc

        # 7. Retrieve fresh device status post-execution
        fresh_dev = self.get_device_status(device_id)
        return fresh_dev.state


__all__ = [
    "HomeAssistantProvider",
    "is_local_or_private_host",
    "validate_home_assistant_endpoint",
]
