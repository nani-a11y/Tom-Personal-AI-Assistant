"""Tom Smart Environment Specialist Agent.

Focuses on:
- Discovering connected smart devices and reading sensory data.
- Room-aware environment state queries (lights, climate, motion, door/window contacts).
- Secure, authorized smart device control for supported devices (lights: turn_on, turn_off, set_brightness).
- Strict human interactive authorization gate enforcement via HumanInteractiveToken.
- Rejection of boolean confirmation flags (BooleanConfirmationRejectedError).
- Target resolution, parameter validation, offline detection, and post-action verification.
- Concise, factual responses formatted for Tom Core addressing the user as 'boss'.
- Full parity across text chat and voice interfaces with cancellation support.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from openjarvis.agents._stubs import AgentResult
from openjarvis.automation.permissions import HumanInteractiveToken, PermissionManager
from openjarvis.engine._stubs import InferenceEngine
from openjarvis.environment.models import (
    BooleanConfirmationRejectedError,
    DeviceActionRequest,
    DeviceActionResult,
    DeviceActionType,
    DeviceAvailability,
    DeviceCategory,
    DeviceOfflineError,
    DeviceVerificationError,
    EnvironmentAuthorizationError,
    EnvironmentError,
    EnvironmentParameterTamperingError,
    EnvironmentReadOnlyError,
    EnvironmentTokenExpiredError,
    EnvironmentTokenMismatchError,
    EnvironmentTokenReplayError,
    EnvironmentTokenRequiredError,
    InvalidDeviceDataError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    UnsupportedDeviceActionError,
)
from openjarvis.environment.service import EnvironmentService
from openjarvis.orchestration.agents.base_specialist import TomSpecialistBase
from openjarvis.security.root_check import ensure_non_root
from openjarvis.speech.interruption import CancellationToken

logger = logging.getLogger(__name__)

ENVIRONMENT_SYSTEM_PROMPT = """You are Tom's internal Smart Environment Specialist subagent.
Your role is to query connected smart devices, inspect sensor readings (temperature, motion, contact),
and perform secure, verified control of supported smart lighting devices under explicit human authorization.

CORE PRINCIPLES:
1. Provide factual, concise sensory and status observations across rooms.
2. In Stage 11.2, device control is supported exclusively for smart lights (turn_on, turn_off, set_brightness).
3. Every state change strictly requires genuine human authorization via HumanInteractiveToken.
4. Boolean confirmation bypasses (confirm=True, auth_token=True) are strictly forbidden.
5. Never assume success; report verified post-action device state.
6. Always address the user as 'boss'."""


class TomEnvironmentAgent(TomSpecialistBase):
    """Specialist subagent for smart environment discovery, sensory monitoring, and secure control."""

    agent_name: str = "environment"
    role_description: str = "Smart Environment & Connected Device Specialist"
    default_max_turns: int = 3
    default_max_tokens: int = 512
    default_temperature: float = 0.1

    def __init__(
        self,
        engine: Optional[InferenceEngine] = None,
        model: str = "qwen2.5:3b",
        *,
        environment_service: Optional[EnvironmentService] = None,
        permission_manager: Optional[PermissionManager] = None,
        system_prompt: Optional[str] = None,
        max_turns: Optional[int] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> None:
        ensure_non_root("TomEnvironmentAgent")
        super().__init__(
            engine=engine,
            model=model,
            system_prompt=system_prompt or ENVIRONMENT_SYSTEM_PROMPT,
            max_turns=max_turns or self.default_max_turns,
            temperature=temperature or self.default_temperature,
            max_tokens=max_tokens or self.default_max_tokens,
            permission_mgr=permission_manager,
        )
        self.service = environment_service or EnvironmentService()

    @staticmethod
    def parse_control_intent(query: str) -> Optional[Tuple[DeviceActionType, Optional[str], Dict[str, Any]]]:
        """Parse natural language query to determine if it is a smart device control intent.

        Returns:
            Tuple of (action_type, target_room_or_device, parameters) if control intent,
            or None if query is a read-only query.
        """
        low = query.strip().lower()

        # Reject read-only sensory queries
        if re.search(r"\b(?:is|are|what|show|list|how|check)\b", low) and not re.search(
            r"\b(?:turn\s+on|turn\s+off|switch\s+on|switch\s+off|set|dim|brighten)\b", low
        ):
            return None
        if re.search(r"\b(?:is|are)\s+(?:the\s+)?.+\s+(?:on|off)\b", low):
            return None

        # Check for brightness value
        brightness_val = None
        b_match = re.search(r"(?:to|at|brightness(?:\s+to)?)\s+(\d{1,3})\s*(?:%|percent)?\b", low)
        if b_match:
            try:
                brightness_val = int(b_match.group(1))
            except ValueError:
                pass

        action_type = None
        if re.search(r"\b(?:turn\s+on|switch\s+on)\b", low):
            action_type = DeviceActionType.TURN_ON
        elif re.search(r"\b(?:turn\s+off|switch\s+off|shut\s+off|shut\s+down)\b", low):
            action_type = DeviceActionType.TURN_OFF
        elif re.search(r"\b(?:set\s+(?:the\s+)?(?:.+?\s+)?brightness|dim|brighten)\b", low):
            action_type = DeviceActionType.SET_BRIGHTNESS
        elif re.search(r"\bset\s+(?:the\s+)?(.+?\s+)?(?:lights?|lamps?)\s+(?:to\s+)?\d+", low):
            action_type = DeviceActionType.SET_BRIGHTNESS

        if action_type is None:
            return None

        params: Dict[str, Any] = {}
        if brightness_val is not None:
            params["brightness"] = brightness_val
        elif action_type == DeviceActionType.SET_BRIGHTNESS:
            num_m = re.search(r"\b(\d{1,3})\s*(?:%|percent)?\b", low)
            if num_m:
                params["brightness"] = int(num_m.group(1))

        # Extract target room or device identifier
        target_id: Optional[str] = None
        if "bedroom" in low:
            target_id = "bedroom"
        elif "kitchen" in low:
            target_id = "kitchen"
        elif "living" in low:
            target_id = "living_room"
        elif "hallway" in low:
            target_id = "hallway"
        elif "garage" in low:
            target_id = "garage"
        elif "balcony" in low:
            target_id = "balcony"
        else:
            m = re.search(r"(?:on|off|set|dim|brighten)\s+(?:the\s+)?([a-z0-9_\-]+(?:\s+[a-z0-9_\-]+)?)\s+(?:light|lamp)", low)
            if m:
                target_id = m.group(1).strip()
            else:
                m2 = re.search(r"\b(light_[a-z0-9_]+)\b", low)
                if m2:
                    target_id = m2.group(1)
                else:
                    m_gen = re.search(r"(?:on|off|set|dim|brighten)\s+(?:the\s+)?([a-z0-9_\-]+(?:\s+[a-z0-9_\-]+)?)", low)
                    if m_gen:
                        target_id = m_gen.group(1).strip().rstrip(".,;!?")

        return (action_type, target_id, params)

    def execute_pipeline(
        self,
        query: str,
        confirm_callback: Optional[Callable[..., Any]] = None,
        interactive_token: Optional[HumanInteractiveToken] = None,
        cancellation_token: Optional[CancellationToken] = None,
        **kwargs: Any,
    ) -> DeviceActionResult:
        """Execute smart environment query or control action following strict security pipeline."""
        ensure_non_root("TomEnvironmentAgent")

        # 1. Cancellation check
        if cancellation_token and cancellation_token.is_cancelled:
            return DeviceActionResult(
                success=False,
                device_id="none",
                action_type="cancelled",
                parameters={},
                verified=False,
                message="Cancelled, boss.",
                error="cancelled",
            )

        # 2. Strict rejection of caller-supplied boolean confirmation flags
        for k in ("confirm", "force", "bypass", "explicit_confirm", "auth_token"):
            if k in kwargs and isinstance(kwargs[k], bool):
                raise BooleanConfirmationRejectedError(
                    f"Caller-supplied boolean flag '{k}={kwargs[k]}' is strictly forbidden. "
                    "An authentic HumanInteractiveToken is required."
                )
        if isinstance(interactive_token, bool):
            raise BooleanConfirmationRejectedError(
                "Caller-supplied boolean interactive_token=True/False is strictly forbidden. "
                "An authentic HumanInteractiveToken is required."
            )

        # 3. Intent classification: Read-only vs. State-changing control
        control_intent = self.parse_control_intent(query)

        # Branch A: Read-only observation query
        if control_intent is None:
            try:
                response_text = self.service.answer_query(query)
                return DeviceActionResult(
                    success=True,
                    device_id="environment",
                    action_type="read_query",
                    parameters={"query": query},
                    verified=True,
                    message=response_text,
                )
            except EnvironmentReadOnlyError as ro_err:
                return DeviceActionResult(
                    success=False,
                    device_id="environment",
                    action_type="read_query",
                    verified=False,
                    message=f"I cannot change device settings right now, boss. {ro_err}",
                    error=str(ro_err),
                )
            except Exception as exc:
                logger.error("Environment query failed: %s", exc)
                return DeviceActionResult(
                    success=False,
                    device_id="environment",
                    action_type="read_query",
                    verified=False,
                    message=f"I couldn't retrieve the environment status, boss: {exc}",
                    error=str(exc),
                )

        # Branch B: State-changing device control
        action_type, target_str, parameters = control_intent

        # 4. Target device resolution
        lights = self.service.registry.list_devices(category=DeviceCategory.LIGHT)
        matched_lights = []
        if target_str:
            target_str_low = target_str.lower()
            matched_lights = [
                l for l in lights
                if (l.room and target_str_low in l.room.room_id.lower())
                or (l.room and target_str_low in l.room.name.lower())
                or (target_str_low in l.device_id.lower())
                or (target_str_low in l.name.lower())
            ]

        if not matched_lights:
            # Check if user requested a non-light device
            all_devices = self.service.registry.list_devices()
            if target_str:
                target_str_low = target_str.lower()
                non_light = [
                    d for d in all_devices
                    if (d.room and target_str_low in d.room.room_id.lower())
                    or (d.room and target_str_low in d.room.name.lower())
                    or (target_str_low in d.device_id.lower())
                    or (target_str_low in d.name.lower())
                ]
                if non_light:
                    d_target = non_light[0]
                    return DeviceActionResult(
                        success=False,
                        device_id=d_target.device_id,
                        action_type=action_type.value,
                        parameters=parameters,
                        verified=False,
                        message=(
                            f"Smart device control is restricted to lighting in Stage 11.2, boss. "
                            f"Device '{d_target.name}' ({d_target.category.value}) cannot be controlled."
                        ),
                        error="unsupported_device_category",
                    )
            return DeviceActionResult(
                success=False,
                device_id=target_str or "unknown",
                action_type=action_type.value,
                parameters=parameters,
                verified=False,
                message=f"I couldn't find a light matching '{target_str or query}', boss.",
                error="device_not_found",
            )

        if len(matched_lights) > 1:
            candidates = ", ".join(f"'{l.name}'" for l in matched_lights)
            return DeviceActionResult(
                success=False,
                device_id="ambiguous",
                action_type=action_type.value,
                parameters=parameters,
                verified=False,
                message=f"Multiple lights match '{target_str}', boss: {candidates}. Please specify which light you want.",
                error="ambiguous_device_target",
            )

        target_device = matched_lights[0]

        # 5. Offline availability check
        if target_device.availability != DeviceAvailability.ONLINE:
            return DeviceActionResult(
                success=False,
                device_id=target_device.device_id,
                action_type=action_type.value,
                parameters=parameters,
                verified=False,
                message=f"The {target_device.name} is currently {target_device.availability.value} and cannot be controlled, boss.",
                error="device_offline",
            )

        # 6. Parameter validation for brightness
        if action_type == DeviceActionType.SET_BRIGHTNESS:
            if "brightness" not in parameters:
                return DeviceActionResult(
                    success=False,
                    device_id=target_device.device_id,
                    action_type=action_type.value,
                    parameters=parameters,
                    verified=False,
                    message=f"Please specify a brightness level (0 to 100%) for the {target_device.name}, boss.",
                    error="missing_brightness_parameter",
                )
            b = parameters["brightness"]
            if not isinstance(b, int) or isinstance(b, bool) or not (0 <= b <= 100):
                return DeviceActionResult(
                    success=False,
                    device_id=target_device.device_id,
                    action_type=action_type.value,
                    parameters=parameters,
                    verified=False,
                    message=f"Brightness level must be between 0 and 100, got: {b}, boss.",
                    error="invalid_brightness_value",
                )

        # 7. Action request construction and Human Authorization acquisition
        action_desc = f"Smart device control: {action_type.value} on {target_device.name}"
        action_req = DeviceActionRequest(
            device_id=target_device.device_id,
            action_type=action_type.value,
            parameters=parameters,
            description=action_desc,
        )

        auth_token = interactive_token
        action_id: Optional[str] = getattr(auth_token, "action_id", None)

        if auth_token is None:
            if confirm_callback is not None:
                # Register pending action with authorization gate to issue single-use action_id
                action_id = self.service.auth_gate.register_action(action_req)
                token_result = confirm_callback(action_desc, action_id=action_id)

                # Strict rejection of boolean returned by callback
                if isinstance(token_result, bool):
                    raise BooleanConfirmationRejectedError(
                        "Caller-supplied boolean confirm=True/False is strictly forbidden. "
                        "An authentic HumanInteractiveToken is required."
                    )
                if not token_result:
                    return DeviceActionResult(
                        success=False,
                        device_id=target_device.device_id,
                        action_type=action_type.value,
                        parameters=parameters,
                        verified=False,
                        message=f"Action '{action_desc}' was not authorized, boss.",
                        error="authorization_denied",
                    )
                auth_token = token_result
                action_id = getattr(auth_token, "action_id", action_id)
            else:
                # No token and no callback: register and return prompt
                action_id = self.service.auth_gate.register_action(action_req)
                return DeviceActionResult(
                    success=False,
                    device_id=target_device.device_id,
                    action_type=action_type.value,
                    parameters=parameters,
                    verified=False,
                    message=(
                        f"Controlling '{target_device.name}' requires verified human authorization, boss. "
                        f"(Pending action ID: {action_id})."
                    ),
                    error="authorization_required",
                )

        if isinstance(auth_token, bool):
            raise BooleanConfirmationRejectedError(
                "Caller-supplied boolean auth_token=True/False is strictly forbidden. "
                "An authentic HumanInteractiveToken is required."
            )

        # 8. Execution through EnvironmentService (which enforces gate authorization & verification)
        try:
            result = self.service.execute_device_action(
                device_id=target_device.device_id,
                action_type=action_type.value,
                params=parameters,
                auth_token=auth_token,
                action_id=action_id,
                **kwargs,
            )

            # Format concise, boss-addressed confirmation
            if action_type == DeviceActionType.TURN_ON:
                if "brightness" in parameters:
                    msg = f"I've turned on the {target_device.name} at {parameters['brightness']}% brightness for you, boss. The state is verified."
                else:
                    msg = f"I've turned on the {target_device.name} for you, boss. The state is verified."
            elif action_type == DeviceActionType.TURN_OFF:
                msg = f"I've turned off the {target_device.name} for you, boss. The state is verified."
            elif action_type == DeviceActionType.SET_BRIGHTNESS:
                msg = f"I've set the {target_device.name} brightness to {parameters.get('brightness')}%, boss. The state is verified."
            else:
                msg = f"I've completed '{action_type.value}' on {target_device.name} for you, boss. The state is verified."

            result.message = msg
            return result

        except BooleanConfirmationRejectedError:
            raise
        except (
            EnvironmentTokenRequiredError,
            EnvironmentTokenExpiredError,
            EnvironmentTokenMismatchError,
            EnvironmentTokenReplayError,
            EnvironmentParameterTamperingError,
            EnvironmentAuthorizationError,
        ) as auth_err:
            logger.warning("Authorization rejected for device action: %s", auth_err)
            return DeviceActionResult(
                success=False,
                device_id=target_device.device_id,
                action_type=action_type.value,
                parameters=parameters,
                verified=False,
                message=f"Authorization rejected for '{target_device.name}', boss: {auth_err}",
                error=type(auth_err).__name__,
            )
        except DeviceOfflineError as off_err:
            return DeviceActionResult(
                success=False,
                device_id=target_device.device_id,
                action_type=action_type.value,
                parameters=parameters,
                verified=False,
                message=f"The {target_device.name} is currently offline and cannot be controlled, boss.",
                error="DeviceOfflineError",
            )
        except DeviceVerificationError as ver_err:
            return DeviceActionResult(
                success=False,
                device_id=target_device.device_id,
                action_type=action_type.value,
                parameters=parameters,
                verified=False,
                message=f"Device control verification failed for '{target_device.name}', boss: {ver_err}",
                error="DeviceVerificationError",
            )
        except UnsupportedDeviceActionError as unsupp_err:
            return DeviceActionResult(
                success=False,
                device_id=target_device.device_id,
                action_type=action_type.value,
                parameters=parameters,
                verified=False,
                message=f"Action '{action_type.value}' is not supported on '{target_device.name}', boss: {unsupp_err}",
                error="UnsupportedDeviceActionError",
            )
        except InvalidDeviceDataError as data_err:
            return DeviceActionResult(
                success=False,
                device_id=target_device.device_id,
                action_type=action_type.value,
                parameters=parameters,
                verified=False,
                message=f"Invalid parameter for '{target_device.name}', boss: {data_err}",
                error="InvalidDeviceDataError",
            )
        except EnvironmentReadOnlyError as ro_err:
            return DeviceActionResult(
                success=False,
                device_id=target_device.device_id,
                action_type=action_type.value,
                parameters=parameters,
                verified=False,
                message=f"I cannot change device settings right now, boss: {ro_err}",
                error="EnvironmentReadOnlyError",
            )
        except ProviderTimeoutError as to_err:
            return DeviceActionResult(
                success=False,
                device_id=target_device.device_id,
                action_type=action_type.value,
                parameters=parameters,
                verified=False,
                message=f"Request to control '{target_device.name}' timed out, boss. The state is unverified and will not be automatically retried.",
                error="ProviderTimeoutError",
            )
        except ProviderUnavailableError as unav_err:
            return DeviceActionResult(
                success=False,
                device_id=target_device.device_id,
                action_type=action_type.value,
                parameters=parameters,
                verified=False,
                message=f"Smart environment provider is unavailable, boss: {unav_err}",
                error="ProviderUnavailableError",
            )
        except Exception as exc:
            logger.error("Device control execution error: %s", exc)
            return DeviceActionResult(
                success=False,
                device_id=target_device.device_id,
                action_type=action_type.value,
                parameters=parameters,
                verified=False,
                message=f"Failed to control '{target_device.name}', boss: {exc}",
                error=str(exc),
            )

    def execute_environment_task(
        self,
        query: str,
        confirm_callback: Optional[Callable[..., Any]] = None,
        interactive_token: Optional[HumanInteractiveToken] = None,
        cancellation_token: Optional[CancellationToken] = None,
        **kwargs: Any,
    ) -> str:
        """Execute a smart environment query or control action with cancellation and security pipeline.

        Args:
            query: Natural language query string.
            confirm_callback: Optional confirmation callback yielding HumanInteractiveToken.
            interactive_token: Optional authentic HumanInteractiveToken.
            cancellation_token: Token to detect cooperative cancellation.

        Returns:
            Concise text response addressing the user as 'boss'.
        """
        ensure_non_root("TomEnvironmentAgent")
        result = self.execute_pipeline(
            query=query,
            confirm_callback=confirm_callback,
            interactive_token=interactive_token,
            cancellation_token=cancellation_token,
            **kwargs,
        )
        return result.message

    def run(
        self,
        task: str,
        context_facts: Optional[List[str]] = None,
        cancellation_token: Optional[CancellationToken] = None,
        confirm_callback: Optional[Callable[[str], bool]] = None,
        interactive_token: Optional[HumanInteractiveToken] = None,
        **kwargs: Any,
    ) -> AgentResult:
        """Standard subagent run interface for orchestrator compatibility."""
        ensure_non_root("TomEnvironmentAgent")

        if cancellation_token and cancellation_token.is_cancelled:
            return AgentResult(
                agent_name=self.agent_name,
                content="[Cancelled] Operation cancelled by user before execution.",
                success=False,
                metadata={"cancelled": True},
            )

        res = self.execute_pipeline(
            query=task,
            confirm_callback=confirm_callback,
            interactive_token=interactive_token,
            cancellation_token=cancellation_token,
            **kwargs,
        )

        return AgentResult(
            agent_name=self.agent_name,
            content=res.message,
            success=res.success,
            metadata={
                "device_id": res.device_id,
                "action_type": res.action_type,
                "verified": res.verified,
                "stage": "11.2",
            },
        )


__all__ = ["TomEnvironmentAgent"]
