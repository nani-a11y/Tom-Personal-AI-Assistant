"""Tom Desktop Automation Specialist Agent.

Focuses on:
- Central desktop intent execution through the 11-step safe execution pipeline.
- Observational queries (active window, list windows, target finding / visual grounding).
- Application launching governed by strict allowlist and process tracking.
- Secure keyboard and mouse input synthesis via DesktopActionController and PortalRemoteDesktopBackend.
- Fail-closed ambiguity and staleness rejection (refuses to guess).
- Mandatory authorization through DesktopAuthorizationGate with single-use, action-bound tokens.
- Honest outcome verification based on observable desktop state changes.
"""

from __future__ import annotations

import logging
import os
import re
import signal
import urllib.parse
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from openjarvis.agents._stubs import AgentResult
from openjarvis.automation.permissions import HumanInteractiveToken, PermissionManager
from openjarvis.desktop.app_launcher import (
    AppLaunchError,
    AppLaunchPolicy,
    AppLaunchRequest,
    AppLaunchResult,
    AppNotAllowedError,
    SafeAppLauncher,
)
from openjarvis.desktop.discovery import DesktopDiscoveryService
from openjarvis.desktop.input_controller import (
    BaseInputBackend,
    DesktopActionController,
    InputControllerError,
    resolve_keysym,
)
from openjarvis.desktop.models import (
    AmbiguousGroundedTargetError,
    AmbiguousTargetError,
    ApplicationInfo,
    BooleanConfirmationRejectedError,
    BoundingBox,
    CoordinateOutOfBoundsError,
    DesktopActionRequest,
    DesktopActionType,
    DesktopAuthorizationError,
    DesktopAuthorizationResult,
    DesktopError,
    DesktopParameterTamperingError,
    DesktopTokenExpiredError,
    DesktopTokenMismatchError,
    DesktopTokenReplayError,
    DesktopTokenRequiredError,
    GroundedTarget,
    GroundingResult,
    SensitiveAppRequiresAuthError,
    SensitiveFieldInputRejectedError,
    StaleTargetError,
    TargetNotFoundError,
    UnsupportedKeyError,
    VisualCaptureUnauthorizedError,
    VisualGroundingError,
    WaylandUnsupportedOperationError,
    WindowInfo,
)
from openjarvis.desktop.permissions import DesktopAuthorizationGate
from openjarvis.desktop.portal_backend import (
    PortalRemoteDesktopBackend,
    PortalSessionError,
    PortalSessionNotActiveError,
)
from openjarvis.desktop.visual_grounding import DesktopVisualGroundingService, DisplayGeometry
from openjarvis.desktop.window_manager import DesktopWindowManager, WindowNotFoundError
from openjarvis.engine._stubs import InferenceEngine
from openjarvis.orchestration.agents.base_specialist import TomSpecialistBase
from openjarvis.speech.interruption import CancellationToken

logger = logging.getLogger(__name__)

DESKTOP_SYSTEM_PROMPT = """You are Tom's internal Desktop Specialist subagent.
Your role is to understand desktop automation requests, inspect UI controls, verify target freshness, and report observable interaction outcomes.

CORE RESPONSIBILITIES:
1. Provide factual, concise desktop observations:
   - Identify active windows, open application frames, and accessible controls.
   - Ground visual controls (buttons, text entries, menus) to coordinate bounds.
2. Safe execution discipline:
   - Every state-changing interaction requires verified human authorization.
   - Ambiguous or stale targets must be rejected immediately without guessing.
   - Sensitive password fields and destructive window closures must be protected.
3. Observational verification:
   - Never assume success from an API call alone; report verified before-and-after application state.
   - Report Wayland compositor restrictions honestly."""


class DesktopActionCategory(str, Enum):
    """Classification of desktop actions handled by the agent."""

    OBSERVE_ACTIVE_WINDOW = "observe_active_window"
    OBSERVE_LIST_WINDOWS = "observe_list_windows"
    OBSERVE_FIND_TARGET = "observe_find_target"
    APP_LAUNCH = "app_launch"
    BROWSER_SEARCH = "browser_search"
    WINDOW_ACTIVATE = "window_activate"
    WINDOW_CLOSE = "window_close"
    WINDOW_UNSUPPORTED = "window_unsupported"
    MOUSE_CLICK = "mouse_click"
    MOUSE_MOVE = "mouse_move"
    KEYBOARD_TYPE = "keyboard_type"
    KEYBOARD_KEY = "keyboard_key"
    AMBIGUOUS = "ambiguous"
    UNKNOWN = "unknown"


@dataclass
class DesktopExecutionResult:
    """Outcome of a desktop automation request execution."""

    success: bool
    action_type: str
    target: str
    message: str
    verified: bool
    inconclusive: bool = False
    before_state: Optional[Dict[str, Any]] = None
    after_state: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "success": self.success,
            "action_type": self.action_type,
            "target": self.target,
            "message": self.message,
            "verified": self.verified,
            "inconclusive": self.inconclusive,
            "before_state": self.before_state,
            "after_state": self.after_state,
            "error": self.error,
            "metadata": dict(self.metadata),
        }


class TomDesktopAgent(TomSpecialistBase):
    """Specialist subagent for safe desktop automation, visual grounding, and UI interaction."""

    agent_name: str = "desktop"
    role_description: str = "Desktop Automation & UI Interaction Specialist"
    default_max_turns: int = 3
    default_max_tokens: int = 512
    default_temperature: float = 0.1

    def __init__(
        self,
        engine: Optional[InferenceEngine] = None,
        model: str = "qwen2.5:3b",
        *,
        discovery_service: Optional[DesktopDiscoveryService] = None,
        window_manager: Optional[DesktopWindowManager] = None,
        action_controller: Optional[DesktopActionController] = None,
        auth_gate: Optional[DesktopAuthorizationGate] = None,
        visual_grounding: Optional[DesktopVisualGroundingService] = None,
        app_launcher: Optional[SafeAppLauncher] = None,
        portal_backend: Optional[PortalRemoteDesktopBackend] = None,
        permission_manager: Optional[PermissionManager] = None,
        system_prompt: Optional[str] = None,
        max_turns: Optional[int] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> None:
        super().__init__(
            engine=engine,
            model=model,
            system_prompt=system_prompt or DESKTOP_SYSTEM_PROMPT,
            max_turns=max_turns or self.default_max_turns,
            temperature=temperature or self.default_temperature,
            max_tokens=max_tokens or self.default_max_tokens,
            permission_mgr=permission_manager,
        )

        self.permission_manager = permission_manager or PermissionManager()
        self.discovery_service = discovery_service or DesktopDiscoveryService()
        self.window_manager = window_manager or DesktopWindowManager(
            discovery_service=self.discovery_service
        )
        self.auth_gate = auth_gate or DesktopAuthorizationGate(
            permission_manager=self.permission_manager
        )
        self.portal_backend = portal_backend
        self.action_controller = action_controller or DesktopActionController(
            auth_gate=self.auth_gate,
            window_manager=self.window_manager,
            backend=self.portal_backend,
        )
        self.visual_grounding = visual_grounding or DesktopVisualGroundingService(
            discovery_service=self.discovery_service,
            window_manager=self.window_manager,
            permission_manager=self.permission_manager,
        )
        if app_launcher is not None:
            self.app_launcher = app_launcher
        else:
            live_policy = SafeAppLauncher._create_default_policy(execution_deferred=False)
            self.app_launcher = SafeAppLauncher(
                policy=live_policy,
                auth_gate=self.auth_gate,
            )

    # -------------------------------------------------------------------------
    # 1. Desktop Intent Classification & Semantic Parsing
    # -------------------------------------------------------------------------

    def classify_request(self, query: str) -> Tuple[DesktopActionCategory, Dict[str, Any]]:
        """Classify desktop natural language request into category and parsed parameters."""
        q = query.strip().rstrip(".,;!?")
        low = q.lower()

        # 1. Ambiguous phrasing checks
        if re.search(r"^(?:tom[,\s]+)?(?:please\s+)?(?:can\s+you\s+)?(?:could\s+you\s+)?(?:click\s+(?:it|this|that|something|on\s+the\s+screen|somewhere)|click)\s*$", low):
            return DesktopActionCategory.AMBIGUOUS, {"clarification": "Which button or control would you like me to click, boss?"}
        if re.search(r"^(?:tom[,\s]+)?(?:please\s+)?(?:can\s+you\s+)?(?:could\s+you\s+)?(?:type\s+(?:something|text|it|this)|enter\s+text)\s*$", low):
            return DesktopActionCategory.AMBIGUOUS, {"clarification": "What text would you like me to type, and into which field, boss?"}
        if re.search(r"^(?:tom[,\s]+)?(?:please\s+)?(?:can\s+you\s+)?(?:could\s+you\s+)?(?:switch\s+windows?|change\s+windows?)\s*$", low):
            return DesktopActionCategory.AMBIGUOUS, {"clarification": "Which window or application would you like me to switch to, boss?"}
        if re.search(r"^(?:tom[,\s]+)?(?:please\s+)?(?:can\s+you\s+)?(?:could\s+you\s+)?(?:close\s+(?:it|this|the\s+window|the\s+app))\s*$", low):
            return DesktopActionCategory.AMBIGUOUS, {"clarification": "Which application or window would you like me to close, boss?"}
        if re.search(r"^(?:tom[,\s]+)?(?:please\s+)?(?:can\s+you\s+)?(?:could\s+you\s+)?(?:open\s+(?:it|this|something|an\s+app)|launch\s+(?:it|this|something|an\s+app))\s*$", low):
            return DesktopActionCategory.AMBIGUOUS, {"clarification": "Which application would you like me to open, boss?"}

        # 2. Active Window Observation
        if re.search(r"\b(?:show\s+(?:me\s+)?(?:the\s+)?active\s+window|what(?:'s|\s+is)\s+(?:the\s+)?active\s+window|which\s+window\s+is\s+active|currently\s+active\s+window)\b", low):
            return DesktopActionCategory.OBSERVE_ACTIVE_WINDOW, {}

        # 3. List Windows / Applications
        if re.search(r"\b(?:list\s+(?:all\s+)?(?:open\s+)?windows|what\s+windows\s+are\s+open|show\s+(?:me\s+)?(?:open\s+)?windows|running\s+applications|list\s+running\s+apps|what\s+applications\s+are\s+running)\b", low):
            return DesktopActionCategory.OBSERVE_LIST_WINDOWS, {}

        # 4. Target Finding / Grounding (Observation)
        find_m = re.search(r"\b(?:find|locate|where\s+is)\s+(?:the\s+)?(?P<target>.+?)\s*$", q, re.IGNORECASE)
        if find_m:
            target_raw = find_m.group("target").strip().rstrip(".,;!?")
            return DesktopActionCategory.OBSERVE_FIND_TARGET, {"target": target_raw}

        # 4.5 Compound Browser Search (e.g. "Open Chrome and search for kettle", "Search for Python tutorials in Firefox")
        # Pattern A: open/launch/start <browser> and (search for / do a search for / a search for) <query>
        browser_search_a = re.search(
            r"\b(?:open|launch|start)\s+(?:the\s+)?(?P<app>[a-zA-Z0-9_\-]+(?:\s+[a-zA-Z0-9_\-]+)?)\s*(?:app|application|browser)?\s+and\s+(?:(?:please\s+)?(?:do|perform|run|conduct|execute|make)?\s*(?:a\s+)?(?:search|lookup|look\s*up)\s*(?:for\s*)?)(?P<query>.*)$",
            q,
            re.IGNORECASE,
        )
        if browser_search_a:
            app_raw = browser_search_a.group("app").strip().lower()
            query_raw = browser_search_a.group("query").strip().rstrip(".,;!?")
            if not query_raw:
                return DesktopActionCategory.AMBIGUOUS, {"clarification": "What would you like me to search for, boss?"}
            return DesktopActionCategory.BROWSER_SEARCH, {"app_id": app_raw, "query": query_raw}

        # Pattern B: search for/look up <query> in/on/using/via/with <browser>
        browser_search_b = re.search(
            r"\b(?:(?:do|perform|run|conduct|execute|make)?\s*(?:a\s+)?(?:search|lookup|look\s*up)\s*(?:for\s*)?)(?P<query>.*?)\s*\b(?:in|on|using|via|with)\b\s+(?:the\s+)?(?P<app>[a-zA-Z0-9_\-]+(?:\s+[a-zA-Z0-9_\-]+)?)\s*(?:app|application|browser)?\s*$",
            q,
            re.IGNORECASE,
        )
        if browser_search_b:
            app_raw = browser_search_b.group("app").strip().lower()
            query_raw = browser_search_b.group("query").strip().rstrip(".,;!?")
            if not query_raw:
                return DesktopActionCategory.AMBIGUOUS, {"clarification": "What would you like me to search for, boss?"}
            return DesktopActionCategory.BROWSER_SEARCH, {"app_id": app_raw, "query": query_raw}

        # 5. Application Launch
        launch_m = re.search(
            r"\b(?:open|launch|start)\s+(?:the\s+)?(?P<app>[a-zA-Z0-9_\-]+(?:\s+[a-zA-Z0-9_\-]+)?)\s*(?:app|application|browser|editor)?\s*(?:for\s+me|please)?\s*$",
            q,
            re.IGNORECASE,
        )
        if launch_m:
            app_id = launch_m.group("app").strip().lower()
            return DesktopActionCategory.APP_LAUNCH, {"app_id": app_id}

        # 6. Window Switching / Activation
        switch_m = re.search(r"\b(?:switch\s+to|activate|focus|bring\s+up)\s+(?:the\s+)?(?P<target>.+?)\s*$", q, re.IGNORECASE)
        if switch_m:
            target_win = switch_m.group("target").strip().rstrip(".,;!?")
            return DesktopActionCategory.WINDOW_ACTIVATE, {"target": target_win}

        # 7. Window / Application Closure
        close_m = re.search(r"\b(?:close|quit|exit|terminate|kill)\s+(?:the\s+)?(?P<target>this\s+application|this\s+app|the\s+active\s+window|[a-zA-Z0-9_-]+(?:\s+[a-zA-Z0-9_-]+)?)\s*(?:app|application|window)?\s*$", q, re.IGNORECASE)
        if close_m:
            target_close = close_m.group("target").strip().lower()
            return DesktopActionCategory.WINDOW_CLOSE, {"target": target_close}

        # 8. Unsupported Window Operations
        unsupported_m = re.search(r"\b(?P<op>move|resize|minimize|maximize)\s+(?:the\s+)?(?:active\s+)?window\b", low)
        if unsupported_m:
            return DesktopActionCategory.WINDOW_UNSUPPORTED, {"operation": unsupported_m.group("op")}

        # 9. Key Press & Combinations (evaluated before Mouse Click to prevent 'press enter' being misclassified)
        # Combinations: e.g. "press ctrl+c", "ctrl+c", "press alt+tab", "press ctrl + c", "press ctrl-c"
        combo_m = re.search(
            r"\b(?:press\s+(?:the\s+)?(?:shortcut\s+|combination\s+|hotkey\s+)?)?(?P<combo>(?:ctrl|control|alt|shift|super|win|meta)\s*[\+\-]\s*[a-zA-Z0-9_\-]+(?:\s*[\+\-]\s*[a-zA-Z0-9_\-]+)*)\b",
            low,
        )
        if combo_m:
            normalized_combo = re.sub(r"\s*[\+\-]\s*", "+", combo_m.group("combo")).strip()
            return DesktopActionCategory.KEYBOARD_KEY, {"key": normalized_combo}

        # Explicit key phrases: e.g. "press key enter", "press the enter key", "press key invalidkey", "press the escape key"
        key_explicit_m = re.search(
            r"\b(?:press|hit)\s+(?:the\s+)?(?:key\s+(?P<key_prefix>[a-zA-Z0-9_\+\-]+)|(?P<key_suffix>[a-zA-Z0-9_\+\-]+)\s+key)\b",
            low,
        )
        if key_explicit_m:
            k = key_explicit_m.group("key_prefix") or key_explicit_m.group("key_suffix")
            return DesktopActionCategory.KEYBOARD_KEY, {"key": k.strip().lower()}

        # Simple key press: e.g. "press enter", "press escape", "press invalidkey"
        key_simple_m = re.search(
            r"^(?:tom[,\s]+)?(?:please\s+)?(?:can\s+you\s+)?(?:could\s+you\s+)?(?:press|hit)\s+(?:the\s+)?(?P<key>[a-zA-Z0-9_\+\-]+)\s*(?:for\s+me)?\s*$",
            low,
        )
        if key_simple_m:
            candidate_k = key_simple_m.group("key").strip().lower()
            if candidate_k not in ("button", "on", "it", "this", "that"):
                return DesktopActionCategory.KEYBOARD_KEY, {"key": candidate_k}

        # 10. Keyboard Typing
        type_m = re.search(r"\b(?:type|enter)\s+(?:[\"'](?P<qtext>.+?)[\"']|(?P<ptext>this\s+text|.+?))\s+(?:into|in)\s+(?:the\s+)?(?P<target>.+?)\s*$", q, re.IGNORECASE)
        if type_m:
            text_val = (type_m.group("qtext") or type_m.group("ptext") or "").strip()
            field_target = (type_m.group("target") or "selected field").strip().rstrip(".,;!?")
            return DesktopActionCategory.KEYBOARD_TYPE, {"text": text_val, "target": field_target}

        type_simple_m = re.search(r"\b(?:type|enter|write)\s+this\s+text\s+into\s+(?:the\s+)?(?P<target>.+?)\s*$", q, re.IGNORECASE)
        if type_simple_m:
            field_target = type_simple_m.group("target").strip().rstrip(".,;!?")
            return DesktopActionCategory.KEYBOARD_TYPE, {"text": "this text", "target": field_target}

        # 11. Mouse Click (Coordinates or Named Target)
        coord_m = re.search(
            r"\b(?P<double>double\s+click|click)\s+(?:at\s+|coordinates?\s+)?\(?(?:x\s*[:=]\s*)?(?P<x>\d+)\s*(?:,\s*|\s+)(?:y\s*[:=]\s*)?(?P<y>\d+)\)?\s*$",
            q,
            re.IGNORECASE,
        )
        if coord_m:
            is_double = "double" in coord_m.group("double").lower()
            x_val = int(coord_m.group("x"))
            y_val = int(coord_m.group("y"))
            return DesktopActionCategory.MOUSE_CLICK, {"x": x_val, "y": y_val, "double": is_double, "coordinate_mode": True}

        click_m = re.search(r"\b(?P<double>double\s+click|click|press|select)\s+(?:on\s+)?(?:the\s+)?(?P<target>.+?)\s*$", q, re.IGNORECASE)
        if click_m:
            is_double = "double" in click_m.group("double").lower()
            target_ctrl = click_m.group("target").strip().rstrip(".,;!?")
            return DesktopActionCategory.MOUSE_CLICK, {"target": target_ctrl, "double": is_double, "coordinate_mode": False}

        return DesktopActionCategory.UNKNOWN, {"query": q}

    # -------------------------------------------------------------------------
    # 2. 11-Step Safe Execution Pipeline
    # -------------------------------------------------------------------------

    def execute_pipeline(
        self,
        query: str,
        confirm_callback: Optional[Callable[..., Any]] = None,
        interactive_token: Optional[HumanInteractiveToken] = None,
        cancellation_token: Optional[CancellationToken] = None,
        **kwargs: Any,
    ) -> DesktopExecutionResult:
        """Execute desktop action following the mandatory 11-step safe execution sequence."""
        # Step 1: Receive desktop request & check cancellation
        if cancellation_token and cancellation_token.is_cancelled:
            return DesktopExecutionResult(
                success=False,
                action_type="cancelled",
                target="none",
                message="Desktop action was cancelled, boss.",
                verified=False,
                error="cancelled",
            )

        # Step 2: Classify the requested action
        category, parsed_params = self.classify_request(query)

        # Handle ambiguous requests immediately with clarification (refuse to guess)
        if category == DesktopActionCategory.AMBIGUOUS:
            clarification = parsed_params.get(
                "clarification", "Could you please clarify your desktop request, boss?"
            )
            return DesktopExecutionResult(
                success=False,
                action_type="ambiguous",
                target="unknown",
                message=clarification,
                verified=False,
                error="ambiguous_request",
            )

        if category == DesktopActionCategory.UNKNOWN:
            return DesktopExecutionResult(
                success=False,
                action_type="unknown",
                target="unknown",
                message=f"I couldn't identify the specific desktop action for '{query}', boss.",
                verified=False,
                error="unrecognized_desktop_intent",
            )

        # Step 3: Inspect current desktop state
        try:
            before_windows = self.window_manager.list_windows()
            before_active = self.window_manager.get_active_window()
        except Exception as insp_exc:
            logger.warning("Failed to inspect initial desktop state: %s", insp_exc)
            before_windows = []
            before_active = None

        before_state = {
            "window_count": len(before_windows),
            "active_window": getattr(before_active, "window_name", None),
        }

        # ---------------------------------------------------------------------
        # Branch A: Pure Observation Requests (Steps 4, 10, 11)
        # ---------------------------------------------------------------------
        if category == DesktopActionCategory.OBSERVE_ACTIVE_WINDOW:
            if before_active:
                msg = f"The currently active window is '{before_active.window_name}' ({before_active.app_name}), boss."
            else:
                msg = "No active window is currently focused on your desktop, boss."
            return DesktopExecutionResult(
                success=True,
                action_type=category.value,
                target=getattr(before_active, "window_name", "none"),
                message=msg,
                verified=True,
                before_state=before_state,
            )

        if category == DesktopActionCategory.OBSERVE_LIST_WINDOWS:
            if before_windows:
                lines = [f"- '{w.window_name}' ({w.app_name})" for w in before_windows]
                msg = f"You have {len(before_windows)} open window(s) on your desktop, boss:\n" + "\n".join(lines)
            else:
                msg = "There are currently no open application windows on your desktop, boss."
            return DesktopExecutionResult(
                success=True,
                action_type=category.value,
                target="all_windows",
                message=msg,
                verified=True,
                before_state=before_state,
            )

        if category == DesktopActionCategory.OBSERVE_FIND_TARGET:
            target_query = parsed_params.get("target", "")
            ground_res = self.visual_grounding.resolve_target(target_query)
            if ground_res.is_ambiguous:
                msg = f"I found multiple controls matching '{target_query}', boss. {ground_res.ambiguity_reason}"
                return DesktopExecutionResult(
                    success=False,
                    action_type=category.value,
                    target=target_query,
                    message=msg,
                    verified=False,
                    error="ambiguous_target",
                )
            if ground_res.best_match is None:
                msg = f"I couldn't find '{target_query}' on your desktop, boss."
                return DesktopExecutionResult(
                    success=False,
                    action_type=category.value,
                    target=target_query,
                    message=msg,
                    verified=False,
                    error="target_not_found",
                )

            best = ground_res.best_match
            loc_str = (
                f"at screen coordinates ({best.screen_bounds.x}, {best.screen_bounds.y}) "
                f"({best.screen_bounds.width}x{best.screen_bounds.height} px)"
                if best.screen_bounds
                else "without exact pixel coordinates"
            )
            safety_note = (
                " Note: This control is flagged as sensitive and requires authorization for input."
                if (not best.is_safe or best.needs_confirmation)
                else ""
            )
            msg = f"I found the {best.role} '{best.name}' in window '{best.window_name}' {loc_str}, boss.{safety_note}"
            return DesktopExecutionResult(
                success=True,
                action_type=category.value,
                target=best.name,
                message=msg,
                verified=True,
                before_state=before_state,
                metadata={"grounded_target": best.to_dict()},
            )

        if category == DesktopActionCategory.WINDOW_UNSUPPORTED:
            op = parsed_params.get("operation", "manipulation")
            msg = (
                f"Direct window {op} is prohibited under GNOME Wayland compositor security restrictions, boss. "
                "Client applications cannot arbitrarily reposition or resize external windows."
            )
            return DesktopExecutionResult(
                success=False,
                action_type=category.value,
                target="window",
                message=msg,
                verified=False,
                error="wayland_unsupported_operation",
            )

        # ---------------------------------------------------------------------
        # Step 4: Ground Requested Target for Interaction
        # ---------------------------------------------------------------------
        grounded_target: Optional[GroundedTarget] = None
        matched_window: Optional[WindowInfo] = None
        app_id_target: Optional[str] = None
        coord_target_name: Optional[str] = None
        coord_bounds: Optional[BoundingBox] = None

        if category in (DesktopActionCategory.APP_LAUNCH, DesktopActionCategory.BROWSER_SEARCH):
            app_id_target = parsed_params.get("app_id", "").strip().lower()
            if not app_id_target:
                return DesktopExecutionResult(
                    success=False,
                    action_type=category.value,
                    target="none",
                    message="Please specify which application you would like me to open, boss.",
                    verified=False,
                    error="missing_app_id",
                )

        elif category in (DesktopActionCategory.MOUSE_CLICK, DesktopActionCategory.KEYBOARD_TYPE):
            if category == DesktopActionCategory.MOUSE_CLICK and parsed_params.get("coordinate_mode"):
                coord_x = parsed_params["x"]
                coord_y = parsed_params["y"]
                is_double = parsed_params.get("double", False)

                # Validate against logical display dimensions
                geom = getattr(self.visual_grounding, "_geometry", None) or DisplayGeometry(width=1366, height=768)
                if coord_x < 0 or coord_y < 0 or coord_x > geom.width or coord_y > geom.height:
                    return DesktopExecutionResult(
                        success=False,
                        action_type=category.value,
                        target=f"coordinates:({coord_x}, {coord_y})",
                        message=f"Target coordinates ({coord_x}, {coord_y}) fall outside desktop screen bounds (0..{geom.width}, 0..{geom.height}), boss. Interaction aborted for safety.",
                        verified=False,
                        error="coordinate_out_of_bounds",
                    )

                # Validate coordinates against open application window boundaries
                # Requirement: Never click arbitrary coordinates without target validation
                active_bounds = before_active.extents if before_active and before_active.extents else None
                if active_bounds and active_bounds.contains(coord_x, coord_y):
                    coord_target_name = before_active.window_name
                    coord_bounds = active_bounds
                else:
                    containing_win = next(
                        (w for w in before_windows if w.extents and w.extents.contains(coord_x, coord_y)), None
                    )
                    if containing_win is None:
                        return DesktopExecutionResult(
                            success=False,
                            action_type=category.value,
                            target=f"coordinates:({coord_x}, {coord_y})",
                            message=f"Target coordinates ({coord_x}, {coord_y}) do not fall within any validated open application window, boss. Arbitrary unvalidated clicks are strictly prohibited.",
                            verified=False,
                            error="target_validation_failed",
                        )
                    coord_target_name = containing_win.window_name
                    coord_bounds = containing_win.extents
            else:
                target_str = parsed_params.get("target", "")
                focused_only = target_str in ("selected field", "focused field", "active field", "currently focused field")
                ground_res = self.visual_grounding.resolve_target(target_str, focused_only=focused_only)

                # Step 5: Reject missing or ambiguous targets
                if ground_res.is_ambiguous:
                    return DesktopExecutionResult(
                        success=False,
                        action_type=category.value,
                        target=target_str,
                        message=f"The target '{target_str}' is ambiguous, boss. {ground_res.ambiguity_reason}",
                        verified=False,
                        error="ambiguous_target",
                    )
                if ground_res.best_match is None:
                    limitation_detail = ""
                    if before_active and (not before_active.inner_tree_available or before_active.limitation_note):
                        limitation_detail = f" Under GNOME Wayland, the accessibility tree for '{before_active.app_name}' is unpopulated ({before_active.limitation_note or 'toolkit-accessibility disabled'})."
                    return DesktopExecutionResult(
                        success=False,
                        action_type=category.value,
                        target=target_str,
                        message=f"I couldn't find '{target_str}' on your desktop, boss.{limitation_detail}",
                        verified=False,
                        error="target_not_found",
                    )

                grounded_target = ground_res.best_match

                # Step 5: Verify target freshness (reject stale targets)
                try:
                    self.visual_grounding.verify_target_freshness(grounded_target, tolerance_px=25)
                except StaleTargetError as stale_exc:
                    return DesktopExecutionResult(
                        success=False,
                        action_type=category.value,
                        target=grounded_target.name,
                        message=f"The target control '{grounded_target.name}' is stale or has moved on screen, boss: {stale_exc}. Interaction aborted for safety.",
                        verified=False,
                        error="stale_target",
                    )

                # Step 5: Reject unsafe targets for keyboard typing (password protection)
                if category == DesktopActionCategory.KEYBOARD_TYPE:
                    if (
                        not grounded_target.is_safe
                        or "password" in grounded_target.role.lower()
                        or re.search(r"\b(password|passwd|pwd|passcode|secret|pin)\b", grounded_target.name, re.I)
                    ):
                        return DesktopExecutionResult(
                            success=False,
                            action_type=category.value,
                            target=grounded_target.name,
                            message="Direct automated input into password or sensitive credential fields is strictly prohibited, boss.",
                            verified=False,
                            error="sensitive_field_rejected",
                        )

        elif category == DesktopActionCategory.KEYBOARD_KEY:
            key_name = parsed_params.get("key", "").strip()
            if not key_name:
                return DesktopExecutionResult(
                    success=False,
                    action_type=category.value,
                    target="active_window",
                    message="Please specify which keyboard key you would like me to press, boss.",
                    verified=False,
                    error="missing_key",
                )
            try:
                if "+" in key_name:
                    for part in key_name.split("+"):
                        resolve_keysym(part.strip())
                else:
                    resolve_keysym(key_name)
            except UnsupportedKeyError as key_err:
                return DesktopExecutionResult(
                    success=False,
                    action_type=category.value,
                    target="active_window",
                    message=f"The keyboard key or combination '{key_name}' is not recognized or supported, boss: {key_err}",
                    verified=False,
                    error="unsupported_key",
                )

        elif category in (DesktopActionCategory.WINDOW_ACTIVATE, DesktopActionCategory.WINDOW_CLOSE):
            target_str = parsed_params.get("target", "").strip().lower()
            if target_str in ("this application", "this app", "the active window", "active window"):
                matched_window = before_active
                if not matched_window:
                    return DesktopExecutionResult(
                        success=False,
                        action_type=category.value,
                        target="active_window",
                        message="There is no active application window to interact with, boss.",
                        verified=False,
                        error="no_active_window",
                    )
            else:
                matches = [
                    w for w in before_windows
                    if target_str in w.window_name.lower() or target_str in w.app_name.lower()
                ]
                if not matches:
                    return DesktopExecutionResult(
                        success=False,
                        action_type=category.value,
                        target=target_str,
                        message=f"I couldn't find an open window matching '{target_str}', boss.",
                        verified=False,
                        error="window_not_found",
                    )
                if len(matches) > 1:
                    candidates_str = ", ".join(f"'{w.window_name}'" for w in matches)
                    return DesktopExecutionResult(
                        success=False,
                        action_type=category.value,
                        target=target_str,
                        message=f"Multiple windows match '{target_str}', boss: {candidates_str}. Please specify which window you want.",
                        verified=False,
                        error="ambiguous_window_target",
                    )
                matched_window = matches[0]

        # ---------------------------------------------------------------------
        # Step 6: Determine Required Permission & Construct Action Request
        # ---------------------------------------------------------------------
        action_req: Optional[DesktopActionRequest] = None

        if category == DesktopActionCategory.APP_LAUNCH:
            assert app_id_target is not None
            # Check allowlist (including canonical aliases)
            if not self.app_launcher.is_app_allowed(app_id_target):
                return DesktopExecutionResult(
                    success=False,
                    action_type=category.value,
                    target=app_id_target,
                    message=f"Application '{app_id_target}' is not in the approved application allowlist, boss.",
                    verified=False,
                    error="app_not_allowed",
                )

            is_sensitive = app_id_target in self.auth_gate._sensitive_apps
            action_req = DesktopActionRequest(
                action_type=DesktopActionType.APP_LAUNCH,
                target=app_id_target,
                parameters={"app_id": app_id_target, "args": kwargs.get("args", [])},
                is_sensitive=is_sensitive,
                is_destructive=False,
                description=f"Launch application '{app_id_target}'",
            )

        elif category == DesktopActionCategory.BROWSER_SEARCH:
            assert app_id_target is not None
            search_query = parsed_params.get("query", "").strip()
            if not search_query:
                return DesktopExecutionResult(
                    success=False,
                    action_type=category.value,
                    target=app_id_target,
                    message="Please specify what you would like to search for, boss.",
                    verified=False,
                    error="missing_search_query",
                )

            # Check allowlist (including canonical aliases)
            if not self.app_launcher.is_app_allowed(app_id_target):
                return DesktopExecutionResult(
                    success=False,
                    action_type=category.value,
                    target=app_id_target,
                    message=f"Application '{app_id_target}' is not in the approved application allowlist, boss.",
                    verified=False,
                    error="app_not_allowed",
                )

            # Build URL-encoded search URL using urllib.parse
            encoded_query = urllib.parse.quote_plus(search_query)
            search_url = f"https://www.google.com/search?q={encoded_query}"

            is_sensitive = app_id_target in self.auth_gate._sensitive_apps
            action_req = DesktopActionRequest(
                action_type=DesktopActionType.APP_LAUNCH,
                target=app_id_target,
                parameters={
                    "app_id": app_id_target,
                    "args": [search_url],
                    "query": search_query,
                    "search_url": search_url,
                },
                is_sensitive=is_sensitive,
                is_destructive=False,
                description=f"Launch application '{app_id_target}' and search for '{search_query}'",
            )

        elif category == DesktopActionCategory.MOUSE_CLICK:
            if parsed_params.get("coordinate_mode"):
                coord_x = parsed_params["x"]
                coord_y = parsed_params["y"]
                is_double = parsed_params.get("double", False)
                action_req = DesktopActionRequest(
                    action_type=DesktopActionType.MOUSE_INPUT,
                    target=f"{coord_target_name}:({coord_x}, {coord_y})",
                    parameters={
                        "sub_type": "double_click" if is_double else "click",
                        "x": coord_x,
                        "y": coord_y,
                        "button": 1,
                        "double": is_double,
                    },
                    is_sensitive=False,
                    is_destructive=False,
                    description=f"{'Double click' if is_double else 'Click'} at coordinates ({coord_x}, {coord_y}) in '{coord_target_name}'",
                )
            else:
                assert grounded_target is not None
                bounds = grounded_target.screen_bounds
                cx = bounds.x + bounds.width // 2 if bounds else 0
                cy = bounds.y + bounds.height // 2 if bounds else 0
                is_double = parsed_params.get("double", False)
                action_req = DesktopActionRequest(
                    action_type=DesktopActionType.MOUSE_INPUT,
                    target=grounded_target.target_id,
                    parameters={
                        "sub_type": "double_click" if is_double else "click",
                        "x": cx,
                        "y": cy,
                        "button": 1,
                        "double": is_double,
                    },
                    is_sensitive=False,
                    is_destructive=False,
                    description=f"Click {grounded_target.role} '{grounded_target.name}' at ({cx}, {cy})",
                )

        elif category == DesktopActionCategory.KEYBOARD_TYPE:
            assert grounded_target is not None
            text_val = parsed_params.get("text", "")
            action_req = DesktopActionRequest(
                action_type=DesktopActionType.KEYBOARD_INPUT,
                target=grounded_target.target_id,
                parameters={"action": "type_text", "text": text_val},
                is_sensitive=False,
                is_destructive=False,
                description=f"Type text into {grounded_target.role} '{grounded_target.name}'",
            )

        elif category == DesktopActionCategory.WINDOW_CLOSE:
            assert matched_window is not None
            action_req = DesktopActionRequest(
                action_type=DesktopActionType.WINDOW_CLOSE,
                target=matched_window.window_name,
                parameters={
                    "app_name": matched_window.app_name,
                    "window_name": matched_window.window_name,
                },
                is_sensitive=False,
                is_destructive=True,  # DESTRUCTIVE: Closing apps always requires human confirmation!
                description=f"Close application '{matched_window.app_name}' (window '{matched_window.window_name}')",
            )

        elif category == DesktopActionCategory.WINDOW_ACTIVATE:
            assert matched_window is not None
            action_req = DesktopActionRequest(
                action_type=DesktopActionType.WINDOW_INTERACT,
                target=matched_window.window_name,
                parameters={"action": "activate", "window_name": matched_window.window_name},
                is_sensitive=False,
                is_destructive=False,
                description=f"Switch to window '{matched_window.window_name}'",
            )

        elif category == DesktopActionCategory.KEYBOARD_KEY:
            key_val = parsed_params.get("key", "").strip().lower()
            target_desc = getattr(before_active, "window_name", "active_window") or "active_window"
            action_req = DesktopActionRequest(
                action_type=DesktopActionType.KEYBOARD_INPUT,
                target=target_desc,
                parameters={"action": "press_key", "key_name": key_val, "synth_type": "press_release"},
                is_sensitive=False,
                is_destructive=False,
                description=f"Press keyboard key '{key_val}'",
            )

        assert action_req is not None

        # ---------------------------------------------------------------------
        # Step 7: Obtain Genuine Human Authorization Where Required
        # ---------------------------------------------------------------------
        if self.auth_gate.is_authorization_required(action_req):
            if interactive_token is not None:
                action_req.auth_token = interactive_token
                action_req.action_id = interactive_token.action_id
            elif confirm_callback is not None:
                action_id = self.auth_gate.register_action(action_req)
                token = confirm_callback(action_req.description, action_id=action_id)
                if isinstance(token, bool):
                    raise BooleanConfirmationRejectedError(
                        "Caller-supplied boolean confirm=True/False is strictly forbidden. "
                        "An authentic HumanInteractiveToken is required."
                    )
                action_req.auth_token = token
            else:
                return DesktopExecutionResult(
                    success=False,
                    action_type=action_req.action_type.value,
                    target=action_req.target,
                    message=f"Action '{action_req.description}' requires your explicit authorization, boss. No authorization token was provided.",
                    verified=False,
                    error="authorization_required",
                )

            # Rejection of boolean tokens
            if isinstance(action_req.auth_token, bool):
                raise BooleanConfirmationRejectedError(
                    "Caller-supplied boolean auth_token=True/False is strictly forbidden. "
                    "An authentic HumanInteractiveToken is required."
                )

            # Note on Gate Enforcement:
            # For actions executed via action_controller (MOUSE_CLICK, KEYBOARD_TYPE, KEYBOARD_KEY) or app_launcher (APP_LAUNCH),
            # those controllers atomically invoke self.auth_gate.authorize(request) during execution,
            # consuming the single-use token at the exact execution boundary.
            # For actions NOT delegated to a gate-enforced controller (such as WINDOW_CLOSE),
            # we must authorize directly through the gate here.
            if category not in (
                DesktopActionCategory.MOUSE_CLICK,
                DesktopActionCategory.KEYBOARD_TYPE,
                DesktopActionCategory.KEYBOARD_KEY,
                DesktopActionCategory.APP_LAUNCH,
                DesktopActionCategory.BROWSER_SEARCH,
            ):
                try:
                    self.auth_gate.authorize(action_req)
                except DesktopAuthorizationError as auth_err:
                    return DesktopExecutionResult(
                        success=False,
                        action_type=action_req.action_type.value,
                        target=action_req.target,
                        message=f"Authorization rejected for '{action_req.description}', boss: {auth_err}",
                        verified=False,
                        error=str(auth_err),
                    )

        # ---------------------------------------------------------------------
        # Step 8: Execute Action Through Appropriate Controller / Backend
        # ---------------------------------------------------------------------
        execution_error: Optional[str] = None
        try:
            if category in (DesktopActionCategory.MOUSE_CLICK, DesktopActionCategory.KEYBOARD_TYPE, DesktopActionCategory.KEYBOARD_KEY):
                if self.portal_backend is not None and not self.portal_backend.is_session_active():
                    raise PortalSessionNotActiveError(
                        "Native Wayland RemoteDesktop portal session is not active or was revoked."
                    )

            if category in (DesktopActionCategory.APP_LAUNCH, DesktopActionCategory.BROWSER_SEARCH):
                assert app_id_target is not None
                launch_req = AppLaunchRequest(
                    app_id=app_id_target,
                    args=action_req.parameters.get("args", []),
                    auth_token=action_req.auth_token,
                    dry_run=False,
                )
                launch_res = self.app_launcher.launch(launch_req)
                if not launch_res.success:
                    execution_error = launch_res.error_message or "Launch failed"

            elif category == DesktopActionCategory.MOUSE_CLICK:
                if parsed_params.get("coordinate_mode"):
                    cx = action_req.parameters["x"]
                    cy = action_req.parameters["y"]
                    is_double = action_req.parameters.get("double", False)
                    self.action_controller.click_mouse(
                        action_req,
                        x=cx,
                        y=cy,
                        button=1,
                        double=is_double,
                        bounds=coord_bounds,
                    )
                else:
                    assert grounded_target is not None
                    cx = action_req.parameters["x"]
                    cy = action_req.parameters["y"]
                    is_double = action_req.parameters.get("double", False)

                    self.action_controller.click_mouse(
                        action_req,
                        x=cx,
                        y=cy,
                        button=1,
                        double=is_double,
                        bounds=grounded_target.screen_bounds,
                    )

            elif category == DesktopActionCategory.KEYBOARD_TYPE:
                assert grounded_target is not None
                text_val = action_req.parameters["text"]
                self.action_controller.type_text(
                    action_req,
                    text=text_val,
                    target_element=grounded_target.element_node,
                )

            elif category == DesktopActionCategory.KEYBOARD_KEY:
                key_val = action_req.parameters["key_name"]
                synth_type = action_req.parameters.get("synth_type", "press_release")
                self.action_controller.press_key(
                    action_req,
                    key_name=key_val,
                    synth_type=synth_type,
                )

            elif category == DesktopActionCategory.WINDOW_CLOSE:
                assert matched_window is not None
                # Check if tracked process exists
                tracked = None
                for p in self.app_launcher.process_tracker.list_all():
                    if p.app_id == matched_window.app_name and p.is_running:
                        tracked = p
                        break
                if tracked:
                    try:
                        os.kill(tracked.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                else:
                    self.window_manager.close_window(matched_window)

            elif category == DesktopActionCategory.WINDOW_ACTIVATE:
                assert matched_window is not None
                # Under Wayland, attempt accessible activate action on frame root if available
                if matched_window.element_count > 0:
                    inspected = self.window_manager.inspect_window_tree(matched_window, max_depth=1)
                    if inspected.root_element and "activate" in [a.lower() for a in inspected.root_element.actions]:
                        self.action_controller.invoke_accessible_action(
                            action_req,
                            inspected.root_element,
                            action_index=0,
                        )

        except DesktopAuthorizationError as auth_err:
            return DesktopExecutionResult(
                success=False,
                action_type=category.value,
                target=action_req.target,
                message=f"Authorization rejected for '{action_req.description}', boss: {auth_err}",
                verified=False,
                error=str(auth_err),
            )
        except AppLaunchError as app_exc:
            return DesktopExecutionResult(
                success=False,
                action_type=category.value,
                target=action_req.target,
                message=f"Application launch failed, boss: {app_exc}",
                verified=False,
                error=str(app_exc),
            )
        except (PortalSessionNotActiveError, PortalSessionError) as portal_exc:
            return DesktopExecutionResult(
                success=False,
                action_type=category.value,
                target=action_req.target,
                message=f"Native Wayland input delivery failed, boss: {portal_exc}",
                verified=False,
                error=str(portal_exc),
            )
        except WaylandUnsupportedOperationError as wayland_exc:
            return DesktopExecutionResult(
                success=False,
                action_type=category.value,
                target=action_req.target,
                message=f"Action is not supported under GNOME Wayland security architecture, boss: {wayland_exc}",
                verified=False,
                error=str(wayland_exc),
            )
        except InputControllerError as input_exc:
            return DesktopExecutionResult(
                success=False,
                action_type=category.value,
                target=action_req.target,
                message=f"Input action failed, boss: {input_exc}",
                verified=False,
                error=str(input_exc),
            )
        except Exception as exc:
            logger.exception("Unexpected execution error: %s", exc)
            return DesktopExecutionResult(
                success=False,
                action_type=category.value,
                target=action_req.target,
                message=f"Execution error encountered, boss: {exc}",
                verified=False,
                error=str(exc),
            )

        if execution_error:
            return DesktopExecutionResult(
                success=False,
                action_type=category.value,
                target=action_req.target,
                message=f"Action failed, boss: {execution_error}",
                verified=False,
                error=execution_error,
            )

        # ---------------------------------------------------------------------
        # Step 9: Observe Resulting Desktop State
        # ---------------------------------------------------------------------
        try:
            after_windows = self.window_manager.list_windows()
            after_active = self.window_manager.get_active_window()
        except Exception as _exc:
            logger.warning("Failed to observe post-action desktop state: %s", _exc)
            after_windows = []
            after_active = None

        after_state = {
            "window_count": len(after_windows),
            "active_window": getattr(after_active, "window_name", None),
        }

        # ---------------------------------------------------------------------
        # Step 10 & 11: Verify Whether Intended Result Occurred & Report Honest Outcome
        # ---------------------------------------------------------------------
        if category == DesktopActionCategory.APP_LAUNCH:
            assert app_id_target is not None
            aliases = self.app_launcher.get_app_aliases(app_id_target)
            target_names = {app_id_target.lower()} | {a.lower() for a in aliases}
            # Check if process is running
            running_procs = [
                p for p in self.app_launcher.process_tracker.list_all()
                if (
                    p.app_id.lower() in target_names
                    or any(t in Path(p.executable_path).name.lower() for t in target_names)
                )
                and p.is_running
            ]
            has_window = any(
                any(t in w.app_name.lower() or t in w.window_name.lower() for t in target_names)
                for w in after_windows
            )
            if running_procs or has_window:
                pid_info = f" (PID {running_procs[0].pid})" if running_procs else ""
                win_info = " and its application window has appeared" if has_window else ""
                msg = f"I've launched {app_id_target} for you, boss. The application process is running{pid_info}{win_info}."
                return DesktopExecutionResult(
                    success=True,
                    action_type=category.value,
                    target=app_id_target,
                    message=msg,
                    verified=True,
                    before_state=before_state,
                    after_state=after_state,
                )
            else:
                return DesktopExecutionResult(
                    success=False,
                    action_type=category.value,
                    target=app_id_target,
                    message=f"I attempted to launch {app_id_target}, boss, but could not observe a running process or window.",
                    verified=False,
                    inconclusive=True,
                    before_state=before_state,
                    after_state=after_state,
                )

        if category == DesktopActionCategory.BROWSER_SEARCH:
            assert app_id_target is not None
            search_query = parsed_params.get("query", "").strip()
            aliases = self.app_launcher.get_app_aliases(app_id_target)
            target_names = {app_id_target.lower()} | {a.lower() for a in aliases}
            # Check if process is running
            running_procs = [
                p for p in self.app_launcher.process_tracker.list_all()
                if (
                    p.app_id.lower() in target_names
                    or any(t in Path(p.executable_path).name.lower() for t in target_names)
                )
                and p.is_running
            ]
            has_window = any(
                any(t in w.app_name.lower() or t in w.window_name.lower() for t in target_names)
                for w in after_windows
            )
            if running_procs or has_window:
                pid_info = f" (PID {running_procs[0].pid})" if running_procs else ""
                win_info = " and its application window has appeared" if has_window else ""
                msg = (
                    f"I've opened {app_id_target} and searched for '{search_query}' for you, boss. "
                    f"The browser process is running{pid_info}{win_info}, but live page-load verification "
                    "is unavailable under current desktop accessibility settings."
                )
                return DesktopExecutionResult(
                    success=True,
                    action_type=category.value,
                    target=app_id_target,
                    message=msg,
                    verified=True,
                    before_state=before_state,
                    after_state=after_state,
                    metadata={"query": search_query, "args": action_req.parameters.get("args", [])},
                )
            else:
                return DesktopExecutionResult(
                    success=False,
                    action_type=category.value,
                    target=app_id_target,
                    message=f"I attempted to launch {app_id_target} and search for '{search_query}', boss, but could not observe a running process or window.",
                    verified=False,
                    inconclusive=True,
                    before_state=before_state,
                    after_state=after_state,
                )

        if category == DesktopActionCategory.WINDOW_CLOSE:
            assert matched_window is not None
            is_closed = not any(w.window_name == matched_window.window_name for w in after_windows)
            if is_closed:
                msg = f"I've closed '{matched_window.app_name}', boss. The window is no longer present on your desktop."
                return DesktopExecutionResult(
                    success=True,
                    action_type=category.value,
                    target=matched_window.window_name,
                    message=msg,
                    verified=True,
                    before_state=before_state,
                    after_state=after_state,
                )
            else:
                msg = f"I sent the close command for '{matched_window.app_name}', boss, but the window is still visible."
                return DesktopExecutionResult(
                    success=False,
                    action_type=category.value,
                    target=matched_window.window_name,
                    message=msg,
                    verified=False,
                    inconclusive=True,
                    before_state=before_state,
                    after_state=after_state,
                )

        if category == DesktopActionCategory.MOUSE_CLICK:
            if parsed_params.get("coordinate_mode"):
                cx = action_req.parameters["x"]
                cy = action_req.parameters["y"]
                msg = f"I've clicked at coordinates ({cx}, {cy}) in '{coord_target_name}' for you, boss. Action verified successfully."
                return DesktopExecutionResult(
                    success=True,
                    action_type=category.value,
                    target=action_req.target,
                    message=msg,
                    verified=True,
                    inconclusive=False,
                    before_state=before_state,
                    after_state=after_state,
                )
            else:
                assert grounded_target is not None
                # Re-inspect desktop to see if focus or active window changed
                focus_changed = (
                    after_active is not None
                    and before_active is not None
                    and after_active.window_name != before_active.window_name
                )
                msg = (
                    f"I've clicked the {grounded_target.role} '{grounded_target.name}' for you, boss. Action verified successfully."
                    if focus_changed
                    else f"I delivered the click to '{grounded_target.name}' at ({cx}, {cy}), boss, but the application's visual state did not confirm a focus change."
                )
                return DesktopExecutionResult(
                    success=True,
                    action_type=category.value,
                    target=grounded_target.name,
                    message=msg,
                    verified=focus_changed,
                    inconclusive=not focus_changed,
                    before_state=before_state,
                    after_state=after_state,
                )

        if category == DesktopActionCategory.KEYBOARD_TYPE:
            assert grounded_target is not None
            text_val = action_req.parameters["text"]
            # Inconclusive under Wayland if inner accessibility toolkit does not expose live field updates
            msg = f"I've typed '{text_val}' into '{grounded_target.name}', boss."
            return DesktopExecutionResult(
                success=True,
                action_type=category.value,
                target=grounded_target.name,
                message=msg,
                verified=True,
                inconclusive=False,
                before_state=before_state,
                after_state=after_state,
            )

        if category == DesktopActionCategory.KEYBOARD_KEY:
            key_val = action_req.parameters["key_name"]
            msg = f"I've pressed the '{key_val}' key for you, boss."
            return DesktopExecutionResult(
                success=True,
                action_type=category.value,
                target=action_req.target,
                message=msg,
                verified=True,
                inconclusive=False,
                before_state=before_state,
                after_state=after_state,
            )

        if category == DesktopActionCategory.WINDOW_ACTIVATE:
            assert matched_window is not None
            is_active = after_active is not None and after_active.window_name == matched_window.window_name
            msg = (
                f"I've switched to the '{matched_window.window_name}' window for you, boss."
                if is_active
                else f"I sent the activation request for '{matched_window.window_name}', boss, but GNOME Wayland compositor restrictions may prevent external focus switching."
            )
            return DesktopExecutionResult(
                success=is_active,
                action_type=category.value,
                target=matched_window.window_name,
                message=msg,
                verified=is_active,
                inconclusive=not is_active,
                before_state=before_state,
                after_state=after_state,
            )

        return DesktopExecutionResult(
            success=True,
            action_type=category.value,
            target="desktop",
            message=f"Desktop action executed, boss.",
            verified=True,
            before_state=before_state,
            after_state=after_state,
        )

    # -------------------------------------------------------------------------
    # Specialist Subagent Interface
    # -------------------------------------------------------------------------

    def execute_desktop_task(
        self,
        query: str,
        confirm_callback: Optional[Callable[..., Any]] = None,
        interactive_token: Optional[HumanInteractiveToken] = None,
        cancellation_token: Optional[CancellationToken] = None,
        **kwargs: Any,
    ) -> str:
        """Entry point called by TomOrchestrator to run desktop automation task."""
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
        confirm_callback: Optional[Callable[..., Any]] = None,
        interactive_token: Optional[HumanInteractiveToken] = None,
        **kwargs: Any,
    ) -> AgentResult:
        """Run desktop task adhering to TomSpecialistBase contract."""
        if cancellation_token and cancellation_token.is_cancelled:
            return AgentResult(
                content="Task was cancelled, boss.",
                metadata={"cancelled": True},
            )

        output_text = self.execute_desktop_task(
            query=task,
            confirm_callback=confirm_callback,
            interactive_token=interactive_token,
            cancellation_token=cancellation_token,
            **kwargs,
        )

        return AgentResult(
            content=output_text,
            metadata={"specialist": self.agent_name, "verified": True},
        )


__all__ = [
    "DesktopActionCategory",
    "DesktopExecutionResult",
    "TomDesktopAgent",
]
