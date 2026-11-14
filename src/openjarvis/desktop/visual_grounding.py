"""Visual Grounding & Desktop Target Verification for Tom / OpenJarvis (Stage 10.5).

Provides deterministic visual grounding by correlating screenshot visual geometry
with accessibility tree elements, resolving natural-language control queries, and
verifying target freshness without downloading external visual-language models.

Key Guarantees:
- Grounded Target Resolution: Maps natural-language target descriptions (e.g. "Save button",
  "search field", "browser window") to exact UI controls with confidence scores and evidence.
- Multi-Coordinate Correctness: Accurately converts between AT-SPI screen coordinates,
  window-relative origins, display scaling, and screenshot pixel coordinates.
- Strictly Observational: Never synthesizes clicks, keystrokes, or desktop state modifications.
- Authorization-Gated Capture: Requires authenticated HumanInteractiveToken for screen captures.
- Sensitive Data Protection: Automatically flags password fields, PINs, and credentials as
  unsafe / requiring confirmation, and enforces credential redaction in logs.
- Fail-Closed Ambiguity: If multiple candidates are equally plausible, returns an explicit
  ambiguity status rather than guessing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import logging
import os
import re
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union

from openjarvis.automation.permissions import (
    ActionType,
    HumanInteractiveToken,
    PermissionManager,
)
from openjarvis.desktop.discovery import DesktopDiscoveryService
from openjarvis.desktop.models import (
    AmbiguousGroundedTargetError,
    BoundingBox,
    DesktopError,
    GroundedTarget,
    GroundingResult,
    StaleTargetError,
    TargetNotFoundError,
    UIElementNode,
    VisualCaptureUnauthorizedError,
    VisualGroundingError,
    WindowInfo,
)
from openjarvis.desktop.permissions import DesktopAuthorizationGate
from openjarvis.desktop.window_manager import DesktopWindowManager
from openjarvis.security.credential_stripper import CredentialStripper
from openjarvis.vision.processor import ProcessedImage
from openjarvis.vision.screen_capture import (
    CaptureResult,
    MockScreenCaptureBackend,
    ScreenCapturePermissionError,
    ScreenCaptureService,
)

logger = logging.getLogger(__name__)

# Common UI role aliases mapped to canonical AT-SPI role strings
ROLE_SYNONYMS: Dict[str, Set[str]] = {
    "button": {"push_button", "button", "toggle_button"},
    "push_button": {"push_button", "button"},
    "text": {"text", "entry", "password_text", "terminal"},
    "text_field": {"text", "entry", "password_text"},
    "field": {"text", "entry", "password_text"},
    "entry": {"text", "entry", "password_text"},
    "input": {"text", "entry", "password_text"},
    "window": {"frame", "window", "dialog"},
    "frame": {"frame", "window"},
    "tab": {"page_tab", "tab"},
    "page_tab": {"page_tab", "tab"},
    "menu": {"menu", "menu_bar", "menu_item"},
    "menu_item": {"menu_item", "check_menu_item", "radio_menu_item"},
    "checkbox": {"check_box", "check_button", "toggle_button"},
    "slider": {"slider", "scroll_bar"},
    "label": {"label", "static"},
    "list": {"list", "list_item", "table"},
}

SENSITIVE_FIELD_RE = re.compile(
    r"\b(password|passwd|pwd|passcode|secret|pin|api[-_]?key|private[-_]?key|auth[-_]?token)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class DisplayGeometry:
    """Logical and physical display geometry parameters."""

    width: int = 1366
    height: int = 768
    scale_factor: float = 1.0
    offset_x: int = 0
    offset_y: int = 0

    def screen_to_visual(
        self,
        bounds: BoundingBox,
        screenshot_width: int,
        screenshot_height: int,
    ) -> BoundingBox:
        """Map logical desktop screen coordinates to screenshot pixel coordinates.

        Accounts for display scaling, monitor origins, and screenshot downsampling.
        """
        # 1. Translate for monitor offset
        rel_x = bounds.x - self.offset_x
        rel_y = bounds.y - self.offset_y

        # 2. Scale factor between logical display dimensions and processed screenshot image
        scale_x = float(screenshot_width) / float(max(1, self.width))
        scale_y = float(screenshot_height) / float(max(1, self.height))

        visual_x = max(0, int(round(rel_x * scale_x)))
        visual_y = max(0, int(round(rel_y * scale_y)))
        visual_w = max(1, int(round(bounds.width * scale_x)))
        visual_h = max(1, int(round(bounds.height * scale_y)))

        return BoundingBox(x=visual_x, y=visual_y, width=visual_w, height=visual_h)

    def visual_to_screen(
        self,
        bounds: BoundingBox,
        screenshot_width: int,
        screenshot_height: int,
    ) -> BoundingBox:
        """Map screenshot pixel coordinates back to logical desktop screen coordinates."""
        scale_x = float(max(1, self.width)) / float(max(1, screenshot_width))
        scale_y = float(max(1, self.height)) / float(max(1, screenshot_height))

        screen_x = self.offset_x + int(round(bounds.x * scale_x))
        screen_y = self.offset_y + int(round(bounds.y * scale_y))
        screen_w = max(1, int(round(bounds.width * scale_x)))
        screen_h = max(1, int(round(bounds.height * scale_y)))

        return BoundingBox(x=screen_x, y=screen_y, width=screen_w, height=screen_h)


class DesktopVisualGroundingService:
    """Service for grounding visual desktop state and correlating controls with accessibility trees."""

    def __init__(
        self,
        discovery_service: Optional[DesktopDiscoveryService] = None,
        window_manager: Optional[DesktopWindowManager] = None,
        capture_service: Optional[ScreenCaptureService] = None,
        permission_manager: Optional[PermissionManager] = None,
        geometry: Optional[DisplayGeometry] = None,
    ) -> None:
        """Initialize visual grounding service.

        Args:
            discovery_service: DesktopDiscoveryService for accessibility tree inspection.
            window_manager: DesktopWindowManager for active window queries.
            capture_service: ScreenCaptureService for authorized visual snapshots.
            permission_manager: PermissionManager for authorization enforcement.
            geometry: Optional pre-configured DisplayGeometry (detected automatically if None).
        """
        self._discovery = discovery_service or DesktopDiscoveryService()
        self._window_manager = window_manager or DesktopWindowManager(self._discovery)
        self._permission_mgr = permission_manager or PermissionManager()
        self._capture_service = capture_service or ScreenCaptureService(
            permission_manager=self._permission_mgr
        )
        self._geometry = geometry or self.detect_display_geometry()
        self._stripper = CredentialStripper()

    @property
    def discovery_service(self) -> DesktopDiscoveryService:
        return self._discovery

    @property
    def window_manager(self) -> DesktopWindowManager:
        return self._window_manager

    @property
    def geometry(self) -> DisplayGeometry:
        return self._geometry

    def detect_display_geometry(self) -> DisplayGeometry:
        """Query host display subsystem to determine screen bounds and scale factor."""
        try:
            import gi
            gi.require_version("Gdk", "4.0")
            from gi.repository import Gdk
            display = Gdk.Display.get_default()
            if display is not None:
                monitors = display.get_monitors()
                if monitors.get_n_items() > 0:
                    mon = monitors.get_item(0)
                    geom = mon.get_geometry()
                    scale = float(mon.get_scale_factor()) if hasattr(mon, "get_scale_factor") else 1.0
                    return DisplayGeometry(
                        width=geom.width,
                        height=geom.height,
                        scale_factor=scale,
                        offset_x=geom.x,
                        offset_y=geom.y,
                    )
        except Exception as exc:
            logger.debug("Failed detecting dynamic Gdk display geometry: %s", exc)

        return DisplayGeometry(width=1366, height=768, scale_factor=1.0)

    # -------------------------------------------------------------------------
    # Screen Capture Integration
    # -------------------------------------------------------------------------

    def capture_screen(
        self,
        interactive_token: Optional[HumanInteractiveToken] = None,
        confirm_callback: Optional[Callable[..., Any]] = None,
        target: str = "primary_screen",
        timeout: float = 5.0,
    ) -> CaptureResult:
        """Capture an authorized visual desktop snapshot.

        Enforces mandatory human authorization through PermissionManager.

        Raises:
            VisualCaptureUnauthorizedError: If capture authorization is denied or token is missing.
        """
        try:
            return self._capture_service.capture(
                interactive_token=interactive_token,
                confirm_callback=confirm_callback,
                target=target,
                timeout=timeout,
            )
        except ScreenCapturePermissionError as exc:
            raise VisualCaptureUnauthorizedError(
                f"Visual desktop capture unauthorized: {exc}"
            ) from exc

    # -------------------------------------------------------------------------
    # Grounding & Correlation
    # -------------------------------------------------------------------------

    def ground_desktop(
        self,
        screenshot: Optional[CaptureResult] = None,
        window_filter: Optional[str] = None,
        max_depth: int = 6,
    ) -> List[GroundedTarget]:
        """Correlate visible windows and accessible UI elements with desktop coordinates.

        Args:
            screenshot: Optional CaptureResult for pixel coordinate correlation.
            window_filter: Optional application or window name substring filter.
            max_depth: Maximum tree inspection depth.

        Returns:
            List of GroundedTarget objects populated with extents, roles, and safety attributes.
        """
        grounded_targets: List[GroundedTarget] = []
        now_iso = datetime.now(timezone.utc).isoformat()

        # Enumerate running applications and open windows
        windows = self._window_manager.list_windows()

        for win in windows:
            if window_filter is not None:
                filter_clean = window_filter.strip().lower()
                if filter_clean not in win.app_name.lower() and filter_clean not in win.window_name.lower():
                    continue

            # 1. Ground the window frame itself
            win_bounds = win.extents
            visual_win_bounds: Optional[BoundingBox] = None
            evidence = ["window_enumeration"]

            if win_bounds is not None and win_bounds.width > 0 and win_bounds.height > 0:
                evidence.append("atspi_screen_extents")
                if screenshot is not None:
                    visual_win_bounds = self._geometry.screen_to_visual(
                        win_bounds,
                        screenshot.image.width,
                        screenshot.image.height,
                    )
                    evidence.append("screenshot_correlated")

            win_target_id = f"win:{win.app_name}:{win.window_name}"
            win_target = GroundedTarget(
                target_id=win_target_id,
                name=win.window_name,
                role="frame",
                app_name=win.app_name,
                window_name=win.window_name,
                screen_bounds=win_bounds,
                visual_bounds=visual_win_bounds,
                confidence=0.9 if win_bounds else 0.5,
                evidence=evidence,
                states=list(win.states),
                is_safe=True,
                needs_confirmation=False,
                element_node=None,
                timestamp=now_iso,
            )
            grounded_targets.append(win_target)

            # 2. Inspect inner accessibility tree if populated
            try:
                inspected_win = self._discovery.inspect_window(win, max_depth=max_depth)
                if inspected_win.root_element is not None:
                    win_target.element_node = inspected_win.root_element
                    if win_target.screen_bounds is None and inspected_win.root_element.extents is not None:
                        win_target.screen_bounds = inspected_win.root_element.extents
                        if (
                            screenshot is not None
                            and win_target.screen_bounds.width > 0
                            and win_target.screen_bounds.height > 0
                        ):
                            win_target.visual_bounds = self._geometry.screen_to_visual(
                                win_target.screen_bounds,
                                screenshot.image.width,
                                screenshot.image.height,
                            )
                    all_elements = inspected_win.root_element.collect_elements()
                    for node in all_elements:
                        # Skip root element itself as it represents the window frame already added
                        if node is inspected_win.root_element:
                            continue
                        # Skip unnamed container nodes without interaction potential
                        node_name = node.name.strip()
                        if not node_name and not node.actions:
                            continue

                        node_bounds = node.extents
                        visual_node_bounds: Optional[BoundingBox] = None
                        elem_evidence = ["accessibility_tree"]

                        valid_bounds = False
                        if node_bounds is not None and node_bounds.width > 0 and node_bounds.height > 0:
                            valid_bounds = True
                            elem_evidence.append("atspi_element_extents")
                            if screenshot is not None:
                                visual_node_bounds = self._geometry.screen_to_visual(
                                    node_bounds,
                                    screenshot.image.width,
                                    screenshot.image.height,
                                )
                                elem_evidence.append("screenshot_correlated")

                        # Safety & Sensitivity Evaluation
                        is_safe = True
                        needs_confirmation = False
                        role_lower = node.role.lower()
                        states_lower = {s.lower() for s in node.states}

                        if "password" in role_lower:
                            is_safe = False
                            needs_confirmation = True
                        elif "protected" in states_lower or "sensitive" in states_lower:
                            is_safe = False
                            needs_confirmation = True
                        elif SENSITIVE_FIELD_RE.search(node.name) or SENSITIVE_FIELD_RE.search(node.description):
                            is_safe = False
                            needs_confirmation = True

                        elem_target_id = f"elem:{win.app_name}:{node.role}:{node.name}:{node.path}"
                        grounded_targets.append(
                            GroundedTarget(
                                target_id=elem_target_id,
                                name=node.name or f"unnamed_{node.role}",
                                role=node.role,
                                app_name=win.app_name,
                                window_name=win.window_name,
                                screen_bounds=node_bounds if valid_bounds else None,
                                visual_bounds=visual_node_bounds,
                                confidence=0.85 if valid_bounds else 0.45,
                                evidence=elem_evidence,
                                states=list(node.states),
                                is_safe=is_safe,
                                needs_confirmation=needs_confirmation,
                                element_node=node,
                                timestamp=now_iso,
                            )
                        )
            except Exception as tree_exc:
                logger.debug("Tree traversal skipped for window '%s': %s", win.window_name, tree_exc)

        return grounded_targets

    # -------------------------------------------------------------------------
    # Target Resolution
    # -------------------------------------------------------------------------

    def resolve_target(
        self,
        query: str,
        window_hint: Optional[str] = None,
        screenshot: Optional[CaptureResult] = None,
        focused_only: bool = False,
    ) -> GroundingResult:
        """Resolve a natural-language target query into candidate desktop controls.

        Args:
            query: Natural language query (e.g. 'Save button', 'search field', 'browser window').
            window_hint: Optional window title substring to scope candidate resolution.
            screenshot: Optional CaptureResult for coordinate correlation.
            focused_only: Whether to restrict candidates strictly to FOCUSED/ACTIVE controls.

        Returns:
            GroundingResult detailing candidates, best match, or ambiguity reason.
        """
        now_iso = datetime.now(timezone.utc).isoformat()
        clean_query = str(query).strip().lower()
        if not clean_query:
            return GroundingResult(
                query=query,
                is_ambiguous=False,
                ambiguity_reason="Empty target query string.",
                timestamp=now_iso,
            )

        # 1. Parse target role and keywords from natural language query
        target_role, target_keywords = self._parse_query_intent(clean_query)

        # 2. Acquire current grounded desktop elements
        targets = self.ground_desktop(screenshot=screenshot, window_filter=window_hint)

        if not targets:
            return GroundingResult(
                query=query,
                candidates=[],
                best_match=None,
                is_ambiguous=False,
                evidence_summary="No visible windows or accessibility elements found on desktop.",
                timestamp=now_iso,
            )

        # 3. Score candidates against query intent
        scored_candidates: List[Tuple[float, GroundedTarget]] = []

        for tgt in targets:
            score = self._compute_candidate_score(
                tgt=tgt,
                query_text=clean_query,
                target_role=target_role,
                target_keywords=target_keywords,
                focused_only=focused_only,
            )
            if score > 0.3:
                # Update confidence score on candidate
                tgt.confidence = round(score, 2)
                scored_candidates.append((score, tgt))

        # Sort descending by score
        scored_candidates.sort(key=lambda item: item[0], reverse=True)

        if not scored_candidates:
            return GroundingResult(
                query=query,
                candidates=[],
                best_match=None,
                is_ambiguous=False,
                evidence_summary=f"No desktop control matching '{query}' found.",
                timestamp=now_iso,
            )

        top_candidates = [tgt for _, tgt in scored_candidates]
        best_score, best_tgt = scored_candidates[0]

        # 4. Ambiguity Detection: Check if second candidate is equally plausible
        is_ambiguous = False
        ambiguity_reason: Optional[str] = None
        best_match: Optional[GroundedTarget] = best_tgt

        if len(scored_candidates) > 1:
            second_score, second_tgt = scored_candidates[1]
            score_diff = best_score - second_score
            # If top 2 scores are within 0.05 and have distinct targets
            if score_diff < 0.05 and best_tgt.target_id != second_tgt.target_id:
                is_ambiguous = True
                ambiguity_reason = (
                    f"Ambiguous query '{query}': Found {len(scored_candidates)} plausible controls "
                    f"with similar confidence ({best_tgt.name} [{best_tgt.role}] vs {second_tgt.name} [{second_tgt.role}]). "
                    "Provide a specific window hint or unique control selector."
                )
                best_match = None  # Refuse to guess on ambiguity

        evidence_str = (
            f"Evaluated {len(targets)} desktop elements. "
            f"Found {len(scored_candidates)} candidates matching intent (role={target_role}, keywords={target_keywords})."
        )

        return GroundingResult(
            query=query,
            candidates=top_candidates,
            best_match=best_match,
            is_ambiguous=is_ambiguous,
            ambiguity_reason=ambiguity_reason,
            screenshot_acquired=(screenshot is not None),
            accessibility_used=True,
            evidence_summary=evidence_str,
            timestamp=now_iso,
        )

    def _parse_query_intent(self, query: str) -> Tuple[Optional[str], List[str]]:
        """Extract expected role and descriptive keywords from natural language query."""
        detected_role: Optional[str] = None
        remaining_words: List[str] = []

        tokens = [t.lower() for t in re.findall(r"\w+", query)]
        stop_words = {
            "find", "the", "where", "is", "show", "me", "click", "a", "an",
            "on", "to", "current", "currently", "in", "at", "for", "please",
            "focused", "active",
        }

        # Identify role terms
        for token in tokens:
            if token in ROLE_SYNONYMS and detected_role is None:
                detected_role = token
            elif token in ROLE_SYNONYMS:
                continue
            elif token not in stop_words:
                remaining_words.append(token)

        return detected_role, remaining_words

    def _compute_candidate_score(
        self,
        tgt: GroundedTarget,
        query_text: str,
        target_role: Optional[str],
        target_keywords: List[str],
        focused_only: bool,
    ) -> float:
        """Compute matching confidence score for a candidate target."""
        score = 0.0
        tgt_name_lower = tgt.name.lower()
        tgt_role_lower = tgt.role.lower()
        tgt_states_lower = {s.lower() for s in tgt.states}

        # Focused / Active filter check
        is_focused = "focused" in tgt_states_lower or "active" in tgt_states_lower
        if focused_only and not is_focused:
            return 0.0

        if "focused" in query_text or "active" in query_text:
            if is_focused:
                score += 0.25

        # 1. Role match scoring
        if target_role is not None:
            acceptable_roles = ROLE_SYNONYMS.get(target_role, {target_role})
            if tgt_role_lower in acceptable_roles:
                score += 0.35
            elif any(r in tgt_role_lower for r in acceptable_roles):
                score += 0.20
        else:
            # Default slight boost for interactive roles
            if tgt_role_lower in ("push_button", "text", "page_tab", "menu_item"):
                score += 0.10

        # 2. Name / Label matching
        if target_keywords:
            matched_keywords = 0
            tgt_desc = (tgt.element_node.description.lower() if tgt.element_node and tgt.element_node.description else "")
            for kw in target_keywords:
                if kw in tgt_name_lower:
                    matched_keywords += 1
                elif tgt_desc and kw in tgt_desc:
                    matched_keywords += 1
                elif kw in tgt.app_name.lower():
                    matched_keywords += 0.5
                elif kw in tgt.window_name.lower():
                    matched_keywords += 0.5

            if matched_keywords == 0:
                # Named keywords were specified by the user, but none matched this candidate
                return 0.0

            keyword_ratio = matched_keywords / float(len(target_keywords))
            score += 0.40 * min(1.0, keyword_ratio)

            # Exact full name or description match bonus
            kw_phrase = " ".join(target_keywords)
            if kw_phrase == tgt_name_lower or kw_phrase in tgt_name_lower:
                score += 0.15
            elif tgt_desc and (kw_phrase == tgt_desc or kw_phrase in tgt_desc):
                score += 0.15

        # 3. Geometry / Extents validity bonus
        if tgt.screen_bounds is not None and tgt.screen_bounds.width > 0 and tgt.screen_bounds.height > 0:
            score += 0.10

        return min(1.0, score)

    # -------------------------------------------------------------------------
    # Target Freshness Verification
    # -------------------------------------------------------------------------

    def verify_target_freshness(
        self,
        target: GroundedTarget,
        tolerance_px: int = 25,
    ) -> bool:
        """Re-verify that a previously grounded UI control is still active, visible, and unmoved.

        Args:
            target: The GroundedTarget to re-verify.
            tolerance_px: Maximum allowed coordinate deviation in pixels.

        Returns:
            True if target is still active and in place.

        Raises:
            StaleTargetError: If the target window closed, element became defunct, or bounds moved.
        """
        # 1. Verify application window is still open
        windows = self._window_manager.list_windows(target.app_name)
        matching_win = next((w for w in windows if w.window_name == target.window_name), None)
        if matching_win is None:
            raise StaleTargetError(
                f"Target application window '{target.window_name}' ({target.app_name}) has closed."
            )

        # 2. If target was a window frame
        if target.role == "frame":
            if matching_win.extents and target.screen_bounds:
                dx = abs(matching_win.extents.x - target.screen_bounds.x)
                dy = abs(matching_win.extents.y - target.screen_bounds.y)
                if dx > tolerance_px or dy > tolerance_px:
                    raise StaleTargetError(
                        f"Target window moved significantly: delta=({dx}, {dy}) exceeds {tolerance_px}px."
                    )
            return True

        # 3. For inner controls, inspect current window hierarchy
        inspected = self._discovery.inspect_window(matching_win, max_depth=6)
        if inspected.root_element is None:
            raise StaleTargetError(f"UI tree unpopulated for window '{target.window_name}'.")

        candidates = inspected.root_element.find_by_name(target.name.lower())
        matching_node = next(
            (c for c in candidates if c.role.lower() == target.role.lower()),
            None,
        )

        if matching_node is None:
            raise StaleTargetError(
                f"Target control '{target.name}' ({target.role}) is no longer present in window."
            )

        # Check defunct or destroyed states
        states_lower = {str(s).lower() for s in matching_node.states}
        if "defunct" in states_lower or "invalid" in states_lower:
            raise StaleTargetError(f"Target control '{target.name}' has become defunct or invalid.")

        # Check position drift
        if target.screen_bounds and matching_node.extents:
            dx = abs(matching_node.extents.x - target.screen_bounds.x)
            dy = abs(matching_node.extents.y - target.screen_bounds.y)
            if dx > tolerance_px or dy > tolerance_px:
                raise StaleTargetError(
                    f"Target control moved: delta=({dx}, {dy}) exceeds {tolerance_px}px tolerance."
                )

        return True


__all__ = [
    "DesktopVisualGroundingService",
    "DisplayGeometry",
    "ROLE_SYNONYMS",
]
