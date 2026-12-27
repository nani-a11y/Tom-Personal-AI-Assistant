# Safe Computer Control & Desktop Automation (Phase 10)

## Overview

Phase 10 unifies Tom's existing desktop security, accessibility, visual grounding, and input synthesis modules behind a single permission-gated, rate-limited, cancellable facade (`DesktopControlService`) and a lazy-loaded `jarvis desktop` CLI group.

No remote desktop, network control, cloud fallback, hidden recording, keylogging, clipboard scraping, or arbitrary shell-command workarounds are used.

## Architecture & Reuse

| Layer | Module | Responsibility |
| :--- | :--- | :--- |
| Unified facade | `openjarvis.desktop.control_service` (`DesktopControlService`) | Rate limiting, sensitive-target blocking, redacted action previews, `CancellationToken` checks, sequence abort, session cleanup, untrusted window framing |
| Authorization gate | `openjarvis.desktop.permissions` (`DesktopAuthorizationGate`) | Cryptographic single-use `HumanInteractiveToken`, parameter fingerprint binding, replay protection, boolean confirmation rejection (`confirm=True` forbidden) |
| Input controller | `openjarvis.desktop.input_controller` (`DesktopActionController`) | Bounded coordinates, sensitive-field protection, serialized dispatch to `AtspiInputBackend`, `PortalRemoteDesktopBackend`, or `MockInputBackend` (no silent fallback) |
| Window inspection | `openjarvis.desktop.window_manager` (`DesktopWindowManager`) | Read-only AT-SPI2 window discovery and honest Wayland restriction reporting |
| Visual grounding (sibling) | `openjarvis.desktop.visual_grounding` (`DesktopVisualGroundingService`) | Existing display geometry scaling and target freshness verification |
| Portal backend (sibling) | `openjarvis.desktop.portal_backend` (`PortalRemoteDesktopBackend`) | Existing XDG RemoteDesktop portal D-Bus backend |
| CLI surface | `openjarvis.cli.desktop_cmd` (`jarvis desktop`) | Lazy-registered CLI (`status`, `windows`, `click`, `type`, `switch-window`) with zero eager `numpy`/desktop imports |

## Security Model & Threat Controls

- **Deny by default:** Every state-changing GUI action (`click`, `type`, `switch-window`) requires a valid, unconsumed, parameter-bound `HumanInteractiveToken` minted via interactive confirmation.
- **No bypasses:** Non-interactive shells, forged booleans (`confirm=True`), generic `--yes` flags, and environment variables cannot authorize actions.
- **Sensitive target blocking:** Automated interaction with terminals, password managers, auth dialogs, payment windows, and system settings is rejected (`DesktopSensitiveTargetError`) using both `DEFAULT_SENSITIVE_DESKTOP_APPS` and `_SENSITIVE_TARGET_RE`.
- **Untrusted desktop content:** Window titles are sanitized via fail-closed `BoundaryGuard(mode="redact", require_scanners=True)`, `CredentialStripper`, path masking (`~/`), and wrapped in `<untrusted_content source="tom_desktop_window" type="window_title">`. On-screen text can never authorize actions.
- **Redacted previews & logs:** `preview_action()` exposes only character count (`char_count`) for typed text—never raw keystrokes or secrets.
- **Bounded operations:** Conservative token-bucket rate limit (`20` ops/min, burst `5`), `MAX_TYPE_TEXT_CHARS = 500`, `MAX_CLICK_BUTTON = 3`, serialized locking.
- **Immediate cancellation:** `CancellationToken` is checked before rate limiting, before authorization, before dispatch, and between actions in `run_sequence()`.
- **MCP & Agensi isolation:** Zero MCP tools were added; the 9-tool MCP contract and submitted Agensi v1.0 skill package remain unchanged.

## Supported Platforms & Honest Limitations

| Platform / Session | Discovery (`windows`) | Input (`click`, `type`) | Window Switching | Notes |
| :--- | :---: | :---: | :---: | :--- |
| Linux / GNOME Wayland | Read-only (AT-SPI2) | Portal-only / restricted | **Unsupported** | Compositor blocks arbitrary window switching/move/resize/close; no `wmctrl`/`xdotool` shell workaround used |
| Linux / X11 | Read-only (AT-SPI2) | Backend-dependent | **Unsupported** in facade | Only mocked backend supports `switch_window` in Phase 10 foundation |
| Headless / No display | Empty / unavailable | Denied | Unsupported | Fails closed cleanly |
| macOS / Windows | Not verified in Phase 10 | Not verified in Phase 10 | Unsupported | Deferred; reported honestly by `jarvis desktop status` |

## CLI Usage

```bash
jarvis desktop status [--json]
jarvis desktop windows [--app NAME] [--json]
jarvis desktop click <target> <x> <y> [--button 1] [--double]
jarvis desktop type <target> <text>
jarvis desktop switch-window <title> [--app NAME]
```

All mutating commands require an interactive TTY confirmation prompt and fail closed when run non-interactively.
