# Smart Environment, Personal Navigation & Predictive Assistance (Phase 11)

## Overview

Phase 11 delivers a local-first, privacy-preserving foundation across three domains without introducing heavyweight ML dependencies, mandatory cloud APIs, or autonomous physical actuation:

1. **Smart Environment** — Reuses `openjarvis.environment` (`EnvironmentService`, `HomeAssistantProvider`, `EnvironmentAuthorizationGate`, `DeviceRegistry`) and adds the lazy-loaded `jarvis environment` CLI.
2. **Personal Navigation** — Reuses `openjarvis.navigation` (`NavigationService`, `OfflineNavigationProvider`, `LocationAuthorizationGate`, `redact_coordinates`) and adds the lazy-loaded `jarvis navigation` CLI.
3. **Predictive Assistance** — Adds `openjarvis.proactive` (`PredictiveAssistanceService`, `ProactiveConfig`, `Suggestion`) and the lazy-loaded `jarvis proactive` CLI using deterministic, explainable stdlib rules over explicitly authorized local task/memory data.

## Smart Environment (`jarvis environment`)

- **Local-only endpoint validation:** `validate_home_assistant_endpoint()` rejects public/cloud endpoints by default; only loopback and private local network hosts (`.local`, `.lan`, `192.168.x.x`, `10.x.x.x`, `172.16-31.x.x`, `localhost`) are accepted.
- **Read/write separation:** `status`, `devices`, and `inspect` are strictly read-only.
- **Strict authorization:** `action` requires an interactive TTY confirmation (`PermissionManager.create_cli_confirmation_callback()`) bound to a single-use `HumanInteractiveToken` via `EnvironmentAuthorizationGate`. Non-interactive execution fails closed.
- **Safety restrictions:** No door unlocking, alarm disabling, access-control bypass, hazardous appliance operation, arbitrary HTTP calls, or unrestricted MQTT publishing.
- **Credentials:** Tokens are supplied via environment/credential configuration—never stored in source, logs, CLI output, or test fixtures.

## Personal Navigation (`jarvis navigation`)

- **Offline-first & fail-closed:** `OfflineNavigationProvider` reports `is_mock=False` and fails closed with `RoutingNotAvailableError` when no local map dataset (`OPENJARVIS_MAP_DATASET_PATH`) or local routing daemon (`OPENJARVIS_ROUTING_URL`) is installed. It never downloads map data automatically or calls cloud APIs.
- **Coordinate validation:** Validates `latitude ∈ [-90, 90]` and `longitude ∈ [-180, 180]`.
- **Location privacy:** Reuses `LocationAuthorizationGate` and `redact_coordinates()`. No continuous background tracking or location history logging.
- **Limitations:** Full offline road-network routing (e.g., OSRM/Valhalla) requires the user to supply and run a local dataset/daemon.

## Predictive Assistance (`jarvis proactive`)

- **Deterministic & explainable:** Detects upcoming deadlines, overdue/neglected tasks, same-day scheduling clusters (conflicts), recurring title patterns (`predicted_pattern`), and optional opt-in memory context notes.
- **Observed vs predicted:** Every `Suggestion` explicitly labels `fact_vs_prediction` (`observed_fact` vs `predicted_pattern`), `confidence` (`high`, `medium`, `low`), and `evidence`.
- **Privacy & opt-out:** `enable_memory_source` defaults to `False` (opt-in only). Sensitive items (passwords, tokens, API keys, credentials) are excluded. Outputs pass through fail-closed `BoundaryGuard(mode="redact", require_scanners=True)`, `CredentialStripper`, path masking (`~/`), and `<untrusted_content>` framing.
- **Quiet hours & deduplication:** Respects user-configured quiet hours and suppresses duplicate suggestions using stable SHA-256 fingerprints (`psug_<12hex>`).
- **Zero autonomous execution:** `requires_user_action` is always `True`; `autonomous_execution_enabled` is always `False`.

## CLI Usage

```bash
jarvis environment status [--json]
jarvis environment devices [--json]
jarvis environment inspect <device_id> [--json]
jarvis environment action <device_id> <action_name>

jarvis navigation status [--json]
jarvis navigation route <lat,lon> <lat,lon> [--mode driving|walking|cycling] [--json]

jarvis proactive status [--json]
jarvis proactive suggestions [--json]
```

## Dependencies & Scope Isolation

- **Zero new dependencies added** (`pyproject.toml` and `uv.lock` untouched).
- **MCP contract unchanged:** `src/openjarvis/mcp/` retains the exact 9-tool contract.
- **Agensi v1.0 unchanged:** `distribution/agensi-skill/` and `dist/tom-personal-ai-assistant-skill.zip` remain untouched.
