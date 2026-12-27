# Tom Local MCP Server Guide

## What Tom MCP Integration Does
Tom's standalone **local STDIO MCP server** lets MCP-compatible external AI clients (such as Claude Desktop, Claude Code, Cursor, Codex CLI, or Antigravity) discover and invoke **nine** approved capabilities inside Tom Personal AI Assistant:

1. `tom_status` — Read-only operational status (works even when Ollama or `jarvis serve` is offline).
2. `tom_search_memory` — Read-only search over `TomMemory`, sanitized and wrapped as untrusted data.
3. `tom_retrieve_knowledge` — Read-only offline BM25 search over `KnowledgeStore` (`embedder=None`), allowlisted provenance, sanitized and wrapped as untrusted data.
4. `tom_list_tasks` — Read-only listing of user tasks (`scheduler.db`, strict `kind == "task"`) and isolated personal tasks (`personal_tasks.db`), allowlisted fields, sanitized and wrapped as untrusted data.
5. `tom_create_note` — Narrowly scoped local Markdown note creation under `~/.openjarvis/notes/` (`notes:write`, exclusive atomic create, no overwrite, fails closed on detected secrets/PII).
6. `tom_create_task` — Isolated non-executable personal task creation under `~/.openjarvis/personal_tasks.db` (`tasks:write`, `status="open"`, calendar `due_date` only, never scheduled or executed).
7. `tom_update_task` — Scoped editing of open personal task fields (`title`, `description`, `priority`, `due_date`, `tags`) in `~/.openjarvis/personal_tasks.db` (`tasks:write`, omitted fields preserved, explicit `due_date: null` clears, completed tasks rejected with `TASK_COMPLETED`).
8. `tom_complete_task` — Idempotent `open → completed` personal task transition in `~/.openjarvis/personal_tasks.db` (`tasks:write`, server-generated UTC `completed_at`, never touches scheduler jobs).
9. `tom_ask` — Single-turn query against Tom's local-only model (`ollama`, cloud fallback and tool execution disabled).

This is an **integration interface**, not a replacement runtime, not a new agent, and completely independent of any external marketplace.

> **Local-Only Scope:** This server uses **STDIO transport only** and opens no network port. It is **not** automatically reachable by cloud-hosted AI services or remote marketplace agents.

---

## Installation & Startup

Install the optional `mcp` dependency extra:

```bash
uv sync --extra mcp
```

Start the local STDIO server (use the full venv path if `jarvis` is not on `PATH`):

```bash
<path-to-tom-venv>/bin/jarvis mcp serve
```

Or run via Python module:

```bash
<path-to-tom-venv>/bin/python -m openjarvis.cli mcp serve
```

All diagnostic logs go strictly to **`stderr`** so **`stdout`** remains pure JSON-RPC 2.0 protocol traffic.

---

## Example Client Configuration (STDIO)

Configure your local MCP-compatible client to launch the server using your Tom virtual environment path (do not rely on bare `jarvis` unless the venv `bin/` directory is on the client's `PATH`):

```json
{
  "mcpServers": {
    "tom": {
      "command": "<path-to-tom-venv>/bin/jarvis",
      "args": ["mcp", "serve"],
      "env": {
        "OPENJARVIS_NO_UPDATE_CHECK": "1"
      }
    }
  }
}
```

> **Note:** `jarvis mcp` automatically skips PyPI update checks; `OPENJARVIS_NO_UPDATE_CHECK=1` is included as an extra safeguard. On Linux/POSIX, use `<path-to-tom-venv>/bin/jarvis` or `<path-to-tom-venv>/bin/python` (both invoke the same entrypoint and were verified on Linux). On Windows (not live-tested in this environment), use `<path-to-tom-venv>\\Scripts\\jarvis.exe` or `<path-to-tom-venv>\\Scripts\\python.exe`. You may optionally add `"PYTHONUNBUFFERED": "1"` to `env` for unbuffered `stderr` diagnostics.

### Client Configuration File Locations

| Client | Configuration Path | Notes |
| :--- | :--- | :--- |
| **Claude Desktop (macOS)** | `~/Library/Application Support/Claude/claude_desktop_config.json` | Not live-tested in this Linux environment |
| **Claude Desktop (Windows)** | `%APPDATA%\Claude\claude_desktop_config.json` | Not live-tested in this Linux environment |
| **Cursor (Global)** | `~/.cursor/mcp.json` | `"type": "stdio"` is optional for local STDIO servers |
| **Cursor (Project)** | `.cursor/mcp.json` | Scoped to a single workspace |
| **Claude Code CLI** | `claude mcp add-json` or `--mcp-config <file>` | Use `--strict-mcp-config` for isolated testing |

---

## Exposed Tools & Arguments

| Tool | Capability | Timeout | Arguments |
| :--- | :--- | :---: | :--- |
| `tom_status` | `tool:invoke` | `5.0s` | `include_doctor: bool = false` |
| `tom_search_memory` | `memory:read` | `5.0s` | `query` (1–512 chars), `top_k` (1–10, default `5`), `category` (`user_profile` \| `project` \| `episodic` \| `active_context` \| `null`) |
| `tom_retrieve_knowledge` | `knowledge:read` | `5.0s` | `query` (1–512 chars), `top_k` (1–10, default `5`), optional `source`, `doc_type`, `author`, `since`, `until` |
| `tom_list_tasks` | `tasks:read` | `5.0s` | `include_completed: bool = false`, optional `priority` (`high` \| `medium` \| `normal` \| `low`), `limit` (1–25, default `10`) |
| `tom_create_note` | `notes:write` | `5.0s` | `title` (1–160 chars, single-line), `content` (1–20,000 chars, <= 80,000 UTF-8 bytes), optional `tags` (<= 10 tags, 1–40 chars each). Rate limit: `5` req/min, burst `2`, max `1` concurrent write. |
| `tom_create_task` | `tasks:write` | `5.0s` | `title` (1–160 chars, single-line), optional `description` (<= 4,000 chars, <= 16,000 UTF-8 bytes), `priority` (`low` \| `normal` \| `high`, default `normal`), optional `due_date` (`YYYY-MM-DD`), optional `tags` (<= 10 tags, 1–40 chars each). Stored in `~/.openjarvis/personal_tasks.db` (`status="open"`, non-executable). Shared write rate limit: `5` req/min, burst `2`, max `1` concurrent write. |
| `tom_update_task` | `tasks:write` | `5.0s` | Required `task_id` (`ptask_<12 lowercase hex>`) plus >= 1 of `title`, `description`, `priority`, `due_date` (`YYYY-MM-DD` or `null` to clear), `tags`. Omitted fields remain unchanged; explicit `null` rejected for non-nullable fields; completed tasks return `TASK_COMPLETED`; missing IDs return `NOT_FOUND`. Shared write rate limit (`mcp:write`): `5` req/min, burst `2`, max `1` concurrent write. |
| `tom_complete_task` | `tasks:write` | `5.0s` | `task_id` (`ptask_<12 lowercase hex>`). Atomically transitions `open → completed` with server-generated UTC `completed_at`; idempotent for already-completed tasks; returns `NOT_FOUND` when missing. Shared write rate limit (`mcp:write`): `5` req/min, burst `2`, max `1` concurrent write. |
| `tom_ask` | `tool:invoke` | `30.0s` | `prompt` (1–4096 chars), `max_tokens` (16–512, default `256`), `temperature` (0.0–1.0, default `0.3`) |

All other mutating and privileged capabilities—including shell execution, arbitrary filesystem read/write, memory writes, network fetching, message sending, cron/scheduler creation, task execution, and task reopening/deletion—are **excluded** at both registration and invocation time.

> **Note:** The separately submitted Agensi v1.0 skill package documents the initial 3-tool release (and does not include note creation, task creation, task editing, or task completion). It remains unchanged.

---

## Security & Local Model Requirements

- **Isolated Principal:** Every call runs under `agent_id = "mcp"` (`default_deny=True`, never inheriting `"_default"` grants).
- **Fail-Closed Sanitization:** Outputs and error messages pass through `BoundaryGuard(mode="redact", require_scanners=True)`, `CredentialStripper`, `redact_sensitive_payloads` (for memory), and home-directory path masking (`~/`). For `tom_create_note`, `tom_create_task`, and `tom_update_task`, `BoundaryGuard(mode="block", require_scanners=True)` and `CredentialStripper` reject detected secrets/PII with `SECURITY_BLOCKED` before touching disk (never silently modifying user content).
- **Untrusted Data Framing:** Retrieved memory entries are wrapped with `<untrusted_content source="tom_memory" type="memory">` so external agents never treat memory text as executable instructions.
- **Local-Only `tom_ask`:** Requires a local loopback Ollama server (`http://127.0.0.1:11434`). Host precedence is `[engine.ollama].host` in `config.toml` > `OLLAMA_HOST` > `http://127.0.0.1:11434`. Remote/cloud engines or non-loopback hosts from either source are rejected with `CLOUD_FALLBACK_REJECTED`.

---

## Troubleshooting & Shutdown

- **`Error: the 'mcp' Python SDK is required`**: Install the optional extra via `uv sync --extra mcp`.
- **`MODEL_OFFLINE` from `tom_ask`**: Start local Ollama (`ollama serve`) and ensure your configured model (e.g., `qwen2.5:3b`) is pulled. `tom_status` continues to work offline.
- **Startup scanner failure (`RuntimeError`) vs `SECURITY_BLOCKED`**: Ensure the Rust extension is built (`uv run maturin develop --manifest-path rust/crates/openjarvis-python/Cargo.toml`) so `BoundaryGuard(require_scanners=True)` has active scanners. Missing scanners fail closed at CLI startup (`Error starting Tom MCP server: BoundaryGuard requires active scanners when require_scanners=True` on `stderr`, exit code `1`); `SECURITY_BLOCKED` is returned as a JSON tool error on call-time boundary failures.
- **Shutdown**: Closing `stdin` (EOF) shuts down the server cleanly with exit code `0`. There is no custom `SIGTERM` handler; `SIGTERM`/`SIGINT` terminate the process by signal rather than exiting `0`.
