# Tom Local MCP Server Guide

## What Tom MCP Integration Does
Tom's standalone **local STDIO MCP server** lets MCP-compatible external AI clients (such as Claude Desktop, Claude Code, Cursor, Codex CLI, or Antigravity) discover and invoke **exactly three** approved capabilities inside Tom Personal AI Assistant:

1. `tom_status` — Read-only operational status (works even when Ollama or `jarvis serve` is offline).
2. `tom_search_memory` — Read-only search over `TomMemory`, sanitized and wrapped as untrusted data.
3. `tom_ask` — Single-turn query against Tom's local-only model (`ollama`, cloud fallback and tool execution disabled).

This is an **integration interface**, not a replacement runtime, not a new agent, and completely independent of any external marketplace.

> **Local-Only Scope:** This server uses **STDIO transport only** and opens no network port. It is **not** automatically reachable by cloud-hosted AI services or remote marketplace agents.

---

## Installation & Startup

Install the optional `mcp` dependency extra:

```bash
uv sync --extra mcp
```

Start the local STDIO server:

```bash
jarvis mcp serve
```

All diagnostic logs go strictly to **`stderr`** so **`stdout`** remains pure JSON-RPC 2.0 protocol traffic.

---

## Example Client Configuration (STDIO)

Configure your local MCP-compatible client to launch `jarvis mcp serve` (replace the path with your environment's `jarvis` executable):

```json
{
  "mcpServers": {
    "tom": {
      "command": "jarvis",
      "args": ["mcp", "serve"]
    }
  }
}
```

---

## Exposed Tools & Arguments

| Tool | Capability | Timeout | Arguments |
| :--- | :--- | :---: | :--- |
| `tom_status` | `tool:invoke` | `5.0s` | `include_doctor: bool = false` |
| `tom_search_memory` | `memory:read` | `5.0s` | `query` (1–512 chars), `top_k` (1–10, default `5`), `category` (`user_profile` \| `project` \| `episodic` \| `active_context` \| `null`) |
| `tom_ask` | `tool:invoke` | `30.0s` | `prompt` (1–4096 chars), `max_tokens` (16–512, default `256`), `temperature` (0.0–1.0, default `0.3`) |

All other capabilities—including shell execution, filesystem read/write, memory writes, network fetching, message sending, scheduling, `tom_retrieve_knowledge`, and `tom_create_note`—are **excluded** at both registration and invocation time.

---

## Security & Local Model Requirements

- **Isolated Principal:** Every call runs under `agent_id = "mcp"` (`default_deny=True`, never inheriting `"_default"` grants).
- **Fail-Closed Sanitization:** Outputs and error messages pass through `BoundaryGuard(mode="redact", require_scanners=True)`, `CredentialStripper`, `redact_sensitive_payloads` (for memory), and home-directory path masking (`~/`).
- **Untrusted Data Framing:** Retrieved memory entries are wrapped with `<untrusted_content source="tom_memory">` so external agents never treat memory text as executable instructions.
- **Local-Only `tom_ask`:** Requires a local loopback Ollama server (`http://127.0.0.1:11434`). Remote/cloud engines or non-loopback `OLLAMA_HOST` values are rejected with `CLOUD_FALLBACK_REJECTED`.

---

## Troubleshooting & Shutdown

- **`Error: the 'mcp' Python SDK is required`**: Install the optional extra via `uv sync --extra mcp`.
- **`MODEL_OFFLINE` from `tom_ask`**: Start local Ollama (`ollama serve`) and ensure your configured model (e.g., `qwen2.5:3b`) is pulled. `tom_status` continues to work offline.
- **Startup `RuntimeError` / `SECURITY_BLOCKED`**: Ensure the Rust extension is built (`uv run maturin develop --manifest-path rust/crates/openjarvis-python/Cargo.toml`) so `BoundaryGuard(require_scanners=True)` has active scanners. Missing scanners fail closed at server startup (stderr, exit 1) and return `SECURITY_BLOCKED` on tool-level boundary failures.
- **Shutdown**: Closing `stdin` (EOF) or sending `SIGTERM`/`SIGINT` shuts down the server cleanly with exit code `0`.
