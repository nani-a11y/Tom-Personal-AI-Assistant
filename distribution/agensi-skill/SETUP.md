# Setup Guide — Local Tom MCP Server

This guide configures a **local** MCP-compatible client to launch Tom's local STDIO MCP server (`tom-personal-ai-assistant`).

> **Local clients only:** A STDIO MCP configuration launches Tom as a local child process on your machine. Remote or cloud-hosted AI agents cannot automatically access your local STDIO or `localhost` endpoints. Do **not** bridge the STDIO server onto a network socket.

## 1. Prerequisites

Ensure the following are already installed in your local Tom environment:

1. **Tom Personal AI Assistant** (repository checkout with virtual environment, Python `>=3.10,<3.14`).
2. **Optional `mcp` extra (`mcp>=1.12,<3`):**
   ```bash
   uv sync --extra mcp
   ```
   *(If `mcp` is missing, the server prints an error to `stderr` and exits with code `1`.)*
3. **Rust security scanners (`openjarvis_rust`):**
   Tom's MCP server enables `BoundaryGuard(mode="redact", require_scanners=True)` and fails closed at startup if the compiled Rust scanners are absent.
   ```bash
   uv run maturin develop --manifest-path rust/crates/openjarvis-python/Cargo.toml
   ```
4. **Local Ollama (required only for `tom_ask`):**
   Start Ollama on a loopback address (`http://127.0.0.1:11434`) and pull your configured local model (default fallback: `qwen2.5:3b`). `tom_status` and `tom_search_memory` continue to work while Ollama is offline.

## 2. Verified Server Commands

Either command starts the STDIO MCP server cleanly with all diagnostic logs directed to `stderr` (keeping `stdout` pure JSON-RPC 2.0):

- **Recommended (Python module inside Tom's venv):**
  ```text
  <path-to-tom-venv>/bin/python -m openjarvis.cli mcp serve
  ```
- **Console script (inside Tom's venv):**
  ```text
  <path-to-tom-venv>/bin/jarvis mcp serve
  ```

Replace `<path-to-tom-venv>` with the path to your local Tom virtual environment. Do not rely on bare `jarvis` unless Tom's virtualenv `bin/` directory is already on your client's `PATH`.

> **Platform scope:** The templates in `mcp-config/` use POSIX paths (`<path-to-tom-venv>/bin/python`, `<path-to-tom-venv>/bin/jarvis`), which are the verified paths on Linux/macOS. On Windows (not live-tested in this environment), adjust the executable path to `<path-to-tom-venv>\\Scripts\\python.exe` or `<path-to-tom-venv>\\Scripts\\jarvis.exe` inside JSON.

## 3. Client Configuration Templates

All templates in `mcp-config/` use the standard `mcpServers` STDIO JSON format and contain **no** credentials, user-specific paths, or network URLs.

- **`mcp-config/generic-stdio.json`** — Generic STDIO MCP client configuration using `<path-to-tom-venv>/bin/python -m openjarvis.cli mcp serve`.
- **`mcp-config/claude-desktop.json`** — Claude Desktop `mcpServers` STDIO configuration using `<path-to-tom-venv>/bin/jarvis mcp serve`.
- **`mcp-config/cursor.json`** — Cursor `mcpServers` STDIO configuration using `<path-to-tom-venv>/bin/jarvis mcp serve`.

Optional environment variable (only needed if overriding default loopback host):

- `OLLAMA_HOST`: Must be a loopback `http://` or `https://` URL (e.g., `http://127.0.0.1:11434`). Non-loopback hosts are rejected by `tom_ask` with `CLOUD_FALLBACK_REJECTED`. Note that if `[engine.ollama].host` is explicitly set in `config.toml`, it takes precedence over `OLLAMA_HOST`.
- `OPENJARVIS_NO_UPDATE_CHECK`: Set to `"1"` in the templates as an extra safeguard (the `mcp` CLI subcommand also skips update checks automatically).

## 4. Verification Checklist

1. **Check CLI registration and help:**
   ```bash
   <path-to-tom-venv>/bin/jarvis mcp serve --help
   ```
   Confirm exit code `0` and usage output for `serve`.
2. **Verify MCP handshake & tool discovery:**
   Connect your configured local MCP client and list tools. Confirm:
   - Server name is `tom-personal-ai-assistant`.
   - **Exactly three** tools are listed: `tom_status`, `tom_search_memory`, and `tom_ask`.
   - No internal Tom tools (shell, file, write, channel, schedule, or admin) appear.
3. **Test `tom_status`:**
   Invoke `tom_status` with `{}` (or `{"include_doctor": true}`). Confirm it succeeds whether Ollama is online (`"status": "ok"`) or offline (`"status": "degraded"`).
4. **Verify clean shutdown:**
   Closing the MCP client (EOF on `stdin`) shuts down the server cleanly without hanging.

## 5. Troubleshooting

| Symptom | Likely Cause & Fix |
| :--- | :--- |
| `Error: the 'mcp' Python SDK is required.` (stderr, exit 1) | Install the optional MCP extra in Tom's venv with `uv sync --extra mcp`. |
| `Error starting Tom MCP server: ... require_scanners=True ...` (stderr, exit 1) | Build the Rust extension (`openjarvis_rust`) in Tom's venv so fail-closed `BoundaryGuard` scanners are available. |
| `tom_ask` returns `MODEL_OFFLINE` | Local Ollama is stopped or unreachable. Start Ollama locally; `tom_status` and `tom_search_memory` still work offline. |
| `tom_ask` returns `CLOUD_FALLBACK_REJECTED` | Tom's configured engine/provider is a cloud provider or `OLLAMA_HOST` is non-loopback. Switch to a local loopback Ollama host. |
| `tom_status` hits `TIMEOUT` (5.0s) on first cold run | Retry once; the initial call performs lazy Python imports on cold disk cache. |
| Client fails to spawn `jarvis` | Use the full `<path-to-tom-venv>/bin/python` (with `-m openjarvis.cli mcp serve`) or `<path-to-tom-venv>/bin/jarvis` placeholder replacement. |
| Malformed JSON-RPC / banner errors on stdout | Confirm your client connects directly to `mcp serve` without wrapper scripts printing to `stdout`. |
