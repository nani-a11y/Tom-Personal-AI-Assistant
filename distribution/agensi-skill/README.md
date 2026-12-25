# Tom Personal AI Assistant — Agent Skill Package

A standalone, non-executable Agent Skill package that documents how compatible **local** MCP clients connect to **Tom Personal AI Assistant** over its local STDIO Model Context Protocol (MCP) server.

## Architectural Independence

```text
Local MCP Client (Claude Desktop, Cursor, or any STDIO MCP client)
    -> Local STDIO transport
    -> Tom MCP Server (`tom-personal-ai-assistant`)
    -> Security boundary (`mcp` principal, BoundaryGuard, CredentialStripper)
    -> Approved Tom capabilities (`tom_status`, `tom_search_memory`, `tom_ask`)
```

- **Tom** runs independently on your machine.
- **The Tom MCP Server** runs independently over local STDIO with no network listener.
- **This skill package** is pure documentation and static JSON configuration templates (no executable code, no runtime SDKs).
- **No hosted service:** This package does not install, start, or host Tom, and it does not grant remote or cloud-hosted agents access to your local machine.

## Prerequisites

1. A local installation of Tom Personal AI Assistant (Python `>=3.10,<3.14`).
2. The optional MCP SDK extra (`mcp>=1.12,<3`), installed locally in Tom's environment.
3. Compiled Rust security scanners (`openjarvis_rust`) for fail-closed output redaction.
4. A local MCP-compatible client that supports STDIO servers.
5. Local loopback Ollama (e.g., `http://127.0.0.1:11434`) for `tom_ask` (`tom_status` and `tom_search_memory` work offline).

## Included Files

| File | Purpose |
| :--- | :--- |
| `SKILL.md` | Skill entrypoint (YAML frontmatter + invocation rules for AI agents) |
| `SETUP.md` | Local setup, client configuration, verification, and troubleshooting |
| `SECURITY.md` | Isolated `mcp` principal policy, redaction pipeline, and trust boundaries |
| `mcp-config/generic-stdio.json` | Generic STDIO MCP template using Tom's venv Python module |
| `mcp-config/claude-desktop.json` | Standard `mcpServers` STDIO template for Claude Desktop |
| `mcp-config/cursor.json` | Standard `mcpServers` STDIO template for Cursor |

## License

Dual-licensed under `MIT AND Apache-2.0` to match the repository's licensing arrangement (MIT for Tom additions, Apache-2.0 for upstream OpenJarvis foundations).
