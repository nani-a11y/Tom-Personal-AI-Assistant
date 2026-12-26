"""CLI entrypoint for the standalone local Tom STDIO MCP server."""

from __future__ import annotations

import sys

import click


@click.group(help="Local Model Context Protocol (MCP) server for Tom.")
def mcp() -> None:
    """Manage Tom's local MCP integration."""


@mcp.command("serve", help="Run the local STDIO Tom MCP server.")
def serve() -> None:
    """Start the standalone local STDIO MCP server.

    Diagnostics are written strictly to stderr so stdout carries only
    JSON-RPC 2.0 MCP protocol messages.
    """
    try:
        import mcp as _mcp_sdk  # noqa: F401
    except ImportError:
        click.echo(
            "Error: the 'mcp' Python SDK is required. "
            "Install with: uv sync --extra mcp",
            err=True,
        )
        sys.exit(1)

    try:
        from openjarvis.mcp.tom_server import run_tom_mcp_stdio

        run_tom_mcp_stdio()
    except KeyboardInterrupt:
        return
    except Exception as exc:
        click.echo(f"Error starting Tom MCP server: {exc}", err=True)
        sys.exit(1)
