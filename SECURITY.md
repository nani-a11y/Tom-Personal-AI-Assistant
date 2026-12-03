# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :--- |
| `main` (active development) | :white_check_mark: |
| Older pre-hardening snapshots | :x: |

---

## Reporting a Vulnerability

The Tom Personal AI Assistant maintainers take security issues seriously—especially around local command execution, server authentication, and tool authorization.

**Please do NOT file a public GitHub issue for security vulnerabilities.**

Instead, please report vulnerabilities privately through **GitHub Private Vulnerability Reporting** on the repository's Security tab.

### Please Include
1. A clear description of the vulnerability and attack vector.
2. Steps to reproduce or a minimal proof-of-concept (PoC).
3. Potential impact on local execution, server endpoints, or user data.
4. Any suggested remediation or patch.

---

## Security Architecture & Known Boundaries

Tom Personal AI Assistant implements defense-in-depth controls for local AI tool execution:

- **Non-Shell Execution (`shell=False`):** `CommandExecutor` and `shell_exec` tokenize commands into argument vectors (`shlex.split`) without invoking `/bin/sh -c`, preventing subshell chaining and shell injection.
- **Process-Group Isolation:** Subprocesses run in dedicated sessions (`start_new_session=True`) and are terminated/reaped at the process-group level on timeout.
- **Fail-Closed Confirmation Gates:** Sensitive tools (`requires_confirmation=True`) fail closed when no interactive human confirmation callback is available. Managed-agent SSE routes do not auto-approve sensitive actions.
- **Server Exposure Controls:** `AuthMiddleware` enforces API key authentication when configured; non-loopback binding should always be paired with `OPENJARVIS_API_KEY` and strict `CapabilityPolicy` rules.

No automated guardrail can guarantee 100% immunity against all adversarial prompt injections. Always run with least-privilege user accounts and explicit confirmation enabled for destructive tools.
