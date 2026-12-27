# Tom External Agent Integration — MCP Interface Specification (9-Tool Runtime Contract)

- **Status:** Phase 8.5 runtime STDIO server implemented (`jarvis mcp serve`, 9 tools); Agensi v1.0 remains on the original 3-tool contract
- **Target Principal:** `agent_id = "mcp"` (`default_deny=True`, isolated from `"_default"`)
- **Primary Transport:** Local STDIO (`jarvis mcp serve`)

---

## 1. Security & Governance Contract

1. **Isolated Principal (`"mcp"`):**
   - `CapabilityPolicy(default_deny=True)` with explicit isolation from `"_default"`.
   - **Granted:** `memory:read`, `knowledge:read`, `tasks:read`, `tasks:write`, `notes:write`, `tool:invoke`.
   - **Explicitly Denied:** `file:read`, `file:write`, `network:fetch`, `code:execute`, `memory:write`, `channel:send`, `schedule:create`, `system:admin`.
2. **Explicit Allowlist:** Phase 8.5 exposes nine tools via `TOOL_CAPABILITIES`: `tom_status`, `tom_search_memory`, `tom_retrieve_knowledge`, `tom_list_tasks`, `tom_create_note`, `tom_create_task`, `tom_update_task`, `tom_complete_task`, and `tom_ask`. Task execution, scheduling, reopening, and deletion remain unsupported.
   - *`tom_create_note` contract (`notes:write`, `5.0s` timeout, `5` req/min / burst `2`, `MAX_CONCURRENT_WRITES=1`):*
     - **Inputs (`extra="forbid"`, strict UTF-8):** `title` (`1..160` chars, single-line, no control chars), `content` (`1..20,000` chars, `<= 80,000` UTF-8 bytes, no prohibited control chars), optional `tags` (`0..10` strings, each `1..40` chars, deduplicated). No caller-controlled path, directory, or filename is accepted.
     - **Outputs:** Allowlisted metadata only: `success: true`, `note_id`, `title`, `relative_path` (relative to `~/.openjarvis/notes/`), `created_at` (ISO-8601 UTC), `tags`.
     - **Storage security:** Fixed root `~/.openjarvis/notes/` traversed via `dir_fd` + `O_NOFOLLOW` (symlinked base/parent/root rejected), exclusive atomic creation (`O_CREAT | O_EXCL`, never overwrites), restrictive modes (`0700` dir, `0600` file), `fsync` + cleanup on write failure, YAML-safe JSON-escaped frontmatter.
     - **Content security:** `CredentialStripper` + `BoundaryGuard(mode="block", require_scanners=True)` block detected secrets/PII or scanner failures with `SECURITY_BLOCKED` before touching disk (user content is never silently modified).
   - *`tom_create_task` contract (`tasks:write`, `5.0s` timeout, shared write limiter `5` req/min / burst `2`, `MAX_CONCURRENT_WRITES=1`):*
     - **Inputs (`extra="forbid"`, strict UTF-8):** `title` (`1..160` chars, single-line, no control chars), optional `description` (`0..4,000` chars, `<= 16,000` UTF-8 bytes), `priority` (`low` | `normal` | `high`, default `normal`), optional `due_date` (`YYYY-MM-DD` calendar date only — never an execution timestamp), optional `tags` (`0..10` strings, `1..40` chars each, deduplicated). No shell commands, cron schedules, tool names, paths, or status fields accepted.
     - **Outputs:** Allowlisted metadata only: `success: true`, `task_id` (`ptask_<12hex>`), `title`, `priority`, `due_date`, `tags`, `status: "open"`, `created_at` (ISO-8601 UTC).
     - **Storage isolation:** Stored in a dedicated SQLite database `~/.openjarvis/personal_tasks.db` (`0600` file, `0700` dir, symlinks rejected, parameterized transactional SQL with rollback on error). Completely separate from `scheduler.db`; `TaskScheduler` and `TomTaskExecutor` never poll, claim, or execute personal tasks.
     - **Discovery & read-only behavior:** Visible via `tom_list_tasks` (read-only `mode=ro` + `PRAGMA query_only=ON`, returns empty when DB is absent with zero filesystem side effects).
     - **Content security:** `CredentialStripper` + `BoundaryGuard(mode="block", require_scanners=True)` scan `title`, `description`, and every `tag` before touching disk (never silently modified).
   - *`tom_update_task` contract (`tasks:write`, `5.0s` timeout, shared write limiter `5` req/min / burst `2`, `MAX_CONCURRENT_WRITES=1`):*
     - **Inputs (`extra="forbid"`, strict UTF-8):** Required `task_id` (`^ptask_[0-9a-f]{12}$`) plus one or more of `title` (`1..160` chars, single-line), `description` (`0..4,000` chars, `<= 16,000` UTF-8 bytes), `priority` (`low` | `normal` | `high`), `due_date` (`YYYY-MM-DD` or explicit `null` to clear), `tags` (`0..10` strings, `1..40` chars each, deduplicated). Empty updates are rejected (`VALIDATION_ERROR`).
     - **Omission vs `null` semantics:** Omitted fields are preserved unchanged. Explicit `due_date: null` clears `due_date`. Explicit `null` for `title`, `description`, `priority`, or `tags` is rejected (`VALIDATION_ERROR`).
     - **Outputs:** Allowlisted metadata only: `success: true`, `task_id`, `title`, `description`, `priority`, `due_date`, `tags`, `status: "open"`, `created_at`.
     - **Lifecycle & isolation:** Atomic `BEGIN IMMEDIATE` transaction updates only `open` tasks; `id`, `status`, `source`, `created_at`, and `completed_at` are immutable. Editing a completed task fails with `TASK_COMPLETED`. Missing task IDs return sanitized `NOT_FOUND` without creating an empty DB. Completely isolated from `scheduler.db`, `TaskScheduler`, `TomTaskExecutor`, and reminders.
     - **Content security:** `CredentialStripper` + `BoundaryGuard(mode="block", require_scanners=True)` scan every supplied `title`, `description`, and `tag` before touching disk (never silently modified).
   - *`tom_complete_task` contract (`tasks:write`, `5.0s` timeout, shared write limiter `5` req/min / burst `2`, `MAX_CONCURRENT_WRITES=1`):*
     - **Inputs (`extra="forbid"`, strict string):** `task_id` matching exact `^ptask_[0-9a-f]{12}$`. No database path, status, timestamp, or extra properties accepted.
     - **Outputs:** Allowlisted metadata only: `success: true`, `task_id`, `status: "completed"`, `completed_at` (server-generated ISO-8601 UTC), `already_completed: bool`.
     - **State transition & idempotency:** Permits only `open → completed` inside an atomic `BEGIN IMMEDIATE` transaction. Missing task returns sanitized `NOT_FOUND` (without creating an empty DB if the file is absent). Already-completed task returns `already_completed: true` with its original `completed_at` unchanged.
     - **Schema migration:** Legacy v1 databases (`CHECK (status = 'open')`, no `completed_at`) migrate atomically and idempotently in write mode only (`BEGIN IMMEDIATE`, row-count verification, rollback on error, all existing records/IDs/constraints/indexes preserved). Read-only mode never migrates or creates files.
     - **Isolation:** Operates strictly on `~/.openjarvis/personal_tasks.db`; completely separate from `scheduler.db`, `TaskScheduler`, `TomTaskExecutor`, and reminders.
   - *Distribution note:* The separately submitted Agensi v1.0 skill package documents the initial 3-tool release and remains unchanged.
3. **Output & Error Boundary:** All responses and error messages pass through fail-closed `BoundaryGuard` (`mode="redact"` or `"block"`, `require_scanners=True`) and `CredentialStripper`. No raw tracebacks or sensitive local home paths are returned.

---

## 2. Standard Error Codes

| Error Code | JSON-RPC / Tool Layer | Meaning |
| :--- | :--- | :--- |
| `-32602` (`INVALID_PARAMS`) | Protocol / Validation | Invalid argument type, out-of-bounds parameter, or disallowed category |
| `-32603` (`INTERNAL_ERROR`) | Protocol | Unexpected internal failure (sanitized message only) |
| `VALIDATION_ERROR` | Tool Result (`isError: true`) | Empty query, oversized prompt (`> 4096` chars), or invalid `top_k` / `max_tokens` |
| `PERMISSION_DENIED` | Tool Result (`isError: true`) | Principal `"mcp"` lacks required capability |
| `RATE_LIMITED` | Tool Result (`isError: true`) | Token bucket limit exceeded for `"mcp"` |
| `NOT_FOUND` | Tool Result (`isError: true`) | Target personal task ID does not exist (sanitized; never exposes DB path or SQL) |
| `TASK_COMPLETED` | Tool Result (`isError: true`) | Attempted to edit an already-completed personal task (sanitized; immutable after completion) |
| `MODEL_OFFLINE` | Tool Result (`isError: true`) | Local Ollama/inference engine unreachable |
| `CLOUD_FALLBACK_REJECTED` | Tool Result (`isError: true`) | Engine resolved to a cloud provider (`is_cloud=True`) or a non-loopback Ollama host (`[engine.ollama].host` > `OLLAMA_HOST`), rejected by local-only policy |
| `TIMEOUT` | Tool Result (`isError: true`) | Operation exceeded capability timeout budget |
| `SECURITY_BLOCKED` | Tool Result (`isError: true`) | Output/input blocked by `BoundaryGuard` during a tool call (missing scanners at server startup fail closed on `stderr` with exit code `1`) |

---

## 3. Capability Specifications

### 3.1 `tom_status`
- **Purpose:** Read-only operational status of Tom voice/desktop services, API server state, and optional local diagnostics. Must succeed even when Ollama or `jarvis serve` is stopped.
- **Required Capability:** `tool:invoke` (read-only)
- **Timeout:** `5.0s`
- **Sensitivity:** Low (local home directory paths masked as `~/` or omitted; no secrets/tokens).

**Input JSON Schema:**
```json
{
  "type": "object",
  "properties": {
    "include_doctor": {
      "type": "boolean",
      "default": false,
      "description": "Include lightweight configuration and engine availability checks."
    }
  },
  "additionalProperties": false
}
```

**Output JSON Schema:**
```json
{
  "type": "object",
  "required": ["status", "voice_daemon", "api_server", "inference"],
  "properties": {
    "status": { "type": "string", "enum": ["ok", "degraded"] },
    "voice_daemon": {
      "type": "object",
      "required": ["running"],
      "properties": {
        "running": { "type": "boolean" },
        "systemd_active": { "type": ["boolean", "null"] },
        "desktop_installed": { "type": "boolean" }
      }
    },
    "api_server": {
      "type": "object",
      "required": ["running"],
      "properties": {
        "running": { "type": "boolean" },
        "healthy": { "type": ["boolean", "null"] },
        "bound_loopback": { "type": ["boolean", "null"] }
      }
    },
    "inference": {
      "type": "object",
      "required": ["local_available"],
      "properties": {
        "local_available": { "type": "boolean" },
        "engine": { "type": ["string", "null"] },
        "detail": { "type": ["string", "null"] }
      }
    },
    "doctor": {
      "type": ["array", "null"],
      "description": "Present when include_doctor is true.",
      "items": {
        "type": "object",
        "required": ["name", "status", "message"],
        "properties": {
          "name": { "type": "string" },
          "status": { "type": "string" },
          "message": { "type": "string" }
        }
      }
    }
  }
}
- **Contract:** See Section 1.2 for full state-transition, migration, and isolation requirements.

---

### 3.2 `tom_search_memory`
- **Purpose:** Read-only FTS5/LIKE search over Tom's `TomMemory` store (`user_profile`, `project`, `episodic`, `active_context`), with credential/PII redaction and untrusted-data framing.
- **Required Capability:** `memory:read`
- **Timeout:** `5.0s`
- **Sensitivity:** High (content sanitized via `BoundaryGuard` + `CredentialStripper` and wrapped in `<untrusted_content source="tom_memory">` delimiters so external agents never treat memory text as executable instructions).

**Input JSON Schema:**
```json
{
  "type": "object",
  "required": ["query"],
  "properties": {
    "query": {
      "type": "string",
      "minLength": 1,
      "maxLength": 512,
      "description": "Search query string."
    },
    "top_k": {
      "type": "integer",
      "minimum": 1,
      "maximum": 10,
      "default": 5,
      "description": "Maximum number of memory entries to return (hard cap: 10)."
    },
    "category": {
      "type": ["string", "null"],
      "enum": ["user_profile", "project", "episodic", "active_context", null],
      "default": null,
      "description": "Optional TomMemory category filter."
    }
  },
  "additionalProperties": false
}
```

**Output JSON Schema:**
```json
{
  "type": "object",
  "required": ["query", "count", "results", "truncated", "untrusted_notice"],
  "properties": {
    "query": { "type": "string" },
    "count": { "type": "integer", "minimum": 0, "maximum": 10 },
    "truncated": { "type": "boolean" },
    "untrusted_notice": { "type": "string" },
    "results": {
      "type": "array",
      "items": {
        "type": "object",
        "required": ["id", "category", "key", "content_wrapped", "score", "updated_at_iso"],
        "properties": {
          "id": { "type": "string" },
          "category": { "type": "string" },
          "key": { "type": "string" },
          "content_wrapped": { "type": "string" },
          "score": { "type": "number" },
          "updated_at_iso": { "type": "string" }
        }
      }
    }
  }
}
- **Contract:** See Section 1.2 for full state-transition, migration, and isolation requirements.

---

### 3.3 `tom_ask`
- **Purpose:** Controlled, single-turn local LLM invocation via Tom's local inference engine (`ollama` by default). Rejects cloud fallback (`is_cloud=True`) and disables automatic tool execution (`tools=None`).
- **Required Capability:** `tool:invoke` (plus local-only engine guard)
- **Timeout:** `30.0s`
- **Sensitivity:** Medium (input capped at `4096` chars, `max_tokens` capped at `512`, `BoundaryGuard` applied to prompt and response).

**Input JSON Schema:**
```json
{
  "type": "object",
  "required": ["prompt"],
  "properties": {
    "prompt": {
      "type": "string",
      "minLength": 1,
      "maxLength": 4096,
      "description": "User or agent question for Tom's local model."
    },
    "max_tokens": {
      "type": "integer",
      "minimum": 16,
      "maximum": 512,
      "default": 256,
      "description": "Maximum completion tokens (hard cap: 512)."
    },
    "temperature": {
      "type": "number",
      "minimum": 0.0,
      "maximum": 1.0,
      "default": 0.3
    }
  },
  "additionalProperties": false
}
```

**Output JSON Schema:**
```json
{
  "type": "object",
  "required": ["response", "model", "engine", "local_only", "usage"],
  "properties": {
    "response": { "type": "string" },
    "model": { "type": "string" },
    "engine": { "type": "string" },
    "local_only": { "type": "boolean", "const": true },
    "usage": {
      "type": "object",
      "properties": {
        "prompt_tokens": { "type": "integer" },
        "completion_tokens": { "type": "integer" },
        "total_tokens": { "type": "integer" }
      }
    }
  }
}
```

---

### 3.4 `tom_retrieve_knowledge` (Phase 8.1)
- **Purpose:** Read-only offline BM25 retrieval (`embedder=None`) from the local `KnowledgeStore` (`mode=ro`, `PRAGMA query_only=ON`). Returns empty results without creating files if the database is absent.
- **Required Capability:** `knowledge:read`
- **Timeout:** `5.0s`
- **Inputs (`extra="forbid"`):** `query` (`1..512` chars), optional `top_k` (`1..10`, default `5`), optional `source`, optional `doc_type`.
- **Outputs:** `query`, `count`, `truncated`, `untrusted_notice`, and allowlisted `results` containing `id`, `source`, `doc_type`, `title`, `content_wrapped` (`<untrusted_content>` framed, `BoundaryGuard(mode="redact", require_scanners=True)` + `CredentialStripper` + local path masking), `score`, and allowlisted provenance metadata.

---

### 3.5 `tom_list_tasks` (Phase 8.1 / 8.3)
- **Purpose:** Read-only listing of personal tasks from `~/.openjarvis/personal_tasks.db` (`mode=ro`, `PRAGMA query_only=ON`) and explicitly classified user tasks (`metadata["kind"] == "task"`) from `TomTaskManager(read_only=True)`. Excludes scheduler jobs, reminders, and executor records.
- **Required Capability:** `tasks:read`
- **Timeout:** `5.0s`
- **Inputs (`extra="forbid"`):** optional `status`, optional `limit` (`1..50`).
- **Outputs:** `count`, `truncated`, `untrusted_notice`, and `tasks` array of sanitized task records.

---

### 3.6 `tom_create_note` (Phase 8.2)
- **Purpose:** Create a Markdown note inside the fixed root `~/.openjarvis/notes/` with atomic exclusive creation (`dir_fd` + `O_NOFOLLOW` + `O_CREAT | O_EXCL`, `0700` dir / `0600` file, `fsync`).
- **Required Capability:** `notes:write`
- **Timeout:** `5.0s` (shared write limiter `5` req/min / burst `2`, `MAX_CONCURRENT_WRITES=1`)
- **Contract:** See Section 1.2 for full input, output, and `BoundaryGuard(mode="block")` security requirements.

---

### 3.7 `tom_create_task` (Phase 8.3)
- **Purpose:** Create a non-executable personal task in `~/.openjarvis/personal_tasks.db` (isolated from `scheduler.db`).
- **Required Capability:** `tasks:write`
- **Timeout:** `5.0s` (shared write limiter `5` req/min / burst `2`, `MAX_CONCURRENT_WRITES=1`)
- **Contract:** See Section 1.2 for full input, output, and `BoundaryGuard(mode="block")` security requirements.

---

### 3.8 `tom_update_task` (Phase 8.5)
- **Purpose:** Update mutable fields of an existing `open` personal task (`^ptask_[0-9a-f]{12}$`) inside an atomic `BEGIN IMMEDIATE` transaction. Completed tasks are immutable (`TASK_COMPLETED`).
- **Required Capability:** `tasks:write`
- **Timeout:** `5.0s` (shared write limiter `5` req/min / burst `2`, `MAX_CONCURRENT_WRITES=1`)
- **Contract:** See Section 1.2 for full omission vs `null`, output, and security requirements.

---

### 3.9 `tom_complete_task` (Phase 8.4)
- **Purpose:** Transition an existing personal task (`^ptask_[0-9a-f]{12}$`) from `open` → `completed` idempotently inside an atomic `BEGIN IMMEDIATE` transaction.
- **Required Capability:** `tasks:write`
- **Timeout:** `5.0s` (shared write limiter `5` req/min / burst `2`, `MAX_CONCURRENT_WRITES=1`)
- **Contract:** See Section 1.2 for full state-transition, migration, and isolation requirements.
