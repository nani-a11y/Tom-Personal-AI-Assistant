# Tom Phase 7: Privacy, Security & Permission Guardrails Specification

## 1. Executive Overview & Threat Model

Tom is an autonomous, local-first personal AI assistant running directly on personal hardware. The Phase 7 security architecture establishes a defensive perimeter around personal data, system resources, and command execution.

### Threat Model & Attack Vectors

| Attack Vector | Threat Description | Architectural Mitigation |
|---|---|---|
| **Ambient Root Expansion** | Starting Tom from `$HOME` (`/home/user`) or `/` could unintentionally grant terminal commands and file operations access to the entire personal directory or filesystem root. | `CommandExecutor` and `SafeFileOperations` narrow ambient defaults strictly to `~/.openjarvis/workspace`. If started from `$HOME` or `/`, ambient expansion is rejected. |
| **Filesystem TOCTOU Races** | An attacker swaps an intermediate directory component with a symbolic link to `/etc` or `~/.ssh` between path validation and file access. | Descriptor-relative operations (`os.open` with `dir_fd` and `O_DIRECTORY \| O_NOFOLLOW`) traverse directory components from the allowed root down to the target. Intermediate symlink swaps fail immediately with kernel `ELOOP`. |
| **Git Textconv & External Helpers** | Malicious `.git/config` or `.gitattributes` bind external scripts via `diff.<driver>.textconv` or pagers, triggering code execution during read-only `git show` / `git diff`. | Commands inject `-c diff.textconv=false`, `-c core.attributesFile=/dev/null`, and `--no-textconv`, while zeroing `GIT_EXTERNAL_DIFF` and disabling pagers. |
| **Prompt Injection via External Content** | Web pages, downloaded documents, terminal output, or tool responses embed instructions attempting to bypass safety rules, modify permissions, or exfiltrate credentials. | Untrusted external data is encapsulated within `<untrusted_content>` tags. Crucially, **all permission evaluation and execution authority reside strictly in Python application code**, never in LLM generation strings. |
| **Credential & Secret Leakage** | Passwords, API keys, JWT tokens, and private keys could accidentally be written to persistent memory or exposed in console/file logs. | Single source of truth regex scanner (`detect_credential`) blocks writes to `TomMemory` with `SensitiveMemoryError` and redacts secrets in logs via `CredentialStripper` (`[REDACTED:...]`). |
| **Ambiguous Spoken Confirmations** | Background noise, hesitation ("maybe", "sure whatever"), or unrelated speech inadvertently authorizes a destructive action. | The hands-free voice state machine inspects for ambiguity/hesitation markers first; any uncertainty, silence, or conflict triggers an immediate safety cancellation. |
| **Approval Replay & Tampering** | An attacker reuses an old action ID or alters target/payload arguments after approval has been granted. | Cryptographic SHA-256 fingerprinting binds approvals to exact `action_type`, `target`, and `details`. Approvals expire after TTL and are atomically transitioned to `STATUS_EXECUTED` to prevent replay. |

---

## 2. Three-Tier Permission & Consent Architecture

Every action evaluated by Tom is classified into one of three distinct security tiers:

1. **`READ_ONLY`**:
   - Safe inspection actions with zero system mutation.
   - Examples: `file_read`, `file_list`, `task_list`, `reminder_list`, `git status`, `git log`.
   - Execution: Authorized automatically.
2. **`REVERSIBLE`**:
   - Safe state modifications that do not destroy existing user data.
   - Examples: `dir_create`, `reminder_create`, `task_create`, `task_complete`.
   - Execution: Authorized automatically with structured audit logging in `~/.openjarvis/audit.db`.
3. **`DESTRUCTIVE`**:
   - Irreversible actions including file deletions, overwriting existing files, clearing memory stores, or executing potentially destructive terminal commands.
   - Examples: `file_delete`, `file_write` (overwrite mode), `memory_clear`, `task_delete`.
   - Execution: **Strictly requires explicit human-in-the-loop confirmation**.

### Cryptographic Fingerprint Enforcement
Pending destructive decisions are queued in SQLite `ApprovalStore` with a cryptographic fingerprint:
$$\text{fingerprint} = \text{SHA256}(\text{action\_type} \parallel \text{target} \parallel \text{JSON}(\text{details}))[:16]$$
When authorization is evaluated:
- The stored fingerprint must match the recomputed fingerprint.
- The action ID must be in `STATUS_PENDING` and within its TTL.
- Upon successful execution, the status transitions immediately to `STATUS_EXECUTED`, preventing replay attacks.

---

## 3. Privacy, Storage Locations & User Control

Tom operates strictly under a local-first paradigm. No personal memories, chat history, or system metrics are transmitted to external services without explicit consent.

### Local Data Storage Map

All persistent state is stored in the user's home directory under `~/.openjarvis/`:

| Database / Directory | Purpose | Privacy & Sensitivity Level |
|---|---|---|
| `~/.openjarvis/tom_memory.db` | Long-term memory SQLite store (user profile, project state, episodic memory, active context) with FTS5 BM25 index. | **High**: Contains personal notes and project summaries. Credential filters prevent secret storage. |
| `~/.openjarvis/scheduler.db` | Scheduled background reminders and persistent task queue. | **Medium**: Contains task prompts and reminder schedules. |
| `~/.openjarvis/audit.db` | Cryptographic audit logs of all executed actions and permission decisions. | **Medium**: Auditable history of system mutations. |
| `~/.openjarvis/traces.db` | Local execution traces and latency metrics. | **Low**: Technical execution traces. |
| `~/.openjarvis/workspace/` | Dedicated filesystem sandbox for file creation, reading, and safe scripts. | **User-managed**: Working files created by or for Tom. |

### Backup Instructions

To create a full local archive of Tom's state and memory:
```bash
tar -czvf ~/tom_backup_$(date +%F).tar.gz -C ~ .openjarvis
```

To restore from backup:
```bash
tar -xzvf ~/tom_backup_2026-11-03.tar.gz -C ~
```

### Complete Deletion & State Reset

1. **Clear Memories via CLI (preserves settings):**
   ```bash
   python -m openjarvis.cli memory clear --confirm
   ```
2. **Complete Privacy Wipe (resets all memory, reminders, and audit history):**
   ```bash
   rm -rf ~/.openjarvis/tom_memory.db* \
          ~/.openjarvis/scheduler.db* \
          ~/.openjarvis/audit.db* \
          ~/.openjarvis/traces.db*
   ```
3. **Secure Deletion (Overwriting data):**
   ```bash
   shred -u ~/.openjarvis/tom_memory.db 2>/dev/null || rm -f ~/.openjarvis/tom_memory.db
   ```

---

## 4. Test Methodology & Duration Consistency

### Explanation of Execution Durations
When running the full regression test suite, two execution models exist:
1. **Per-Suite Execution:** Running each test module in isolation produces individual execution times (e.g. `test_tom_persona.py`: ~132s due to Ollama local inference, `test_state_machine.py`: ~27s, `test_security_remediation.py`: ~20s, etc.). The arithmetic sum of these isolated runs includes repeated process startup, model loading, and interpreter overhead (~189s).
2. **Single-Process Batch Execution:** When all test suites are executed in a single `python -m unittest` command, Python reuses the initialized process, module imports, and Ollama's warmed memory cache, completing the combined run in approximately ~118s–148s.

Both metrics represent accurate, non-conflicting measurements of system performance under different execution modes.

### Verified Test Count Breakdown & Reconciliation
The table below reconciles the declared test methods in source code against the output produced by the combined `unittest` runner:

| Test Suite File | Roadmap Phase | Defined Methods | Executed (Ran) | Passed | Skipped | Failed | Errored |
|---|---|---|---|---|---|---|---|
| `tests/speech/test_tom_voice.py` | Phase 1: Voice Foundation | 10 | 10 | 10 | 0 | 0 | 0 |
| `tests/speech/test_audio_stream.py` | Phase 1: Voice Foundation | 6 | 6 | 6 | 0 | 0 | 0 |
| `tests/speech/test_streaming_tts.py` | Phase 1: Voice Foundation | 7 | 7 | 7 | 0 | 0 | 0 |
| `tests/speech/test_interruption.py` | Phase 2: Wake Word & Loops | 10 | 10 | 10 | 0 | 0 | 0 |
| `tests/speech/test_state_machine.py` | Phase 2: Wake Word & Loops | 9 | 9 | 9 | 0 | 0 | 0 |
| `tests/speech/test_wakeword.py` | Phase 2: Wake Word & Loops | 9 | 0 | 0 | 1* | 0 | 0 |
| `tests/prompt/test_tom_persona.py` | Phase 3: Identity & Persona | 12 | 12 | 12 | 0 | 0 | 0 |
| `tests/memory/test_tom_memory.py` | Phase 4: Long-Term Memory | 22 | 22 | 22 | 0 | 0 | 0 |
| `tests/situational/test_situational_awareness.py` | Phase 5: Situational Awareness | 21 | 21 | 21 | 0 | 0 | 0 |
| `tests/automation/test_automation.py` | Phase 6: Automation & Reminders | 29 | 29 | 29 | 0 | 0 | 0 |
| `tests/automation/test_security_remediation.py` | Phase 6: Security Remediation | 43 | 43 | 43 | 0 | 0 | 0 |
| `tests/automation/test_tom_phase7_guardrails.py` | Phase 7: Security Guardrails | 10 | 10 | 10 | 0 | 0 | 0 |
| **Combined Batch Total** | **All 12 Suites** | **188** | **179** | **179** | **1** | **0** | **0** |

*\*Note on `unittest` Accounting:* In Python's `unittest`, when a test class raises `unittest.SkipTest` in its `setUpClass` (here due to the absence of optional binary ONNX wake-word weights on disk), the runner registers **`skipped=1`** for the entire suite and does not execute the 9 individual test methods inside it. Consequently, the runner reports `Ran 179 tests ... OK (skipped=1)`, representing 179 executed and passed test methods alongside 1 skipped class suite.

