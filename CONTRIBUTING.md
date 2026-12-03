# Contributing to Tom Personal AI Assistant

Thank you for your interest in contributing to **Tom Personal AI Assistant**! We welcome bug fixes, reliability improvements, tests, and documentation enhancements.

---

## Code of Conduct

All contributors and participants are expected to adhere to our [Code of Conduct](CODE_OF_CONDUCT.md).

---

## Getting Started

### 1. Prerequisites
- Python `>=3.10,<3.14` (3.12 or 3.13 recommended)
- [`uv`](https://docs.astral.sh/uv/) for locked dependency management
- Rust toolchain (`>=1.89`) for building the native `openjarvis_rust` PyO3 workspace
- Optional for voice testing: `espeak-ng`, PipeWire/PortAudio, and local Ollama (`qwen2.5:3b` / `llama3.2:3b`)

### 2. Fork and Clone
```bash
git clone https://github.com/nani-a11y/Tom-Personal-AI-Assistant.git
cd Tom-Personal-AI-Assistant
```

### 3. Setup Environment
```bash
uv sync --extra dev --extra server
uv run maturin develop --manifest-path rust/crates/openjarvis-python/Cargo.toml
cp .env.example .env
```

---

## Development Workflow

1. **Create a Feature Branch:**
   ```bash
   git checkout -b feat/your-feature-name
   ```
2. **Run Lint & Formatting Checks:**
   ```bash
   uv run ruff check src/ tests/
   uv run ruff format --check src/ tests/
   ```
3. **Run Tests:**
   ```bash
   # Python test suite (offline/non-live)
   uv run pytest tests/ -q -m "not live and not cloud and not hub"

   # Rust workspace tests & clippy
   cd rust && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace
   ```
4. **Security Hygiene:**
   - Never commit real API keys, tokens, `.env` files, personal databases (`*.db`), or local user paths (`/home/<user>/...`).
   - Preserve `shell=False` execution boundaries and fail-closed confirmation gates on sensitive tools.
5. **Commit Convention:**
   Use [Conventional Commits](https://www.conventionalcommits.org/):
   - `feat(scope): ...`
   - `fix(scope): ...`
   - `security(scope): ...`
   - `docs(scope): ...`
   - `test(scope): ...`
