# Third-Party Notices & Asset Attribution

Tom Personal AI Assistant builds upon open-source software and locally executed AI models. Original Tom extensions and repository additions are licensed under the [MIT License](LICENSE). Upstream and third-party components retain their original licenses below.

---

## 1. Upstream Base Framework

| Component | Upstream Project | License | Notes |
| :--- | :--- | :--- | :--- |
| **OpenJarvis Core Framework** | `open-jarvis/OpenJarvis` | Apache-2.0 | Full license text preserved in [`LICENSE-APACHE-2.0`](LICENSE-APACHE-2.0). |

---

## 2. Core Python Dependencies

| Package | License | Purpose |
| :--- | :--- | :--- |
| **FastAPI** | MIT | HTTP & SSE API server |
| **Uvicorn** | BSD-3-Clause | ASGI server |
| **Pydantic** | MIT | Data validation & schemas |
| **PyTorch** | BSD-3-Clause | Neural wake-word streaming classifier |
| **Faster-Whisper** | MIT | Local speech-to-text inference (`CTranslate2`) |
| **Kokoro (`kokoro`)** | Apache-2.0 | Local neural text-to-speech synthesis |
| **NumPy** | BSD-3-Clause | Audio & array processing |
| **sounddevice** | MIT | PipeWire / PortAudio audio I/O |
| **soundfile** | BSD-3-Clause | Audio file reading/writing |
| **Click** | BSD-3-Clause | CLI framework |
| **Rich** | MIT | Terminal formatting |
| **httpx** | BSD-3-Clause | Async/sync HTTP client |
| **psutil** | BSD-3-Clause | Memory-pressure & process monitoring |
| **openai** | Apache-2.0 | OpenAI-compatible client API |
| **anthropic** | MIT | Optional cloud provider client |
| **litellm** | MIT | Optional multi-provider routing |

---

## 3. Rust Workspace Crates (`rust/Cargo.toml`)

| Crate | License | Purpose |
| :--- | :--- | :--- |
| **PyO3** | MIT OR Apache-2.0 | Python-Rust native FFI bindings |
| **Tokio** | MIT | Async runtime |
| **Serde / serde_json** | MIT OR Apache-2.0 | Serialization |
| **rusqlite** | MIT | Embedded SQLite bindings |
| **reqwest** | MIT OR Apache-2.0 | HTTP client |
| **rig-core** | MIT | Agent primitives |
| **ed25519-dalek** | BSD-3-Clause | Cryptographic signing |

---

## 4. Models, Voice Assets & Datasets (User-Obtained)

**Tom Personal AI Assistant does NOT redistribute third-party LLM weights, Whisper weights, Kokoro voice checkpoints, or external training datasets.** Users obtain these assets directly from their official upstream sources:

| Asset | License | How to Obtain |
| :--- | :--- | :--- |
| **Ollama** | MIT | Install from [ollama.com](https://ollama.com). |
| **Qwen 2.5 (`qwen2.5:3b`)** | Apache-2.0 (Qwen2.5-3B) | `ollama pull qwen2.5:3b` |
| **Llama 3.2 (`llama3.2:3b`)** | Meta Llama 3.2 Community License | `ollama pull llama3.2:3b` |
| **Faster-Whisper `base` weights** | MIT (OpenAI Whisper) | Downloaded automatically on first run via Hugging Face / `faster-whisper`. |
| **Kokoro TTS (`hexgrad/Kokoro-82M`)** | Apache-2.0 | Downloaded automatically on first run via `kokoro` / Hugging Face (`espeak-ng` required on PATH, GPL-3.0 system binary). |
| **Experimental Wake-Word (`models/wakeword/hey_tom_v0.1.pt`)** | MIT | Original PyTorch CNN weights trained locally on synthetic Kokoro TTS utterances. Synthetic audio cache (`synth_cache.pt`) is excluded from distribution. |
