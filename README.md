** 
Archiving for now - 12/2026. Over the last quarter, too many specialized runtime engines have emerged and are leading performance/capabilities, but may end up forking and morphing into new ones, as we saw with the original ninfer project and its offshoots (basalt, infernix, ninfer-all, strata, etc, and then on the mac side with kapitsa and splash with pieces of splash's engine being integrated into oMLX.

This project may come back at a later date, but for now it's on hold.
**


# Local LLM Foundry

Local LLM Foundry is the 2.0 home for llama.cpp and GGUF inference: one
dashboard for models, live GPU/system telemetry, chat, a hardware-aware setup
wizard, and managed llama.cpp builds on macOS, Linux, and Windows. Rapid-MLX is
also supported as a first-class Apple Silicon backend.

This is a compatibility-preserving rebrand of Llama Monitor. Legacy roots,
API routes, and browser storage remain supported through 2.x. The executable
and release assets use `local-llm-foundry`; see the [2.0 upgrade guide](docs/reference/upgrade-2-0.md).

## Getting started

Run Local LLM Foundry and open it in your browser:

```bash
./local-llm-foundry
# Open http://localhost:7778
```

If you’re unsure whether your setup looks healthy, look for green status indicators and no red warnings in the dashboard.

Quick start:

- Open Local LLM Foundry and connect to a running server.
- Or use the Setup wizard to pick a model, tune settings, and start a server.
- Use the dashboard to check speed, active sessions, and resource usage.
- Start a new conversation from the chat workspace when ready.

## Features

### Preset Bundles

Group a model's quantizations, context/KV-cache options, and performance tunes into one named preset. The welcome screen shows a single compact launch card per bundle — pick a quant, context size, and KV policy from dropdowns instead of managing a separate preset per variant.

![Bundled presets on the welcome screen](docs/screenshots/welcome-preset-bundle-hero.png)

**Details**: [Setup wizard](docs/reference/setup-wizard.md)

### llama.cpp + GGUF (the core path)

llama.cpp is the original engine Local LLM Foundry was built around, and GGUF
is its native model format. The app takes the workflow from model discovery to
an evidence-backed launch configuration:

- **First-class GGUF library**: discover GGUFs locally or on Hugging Face,
  import models from common local-tool ecosystems, and keep model metadata,
  quantization, architecture, and lifecycle state together.
- **Header-aware model intelligence**: inspect GGUF metadata and tensor shapes
  without reading the model weights, then use the real architecture and
  quantization data for VRAM estimates and context-fit decisions.
- **Hardware-aware launch controls**: tune context length, GPU offload, KV
  cache precision, batch and parallel slots, MoE CPU offload, Flash Attention,
  RoPE settings, and other llama-server options from Guided or Pro wizard
  controls.
- **Multimodal and speculative decoding support**: pair vision models with
  `.mmproj.gguf` projectors and configure n-gram, built-in MTP, or external
  draft-model workflows with llama.cpp-native KV and draft controls.
- **Managed upstream builds**: inspect release notes and install supported
  rolling `b#####` builds (including beta/nightly-style builds) from the app;
  the picker filters downloads by the host OS, architecture, and backend.
- **Measure before tuning**: run llama.cpp benchmarks and MTP sweeps from the
  Tuning panel, with live throughput, context, slot, GPU, and system telemetry
  in the same dashboard.

### Rapid-MLX Backend (Apple Silicon)

Rapid-MLX is now a first-class inference backend for Apple Silicon. Local LLM Foundry manages its runtime in an isolated environment—no manual Python setup required.

- Engine selection: choose llama.cpp or Rapid-MLX in the Setup wizard; the wizard recommends Rapid-MLX when using MLX-native models.
- Curated model picker: Rapid-MLX only behaves predictably for models upstream
  hand-validates, so its wizard path lists the upstream-validated catalog —
  with Rapid-MLX's own "Smart"/"Fast" picks for your Mac pinned on top and the
  paired speculative-decoding sidecar filled in automatically.
- Managed runtime: Local LLM Foundry installs, updates, repairs, and rolls back
  the Rapid-MLX runtime automatically; the nav pill turns amber when a newer
  release exists, and both runtimes (Rapid-MLX and the llama.cpp binary) can be
  uninstalled from their manage dialogs — downloaded models are always kept.
- Live telemetry: Rapid-MLX uses the same performance dashboard as llama.cpp, with optional engine-specific telemetry when the runtime provides it.

![Curated Rapid-MLX model picker](docs/screenshots/rapidmlx-local--spawn-wizard-rapid-catalog-picker.png)

### Live Monitoring Cockpit

The shared llama.cpp/Rapid-MLX performance dashboard shows throughput, context pressure, connection details, active sessions, and model/runtime details in real time. Optional engine-specific telemetry appears when provided by the active runtime. Local sessions read host telemetry directly; remote sessions gain host telemetry via the remote agent.

![Performance & metrics](docs/screenshots/neutral--performance-metrics.gif)

### GPU & System Telemetry

Real-time GPU utilization, temperature, memory, and power, plus CPU and system-level metrics. Designed for local-first and secure remote setups.

![GPU & System Metrics](docs/screenshots/neutral--gpu-metrics.gif)

### Chat Workspace & Focus Mode

Chat tabs, prompt controls, telemetry overlays, and logs live next to the monitoring dashboard. Focus mode hides all chrome for a distraction-free view.

- SPA-style navigation and deep linking: seamless transitions between views, browser history support, and stable URLs for conversations (e.g. /chat/:id).
- Multi-session chats with full history and search
- Per-tab prompt and sampling controls
- Focus mode: hide nav, sidebars, and chrome

![Chat Interface](docs/screenshots/chat--neutral--chat.png)
![Focus Mode](docs/screenshots/chat--neutral--focus-mode.png)

### Chat History Q&A

Ask questions about your conversation in a dedicated sliding panel. It searches message history, pulls relevant context, and streams answers without altering your live chat.

![History Q&A](docs/screenshots/chat-history-qa--neutral--panel.png)

### Guided Generation & Prompt Tooling

A per-tab notes sidebar, AI-generated suggestions, quick guide flows, and director/surprise tools help you steer replies without rebuilding the prompt stack.

- Director mode: type one directive and get four distinct continuation options.
- Surprise mode: arm a beat that triggers at a later reply.

![Director Options](docs/screenshots/guided-gen--neutral--director-options.png)

### Appearance & Theming

Four accent palettes pair with dark and light modes for 8 total combinations, switchable from **Settings → Appearance** with instant live updates.

![Carbon Mint appearance](docs/screenshots/appearance-palette--neutral--carbon-mint.png)

Full palette gallery: [Dashboard Capabilities](docs/reference/dashboard.md#appearance--theming)

### TLS, ACME & mTLS

Built-in TLS with ACME (Let's Encrypt) and mTLS for remote agents. Choose No HTTPS, Self-Signed, Bring Your Own Key, or fully automated ACME with DNS-01 and renewal.

See [TLS Architecture](docs/reference/tls-architecture.md) for full details.

![Security & Certificates](docs/screenshots/tls--neutral--certificates-tab.png)

### Start a Server

An integrated setup wizard for discovering, downloading, configuring, and launching a local inference server with llama.cpp or Rapid-MLX. No CLI flags required.

- **Wizard views**: Guided recommendations plus searchable Pro controls with shared canonical state
- **Model sources**:
  - HuggingFace search and curated community picks
  - Third-party import (Ollama, LM Studio, Jan, GPT4All, HF cache)
  - Local GGUF files with VRAM estimates
- **VRAM-aware tuning**: live breakdown bar with auto-size and quant-compare
- **llama.cpp binary management**: browse release notes and auto-download,
  install, update, or roll back supported llama.cpp builds, or build llama.cpp
  from source (Metal, CUDA with every flash-attention K/V pair, CPU) with
  guided prerequisites, live progress and journaled install
  ([details](docs/reference/llama-runtime.md))
- **Rapid-MLX flow**: curated catalog picker, one-click model selection, and
  hardware tuning without llama.cpp jargon

![Setup wizard flow (llama.cpp)](docs/screenshots/llamacpp-local--spawn-wizard-flow.gif)

![Rapid-MLX wizard flow](docs/screenshots/rapidmlx-local--spawn-wizard-flow.gif)

**Details**:
[Setup wizard](docs/reference/setup-wizard.md) ·
[VRAM Estimator](docs/reference/vram-estimator.md)

---

**Monitoring reference**: [Dashboard Capabilities](docs/reference/dashboard.md)  
**Remote telemetry setup**: [Remote Agent](docs/reference/remote-agent.md)  
**Chat and guided generation**: [Chat](docs/reference/chat.md)  
**TLS / ACME / mTLS**: [TLS Architecture](docs/reference/tls-architecture.md)

## Supported Hardware

| Vendor | Tool | Detection |
| -------- | ------ | ----------- |
| AMD | `rocm-smi` | Auto-detected |
| NVIDIA | `nvidia-smi` | Auto-detected |
| Apple Silicon | `mactop` | Auto-detected |
| Apple Silicon (MLX) | Foundry-managed MLX runtime (Rapid-MLX) | Apple Silicon/MLX capability probe; runtime availability shown separately |
| Windows (CPU temp) | `sensor_bridge.exe` | Bundled |

## Installation

Pre-built binaries are available on the [latest release](https://github.com/nmorgowicz-org/local-llm-foundry/releases/latest). To build from source:

```bash
git clone https://github.com/nmorgowicz-org/local-llm-foundry.git
cd local-llm-foundry
cargo build --release
```

## Updating

Local LLM Foundry includes in-app updates via the dashboard (Settings or header update prompt). No manual download is required.

- On Windows, the update is seamless: the app restarts automatically with the new version.
- On macOS (Apple Silicon), release binaries are code-signed and notarized, so Gatekeeper verifies them on first launch (online check; no quarantine workaround). The app briefly shuts down and restarts during an update; if it does not restart on its own, relaunch once.
- On Linux, the app briefly shuts down and restarts; if it does not restart on its own, relaunch once.

## Documentation

- [Dashboard Capabilities](docs/reference/dashboard.md) — Monitoring, telemetry, refresh behavior
- [Remote Agent](docs/reference/remote-agent.md) — Remote host telemetry, SSH setup, agent lifecycle
- [Chat](docs/reference/chat.md) — Chat tabs, guided generation, prompt tooling
- [Navigation](docs/reference/navigation.md) — SPA routing, deep linking, and vendor assets
- [Setup wizard](docs/reference/setup-wizard.md) — Configure, download, and start a server; model discovery; VRAM tuning
- [VRAM Estimator](docs/reference/vram-estimator.md) — Architecture-aware VRAM heuristics
- [Real-Time Communication](docs/reference/realtime-communication.md) — WebSocket schema, polling, network detection
- [API Reference](docs/reference/api.md) — REST endpoints
- [CLI Reference](docs/reference/cli-flags.md) — Supported flags
- [llama.cpp Runtime](docs/reference/llama-runtime.md) — Source builds, prerequisites, K/V support
- [Rapid-MLX Runtime](docs/reference/rapid-mlx-runtime.md) — Managed Rapid-MLX backend, install, update, and diagnostics
- [Cross-Compilation](docs/reference/cross-compilation.md) — Build targets and toolchains
- [Capability Flags](docs/reference/capabilities.md) — Metric capability system

## Development

```bash
cargo run
cargo test
cargo clippy -- -D warnings
cargo fmt
cargo build --release
```

Frontend assets under `static/` are embedded at compile time. There is no Node build step for the shipped app, but the repo uses Node-based tooling for linting, UI tests, and screenshot capture.

## License

MIT
