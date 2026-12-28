# Basalt-Ada-blood

A native, Python-free OpenAI- and Anthropic-compatible LLM inference server written in [Blood](https://github.com/anomalyco/blood) (`0.0.25`) for [Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) (the NVIDIA Ada Lovelace `sm_89` fork of [Basalt](https://basaltllm.com)).

`basalt-blood` replaces the Python HTTP server and subprocess pipe IPC with a single compiled native binary (`~3.3 MB`, `~4 MiB` idle RSS) that loads `basalt_capi.dll` directly in-process via C FFI, serves Basalt-Ada's Web UI and live NVML telemetry, and streams responses with zero steady-state heap allocations on the SSE hot path.

---

## Features

- **Zero Python, Zero Pipe IPC:** Compiles to a standalone executable that binds directly to Basalt-Ada's C-ABI engine (`basalt_capi.dll`), eliminating Python startup, GIL contention, and IPC serialization overhead.
- **Drop-In OpenAI Agentic Tool Calling:**
  - Native **Qwen4** chat template (`Qwen4ChatEncoder` parity): `<|im_start|>tool`, assistant `tool_calls` XML history, `tool_call_id` reordering, compact `<think>` / `<think></think>`, and per-segment special-token anti-injection (`allow_special`).
  - Control-token channel isolation (`by_id` mode for `<think>`, `</think>`, `<tool_call>`, `</tool_call>`) plus Markdown code-fence/backtick safety in plain-text mode so prose and documentation examples never trigger false tool calls.
  - Structural XML parameter scanning preserving literal `<parameter>`, `</parameter>`, `</function>`, and `</tool_call>` tags inside file-edit arguments, with JSON Schema-aware type encoding and legacy JSON `{"name":...,"arguments":...}` fallback.
  - Full `tool_choice` support (`auto`, `none`, `required`, and named function) including lossless post-`</think>` forced opening injection, parallel tool calls, and safe malformed/truncated handling.
- **Full Speculative & Caching Speed Stack:**
  - **DFlash2 speculative decoding** (`DraftPolicy`, up to 8-token verify windows).
  - **SuffixDrafter prompt lookup** for high-speed code refactoring, editing, and quoting.
  - **Multi-turn KV + recurrent-state prefix caching** (live continuation + 6-slot LRU parked session cache), reported accurately in `usage.prompt_tokens_details.cached_tokens` and `timings.cache_n`.
  - **Window-batched SSE emission** combining all verified tokens from a speculative decode window into a single SSE event.
  - **Pinned resident CPU experts** (`--resident-experts`) and elastic KV paging for 16 GiB Ada cards.
- **Structured Outputs:** Constrained JSON object, JSON Schema, and EBNF decoding via Blood's native `grammar` package.
- **Built-In Web UI & Hardware Telemetry:** Serves Basalt-Ada's `serve/web` frontend (`/`, `/api-monitor`, `/api/state/stream`, `/api/monitor`, `/api/logs`) with live GPU/VRAM/CPU/RAM telemetry via NVML (`c_src/platform_dl.c`).
- **Deterministic Simulation Mode (`--sim`):** Runs the complete HTTP/SSE server and test suite with an in-memory `Engine.Sim` layer and zero GPU required.

---

## Benchmarks

All live benchmarks were measured on **Windows 11 x64**, **NVIDIA RTX 4080 (`sm_89`, 16 GiB VRAM)**, **AMD Ryzen 9 9950X3D (64 GiB RAM)** running **`Qwen4-35B-A3B-NVFP4.basalt`** (`--kv k8v5 --vram-reserve-mib 500 --spec 0 --resident-experts`).

### 1. Throughput Progression (Before vs. After Optimizations)

| Stage / Configuration | Prose Decode | Multi-Turn Prefix Reuse | Code Edit (`SuffixDrafter`) | Streaming SSE Granularity |
|---|---:|---:|---:|---:|
| Stock Basalt-Ada (Python server, reference) | `90–130 tok/s` | — | — | per-token |
| Initial `basalt-blood` (before DFlash2, resident experts, SuffixDrafter, KV cache, window-batch SSE) | `~80 tok/s` | no cache reuse | no prompt lookup | per-token |
| **Optimized `basalt-blood` (`--ple-io ram`, 12.77 GiB RAM for experts)** | **`196.4 tok/s`** | **`1,985.8 tok/s`** eff. (`169.2 ms` for 336 tok) | **`319.1 tok/s`** | **`38` SSE events** (128 tok) |
| **Optimized `basalt-blood` after tool-calling overhaul (`--ple-io direct`, 11.54 GiB RAM for experts)** | **`129.7 tok/s`** (`133.9 ms` prompt) | **`2,670.3 – 9,720.8 tok/s`** eff. (`57.8–127.3 ms`, `cache_n=306–539`) | **`278.0 tok/s`** | **`48` SSE events** (`5` events for a 24-tok tool call) |

> **Note on `--ple-io ram` vs. `--ple-io direct`:** `--ple-io ram` pins the 10.7 GiB PLE n-gram table in system RAM, boosting cold prose decode to `196+ tok/s` when ≥36 GiB of host RAM is free. When running alongside memory-heavy workloads or VMs with less free RAM, `--ple-io direct` leaves that 10.7 GiB free so all `5.7 GiB` of off-card MoE experts stay pinned in RAM with zero SSD reads.

### 2. Before vs. After Tool-Calling & Agentic Overhaul

| Workload / Metric | Before Fix | After Fix |
|---|---|---|
| Streaming tool call (`read status.txt`) | Leaked raw XML into `delta.content`, `finish_reason: "stop"` | Valid `delta.tool_calls` (`id`, `index`, `name`, JSON `arguments`), `finish_reason: "tool_calls"`, `5` SSE frames |
| Non-streaming tool call | Intermittent raw text or `"tool_calls": []` with `finish_reason: "tool_calls"` | Parity with streaming; `"content": null`, valid `message.tool_calls`, never empty array with `finish_reason: "tool_calls"` |
| Autonomous `read → edit → read → verify` loop | Failed on Turn 1 | **PASS** (updated file on disk, verified, replied `VERIFIED`, `cache_n = [0, 512, 589, 630]`) |
| Multiline/quoted `bash` + literal XML `<parameter>` edit | Corrupted / truncated | **PASS** (quotes, newlines, and `<parameter=alpha>value_1</parameter>` preserved verbatim) |
| Parallel tool calls + `ENOENT` error recovery | Broken (`tool_calls` history dropped) | **PASS** (2 parallel calls, reversed `tool_call_id` results reordered, recovered `primary.txt → backup.txt`) |
| `tool_choice` (`auto`, `none`, `required`, named) & prose safety | Unparsed / false-triggered on code blocks | **PASS** (`high`+`required` post-`</think>` injection, `none` → `stop`, Markdown `<tool_call>` examples → `0` calls) |
| Sustained 5-turn agentic workload (`--ple-io ram`) | Broken | `prompt_ms`: **`645.1 ms → 103.8 ms`**, `cache_n`: **`0 → 808`**, decode **`118.5 → 220.1 tok/s`** |
| Host SSE overhead (`--bench-loopback`, ABBA 10×256 tok) | `~40 ns/tok`, `0` steady allocs | **`41.0 ns/tok`** OpenAI, **`34.0 ns/tok`** Anthropic, **`0` steady heap allocs**, **`4000 KiB` RSS** |

---

## Repository Structure

```text
.
├── package.blood                 # Blood 0.0.25 package manifest & FFI declarations
├── package.lock                  # Locked Blood standard package dependencies
├── main.blood                    # CLI entry point (--model, --capi-dll, --sim, --bench-loopback)
├── run-blood-server.ps1          # PowerShell launcher for Windows x64
├── c_src/
│   └── platform_dl.c             # Minimal C shim: dlopen/dlsym, RSS, DLL dir, live NVML telemetry
├── ffi/
│   ├── basalt_capi.blood         # Dynamic basalt_capi.dll loader, KV prefix cache, DFlash2/SuffixDrafter loop
│   └── basalt_capi_tests.blood
├── engine/
│   ├── service.blood             # Engine service interface, Engine.Sim, PUA control marks, grammar FFI
│   ├── spec_policy.blood         # DFlash2 DraftPolicy & SuffixDrafter prompt lookup
│   ├── engine_tests.blood
│   └── spec_policy_tests.blood
├── chat/
│   ├── template.blood            # Qwen4 native chat encoder, tool history, tool_choice, legacy formats
│   ├── output_parser.blood       # Zero-alloc streaming reasoning & XML/JSON tool-call parser
│   └── chat_tests.blood
├── pack/
│   ├── basalt_file.blood         # .basalt binary pack header & metadata validator
│   └── basalt_file_tests.blood
├── server/
│   ├── http_server.blood         # HTTP/SSE router, OpenAI/Anthropic handlers, Web UI routes
│   ├── json_api.blood            # Request parsing, tool_choice validation, zero-alloc SSE serializers
│   ├── ui_telemetry.blood        # Live Web UI state snapshots, request monitor, logs, NVML metrics
│   └── server_tests.blood
└── bench/
    └── host_overhead_bench.blood # In-process ABBA loopback SSE latency & allocation benchmark
```

---

## Prerequisites

- **Build toolchain:** [Blood](https://github.com/anomalyco/blood) `0.0.25` with Clang 16+ (and MSVC Build Tools + Windows SDK on Windows x64).
- **Runtime (GPU mode):**
  - NVIDIA Ada Lovelace GPU (`sm_89`, RTX 40-series) with CUDA 13 runtime (`cublas64_13.dll`, `cublasLt64_13.dll`).
  - `basalt_capi.dll` built from the Basalt-Ada C-ABI bridge (`ABI v1`).
  - A `.basalt` model pack (e.g. `Qwen4-35B-A3B-NVFP4.basalt`).
  - Optional: Basalt-Ada's `serve/web` directory for the Web UI (`--web-dir`).

---

## Build & Test

```powershell
# Type-check, run all deterministic unit & HTTP/SSE wire tests (no GPU needed), and lint
blood check
blood test
blood lint

# Build optimized release binary
blood build basalt_blood.main --opt 3 --lto thin -o basalt-blood.exe

# Run built-in zero-allocation SSE loopback benchmark (no GPU needed)
.\basalt-blood.exe --bench-loopback
```

---

## Running the Server

### Simulation Mode (No GPU Required)

```powershell
.\basalt-blood.exe --sim --port 8084
```

### Live GPU Mode (Windows)

```powershell
# Recommended when running alongside VMs or other RAM-heavy apps (keeps all off-card experts pinned in RAM):
.\run-blood-server.ps1 -Port 8084 -Kv k8v5 -PleIo direct -VramReserveMib 500 -Spec 0

# Maximum throughput when >= 36 GiB free system RAM is available (pins both PLE table and off-card experts):
.\run-blood-server.ps1 -Port 8084 -Kv k8v5 -PleIo ram -VramReserveMib 500 -Spec 0

# Or invoke the binary directly with explicit paths:
.\basalt-blood.exe `
  --host 127.0.0.1 --port 8084 `
  --model path\to\Qwen4-35B-A3B-NVFP4.basalt `
  --capi-dll path\to\basalt_capi.dll `
  --web-dir path\to\Basalt-Ada\serve\web `
  --max-context 32768 --kv k8v5 --ple-io direct --vram-reserve-mib 500 --spec 0 --resident-experts
```

Pass `--host 0.0.0.0` (or `-BindHost 0.0.0.0`) only if remote clients on your LAN/tailnet connect directly.

---

## API Endpoints

| Endpoint | Description |
|---|---|
| `POST /v1/chat/completions` | OpenAI Chat Completions (streaming SSE & non-streaming, tools, `tool_choice`, `reasoning_effort`, `response_format`, `stream_options.include_usage`) |
| `POST /v1/completions` | OpenAI Legacy Text Completions (streaming & non-streaming) |
| `POST /v1/messages` | Anthropic Messages API (streaming SSE & non-streaming, thinking & `tool_use` blocks) |
| `GET /v1/models` | Loaded model metadata |
| `POST /v1/trim` | Release unused working-set memory and parked KV slots |
| `GET /health`, `GET /status`, `GET /metrics` | Health check, runtime status JSON, and Prometheus metrics |
| `GET /`, `GET /api-monitor`, `GET /api/state/stream`, `GET /api/monitor`, `GET /api/logs` | Basalt-Ada Web UI & live telemetry endpoints |

---

## Known Limitations

- **Tool call argument buffering:** Streaming tool calls emit one complete, schema-validated `delta.tool_calls` chunk upon `</tool_call>` rather than token-by-token partial JSON fragments (guarantees valid JSON arguments and prevents malformed leaks).
- **Client `stop` strings:** `stop` / `stop_sequences` are parsed from requests but mid-generation custom stop-string matching is not yet enforced (model EOS tokens and `max_tokens` terminate generation).
- **Anthropic `tool_result` history:** OpenAI `/v1/chat/completions` has full multi-turn tool history and `tool_choice` support; Anthropic `/v1/messages` multi-turn `tool_result` content-block flattening is not yet wired.

---

## Credits & License

- Built on the C-ABI inference engine and Web UI of [Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) / [Basalt](https://basaltllm.com) (MIT License).
- Written in [Blood](https://github.com/anomalyco/blood).
- Released under the **MIT License**.
