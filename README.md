# Basalt-Ada-blood

A native, Python-free OpenAI- and Anthropic-compatible LLM inference server written in [Blood](https://github.com/anomalyco/blood) (`0.0.25`) for [Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) (the NVIDIA Ada Lovelace `sm_89` fork of [Basalt](https://basaltllm.com)).

`basalt-blood` replaces the Python HTTP server and subprocess pipe IPC with a single compiled native binary (`~3.66 MB` with `--lto full`, `~4 MiB` idle RSS) that loads `basalt_capi.dll` directly in-process via C FFI, serves Basalt-Ada's Web UI and live NVML telemetry, and streams responses with zero steady-state heap allocations on the SSE hot path.

---

## Features

- **Zero Python, Zero Pipe IPC:** Compiles to a standalone executable that binds directly to Basalt-Ada's C-ABI engine (`basalt_capi.dll`), eliminating Python startup, GIL contention, and IPC serialization overhead.
- **Full Basalt-Ada Model-Dialect Parity (10 Models):**
  - **Qwen4** (`qwen4exp` / `qwen4`): `Qwen4ChatEncoder` parity, `<|im_start|>tool`, `tool_call_id` reordering, compact `<think>`/`<think></think>`, XML `<tool_call>` + `by_id` PUA control marks.
  - **Muse Glimmer 1.5** (`museglimmer`): recipient-addressed framing (`<|begin_of_text|>`, `<|start|>assistant to=self|user|commentary|TOOL<|message|>...<|eom|>/<|eot|>`), `<atem:function_calls>`, schema-aware typing, `reasoning_effort` (`8`/`32`/`256`/`512`), `json_schema` system prompt injection, `current_date` override (`YYYY-MM-DD`), `by_id` control marks, and `--ablate FILE` support.
  - **Mistral 5 Nano** (`mistral5`): v15 format (`[SYSTEM_PROMPT]`, `[AVAILABLE_TOOLS]`, `[MODEL_SETTINGS]` with `json_schema`/`json_object`, `[INST]`, `[THINK]`, `[TOOL_CALLS]NAME[ARGS]{json}`, `[TOOL_RESULTS]`), consecutive role merging, `low`/`high`/`max` effort, `by_id` control marks, JSON-string-aware scanning, embedded-call rejection, and capped-finish safety.
  - **Qwen3.5/3.6/3.8** (`qwen35`/`qwen35moe`/`qwen`), **Gemma 4** (`gemma4`), **DeepSeek-V4.1** (`deepseek41` DSML), **GLM-5.3-Flash** (`glm5next`), **Hy4-flash** (`hy4flash`, dynamic `HYTK` suffix), **Inkling 2 Mini** (`inkling2`), and **ERNIE-5.5-Flash** (`ernie55`) — all with per-segment `allow_special` anti-injection boundaries, reasoning extraction, tool-call parsing, and `tool_choice` forced openings.
- **Drop-In OpenAI & Anthropic Agentic APIs:**
  - Control-token channel isolation (`by_id` mode) plus Markdown code-fence/backtick safety in plain-text mode so prose and documentation examples never trigger false tool calls.
  - Structural XML parameter scanning preserving literal `<parameter>`, `</parameter>`, `</function>`, and `</tool_call>` tags inside file-edit arguments, with JSON Schema-aware type encoding and legacy JSON fallback.
  - Full `tool_choice` support (`auto`, `none`, `required`/`any`, and named function) including lossless post-`</think>` forced opening injection, parallel tool calls, and safe malformed/truncated handling.
  - **Client `stop` / `stop_sequences` enforcement** in both streaming (with partial-suffix hold so stop strings never leak) and non-streaming modes, including Anthropic `stop_reason: "stop_sequence"` and `stop_sequence` reporting.
  - **Anthropic `/v1/messages` tool-calling parity:** full `assistant` `tool_use` + `thinking` and `user` `tool_result` content-block history flattening, `output_config.effort`, `thinking.budget_tokens`, and `output_config.format` (`json_schema`).
  - **OpenAI API completeness:** nested `reasoning: {"effort": "...", "enabled": false}`, `reasoning_budget`, `chat_template_kwargs` (`reasoning_effort`, `preserve_reasoning`, `current_date`), `POST /apply-template`, strict validation for `stop`, `logprobs`/`top_logprobs`, and `logit_bias`.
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
| Host SSE overhead (`--bench-loopback`, ABBA 10×256 tok) | `~40 ns/tok`, `0` steady allocs | **`27.0 ns/tok`** OpenAI (`11.9 ns` prefixed frame), **`12.0 ns/tok`** Anthropic, **`0` steady heap allocs**, **`4012 KiB` RSS** |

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
│   ├── template.blood            # ChatFormat routing, Qwen4 encoder, shared JSON/date helpers
│   ├── dialect_museglimmer.blood # Muse Glimmer 1.5 template & by_id GlimmerStreamParser
│   ├── dialect_mistral5.blood    # Mistral 5 Nano v15 template & by_id Mistral5StreamParser
│   ├── dialects_other.blood      # Qwen3.x, Gemma 4, DeepSeek-V4.1, GLM-5.3, Hy4, Inkling 2, ERNIE 5.5 templates
│   ├── dialect_parsers.blood     # Streaming parsers for all dialects + unified DialectOutputParser
│   ├── stop_matcher.blood        # Streaming client stop / stop_sequences matcher
│   ├── output_parser.blood       # Zero-alloc Qwen4/legacy streaming reasoning & XML/JSON tool-call parser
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
# Type-check, run all deterministic unit & HTTP/SSE wire tests (no GPU needed), lint, and microbench
blood check --all-errors
blood test
blood lint
blood bench

# Fast inner-loop development check (optional resident compiler daemon, ~14% faster warm checks)
$env:BLOOD_DAEMON = "1"; blood check

# Build optimized release binary (full LTO shrinks binary by ~190 KB and improves cross-module inlining)
blood build basalt_blood.main --opt 3 --lto full -o basalt-blood.exe

# Faster incremental release build during development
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
| `POST /v1/chat/completions` | OpenAI Chat Completions (streaming SSE & non-streaming, tools, `tool_choice`, `reasoning_effort`, nested `reasoning.effort`, `stop`, `response_format`, `stream_options.include_usage`) |
| `POST /v1/completions` | OpenAI Legacy Text Completions (streaming & non-streaming, `stop`) |
| `POST /v1/messages` | Anthropic Messages API (streaming SSE & non-streaming, thinking, `tool_use`/`tool_result` history, `tool_choice`, `stop_sequences`, `output_config`) |
| `POST /apply-template` | Render the active model dialect's prompt template without allocating an engine slot |
| `GET /v1/models` | Loaded model metadata |
| `POST /v1/trim` | Release unused working-set memory and parked KV slots |
| `GET /health`, `GET /status`, `GET /metrics` | Health check, runtime status JSON, and Prometheus metrics |
| `GET /`, `GET /api-monitor`, `GET /api/state/stream`, `GET /api/monitor`, `GET /api/logs` | Basalt-Ada Web UI & live telemetry endpoints |

---

## Known Limitations

- **Tool call argument buffering:** Streaming tool calls emit chunked `<= 8 KiB` UTF-8-safe `delta.tool_calls` fragments once a call block closes (guarantees valid JSON arguments and prevents malformed leaks).
- **`logit_bias`:** Validated and refused with HTTP `400` because `basalt_capi.h` ABI v1 does not currently export a `set_logit_bias` entry point.
- **Vision / audio inputs:** Image and video encoding endpoints are not yet exposed in the Blood server.

---

## Credits & License

- Built on the C-ABI inference engine and Web UI of [Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) / [Basalt](https://basaltllm.com) (MIT License).
- Written in [Blood](https://github.com/anomalyco/blood).
- Released under the **MIT License**.
