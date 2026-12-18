# Local live-tracking UI (`rustingstrata ui`)

`rustingstrata ui` starts a loopback-only web page for inspecting devices and running the normal `bench` subcommand
with live progress. It is separate from `serve` (OpenAI-compatible API) and does not change that server.

```sh
cargo build --release --locked
./target/release/rustingstrata ui --addr 127.0.0.1:8787
# optional:
./target/release/rustingstrata ui --addr 127.0.0.1:0 --models-dir "D:/path/to/models"
```

The command prints the actual URL (`StrataMix UI: http://127.0.0.1:<port>/`). `--addr 127.0.0.1:0` uses an
ephemeral port; `--open` asks the default browser to open the URL.

## Guarantees

- **No silent GPU work**: opening the page or previewing a plan does not spawn `bench`. A benchmark starts only on an
  explicit `POST /api/launch` from the page's **Lancer le benchmark** button. The UI does not run model loading or
  benchmarks in its own process; it spawns the existing `rustingstrata bench ...` child.
- **Plan first**: **Prévisualiser le plan** validates the configuration and shows the exact command, resolved device
  specs, split shares, output paths and warnings.
- **Explicit stop**: **Arrêter** sends `POST /api/stop`, which kills the child process. A stopped run is marked
  `stopped` and does not write a final result JSON.
- **Generic**: no model name, quantization or architecture is hardcoded. The page only passes the selected GGUF paths
  and CLI options to `bench`.

## Page / API surface

- `GET /` — embedded HTML page (no external assets/CDN).
- `GET /api/devices` — HIP/CUDA inventory: index, name, architecture (`gfx1201`, `sm_89`), free/total VRAM, versions,
  and per-backend errors. `?refresh=1` bypasses the cache. This queries device properties only; it does not compile
  kernels or load weights.
- `GET /api/models?dir=...` — optional `.gguf` listing from `--models-dir` or a requested folder.
- `POST /api/inspect` — reads GGUF headers for `{ "model": "...", "ple": "..." }` (architecture, context, blocks,
  embedding length, tensor count, PLE/MTP markers). No weights are loaded.
- `POST /api/profile` — same configuration object as `/api/plan`; returns the structured
  **Configuration et optimisation** report (`strata.ui.profile.v1`) described below. It reads the GGUF header, the
  calibration profile file and the cached device inventory; it never loads weights or opens a GPU runtime.
- `POST /api/plan` — validates the UI configuration and returns the plan plus the same `profile` object when it
  can be built; no child is spawned.
- `GET /api/serve` — optional proxy to the local OpenAI-compatible server's `GET /api/stats` (base URL from
  `STRATA_SERVE_URL`, default `http://127.0.0.1:8080`). Returns `{ok, url, stats, progress}` or an explicit error
  when the server is not running. It does not start any computation.
- `POST /api/launch` — validates and starts `rustingstrata bench`; returns the PID and plan. Refused with 409 while a
  job is running.
- `POST /api/stop` — kills the running child.
- `GET /api/state` — current snapshot (status, logs, progress events, recent trace events, result JSON, paths).
- `GET /api/events` — Server-Sent Events stream (`event: state`, JSON snapshot); the page also falls back to polling
  `/api/state` if EventSource is unavailable.

## Configuration and optimisation panel (`strata.ui.profile.v1`)

The **Configuration et optimisation** section shows, for the selected model and configuration:

- **Model**: path, name, architecture, size, block/expert counts, first-shard tensor count, split count, and
  whether `ModelConfig::from_gguf` accepts the architecture.
- **Calibration profile**: status (`loaded`, `not_found`, `invalid`, `mismatch_bytes`, `mismatch_gpu`), source
  (`calibration_file` or `defaults`), origin (`automatic_calibration` when `search`/`measured` are present,
  `existing_profile` otherwise, `none` when absent), path, name, modification time (`modified_unix`), backend,
  candidate paths and the profile fields (`schema`, `arch`, `gpu`, `bytes`, `chunk`, `mtp`, `short`, `threads`,
  `ctx`, `best`, `measured`, `search`, `workloads`, `split`).
- **Expert routing profile**: path/status/date/size of `profile-<arch>-<layers>x<experts>-<tensors>.f32` when
  present; its counters are not parsed by the UI. For multi-shard models the name is marked `path_estimated`.
- **Decisions** (`decisions[]`): `{ key, label, value, provenance, reason, warning? }` for backend per device,
  split, chunk, ctx, KV format, VRAM margin, expert residency/offload, expert cache, calibration and traces.
- **VRAM budget** (`vram_budget[]`): per-device free/total VRAM from the inventory, requested margin, estimated
  dense bytes and available bytes for experts. Multi-device or missing-inventory cases stay `null` / `unknown`
  instead of being guessed.
- **Expert offload** (`expert_offload`): first-shard expert tensor bytes/count, `partial`, estimated resident and
  offloaded bytes, and `actual_resident: null` because the real slot placement is only known after a load.
- **Warnings**: non-calibrated defaults, unsupported architecture, multi-shard partial estimates, default chunk,
  high context, trace instrumentation, GPU mismatch.

Provenance labels are deliberately explicit:

| Provenance | Meaning |
|---|---|
| `measured` | A value measured by a calibration/profile (shown under `profile.measured`). |
| `calibrated` | A value read from an existing calibration file (for example `chunk` or calibrated split). |
| `explicit` | A value supplied by the user in the UI/CLI (`--device`, `--chunk`, `--split`, `--kv`, margin, ctx). |
| `default` | A binary/UI default, not measured on this machine (for example 4096 chunk, 512 MB margin, f16 KV). |
| `estimated` | A derived pre-load estimate (VRAM budget, expert residency/offload). |
| `unknown` | Not determinable before loading or with the available inventory; shown as `null`/unknown. |

The UI never presents an estimate as a measurement. In particular, `actual_resident` is `null` before a load,
and a multi-shard expert total is `null` with `partial: true` because `/api/profile` reads only the first shard's
header.

## Server request progress

`GET /api/stats` now also exposes, for the current server request:

- `live_chunk`, `live_chunk_index` (1-based), `live_chunks_total`;
- `live_elapsed_s`, `live_eta_s`;
- the existing `state` (`reading`/`generating`), `live_prompt`, `live_prompt_read`, `live_prefill_tok_s` and
  `live_tokens`.

`serve` logs a periodic line while a request runs (default every 5 s, configurable with
`STRATA_SERVE_PROGRESS_INTERVAL` seconds):

```text
serve progress: phase=reading model=... ctx=... chunk=4096 chunk_index=3/12 read=.../... rate=... tok/s elapsed=...s eta=...s decode_tokens=0 req_elapsed=...s experts=Some((...)) reason=prompt_multi_chunk,experts_offloaded_or_missing
```

The UI's server panel polls `GET /api/serve` and combines these hints with the calibration warnings from the
profile panel (for example "non calibré", large ctx/chunk, offloaded experts). The OpenAI server's `serve` loop
itself is unchanged; the progress reader only observes `Stats`.

## Live progress and traces

`POST /api/launch` runs the existing `bench` command with:

- `--json-out <out_dir>/bench.json`
- `--trace-json <out_dir>/trace.json` when the trace checkbox is enabled
- `STRATA_BENCH_PROGRESS=1`, which makes `bench` print per-repetition prefill/decode start and finish lines
- `STRATA_TRACE_STREAM=<out_dir>/trace.ndjson` when tracing is enabled; `trace.rs` appends each layer/split event as
  NDJSON so the UI can tail and display it live

Outputs go under `target/p1-bench/<label>/` relative to the working directory (`label` defaults to `ui-<unix-time>`).
The page shows stdout/stderr, progress events, error/OOM lines, the result table from `bench.json`, and the last trace
events. Trace mode inserts per-layer barriers, so its throughput is diagnostic and is not comparable to an
uninstrumented run; the page warns about this.

## Limits

- The UI is loopback-only by default and has no authentication; do not expose it to untrusted networks.
- Device inventory depends on the installed CUDA/HIP runtimes; unavailable runtimes appear in `errors`.
- The page was verified by HTTP/SSE smoke tests on an ephemeral port, not by an automated real-browser run.
- Closing the UI process while a benchmark is running does not guarantee that the child `bench` process is killed on
  every platform; use **Arrêter** before stopping the UI server.
- Trace streaming (`trace.ndjson`) is diagnostic; the final `strata.trace.v1` document is still written to
  `trace.json` by `bench`.
- `--models-dir` listing reuses `serve::list_models`; files outside that folder can still be typed manually.
