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
- `POST /api/plan` — validates the UI configuration and returns the plan; no child is spawned.
- `POST /api/launch` — validates and starts `rustingstrata bench`; returns the PID and plan. Refused with 409 while a
  job is running.
- `POST /api/stop` — kills the running child.
- `GET /api/state` — current snapshot (status, logs, progress events, recent trace events, result JSON, paths).
- `GET /api/events` — Server-Sent Events stream (`event: state`, JSON snapshot); the page also falls back to polling
  `/api/state` if EventSource is unavailable.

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
