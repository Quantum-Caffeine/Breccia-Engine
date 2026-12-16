//! Local live-tracking UI for StrataMix benchmarks.
//!
//! `rustingstrata ui` serves a small same-origin web page on loopback. It never starts a GPU run until the user
//! explicitly calls `POST /api/launch`; `POST /api/plan` only validates the configuration and prints the exact
//! child command. The child is the normal `bench` subcommand, so the UI does not add a second inference path.

use crate::backend::{self, DeviceSpec};
use crate::gguf::Gguf;
use crate::serve;
use anyhow::{Context, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value as Json, json};
use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const LOG_KEEP: usize = 1200;
const EVENT_KEEP: usize = 300;
const TRACE_KEEP: usize = 300;
const PAGE: &str = include_str!("ui.html");

/// Configuration posted by the local UI. All fields are strings matching the CLI where a user may use a
/// comma-separated list; validation happens before any child process is spawned.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default)]
pub struct UiConfig {
    pub model: String,
    pub ple: String,
    pub device: String,
    pub backend: String,
    pub split: String,
    pub chunk: String,
    pub ctx: usize,
    pub vram_margin: String,
    pub pp: String,
    pub tg: usize,
    pub reps: usize,
    pub trace: bool,
    pub label: String,
}

impl Default for UiConfig {
    fn default() -> Self {
        Self {
            model: String::new(),
            ple: String::new(),
            device: "0".into(),
            backend: String::new(),
            split: String::new(),
            chunk: String::new(),
            ctx: 4096,
            vram_margin: "512".into(),
            pp: "512,4096".into(),
            tg: 128,
            reps: 3,
            trace: false,
            label: String::new(),
        }
    }
}

/// A validated, non-executed plan. `args` are passed to the same binary as `rustingstrata <args>`.
#[derive(Clone, Debug, Serialize)]
pub struct Plan {
    pub model: String,
    pub ple: Option<String>,
    pub device: String,
    pub backend: Option<String>,
    pub device_specs: Vec<Json>,
    pub split: Option<Vec<f64>>,
    pub chunk: Option<String>,
    pub ctx: usize,
    pub vram_margin: Option<String>,
    pub pp: Vec<usize>,
    pub tg: usize,
    pub reps: usize,
    pub trace: bool,
    pub label: String,
    pub out_dir: String,
    pub json_out: String,
    pub trace_json: Option<String>,
    pub trace_stream: Option<String>,
    pub args: Vec<String>,
    pub command: String,
    pub warnings: Vec<String>,
}

fn shell_quote(s: &str) -> String {
    if s.is_empty() { return "\"\"".into(); }
    if s.chars().all(|c| c.is_ascii_alphanumeric() || "._-/:\\,".contains(c)) { return s.into(); }
    format!("\"{}\"", s.replace('"', "\\\""))
}

fn command_line(exe: &str, args: &[String]) -> String {
    std::iter::once(exe.to_string()).chain(args.iter().cloned()).map(|a| shell_quote(&a)).collect::<Vec<_>>().join(" ")
}

fn validate_pp(raw: &str) -> anyhow::Result<Vec<usize>> {
    let mut out = Vec::new();
    for part in raw.split(',') {
        let p = part.trim();
        if p.is_empty() { bail!("--pp contains an empty entry"); }
        let n: usize = p.parse().with_context(|| format!("invalid prefill length `{p}`"))?;
        if n == 0 { bail!("prefill lengths must be positive"); }
        out.push(n);
    }
    if out.is_empty() { bail!("at least one prefill length is required"); }
    Ok(out)
}

fn validate_margin(raw: &str) -> anyhow::Result<String> {
    let raw = raw.trim();
    if raw.is_empty() { return Ok(String::new()); }
    for part in raw.split(',') {
        let p = part.trim();
        if p.is_empty() { bail!("--vram-margin contains an empty entry"); }
        let mb = match p.split_once(':') {
            Some((idx, mb)) => {
                if idx.trim().is_empty() || idx.trim().parse::<usize>().is_err() {
                    bail!("invalid device index in --vram-margin entry `{p}`");
                }
                mb.trim()
            }
            None => p,
        };
        let n: usize = mb.parse().with_context(|| format!("invalid VRAM margin in `{p}`"))?;
        if n > 1_000_000 { bail!("VRAM margin is implausibly large in `{p}`"); }
    }
    Ok(raw.to_string())
}

fn validate_chunk(raw: &str) -> anyhow::Result<Option<String>> {
    let raw = raw.trim();
    if raw.is_empty() { return Ok(None); }
    if raw.eq_ignore_ascii_case("dynamic") { return Ok(Some("dynamic".into())); }
    let n: usize = raw.parse().with_context(|| format!("invalid chunk `{raw}` (expected a non-negative integer or `dynamic`)"))?;
    Ok(Some(n.to_string()))
}

fn validate_label(raw: &str) -> anyhow::Result<String> {
    let raw = raw.trim();
    let label = if raw.is_empty() {
        format!("ui-{}", SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs()))
    } else { raw.to_string() };
    if label.is_empty() || label == "." || label == ".." || label.len() > 120
        || !label.chars().all(|c| c.is_ascii_alphanumeric() || "._-".contains(c))
    {
        bail!("label may only contain ASCII letters, digits, '.', '_' and '-' (1..120 chars)");
    }
    Ok(label)
}

/// Validate a UI configuration and build the exact `bench` command. This function performs no GPU or model work.
pub fn validate_config(cfg: &UiConfig) -> anyhow::Result<Plan> {
    let model = cfg.model.trim();
    if model.is_empty() { bail!("model GGUF path is required"); }
    let model_path = Path::new(model);
    if !model_path.is_file() { bail!("model file not found: {}", model_path.display()); }

    let ple = cfg.ple.trim();
    if !ple.is_empty() && !Path::new(ple).is_file() {
        bail!("PLE/Engram GGUF file not found: {ple}");
    }

    let device = cfg.device.trim();
    if device.is_empty() { bail!("device list is required (for example `1:hip,0:cuda` or `0`)") }
    let specs = DeviceSpec::parse_list(device)?;
    let backend_raw = cfg.backend.trim();
    let backend = (!backend_raw.is_empty()).then(|| backend_raw.to_string());
    backend::validate_specs(&specs, backend.as_deref())?;
    let device_specs: Vec<Json> = specs.iter().map(|s| json!({
        "index": s.index,
        "backend": s.backend.map(|b| b.as_str()),
        "text": s.to_string(),
    })).collect();

    let split_raw = cfg.split.trim();
    let split = if split_raw.is_empty() {
        None
    } else {
        if specs.len() < 2 { bail!("--split requires at least two devices"); }
        Some(crate::gpu_model::split_shares(split_raw, specs.len())?)
    };

    let chunk = validate_chunk(&cfg.chunk)?;
    if cfg.ctx == 0 { bail!("ctx must be positive"); }
    let vram_margin = validate_margin(&cfg.vram_margin)?;
    let pp = validate_pp(&cfg.pp)?;
    if cfg.tg == 0 { bail!("tg must be positive"); }
    if cfg.reps == 0 { bail!("reps must be positive"); }
    let label = validate_label(&cfg.label)?;

    let out_dir = PathBuf::from("target").join("p1-bench").join(&label);
    let json_out = out_dir.join("bench.json");
    let (trace_json, trace_stream) = if cfg.trace {
        (Some(out_dir.join("trace.json")), Some(out_dir.join("trace.ndjson")))
    } else { (None, None) };

    let mut args = vec![
        "bench".to_string(), "--model".into(), model.to_string(), "--gpu".into(),
        "--device".into(), device.to_string(), "--pp".into(),
        pp.iter().map(usize::to_string).collect::<Vec<_>>().join(","),
        "--tg".into(), cfg.tg.to_string(), "--reps".into(), cfg.reps.to_string(),
        "--ctx".into(), cfg.ctx.to_string(), "--json-out".into(), json_out.display().to_string(),
    ];
    if !ple.is_empty() { args.push("--ple".into()); args.push(ple.to_string()); }
    if let Some(b) = &backend { args.push("--backend".into()); args.push(b.clone()); }
    if !split_raw.is_empty() { args.push("--split".into()); args.push(split_raw.to_string()); }
    if let Some(c) = &chunk { args.push("--chunk".into()); args.push(c.clone()); }
    if !vram_margin.is_empty() { args.push("--vram-margin".into()); args.push(vram_margin.clone()); }
    if let Some(p) = &trace_json { args.push("--trace-json".into()); args.push(p.display().to_string()); }

    let mut warnings = Vec::new();
    if cfg.trace {
        warnings.push("Trace par couche/device activée : les barrières de trace ralentissent le run et ses débits ne sont pas comparables à un run sans trace.".into());
    }
    if chunk.is_none() {
        warnings.push("Aucun --chunk fourni : le binaire utilise le chunk calibré ou 4096 par défaut.".into());
    }
    if out_dir.exists() {
        warnings.push(format!("Le dossier de sortie existe déjà : {}", out_dir.display()));
    }

    let exe = std::env::current_exe().map(|p| p.display().to_string()).unwrap_or_else(|_| "rustingstrata".into());
    let command = command_line(&exe, &args);
    Ok(Plan {
        model: model.to_string(), ple: (!ple.is_empty()).then(|| ple.to_string()), device: device.to_string(),
        backend, device_specs, split, chunk, ctx: cfg.ctx, vram_margin: (!vram_margin.is_empty()).then_some(vram_margin),
        pp, tg: cfg.tg, reps: cfg.reps, trace: cfg.trace, label, out_dir: out_dir.display().to_string(),
        json_out: json_out.display().to_string(), trace_json: trace_json.map(|p| p.display().to_string()),
        trace_stream: trace_stream.map(|p| p.display().to_string()), args, command, warnings,
    })
}

fn inspect_one(path: &Path) -> anyhow::Result<Json> {
    if !path.is_file() { bail!("file not found: {}", path.display()); }
    let size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    let g = Gguf::head(path).with_context(|| format!("reading GGUF header {}", path.display()))?;
    let meta = &g.meta;
    let s = |k: &str| meta.get(k).and_then(|v| v.as_str()).map(str::to_string);
    let u = |k: &str| meta.get(k).and_then(|v| v.as_u64());
    let arch = s("general.architecture").unwrap_or_default();
    let key = |suffix: &str| if arch.is_empty() { suffix.to_string() } else { format!("{arch}.{suffix}") };
    let types: Vec<String> = {
        let mut m = std::collections::BTreeMap::<u32, usize>::new();
        for t in g.tensors.values() { *m.entry(t.ty).or_default() += 1; }
        m.into_iter().map(|(k, n)| format!("type {k}: {n}")).collect()
    };
    Ok(json!({
        "path": path.display().to_string(),
        "size_bytes": size,
        "architecture": arch,
        "name": s("general.name"),
        "file_type": s("general.file_type").or_else(|| u("general.file_type").map(|v| v.to_string())),
        "context_length": u(&key("context_length")),
        "block_count": u(&key("block_count")),
        "embedding_length": u(&key("embedding_length")),
        "nextn_predict_layers": u(&key("nextn_predict_layers")),
        "tensor_count": g.tensors.len(),
        "has_ple_tensor": g.tensors.contains_key("per_layer_token_embd.weight"),
        "has_mtp_head": g.is_mtp_head(),
        "tensor_types": types,
    }))
}

/// Small device inventory, cached in the UI state. Does not compile kernels or open a model.
fn collect_devices() -> Json {
    let mut out = json!({"hip": [], "cuda": [], "errors": {}});
    match crate::hip::Gpu::inventory() {
        Ok(v) => out["hip"] = json!(v),
        Err(e) => out["errors"]["hip"] = json!(format!("{e:#}")),
    }
    match crate::cuda::inventory() {
        Ok(v) => out["cuda"] = json!(v),
        Err(e) => out["errors"]["cuda"] = json!(format!("{e:#}")),
    }
    out["unix_time"] = json!(SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs()));
    out
}

fn now_secs() -> u64 { SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs()) }

fn push_json(q: &mut VecDeque<Json>, v: Json, keep: usize) {
    q.push_back(v);
    while q.len() > keep { q.pop_front(); }
}

/// Shared UI/job state. The child process handle lives behind its own mutex so stop/status checks never hold the
/// state lock while waiting.
pub struct UiState {
    models_dir: Option<PathBuf>,
    devices: Option<Json>,
    status: String,
    version: u64,
    config: UiConfig,
    plan: Option<Plan>,
    logs: VecDeque<String>,
    events: VecDeque<Json>,
    trace: VecDeque<Json>,
    trace_count: usize,
    result: Option<Json>,
    error: Option<String>,
    exit_code: Option<i32>,
    pid: Option<u32>,
    started_at: Option<u64>,
    finished_at: Option<u64>,
    out_dir: Option<String>,
    json_out: Option<String>,
    trace_json: Option<String>,
    trace_stream: Option<String>,
    child: Arc<Mutex<Option<Child>>>,
    stop_requested: Arc<AtomicBool>,
}

impl UiState {
    pub fn new(models_dir: Option<PathBuf>) -> Self {
        Self {
            models_dir, devices: None, status: "idle".into(), version: 0, config: UiConfig::default(),
            plan: None, logs: VecDeque::new(), events: VecDeque::new(), trace: VecDeque::new(),
            trace_count: 0, result: None, error: None, exit_code: None, pid: None, started_at: None,
            finished_at: None, out_dir: None, json_out: None, trace_json: None, trace_stream: None,
            child: Arc::new(Mutex::new(None)), stop_requested: Arc::new(AtomicBool::new(false)),
        }
    }

    fn touch(&mut self) { self.version = self.version.wrapping_add(1); }

    fn snapshot(&self) -> Json {
        json!({
            "status": self.status,
            "version": self.version,
            "pid": self.pid,
            "config": self.config,
            "plan": self.plan,
            "logs": self.logs.iter().cloned().collect::<Vec<_>>(),
            "events": self.events.iter().cloned().collect::<Vec<_>>(),
            "trace": self.trace.iter().cloned().collect::<Vec<_>>(),
            "trace_count": self.trace_count,
            "result": self.result,
            "error": self.error,
            "exit_code": self.exit_code,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "out_dir": self.out_dir,
            "json_out": self.json_out,
            "trace_json": self.trace_json,
            "trace_stream": self.trace_stream,
            "devices": self.devices,
        })
    }
}

fn push_log(state: &Arc<Mutex<UiState>>, line: &str) {
    let line = line.trim_end_matches(['\r', '\n']).to_string();
    if line.is_empty() { return; }
    let mut st = state.lock().unwrap_or_else(|e| e.into_inner());
    st.logs.push_back(line.clone());
    while st.logs.len() > LOG_KEEP { st.logs.pop_front(); }
    let lower = line.to_ascii_lowercase();
    if lower.contains("error:") || lower.contains("out of memory") || lower.contains("oom") {
        st.error = Some(line.clone());
    }
    let event = if lower.contains("bench progress:") {
        Some(json!({"kind": "progress", "line": line}))
    } else if line.contains("prefill") && line.contains("decode") && line.contains("tok/s") {
        Some(json!({"kind": "result", "line": line}))
    } else if lower.contains("gpu memory:") || lower.contains("settings:") || lower.contains("expert ") {
        Some(json!({"kind": "info", "line": line}))
    } else { None };
    if let Some(e) = event {
        push_json(&mut st.events, e, EVENT_KEEP);
    }
    st.touch();
}

fn push_trace(state: &Arc<Mutex<UiState>>, event: Json) {
    let mut st = state.lock().unwrap_or_else(|e| e.into_inner());
    push_json(&mut st.trace, event, TRACE_KEEP);
    st.trace_count += 1;
    st.touch();
}

fn spawn_line_reader<R: Read + Send + 'static>(r: R, state: Arc<Mutex<UiState>>) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        let reader = BufReader::new(r);
        for line in reader.lines() {
            match line {
                Ok(line) => push_log(&state, &line),
                Err(_) => break,
            }
        }
    })
}

fn spawn_trace_reader(path: PathBuf, state: Arc<Mutex<UiState>>, stop: Arc<AtomicBool>) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        use std::io::{Seek, SeekFrom};
        let mut offset = 0u64;
        loop {
            if let Ok(mut f) = std::fs::File::open(&path) {
                let _ = f.seek(SeekFrom::Start(offset));
                let mut reader = BufReader::new(f);
                let mut line = String::new();
                loop {
                    line.clear();
                    match reader.read_line(&mut line) {
                        Ok(0) => break,
                        Ok(n) => {
                            offset += n as u64;
                            if let Ok(v) = serde_json::from_str::<Json>(line.trim()) { push_trace(&state, v); }
                        }
                        Err(_) => break,
                    }
                }
            }
            if stop.load(Ordering::Relaxed) { break; }
            std::thread::sleep(Duration::from_millis(100));
        }
    })
}

fn spawn_job(state: Arc<Mutex<UiState>>, plan: Plan, cfg: UiConfig) -> anyhow::Result<u32> {
    let out_dir = PathBuf::from(&plan.out_dir);
    std::fs::create_dir_all(&out_dir).with_context(|| format!("creating {}", out_dir.display()))?;
    let exe = std::env::current_exe().context("current executable")?;
    let mut cmd = Command::new(exe);
    cmd.args(&plan.args);
    cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    cmd.env("STRATA_BENCH_PROGRESS", "1");
    if let Some(stream) = &plan.trace_stream { cmd.env("STRATA_TRACE_STREAM", stream); }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    let mut child = cmd.spawn().context("spawning bench child")?;
    let pid = child.id();
    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    let child_slot = {
        let mut st = state.lock().unwrap_or_else(|e| e.into_inner());
        st.status = "running".into();
        st.config = cfg;
        st.plan = Some(plan.clone());
        st.logs.clear();
        st.events.clear();
        st.trace.clear();
        st.trace_count = 0;
        st.result = None;
        st.error = None;
        st.exit_code = None;
        st.pid = Some(pid);
        st.started_at = Some(now_secs());
        st.finished_at = None;
        st.out_dir = Some(plan.out_dir.clone());
        st.json_out = Some(plan.json_out.clone());
        st.trace_json = plan.trace_json.clone();
        st.trace_stream = plan.trace_stream.clone();
        st.stop_requested.store(false, Ordering::Relaxed);
        st.touch();
        st.child.clone()
    };
    *child_slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(child);

    let stdout_handle = stdout.map(|r| spawn_line_reader(r, state.clone()));
    let stderr_handle = stderr.map(|r| spawn_line_reader(r, state.clone()));
    let trace_stop = Arc::new(AtomicBool::new(false));
    let trace_handle = plan.trace_stream.as_ref().map(|p| spawn_trace_reader(PathBuf::from(p), state.clone(), trace_stop.clone()));
    let stop_requested = {
        let st = state.lock().unwrap_or_else(|e| e.into_inner());
        st.stop_requested.clone()
    };
    let state_mon = state.clone();
    std::thread::spawn(move || {
        let status = loop {
            let r = {
                let mut slot = child_slot.lock().unwrap_or_else(|e| e.into_inner());
                match slot.as_mut() {
                    Some(c) => c.try_wait(),
                    None => Ok(None),
                }
            };
            match r {
                Ok(Some(s)) => break Some(s),
                Ok(None) => std::thread::sleep(Duration::from_millis(100)),
                Err(e) => {
                    push_log(&state_mon, &format!("error: waiting for bench child: {e}"));
                    break None;
                }
            }
        };
        let _ = child_slot.lock().unwrap_or_else(|e| e.into_inner()).take();
        trace_stop.store(true, Ordering::Relaxed);
        if let Some(h) = stdout_handle { let _ = h.join(); }
        if let Some(h) = stderr_handle { let _ = h.join(); }
        if let Some(h) = trace_handle { let _ = h.join(); }
        let mut st = state_mon.lock().unwrap_or_else(|e| e.into_inner());
        let stopped = stop_requested.load(Ordering::Relaxed);
        let success = status.as_ref().is_some_and(|s| s.success());
        let code = status.and_then(|s| s.code());
        st.status = if stopped { "stopped".into() } else if success { "finished".into() } else { "failed".into() };
        st.exit_code = code;
        st.finished_at = Some(now_secs());
        if !stopped && !success && st.error.is_none() {
            st.error = Some(format!("bench exited with status {code:?}"));
        }
        if let Some(path) = &st.json_out {
            if let Ok(text) = std::fs::read_to_string(path) {
                if let Ok(v) = serde_json::from_str::<Json>(&text) { st.result = Some(v); }
            }
        }
        if let Some(dir) = &st.out_dir {
            let log_text = st.logs.iter().cloned().collect::<Vec<_>>().join("\n");
            let _ = std::fs::write(Path::new(dir).join("run.log"), log_text);
        }
        st.touch();
    });
    Ok(pid)
}

fn query_param<'a>(query: &'a str, key: &str) -> Option<&'a str> {
    query.split('&').find_map(|kv| {
        let (k, v) = kv.split_once('=')?;
        (k == key).then_some(v)
    })
}

fn respond(stream: &mut TcpStream, status: &str, ty: &str, body: &str) {
    let _ = write!(stream, "HTTP/1.1 {status}\r\nContent-Type: {ty}\r\nCache-Control: no-store\r\nConnection: close\r\nX-Frame-Options: DENY\r\nContent-Length: {}\r\n\r\n{body}", body.len());
    let _ = stream.flush();
}

fn respond_json(stream: &mut TcpStream, status: &str, body: Json) {
    let s = serde_json::to_string(&body).unwrap_or_else(|_| "{}".into());
    respond(stream, status, "application/json; charset=utf-8", &s);
}

fn handle_conn(mut stream: TcpStream, state: Arc<Mutex<UiState>>, stop: Arc<AtomicBool>) {
    // A socket accepted from a non-blocking listener can inherit non-blocking mode on Windows; reads must block
    // while the request headers/body arrive.
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));
    let mut reader = match stream.try_clone() {
        Ok(s) => BufReader::new(s),
        Err(_) => return,
    };
    let req = match serve::read_request(&mut reader) {
        Ok(r) => r,
        Err(e) => { respond_json(&mut stream, "400 Bad Request", json!({"ok": false, "error": format!("{e:#}")})); return; }
    };
    let route = req.path.split('?').next().unwrap_or("/");
    let query = req.path.split_once('?').map(|(_, q)| q).unwrap_or("");
    match (req.method.as_str(), route) {
        ("GET", "/") => respond(&mut stream, "200 OK", "text/html; charset=utf-8", PAGE),
        ("GET", "/api/state") => {
            let snap = state.lock().unwrap_or_else(|e| e.into_inner()).snapshot();
            respond_json(&mut stream, "200 OK", snap);
        }
        ("GET", "/api/events") => {
            if write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\nX-Accel-Buffering: no\r\n\r\n").is_err() { return; }
            let _ = stream.flush();
            let mut last_version = u64::MAX;
            let mut last_sent = Instant::now() - Duration::from_secs(10);
            loop {
                if stop.load(Ordering::Relaxed) { break; }
                let (version, snap) = {
                    let st = state.lock().unwrap_or_else(|e| e.into_inner());
                    (st.version, st.snapshot())
                };
                if version != last_version || last_sent.elapsed() >= Duration::from_secs(5) {
                    let s = serde_json::to_string(&snap).unwrap_or_else(|_| "{}".into());
                    if write!(stream, "event: state\ndata: {s}\n\n").is_err() { break; }
                    if stream.flush().is_err() { break; }
                    last_version = version;
                    last_sent = Instant::now();
                }
                std::thread::sleep(Duration::from_millis(100));
            }
        }
        ("GET", "/api/devices") => {
            let refresh = query_param(query, "refresh").is_some_and(|v| v == "1" || v == "true");
            let cached = {
                let st = state.lock().unwrap_or_else(|e| e.into_inner());
                if refresh { None } else { st.devices.clone() }
            };
            let devs = match cached {
                Some(d) => d,
                None => {
                    let d = collect_devices();
                    let mut st = state.lock().unwrap_or_else(|e| e.into_inner());
                    st.devices = Some(d.clone());
                    st.touch();
                    d
                }
            };
            respond_json(&mut stream, "200 OK", json!({"ok": true, "devices": devs}));
        }
        ("GET", "/api/models") => {
            let dir = query_param(query, "dir").map(PathBuf::from).or_else(|| {
                state.lock().unwrap_or_else(|e| e.into_inner()).models_dir.clone()
            });
            let mut models = Vec::new();
            if let Some(dir) = &dir {
                if dir.is_dir() {
                    for (name, path, size) in serve::list_models(dir) {
                        models.push(json!({"name": name, "path": path.display().to_string(), "size": size}));
                    }
                }
            }
            respond_json(&mut stream, "200 OK", json!({"ok": true, "dir": dir.as_ref().map(|d| d.display().to_string()), "models": models}));
        }
        ("POST", "/api/inspect") => {
            let body: Json = match serde_json::from_slice(&req.body) {
                Ok(v) => v,
                Err(e) => { respond_json(&mut stream, "400 Bad Request", json!({"ok": false, "error": format!("invalid JSON: {e}")})); return; }
            };
            let model = body.get("model").and_then(|v| v.as_str()).unwrap_or("").trim();
            if model.is_empty() { respond_json(&mut stream, "400 Bad Request", json!({"ok": false, "error": "model path is required"})); return; }
            let model_res = inspect_one(Path::new(model));
            let ple = body.get("ple").and_then(|v| v.as_str()).unwrap_or("").trim();
            let (ple_json, ple_error) = if ple.is_empty() {
                (None, None)
            } else {
                match inspect_one(Path::new(ple)) {
                    Ok(v) => (Some(v), None),
                    Err(e) => (None, Some(format!("{e:#}"))),
                }
            };
            match model_res {
                Ok(m) => respond_json(&mut stream, "200 OK", json!({
                    "ok": true, "model": m, "ple": ple_json, "ple_error": ple_error,
                })),
                Err(e) => respond_json(&mut stream, "400 Bad Request", json!({"ok": false, "error": format!("{e:#}")})),
            }
        }
        ("POST", "/api/plan") => {
            let cfg: UiConfig = match serde_json::from_slice(&req.body) {
                Ok(c) => c,
                Err(e) => { respond_json(&mut stream, "400 Bad Request", json!({"ok": false, "error": format!("invalid config JSON: {e}")})); return; }
            };
            match validate_config(&cfg) {
                Ok(plan) => {
                    let mut st = state.lock().unwrap_or_else(|e| e.into_inner());
                    st.config = cfg;
                    st.plan = Some(plan.clone());
                    st.touch();
                    drop(st);
                    respond_json(&mut stream, "200 OK", json!({"ok": true, "plan": plan}));
                }
                Err(e) => respond_json(&mut stream, "400 Bad Request", json!({"ok": false, "error": format!("{e:#}")})),
            }
        }
        ("POST", "/api/launch") => {
            let cfg: UiConfig = match serde_json::from_slice(&req.body) {
                Ok(c) => c,
                Err(e) => { respond_json(&mut stream, "400 Bad Request", json!({"ok": false, "error": format!("invalid config JSON: {e}")})); return; }
            };
            let plan = match validate_config(&cfg) {
                Ok(p) => p,
                Err(e) => { respond_json(&mut stream, "400 Bad Request", json!({"ok": false, "error": format!("{e:#}")})); return; }
            };
            {
                let st = state.lock().unwrap_or_else(|e| e.into_inner());
                if st.status == "running" || st.status == "stopping" {
                    respond_json(&mut stream, "409 Conflict", json!({"ok": false, "error": "a benchmark is already running"}));
                    return;
                }
            }
            match spawn_job(state.clone(), plan.clone(), cfg) {
                Ok(pid) => respond_json(&mut stream, "200 OK", json!({"ok": true, "pid": pid, "plan": plan})),
                Err(e) => {
                    let mut st = state.lock().unwrap_or_else(|e| e.into_inner());
                    st.status = "failed".into();
                    st.error = Some(format!("{e:#}"));
                    st.touch();
                    drop(st);
                    respond_json(&mut stream, "500 Internal Server Error", json!({"ok": false, "error": format!("{e:#}")}));
                }
            }
        }
        ("POST", "/api/stop") => {
            let child_arc = state.lock().unwrap_or_else(|e| e.into_inner()).child.clone();
            let killed = {
                let mut slot = child_arc.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(child) = slot.as_mut() {
                    let _ = child.kill();
                    true
                } else { false }
            };
            if killed {
                let mut st = state.lock().unwrap_or_else(|e| e.into_inner());
                st.stop_requested.store(true, Ordering::Relaxed);
                if st.status == "running" { st.status = "stopping".into(); }
                st.touch();
                respond_json(&mut stream, "200 OK", json!({"ok": true, "stopping": true}));
            } else {
                respond_json(&mut stream, "409 Conflict", json!({"ok": false, "error": "no running benchmark"}));
            }
        }
        _ => respond_json(&mut stream, "404 Not Found", json!({"ok": false, "error": "not found"})),
    }
}

/// Serve the local UI until the process is stopped. `addr` is normally `127.0.0.1:<port>`; port 0 asks the OS for
/// an ephemeral port and the actual URL is printed.
pub fn run(addr: &str, models_dir: Option<PathBuf>, open: bool) -> anyhow::Result<()> {
    let listener = TcpListener::bind(addr).with_context(|| format!("binding UI address {addr}"))?;
    let local = listener.local_addr()?;
    let url = format!("http://{local}/");
    println!("StrataMix UI: {url}");
    println!("  aucun benchmark n'est lancé avant un clic explicite sur « Lancer le benchmark »");
    if open { let _ = open_browser(&url); }
    let state = Arc::new(Mutex::new(UiState::new(models_dir)));
    serve_listener(listener, state, Arc::new(AtomicBool::new(false)))
}

fn serve_listener(listener: TcpListener, state: Arc<Mutex<UiState>>, stop: Arc<AtomicBool>) -> anyhow::Result<()> {
    listener.set_nonblocking(true)?;
    while !stop.load(Ordering::Relaxed) {
        match listener.accept() {
            Ok((stream, _)) => {
                let state = state.clone();
                let stop = stop.clone();
                std::thread::spawn(move || handle_conn(stream, state, stop));
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => std::thread::sleep(Duration::from_millis(20)),
            Err(e) => return Err(e).context("UI accept"),
        }
    }
    Ok(())
}

fn open_browser(url: &str) -> anyhow::Result<()> {
    #[cfg(target_os = "windows")]
    { Command::new("cmd").args(["/C", "start", "", url]).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).spawn()?; }
    #[cfg(target_os = "macos")]
    { Command::new("open").arg(url).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).spawn()?; }
    #[cfg(all(unix, not(target_os = "macos")))]
    { Command::new("xdg-open").arg(url).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).spawn()?; }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;

    fn temp_model() -> PathBuf {
        let p = std::env::temp_dir().join(format!("strata-ui-model-{}.gguf", std::process::id()));
        std::fs::write(&p, b"GGUF").unwrap();
        p
    }

    #[test]
    fn validates_mixed_split_plan_without_launching() {
        let model = temp_model();
        let cfg = UiConfig {
            model: model.display().to_string(),
            device: "1:hip,0:cuda".into(),
            split: "30,70".into(),
            chunk: "512".into(),
            ctx: 32896,
            vram_margin: "512".into(),
            pp: "512,4096,32768".into(),
            tg: 128,
            reps: 3,
            trace: false,
            label: "ui-test-plan".into(),
            ..Default::default()
        };
        let plan = validate_config(&cfg).unwrap();
        assert_eq!(plan.device_specs.len(), 2);
        assert_eq!(plan.device_specs[0]["backend"], "hip");
        assert_eq!(plan.device_specs[1]["backend"], "cuda");
        assert_eq!(plan.split, Some(vec![30.0, 70.0]));
        assert_eq!(plan.pp, vec![512, 4096, 32768]);
        assert!(plan.args.contains(&"bench".into()));
        assert!(plan.args.contains(&"1:hip,0:cuda".into()));
        assert!(plan.args.contains(&"512,4096,32768".into()));
        assert!(plan.args.contains(&"--chunk".into()));
        assert!(plan.args.contains(&"512".into()));
        assert!(!plan.args.contains(&"--trace-json".into()));
        assert_eq!(plan.out_dir.replace('\\', "/"), "target/p1-bench/ui-test-plan");
        assert!(plan.command.contains("bench"));
        let _ = std::fs::remove_file(model);
    }

    #[test]
    fn rejects_bad_configs_without_gpu_work() {
        let base = UiConfig { model: "missing-model.gguf".into(), ..Default::default() };
        assert!(validate_config(&base).is_err());
        let model = temp_model();
        let ok = UiConfig { model: model.display().to_string(), ..Default::default() };
        assert!(validate_config(&ok).is_ok());
        let bad_device = UiConfig { model: model.display().to_string(), device: "0:hip,1:hip".into(), ..Default::default() };
        assert!(validate_config(&bad_device).is_err());
        let bad_pp = UiConfig { model: model.display().to_string(), pp: "512,0".into(), ..Default::default() };
        assert!(validate_config(&bad_pp).is_err());
        let bad_chunk = UiConfig { model: model.display().to_string(), chunk: "abc".into(), ..Default::default() };
        assert!(validate_config(&bad_chunk).is_err());
        let bad_label = UiConfig { model: model.display().to_string(), label: "../x".into(), ..Default::default() };
        assert!(validate_config(&bad_label).is_err());
        let _ = std::fs::remove_file(model);
    }

    #[test]
    fn trace_plan_writes_stream_and_warns() {
        let model = temp_model();
        let cfg = UiConfig {
            model: model.display().to_string(), trace: true, label: "ui-test-trace".into(), ..Default::default()
        };
        let plan = validate_config(&cfg).unwrap();
        assert!(plan.trace);
        assert!(plan.args.contains(&"--trace-json".into()));
        assert!(plan.trace_stream.is_some());
        assert!(plan.warnings.iter().any(|w| w.contains("Trace")));
        let _ = std::fs::remove_file(model);
    }

    fn spawn_test_server() -> (std::net::SocketAddr, Arc<AtomicBool>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let state = Arc::new(Mutex::new(UiState::new(None)));
        let stop = Arc::new(AtomicBool::new(false));
        let stop2 = stop.clone();
        std::thread::spawn(move || { let _ = serve_listener(listener, state, stop2); });
        (addr, stop)
    }

    fn http(addr: std::net::SocketAddr, req: &str) -> String {
        let mut s = TcpStream::connect(addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        s.write_all(req.as_bytes()).unwrap();
        s.flush().unwrap();
        let mut out = String::new();
        let _ = s.read_to_string(&mut out);
        out
    }

    #[test]
    fn http_and_sse_endpoints_work_on_ephemeral_port() {
        let (addr, stop) = spawn_test_server();
        let page = http(addr, "GET / HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
        assert!(page.starts_with("HTTP/1.1 200 OK"));
        assert!(page.contains("StrataMix"));
        let state = http(addr, "GET /api/state HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
        assert!(state.contains("\"status\":\"idle\""));

        let model = temp_model();
        let body = json!({"model": model.display().to_string(), "device": "1:hip,0:cuda", "pp": "512,4096", "label": "ui-http-test"}).to_string();
        let plan = http(addr, &format!("POST /api/plan HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", body.len(), body));
        assert!(plan.starts_with("HTTP/1.1 200 OK"), "{plan}");
        assert!(plan.contains("\"ok\":true"));
        assert!(plan.contains("1:hip,0:cuda"));

        let bad_launch = http(addr, "POST /api/launch HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}");
        assert!(bad_launch.starts_with("HTTP/1.1 400 Bad Request"), "{bad_launch}");
        let stop_resp = http(addr, "POST /api/stop HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}");
        assert!(stop_resp.starts_with("HTTP/1.1 409 Conflict"), "{stop_resp}");

        let sse = http(addr, "GET /api/events HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
        assert!(sse.starts_with("HTTP/1.1 200 OK"));
        assert!(sse.contains("text/event-stream"));
        assert!(sse.contains("event: state"));
        assert!(sse.contains("data: "));
        stop.store(true, Ordering::Relaxed);
        let _ = std::fs::remove_file(model);
    }
}
