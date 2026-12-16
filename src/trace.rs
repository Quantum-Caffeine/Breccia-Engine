//! Opt-in per-layer/device trace for StrataMix P1.3.
//!
//! `STRATA_TRACE_JSON=/path` or `rustingstrata bench --trace-json /path` enables it. The main `GpuModel`
//! prefill and decode paths synchronize around each layer and append a `strata.trace.v1` JSON document when
//! the benchmark finishes. The barriers are diagnostic: they serialize layers and change overlap, so traced
//! throughput is not comparable to an uninstrumented run.

use crate::backend::Backend;
use serde::Serialize;
use std::io::Write;
use std::path::Path;
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

static PATH: LazyLock<Mutex<Option<String>>> = LazyLock::new(|| {
    Mutex::new(std::env::var("STRATA_TRACE_JSON").ok().map(|p| p.trim().to_owned()).filter(|p| !p.is_empty()))
});

/// Optional live NDJSON stream (`STRATA_TRACE_STREAM`), used by the local UI to display layer/device events while a
/// benchmark runs. The final `strata.trace.v1` document still goes to `STRATA_TRACE_JSON`/`--trace-json`.
static STREAM_PATH: LazyLock<Mutex<Option<String>>> = LazyLock::new(|| {
    Mutex::new(std::env::var("STRATA_TRACE_STREAM").ok().map(|p| p.trim().to_owned()).filter(|p| !p.is_empty()))
});
static STREAM_FILE: LazyLock<Mutex<Option<std::fs::File>>> = LazyLock::new(|| Mutex::new(None));

fn append_stream(event: &Event) {
    let path = STREAM_PATH.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let Some(path) = path else { return };
    let mut guard = STREAM_FILE.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        let p = Path::new(&path);
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() { let _ = std::fs::create_dir_all(parent); }
        }
        match std::fs::OpenOptions::new().create(true).append(true).open(p) {
            Ok(f) => *guard = Some(f),
            Err(_) => return,
        }
    }
    if let Ok(mut line) = serde_json::to_string(event) {
        line.push('\n');
        if let Some(f) = guard.as_mut() {
            let _ = f.write_all(line.as_bytes());
            let _ = f.flush();
        }
    }
}

pub fn on() -> bool {
    PATH.lock().unwrap_or_else(|e| e.into_inner()).is_some()
}

pub fn path() -> Option<String> {
    PATH.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

pub fn set_path(path: Option<&str>) {
    *PATH.lock().unwrap_or_else(|e| e.into_inner()) = path.map(str::to_owned).filter(|p| !p.is_empty());
}

#[derive(Default)]
struct State {
    events: Vec<Event>,
    pp: Option<usize>,
    rep: Option<usize>,
    stage: Option<String>,
}

static STATE: LazyLock<Mutex<State>> = LazyLock::new(|| Mutex::new(State::default()));

#[derive(Clone, Serialize)]
struct Event {
    seq: u64,
    kind: &'static str,
    phase: &'static str,
    backend: String,
    device: String,
    part_first_layer: usize,
    part_layers: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    layer: Option<usize>,
    layer_count: usize,
    tokens: usize,
    wall_ms: f64,
    gpu_ms: f64,
    sync_ms: f64,
    copy_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pp: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    rep: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stage: Option<String>,
}

fn ms(d: Duration) -> f64 {
    (d.as_secs_f64() * 1e6).round() / 1e3
}

/// Tag the next events with the benchmark row and stage (`prefill` or `decode`).
pub fn context(pp: Option<usize>, rep: Option<usize>, stage: Option<&str>) {
    let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    st.pp = pp;
    st.rep = rep;
    st.stage = stage.map(str::to_owned);
}

/// Record one traced layer. `gpu` is the time from after the pre-layer barrier to after the post-layer barrier
/// (launch plus device work, including the post barrier), `sync` is the pre- and post-layer barrier time, and
/// `wall` is the full host wall time from before the pre barrier to after the post barrier.
pub fn layer(phase: &'static str, first: usize, part_layers: usize, layer: usize, layer_count: usize,
             tokens: usize, gpu: Duration, sync: Duration, wall: Duration, backend: &dyn Backend) {
    let backend_name = backend.name().to_owned();
    let device = backend.device();
    let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let seq = st.events.len() as u64 + 1;
    let (pp, rep, stage) = (st.pp, st.rep, st.stage.clone());
    let event = Event {
        seq, kind: "layer", phase, backend: backend_name, device, part_first_layer: first, part_layers,
        layer: Some(layer), layer_count, tokens, wall_ms: ms(wall), gpu_ms: ms(gpu), sync_ms: ms(sync),
        copy_ms: 0.0, pp, rep, stage,
    };
    st.events.push(event.clone());
    drop(st);
    append_stream(&event);
}

/// Record the boundary between two parts of a device split: `wall` is the part's forward plus sync, `sync` is
/// the barrier wait, and `copy` is the host transfer and next-part input setup.
pub fn split(phase: &'static str, first: usize, part_layers: usize, tokens: usize,
             wall: Duration, sync: Duration, copy: Duration, backend: &dyn Backend) {
    let backend_name = backend.name().to_owned();
    let device = backend.device();
    let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let seq = st.events.len() as u64 + 1;
    let (pp, rep, stage) = (st.pp, st.rep, st.stage.clone());
    let event = Event {
        seq, kind: "split", phase, backend: backend_name, device, part_first_layer: first, part_layers,
        layer: None, layer_count: part_layers, tokens, wall_ms: ms(wall), gpu_ms: 0.0, sync_ms: ms(sync),
        copy_ms: ms(copy), pp, rep, stage,
    };
    st.events.push(event.clone());
    drop(st);
    append_stream(&event);
}

fn record(events: &[Event], unix_time: u64) -> serde_json::Value {
    serde_json::json!({
        "schema": "strata.trace.v1",
        "unix_time": unix_time,
        "instrumentation": {
            "source": "GpuModel::forward + GpuModel::prefill_chunk_to + split boundaries",
            "barrier": "one device sync before and after each traced layer",
            "caveat": "traced timings include explicit barriers and are not comparable to an uninstrumented benchmark",
        },
        "events": events,
    })
}

pub fn write_to(path: &Path) -> anyhow::Result<()> {
    let events = {
        let st = STATE.lock().unwrap_or_else(|e| e.into_inner());
        st.events.clone()
    };
    let unix_time = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let mut line = serde_json::to_string(&record(&events, unix_time))?;
    line.push('\n');
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    std::fs::write(path, line)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trace_record_schema_and_event_fields() {
        let event = Event {
            seq: 1, kind: "layer", phase: "decode", backend: "cuda".into(), device: "test gpu".into(),
            part_first_layer: 0, part_layers: 2, layer: Some(1), layer_count: 2, tokens: 1,
            wall_ms: 1.5, gpu_ms: 1.2, sync_ms: 0.3, copy_ms: 0.0, pp: Some(512), rep: Some(0),
            stage: Some("decode".into()),
        };
        let v = record(&[event], 1_762_617_600);
        assert_eq!(v["schema"], "strata.trace.v1");
        assert_eq!(v["events"][0]["kind"], "layer");
        assert_eq!(v["events"][0]["layer"], 1);
        assert_eq!(v["events"][0]["part_layers"], 2);
        assert_eq!(v["events"][0]["pp"], 512);
        let text = serde_json::to_string(&v).unwrap();
        assert!(serde_json::from_str::<serde_json::Value>(&text).is_ok());
    }
}
