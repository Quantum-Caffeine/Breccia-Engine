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
    pub kv: String,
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
            kv: "f16".into(),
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
    let kv = cfg.kv.trim();
    if !kv.is_empty() && !valid_kv(kv) { bail!("invalid kv `{kv}` (f16, q8, q4, q2, turbo4/3/2 or a pair like f16-q8)"); }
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
    if !kv.is_empty() && kv != "f16" { args.push("--kv".into()); args.push(kv.to_string()); }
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

fn valid_kv(s: &str) -> bool {
    let ok = |v: &str| matches!(v, "f16" | "q8" | "q4" | "q2" | "turbo4" | "turbo3" | "turbo2");
    s.split('-').all(|p| ok(p.trim()))
}

fn calibration_path_for(model: &Path, backend: &str, specs: &[DeviceSpec], cache: &Path) -> PathBuf {
    let stem = model.file_stem().and_then(|s| s.to_str()).unwrap_or("model");
    let mut sfx = if backend == "cuda" { String::new() } else { format!("-{backend}") };
    if specs.iter().any(|d| d.backend.is_some()) {
        sfx += &format!("-spec{}", specs.iter().map(|d| format!("-{}-{}", d.index, d.backend.map_or("default", |k| k.as_str()))).collect::<Vec<_>>().join(""));
    } else if specs.len() > 1 {
        sfx += &format!("-dev{}", specs.iter().map(|d| d.index.to_string()).collect::<Vec<_>>().join("-"));
    }
    cache.join(format!("strata-{stem}{sfx}.json"))
}

fn meta_str(meta: &std::collections::BTreeMap<String, crate::gguf::Value>, key: &str) -> Option<String> {
    meta.get(key).and_then(|v| v.as_str()).map(str::to_string)
}

fn meta_u64(meta: &std::collections::BTreeMap<String, crate::gguf::Value>, key: &str) -> Option<u64> {
    meta.get(key).and_then(|v| v.as_u64())
}

fn meta_f32(meta: &std::collections::BTreeMap<String, crate::gguf::Value>, key: &str) -> Option<f32> {
    meta.get(key).and_then(|v| v.as_f32())
}

fn file_mtime_secs(path: &Path) -> Option<u64> {
    std::fs::metadata(path).ok()?.modified().ok()?.duration_since(UNIX_EPOCH).ok().map(|d| d.as_secs())
}

fn parse_margin_values(raw: &str, specs: &[DeviceSpec]) -> Vec<Option<u64>> {
    let raw = raw.trim();
    if raw.is_empty() { return vec![None; specs.len()]; }
    let parts: Vec<&str> = raw.split(',').map(str::trim).filter(|p| !p.is_empty()).collect();
    if parts.len() == 1 && !parts[0].contains(':') {
        let mb = parts[0].parse::<u64>().ok();
        return vec![mb; specs.len()];
    }
    if parts.iter().all(|p| !p.contains(':')) && parts.len() == specs.len() {
        return parts.iter().map(|p| p.parse::<u64>().ok()).collect();
    }
    let mut out = vec![None; specs.len()];
    for p in parts {
        if let Some((idx, mb)) = p.split_once(':') {
            if let (Ok(i), Ok(mb)) = (idx.trim().parse::<usize>(), mb.trim().parse::<u64>()) {
                if let Some(pos) = specs.iter().position(|d| d.index == i) { out[pos] = Some(mb); }
            }
        }
    }
    out
}

fn device_entry<'a>(devices: &'a Json, backend: &str, index: usize) -> Option<&'a Json> {
    let list = devices.get(backend)?.as_array()?;
    list.iter().find(|d| d.get("index").and_then(|v| v.as_u64()) == Some(index as u64))
}

fn tensor_bytes(t: &crate::gguf::TensorInfo) -> Option<u64> {
    let ty = crate::quant::GgmlType::from_u32(t.ty).ok()?;
    let cols = *t.dims.first()?;
    let rows = t.dims.iter().skip(1).product::<u64>();
    let row_bytes = (cols as usize / ty.block_elems()) * ty.block_bytes();
    Some(row_bytes as u64 * rows)
}

/// Build the structured "Configuration et optimisation" report for the selected model. This reads GGUF headers,
/// the calibration file and the cached device inventory only; it never loads weights or opens a GPU runtime.
pub fn profile_for_config(cfg: &UiConfig, devices: Option<&Json>) -> anyhow::Result<Json> {
    let model_path = Path::new(cfg.model.trim());
    if !model_path.is_file() { bail!("model file not found: {}", model_path.display()); }
    let g = Gguf::head(model_path).with_context(|| format!("reading GGUF header {}", model_path.display()))?;
    let meta = &g.meta;
    let arch = meta_str(meta, "general.architecture").unwrap_or_default();
    let name = meta_str(meta, "general.name");
    let key = |suffix: &str| if arch.is_empty() { suffix.to_string() } else { format!("{arch}.{suffix}") };
    let block_count = meta_u64(meta, &key("block_count"));
    let ctx_len = meta_u64(meta, &key("context_length"));
    let expert_count = meta_u64(meta, &key("expert_count"));
    let split_count = meta_u64(meta, "split.count");
    let file_size = std::fs::metadata(model_path).ok().map(|m| m.len());

    let expert_bytes: u64 = g.tensors.values()
        .filter(|t| t.name.ends_with("_exps.weight"))
        .filter_map(tensor_bytes)
        .sum();
    let expert_tensors = g.tensors.values().filter(|t| t.name.ends_with("_exps.weight")).count();
    let expert_partial = split_count.is_some_and(|n| n > 1);
    let support = crate::config::ModelConfig::from_gguf(&g).map(|_| ());

    let specs = DeviceSpec::parse_list(cfg.device.trim())?;
    let explicit_backend = specs.first().and_then(|d| d.backend).map(|b| b.as_str().to_string())
        .or_else(|| (!cfg.backend.trim().is_empty()).then(|| cfg.backend.trim().to_string()));
    let candidates: Vec<String> = match &explicit_backend {
        Some(b) => vec![b.clone()],
        None => vec!["cuda".into(), "vulkan".into(), "hip".into()],
    };
    let cache = crate::expert_cache::cache_dir();
    let mut candidate_info = Vec::new();
    let mut chosen: Option<(String, PathBuf, bool)> = None;
    for b in &candidates {
        let p = calibration_path_for(model_path, b, &specs, &cache);
        let exists = p.is_file();
        candidate_info.push(json!({"backend": b, "path": p.display().to_string(), "exists": exists}));
        if exists && chosen.is_none() { chosen = Some((b.clone(), p, true)); }
    }
    let (profile_backend, profile_path, profile_exists) = chosen.unwrap_or_else(|| {
        let b = candidates.first().cloned().unwrap_or_else(|| "cuda".into());
        let p = calibration_path_for(model_path, &b, &specs, &cache);
        (b, p, false)
    });
    let mut profile_status = "not_found";
    let mut profile_source = "defaults";
    let mut profile_origin = "none";
    let mut profile_warnings: Vec<String> = Vec::new();
    let mut cal: Json = Json::Null;
    if profile_exists {
        match std::fs::read(&profile_path).ok().and_then(|b| serde_json::from_slice::<Json>(&b).ok()) {
            Some(v) => {
                let bytes_ok = v.get("bytes").and_then(|x| x.as_u64()).is_none_or(|n| file_size == Some(n));
                if !bytes_ok {
                    profile_status = "mismatch_bytes";
                    profile_warnings.push(format!("Le profil {} a été mesuré sur un autre fichier (taille différente) : ignoré.", profile_path.display()));
                } else {
                    profile_status = "loaded";
                    profile_source = "calibration_file";
                    profile_origin = if v.get("search").is_some() || v.get("measured").is_some() { "automatic_calibration" } else { "existing_profile" };
                    let gpu = v.get("gpu").and_then(|x| x.as_str()).unwrap_or("");
                    if let Some(dev) = devices.and_then(|d| device_entry(d, &profile_backend, specs[0].index)) {
                        let dev_name = dev.get("name").and_then(|x| x.as_str()).unwrap_or("");
                        if !gpu.is_empty() && !dev_name.is_empty() && gpu != dev_name {
                            profile_status = "mismatch_gpu";
                            profile_warnings.push(format!("Le profil a été mesuré sur « {gpu} », pas sur « {dev_name} » : ignoré par le binaire."));
                        }
                    }
                }
                cal = v;
            }
            None => {
                profile_status = "invalid";
                profile_warnings.push(format!("Impossible de lire le profil {} : JSON invalide.", profile_path.display()));
            }
        }
    }
    let profile_loaded = profile_status == "loaded";

    let expert_profile_path = if !arch.is_empty() {
        let n_layer = block_count.unwrap_or(0);
        let n_expert = expert_count.unwrap_or(0);
        Some(cache.join(format!("profile-{arch}-{n_layer}x{n_expert}-{}.f32", g.tensors.len())))
    } else { None };
    let expert_profile = expert_profile_path.as_ref().map(|p| {
        let exists = p.is_file();
        json!({
            "kind": "routing_profile",
            "status": if exists { "found" } else { "not_found" },
            "source": if exists { "existing_routing_profile" } else { "none" },
            "path": p.display().to_string(),
            "modified_unix": file_mtime_secs(p),
            "size_bytes": std::fs::metadata(p).ok().map(|m| m.len()),
            "path_estimated": expert_partial,
            "note": if expert_partial { "Modèle multi-shard : le nom du profil est calculé depuis le premier shard seulement." } else { "Profil de routage des experts (compteurs f32) ; son contenu n'est pas relu par l'UI." },
        })
    }).unwrap_or(Json::Null);

    let margins = parse_margin_values(&cfg.vram_margin, &specs);
    let mut vram_budget = Vec::new();
    let mut total_resident_estimate: u64 = 0;
    let mut known_budget = false;
    for (i, spec) in specs.iter().enumerate() {
        let backend = spec.backend.map(|b| b.as_str().to_string())
            .or_else(|| explicit_backend.clone())
            .or_else(|| {
                if devices.and_then(|d| device_entry(d, "cuda", spec.index)).is_some() { Some("cuda".into()) }
                else if devices.and_then(|d| device_entry(d, "hip", spec.index)).is_some() { Some("hip".into()) }
                else { None }
            });
        let entry = backend.as_deref().and_then(|b| devices.and_then(|d| device_entry(d, b, spec.index)));
        let free = entry.and_then(|e| e.get("vram_free_bytes")).and_then(|v| v.as_u64());
        let total = entry.and_then(|e| e.get("vram_total_bytes")).and_then(|v| v.as_u64());
        let margin = margins.get(i).copied().flatten().map(|mb| mb * 1024 * 1024);
        let single = specs.len() == 1;
        let dense = if single { file_size.zip((!expert_partial).then_some(expert_bytes)).map(|(f, e)| f.saturating_sub(e)) } else { None };
        let available = if single { free.zip(margin).zip(dense).map(|((f, m), d)| f.saturating_sub(m).saturating_sub(d)) } else { None };
        if let Some(a) = available { total_resident_estimate = total_resident_estimate.saturating_add(a.min(if expert_partial { a } else { expert_bytes })); known_budget = true; }
        vram_budget.push(json!({
            "device": spec.to_string(),
            "backend": backend,
            "index": spec.index,
            "name": entry.and_then(|e| e.get("name")).and_then(|v| v.as_str()),
            "arch": entry.and_then(|e| e.get("arch")).and_then(|v| v.as_str()),
            "vram_free_bytes": free,
            "vram_total_bytes": total,
            "margin_bytes": margin,
            "estimated_dense_bytes": dense,
            "estimated_available_for_experts_bytes": available,
            "provenance": if free.is_some() && margin.is_some() && available.is_some() { "estimated" } else { "unknown" },
            "note": if entry.is_none() { "Device absent de l'inventaire en cache : VRAM inconnue (rafraîchir l'inventaire)." }
                else if !single { "Plusieurs devices : la part du trunk par device n'est pas connue sans chargement." }
                else if expert_partial { "Modèle multi-shard : la taille des experts du premier shard est partielle." }
                else { "Estimation = VRAM libre − marge − (taille du fichier − experts du premier shard)." },
        }));
    }
    let expert_offload = json!({
        "total_expert_bytes": if expert_partial { Json::Null } else { json!(expert_bytes) },
        "first_shard_expert_bytes": expert_bytes,
        "expert_tensor_count": expert_tensors,
        "partial": expert_partial,
        "estimated_resident_bytes": if known_budget && !expert_partial { Some(total_resident_estimate.min(expert_bytes)) } else { None },
        "estimated_offloaded_bytes": if known_budget && !expert_partial { Some(expert_bytes.saturating_sub(total_resident_estimate.min(expert_bytes))) } else { None },
        "actual_resident": Json::Null,
        "provenance": if known_budget && !expert_partial { "estimated" } else { "unknown" },
        "note": if expert_partial { "Modèle multi-shard : la résidence réelle des experts n'est pas déterminable sans chargement ; le premier shard ne donne qu'une borne partielle." }
            else if known_budget { "Estimation avant chargement ; la résidence réelle (slots, offload, swaps) n'est connue qu'après chargement." }
            else { "Résidence des experts inconnue : inventaire devices ou métadonnées insuffisants." },
    });

    let chunk_raw = cfg.chunk.trim();
    let chunk_value = if chunk_raw.is_empty() {
        if profile_loaded { cal.get("chunk").cloned().unwrap_or(json!(4096)) } else { json!(4096) }
    } else if chunk_raw.eq_ignore_ascii_case("dynamic") { json!("dynamic") } else { json!(chunk_raw.parse::<u64>().unwrap_or(0)) };
    let chunk_provenance = if !chunk_raw.is_empty() { "explicit" } else if profile_loaded && cal.get("chunk").is_some() { "calibrated" } else { "default" };
    let chunk_reason = match chunk_provenance {
        "explicit" => "Valeur saisie dans l'interface ou le flag --chunk.",
        "calibrated" => "Valeur lue dans le profil de calibration (le flag --chunk ne la remplace pas).",
        _ => "Aucun chunk explicite ni calibré : le binaire utilise 4096 par défaut.",
    };
    let margin_raw = cfg.vram_margin.trim();
    let margin_provenance = if margin_raw.is_empty() || margin_raw == "512" { "default" } else { "explicit" };
    let kv_raw = cfg.kv.trim();
    let kv_provenance = if kv_raw.is_empty() || kv_raw == "f16" { "default" } else { "explicit" };
    let ctx_provenance = if cfg.ctx == 4096 { "default" } else { "explicit" };
    let split_raw = cfg.split.trim();
    let split_value: Json = if !split_raw.is_empty() {
        match crate::gpu_model::split_shares(split_raw, specs.len()) { Ok(v) => json!(v), Err(_) => json!(split_raw) }
    } else if profile_loaded {
        cal.get("split").cloned().unwrap_or(Json::Null)
    } else { Json::Null };
    let split_provenance = if !split_raw.is_empty() { "explicit" } else if split_value.is_null() { "default" } else { "calibrated" };
    let split_reason = match split_provenance {
        "explicit" => "Parts de couches saisies dans --split.",
        "calibrated" => "Split de couches issu du profil de calibration (mêmes devices/GPU requis).",
        _ => "Aucun split explicite : répartition automatique proportionnelle à la VRAM libre (ou un seul device).",
    };
    let backend_value: Vec<Json> = specs.iter().map(|s| json!({
        "device": s.to_string(),
        "backend": s.backend.map(|b| b.as_str()).or(explicit_backend.as_deref()),
        "provenance": if s.backend.is_some() || explicit_backend.is_some() { "explicit" } else { "default" },
    })).collect();
    let backend_provenance = if specs.iter().any(|s| s.backend.is_some()) || explicit_backend.is_some() { "explicit" } else { "default" };
    let mtp_value = if profile_loaded { cal.get("mtp").cloned().unwrap_or(json!(0)) } else { json!(0) };
    let mtp_provenance = if profile_loaded && cal.get("mtp").is_some() { "calibrated" } else { "default" };
    let short_value = if profile_loaded { cal.get("short").cloned().unwrap_or(json!(32)) } else { json!(32) };
    let short_provenance = if profile_loaded && cal.get("short").is_some() { "calibrated" } else { "default" };
    let threads_value = if profile_loaded { cal.get("threads").cloned().unwrap_or(Json::Null) } else { Json::Null };
    let threads_provenance = if !threads_value.is_null() { "calibrated" } else { "default" };
    let measured_value = cal.get("measured").cloned().unwrap_or(Json::Null);
    let calibration_value = json!({
        "status": profile_status,
        "source": profile_source,
        "origin": profile_origin,
        "path": profile_path.display().to_string(),
    });
    let decisions = vec![
        json!({"key": "backend", "label": "Backend par device", "value": backend_value, "provenance": backend_provenance,
            "reason": if backend_provenance == "explicit" { "Backend fixé par --device INDEX:BACKEND ou --backend." } else { "Aucun backend explicite : le binaire choisit le backend disponible (cuda/vulkan/hip)." }}),
        json!({"key": "split", "label": "Frontière / parts de couches", "value": split_value, "provenance": split_provenance, "reason": split_reason}),
        json!({"key": "chunk", "label": "Chunk prefill", "value": chunk_value, "provenance": chunk_provenance, "reason": chunk_reason,
            "warning": (chunk_provenance == "default").then_some("Chunk non fixé et aucun profil chargé : défaut 4096.")}),
        json!({"key": "mtp", "label": "MTP / brouillons", "value": mtp_value, "provenance": mtp_provenance,
            "reason": if mtp_provenance == "calibrated" { "Nombre de brouillons MTP lu dans le profil calibré." } else { "Valeur par défaut (0) : non calibrée ou absente du profil." }}),
        json!({"key": "short", "label": "Seuil short-prompt", "value": short_value, "provenance": short_provenance,
            "reason": if short_provenance == "calibrated" { "Seuil lu dans le profil calibré." } else { "Seuil par défaut 32 : prompts plus courts préfillés token par token." }}),
        json!({"key": "threads", "label": "Threads CPU", "value": threads_value, "provenance": threads_provenance,
            "reason": if threads_provenance == "calibrated" { "Nombre de threads retenu par la calibration." } else { "Non fixé par le profil : le binaire utilise les cœurs physiques (valeur non affichée avant chargement)." }}),
        json!({"key": "ctx", "label": "Contexte (ctx)", "value": cfg.ctx, "provenance": ctx_provenance,
            "reason": "Contexte alloué par l'interface ; non calibré. Un ctx élevé augmente le KV et peut déclencher plusieurs chunks de prefill."}),
        json!({"key": "kv", "label": "Format KV", "value": kv_raw, "provenance": kv_provenance,
            "reason": if kv_provenance == "default" { "Format KV par défaut du binaire (f16), non exposé comme calibrable." } else { "Format KV saisi explicitement." }}),
        json!({"key": "vram_margin", "label": "Marge VRAM", "value": margin_raw, "provenance": margin_provenance,
            "reason": if margin_provenance == "default" { "Marge par défaut 512 MB." } else { "Marge saisie explicitement dans l'interface." }}),
        json!({"key": "expert_residency", "label": "Résidence / offload des experts", "value": expert_offload.clone(),
            "provenance": if expert_offload["provenance"] == "estimated" { "estimated" } else { "unknown" },
            "reason": "Estimation depuis les tenseurs d'experts et la VRAM libre ; la résidence réelle (slots résidents, offload, swaps) n'est connue qu'après chargement du modèle."}),
        json!({"key": "expert_cache", "label": "Cache d'experts", "value": {"routing_profile": expert_profile, "cache_ram_mb_default": 4096},
            "provenance": "default",
            "reason": "Le cache d'experts utilise le profil de routage existant s'il est présent ; le budget RAM du cache n'est pas exposé dans cette UI et reste au défaut du binaire."}),
        json!({"key": "calibration", "label": "Profil de calibration", "value": calibration_value,
            "provenance": if profile_loaded { "calibrated" } else { "default" },
            "reason": if profile_loaded { "Profil existant chargé pour ce modèle/backend ; ses valeurs mesurées sont marquées « mesurée »." } else { "Aucun profil exploitable : valeurs par défaut utilisées, non calibrées sur cette machine." }}),
        json!({"key": "calibration_measured", "label": "Mesures du profil (prefill/decode)", "value": measured_value,
            "provenance": if measured_value.is_null() { "unknown" } else { "measured" },
            "reason": if measured_value.is_null() { "Aucune mesure disponible (pas de profil chargé)." } else { "Débits mesurés lors de la calibration sur le GPU indiqué par le profil, pas sur le run courant." }}),
        json!({"key": "trace", "label": "Traces par couche/device", "value": cfg.trace,
            "provenance": "explicit", "reason": if cfg.trace { "Traces activées : barrières et instrumentation ralentissent le run." } else { "Traces désactivées." }}),
    ];

    let mut warnings = profile_warnings.clone();
    if !profile_loaded {
        warnings.push("Non calibré sur cette machine pour ce modèle/backend : les valeurs par défaut sont utilisées. Lancez `rustingstrata calibrate --model <fichier>` pour mesurer chunk/mtp/short/threads.".into());
    }
    if let Err(e) = &support {
        warnings.push(format!("Architecture non supportée par ce binaire : {e:#}"));
    }
    if expert_partial {
        warnings.push("Modèle multi-shard : le budget experts et le profil de routage sont estimés depuis le premier shard uniquement.".into());
    }
    if chunk_provenance == "default" {
        warnings.push("Chunk non explicite et non calibré : 4096 par défaut ; un prompt long sera découpé en plusieurs chunks.".into());
    }
    if cfg.ctx >= 32768 {
        let c = chunk_value.as_u64().unwrap_or(4096).max(1);
        warnings.push(format!("Contexte élevé ({} tokens) avec chunk {} : jusqu'à {} chunks de prefill ; vérifier la VRAM/KV et les experts offloadés.", cfg.ctx, chunk_value, (cfg.ctx as u64).div_ceil(c)));
    }
    if cfg.trace {
        warnings.push("Traces activées : les débits ne sont pas comparables à un run non instrumenté.".into());
    }
    if profile_loaded {
        if let Some(gpu) = cal.get("gpu").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
            warnings.push(format!("Profil de calibration mesuré sur « {gpu} » (arch {}).", cal.get("arch").and_then(|v| v.as_str()).unwrap_or("?")));
        }
    }

    let selected = json!({
        "model": cfg.model.trim(),
        "ple": (!cfg.ple.trim().is_empty()).then_some(cfg.ple.trim()),
        "device": cfg.device.trim(),
        "backend": explicit_backend,
        "split": cfg.split.trim(),
        "chunk": cfg.chunk.trim(),
        "ctx": cfg.ctx,
        "kv": kv_raw,
        "vram_margin": margin_raw,
        "pp": cfg.pp.trim(),
        "tg": cfg.tg,
        "reps": cfg.reps,
        "trace": cfg.trace,
    });

    Ok(json!({
        "schema": "strata.ui.profile.v1",
        "model": {
            "path": model_path.display().to_string(),
            "name": name,
            "architecture": arch,
            "size_bytes": file_size,
            "context_length": ctx_len,
            "block_count": block_count,
            "expert_count": expert_count,
            "tensor_count_first_shard": g.tensors.len(),
            "split_count": split_count,
            "supported": support.is_ok(),
            "support_error": support.err().map(|e| format!("{e:#}")),
            "n_head": meta_u64(meta, &key("attention.head_count")),
            "n_head_kv": meta_u64(meta, &key("attention.head_count_kv")),
            "embedding_length": meta_u64(meta, &key("embedding_length")),
            "expert_used_count": meta_u64(meta, &key("expert_used_count")),
            "moe_latent_size": meta_u64(meta, &key("moe_latent_size")),
            "expert_weights_scale": meta_f32(meta, &key("expert_weights_scale")),
        },
        "selection": selected,
        "profile": {
            "kind": "calibration",
            "status": profile_status,
            "source": profile_source,
            "origin": profile_origin,
            "backend": profile_backend,
            "path": profile_path.display().to_string(),
            "name": profile_path.file_name().and_then(|s| s.to_str()),
            "modified_unix": file_mtime_secs(&profile_path),
            "candidates": candidate_info,
            "schema": cal.get("schema").cloned().unwrap_or(Json::Null),
            "arch": cal.get("arch").cloned().unwrap_or(Json::Null),
            "gpu": cal.get("gpu").cloned().unwrap_or(Json::Null),
            "bytes": cal.get("bytes").cloned().unwrap_or(Json::Null),
            "chunk": cal.get("chunk").cloned().unwrap_or(Json::Null),
            "mtp": cal.get("mtp").cloned().unwrap_or(Json::Null),
            "short": cal.get("short").cloned().unwrap_or(Json::Null),
            "threads": cal.get("threads").cloned().unwrap_or(Json::Null),
            "ctx": cal.get("ctx").cloned().unwrap_or(Json::Null),
            "best": cal.get("best").cloned().unwrap_or(Json::Null),
            "measured": cal.get("measured").cloned().unwrap_or(Json::Null),
            "search": cal.get("search").cloned().unwrap_or(Json::Null),
            "workloads": cal.get("workloads").cloned().unwrap_or(Json::Null),
            "split": cal.get("split").cloned().unwrap_or(Json::Null),
            "warnings": profile_warnings,
        },
        "expert_profile": expert_profile,
        "decisions": decisions,
        "vram_budget": vram_budget,
        "expert_offload": expert_offload,
        "warnings": warnings,
    }))
}

fn serve_url() -> String {
    std::env::var("STRATA_SERVE_URL").ok().filter(|s| !s.is_empty()).unwrap_or_else(|| "http://127.0.0.1:8080".into())
}

fn serve_progress_snapshot() -> Json {
    let base = serve_url();
    let url = format!("{}/api/stats", base.trim_end_matches('/'));
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_connect(Some(Duration::from_millis(500)))
        .timeout_global(Some(Duration::from_secs(2)))
        .http_status_as_error(false)
        .build().into();
    match agent.get(&url).call() {
        Ok(mut resp) => {
            let status = resp.status().as_u16();
            let mut body = String::new();
            if resp.body_mut().as_reader().take(1 << 20).read_to_string(&mut body).is_err() {
                return json!({"ok": false, "url": url, "error": "lecture de la réponse /api/stats impossible"});
            }
            if status >= 400 {
                return json!({"ok": false, "url": url, "status": status, "error": format!("HTTP {status} de {url}")});
            }
            match serde_json::from_str::<Json>(&body) {
                Ok(v) => {
                    let state = v.get("state").and_then(|x| x.as_str()).unwrap_or("unknown");
                    let prompt = v.get("live_prompt").and_then(|x| x.as_u64()).unwrap_or(0);
                    let read = v.get("live_prompt_read").and_then(|x| x.as_u64()).unwrap_or(0);
                    let rate = v.get("live_prefill_tok_s").and_then(|x| x.as_f64()).unwrap_or(0.0);
                    let chunk = v.get("live_chunk").and_then(|x| x.as_u64()).unwrap_or(0);
                    let chunks_total = v.get("live_chunks_total").and_then(|x| x.as_u64()).unwrap_or(0);
                    let chunk_index = v.get("live_chunk_index").and_then(|x| x.as_u64()).unwrap_or(0);
                    let mut hints = Vec::new();
                    if chunk > 0 && prompt > chunk { hints.push("prompt_long_decoupe_en_chunks"); }
                    if chunk == 0 { hints.push("taille_chunk_inconnue"); }
                    if let Some((hits, misses)) = v.get("experts").and_then(|x| x.as_array()).and_then(|a| {
                        Some((a.first()?.as_u64()?, a.get(1)?.as_u64()?))
                    }) {
                        if misses > 0 && misses >= hits / 4 { hints.push("experts_offloades_ou_manquants"); }
                    }
                    if state == "reading" && rate > 0.0 && rate < 100.0 { hints.push("debit_prefill_faible"); }
                    if state == "reading" && prompt > 0 && read == 0 { hints.push("prefill_demarre_aucun_chunk_termine"); }
                    json!({
                        "ok": true, "url": url, "status": status,
                        "stats": v,
                        "progress": {
                            "state": state,
                            "phase": state,
                            "prompt": prompt, "read": read,
                            "percent": if prompt > 0 { Some((read as f64 / prompt as f64 * 100.0).min(100.0)) } else { None },
                            "chunk": chunk, "chunk_index": chunk_index, "chunks_total": chunks_total,
                            "rate_tok_s": rate,
                            "elapsed_s": v.get("live_elapsed_s").cloned().unwrap_or(Json::Null),
                            "eta_s": v.get("live_eta_s").cloned().unwrap_or(Json::Null),
                            "decode_tokens": v.get("live_tokens").cloned().unwrap_or(json!(0)),
                            "hints": hints,
                        }
                    })
                }
                Err(e) => json!({"ok": false, "url": url, "error": format!("réponse /api/stats non JSON: {e}")}),
            }
        }
        Err(e) => json!({"ok": false, "url": url, "error": format!("serveur OpenAI non joignable: {e}")}),
    }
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
        ("POST", "/api/profile") => {
            let cfg: UiConfig = match serde_json::from_slice(&req.body) {
                Ok(c) => c,
                Err(e) => { respond_json(&mut stream, "400 Bad Request", json!({"ok": false, "error": format!("invalid config JSON: {e}")})); return; }
            };
            let cached = state.lock().unwrap_or_else(|e| e.into_inner()).devices.clone();
            let devices = match cached {
                Some(d) => d,
                None => {
                    let d = collect_devices();
                    let mut st = state.lock().unwrap_or_else(|e| e.into_inner());
                    st.devices = Some(d.clone());
                    st.touch();
                    d
                }
            };
            match profile_for_config(&cfg, Some(&devices)) {
                Ok(profile) => respond_json(&mut stream, "200 OK", json!({"ok": true, "profile": profile})),
                Err(e) => respond_json(&mut stream, "400 Bad Request", json!({"ok": false, "error": format!("{e:#}")})),
            }
        }
        ("GET", "/api/serve") => {
            respond_json(&mut stream, "200 OK", serve_progress_snapshot());
        }
        ("POST", "/api/plan") => {
            let cfg: UiConfig = match serde_json::from_slice(&req.body) {
                Ok(c) => c,
                Err(e) => { respond_json(&mut stream, "400 Bad Request", json!({"ok": false, "error": format!("invalid config JSON: {e}")})); return; }
            };
            match validate_config(&cfg) {
                Ok(plan) => {
                    let devices = {
                        let st = state.lock().unwrap_or_else(|e| e.into_inner());
                        st.devices.clone()
                    };
                    let profile = profile_for_config(&cfg, devices.as_ref()).ok();
                    let mut st = state.lock().unwrap_or_else(|e| e.into_inner());
                    st.config = cfg;
                    st.plan = Some(plan.clone());
                    st.touch();
                    drop(st);
                    respond_json(&mut stream, "200 OK", json!({"ok": true, "plan": plan, "profile": profile}));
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

    fn put_gguf_str(b: &mut Vec<u8>, s: &str) {
        b.extend_from_slice(&(s.len() as u64).to_le_bytes());
        b.extend_from_slice(s.as_bytes());
    }

    fn minimal_model(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("strata-ui-profile-{}-{tag}.gguf", std::process::id()));
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        let mut kvs: Vec<(&str, u32, Option<&str>, Option<u32>)> = vec![
            ("general.architecture", 8, Some("qwen4exp"), None),
            ("general.name", 8, Some("ui-test-model"), None),
            ("qwen4exp.block_count", 4, None, Some(2)),
            ("qwen4exp.expert_count", 4, None, Some(4)),
            ("qwen4exp.expert_used_count", 4, None, Some(2)),
            ("qwen4exp.context_length", 4, None, Some(4096)),
            ("qwen4exp.embedding_length", 4, None, Some(64)),
            ("qwen4exp.attention.head_count", 4, None, Some(4)),
            ("qwen4exp.attention.head_count_kv", 4, None, Some(2)),
            ("qwen4exp.moe_latent_size", 4, None, Some(32)),
        ];
        b.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        for (k, ty, s, u) in kvs.drain(..) {
            put_gguf_str(&mut b, k);
            b.extend_from_slice(&ty.to_le_bytes());
            if let Some(s) = s { put_gguf_str(&mut b, s); }
            if let Some(u) = u { b.extend_from_slice(&u.to_le_bytes()); }
        }
        std::fs::write(&p, b).unwrap();
        p
    }

    #[test]
    fn kv_plan_is_forwarded_when_not_default() {
        let model = minimal_model("kv");
        let cfg = UiConfig { model: model.display().to_string(), kv: "q8".into(), label: "ui-kv-test".into(), ..Default::default() };
        let plan = validate_config(&cfg).unwrap();
        let kv_pos = plan.args.iter().position(|a| a == "--kv").expect("--kv");
        assert_eq!(plan.args.get(kv_pos + 1).map(String::as_str), Some("q8"));
        let default_cfg = UiConfig { model: model.display().to_string(), label: "ui-kv-default".into(), ..Default::default() };
        assert!(!validate_config(&default_cfg).unwrap().args.contains(&"--kv".into()));
        let _ = std::fs::remove_file(model);
    }

    #[test]
    fn profile_reports_missing_calibration_and_unknown_residency() {
        let model = minimal_model("missing");
        let cfg = UiConfig { model: model.display().to_string(), device: "0".into(), chunk: String::new(), ..Default::default() };
        let p = profile_for_config(&cfg, None).unwrap();
        assert_eq!(p["schema"], "strata.ui.profile.v1");
        assert_eq!(p["model"]["architecture"], "qwen4exp");
        assert_eq!(p["profile"]["status"], "not_found");
        assert_eq!(p["profile"]["source"], "defaults");
        let decisions = p["decisions"].as_array().unwrap();
        let chunk = decisions.iter().find(|d| d["key"] == "chunk").unwrap();
        assert_eq!(chunk["provenance"], "default");
        assert_eq!(p["expert_offload"]["provenance"], "unknown");
        assert!(p["expert_offload"]["actual_resident"].is_null());
        assert!(p["warnings"].as_array().unwrap().iter().any(|w| w.as_str().unwrap_or("").contains("Non calibré")));
        let _ = std::fs::remove_file(model);
    }

    #[test]
    fn profile_reads_existing_calibration_with_measured_values() {
        let model = minimal_model("loaded");
        let stem = model.file_stem().unwrap().to_str().unwrap().to_string();
        let cache = crate::expert_cache::cache_dir();
        std::fs::create_dir_all(&cache).unwrap();
        let profile_path = cache.join(format!("strata-{stem}.json"));
        let bytes = std::fs::metadata(&model).unwrap().len();
        let cal = json!({
            "schema": 2, "arch": "qwen4exp", "gpu": "", "bytes": bytes,
            "chunk": 512, "mtp": 1, "short": 32, "ctx": 4096,
            "best": {"chunk": 512, "mtp": 1, "short": 32},
            "measured": {"prefill_tok_s": 123.4, "decode_tok_s": 56.7},
            "search": {"samples_used": 6, "score": 1.2, "stop_reason": "converged"},
            "workloads": [{"pp": 512, "tg": 64, "task": "prose"}]
        });
        std::fs::write(&profile_path, cal.to_string()).unwrap();
        let cfg = UiConfig { model: model.display().to_string(), device: "0".into(), backend: "cuda".into(), chunk: String::new(), ..Default::default() };
        let p = profile_for_config(&cfg, None).unwrap();
        assert_eq!(p["profile"]["status"], "loaded");
        assert_eq!(p["profile"]["source"], "calibration_file");
        assert_eq!(p["profile"]["origin"], "automatic_calibration");
        assert_eq!(p["profile"]["measured"]["prefill_tok_s"], 123.4);
        let decisions = p["decisions"].as_array().unwrap();
        let chunk = decisions.iter().find(|d| d["key"] == "chunk").unwrap();
        assert_eq!(chunk["provenance"], "calibrated");
        assert_eq!(chunk["value"], 512);
        let _ = std::fs::remove_file(&profile_path);
        let _ = std::fs::remove_file(model);
    }

    #[test]
    fn http_profile_and_plan_expose_profile_without_launching() {
        let (addr, stop) = spawn_test_server();
        let model = minimal_model("http");
        let body = json!({"model": model.display().to_string(), "device": "1:hip,0:cuda", "pp": "512,4096", "label": "ui-profile-http"}).to_string();
        let profile = http(addr, &format!("POST /api/profile HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", body.len(), body));
        assert!(profile.starts_with("HTTP/1.1 200 OK"), "{profile}");
        assert!(profile.contains("\"schema\":\"strata.ui.profile.v1\""), "{profile}");
        assert!(profile.contains("\"decisions\""), "{profile}");
        let plan = http(addr, &format!("POST /api/plan HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", body.len(), body));
        assert!(plan.starts_with("HTTP/1.1 200 OK"), "{plan}");
        assert!(plan.contains("\"profile\":{"), "{plan}");
        let serve = http(addr, "GET /api/serve HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
        assert!(serve.starts_with("HTTP/1.1 200 OK"), "{serve}");
        assert!(serve.contains("\"progress\"") || serve.contains("\"error\""), "{serve}");
        stop.store(true, Ordering::Relaxed);
        let _ = std::fs::remove_file(model);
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
