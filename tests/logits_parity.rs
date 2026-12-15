//! StrataMix P1.5 logits-parity gate.
//!
//! This test is deliberately opt-in (`--ignored`): it needs a real GGUF model and a working GPU backend, and a
//! missing prerequisite must fail, not pass silently. Run it explicitly:
//!
//!   STRATA_MODEL=/path/model.gguf cargo test --locked --test logits_parity -- --ignored --nocapture
//!   STRATA_MODEL=/path/model.gguf STRATA_PARITY_SPLIT=cuda cargo test --locked --test logits_parity -- --ignored
//!   STRATA_MODEL=/path/model.gguf STRATA_PARITY_SPLIT=hip+cuda cargo test --locked --test logits_parity -- --ignored
//!
//! `STRATA_PARITY_STEPS=N` additionally feeds N greedy CPU-reference tokens to both models (default 0, the prompt
//! only), and `STRATA_PARITY_HIP_DEVICE`/`STRATA_PARITY_CUDA_DEVICE` choose the devices for `hip+cuda` (default 1/0).
//!
//! Threshold: max |logit_gpu - logit_cpu| <= 0.05 * logit_range for the default model, 0.15 * range for other
//! models (the same bounds as `gpu_forward_matches_cpu_reference` in tests/gpu_model.rs). A different argmax is
//! accepted only when the CPU reference scores the GPU's choice within twice the measured error of its own best
//! token. No threshold is claimed as validated until this test actually runs on the target host.

mod common;

use rusting_strata::backend::Backend;
use rusting_strata::gguf::Gguf;
use rusting_strata::gpu_model::GpuModel;
use rusting_strata::model::{Model, State};
use rusting_strata::ops;
use rusting_strata::tokenizer::Tokenizer;

const TOL_DEFAULT_MODEL: f32 = 0.05;
const TOL_OTHER_MODEL: f32 = 0.15;

fn check_logits(label: &str, gm: &mut GpuModel<'_>, ids: &[u32], want: &[Vec<f32>], tol: f32) -> f32 {
    let mut worst = 0f32;
    for (i, (&t, expected)) in ids.iter().zip(want).enumerate() {
        let got = gm.step(t).unwrap_or_else(|e| panic!("{label}: step at pos {i} failed: {e:#}"));
        let range = expected.iter().fold(f32::MIN, |a, &b| a.max(b)) - expected.iter().fold(f32::MAX, |a, &b| a.min(b));
        assert!(range > 0.0, "{label}: pos {i} has a zero logit range");
        let diff = got.iter().zip(expected).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
        let ratio = diff / range;
        worst = worst.max(ratio);
        let (ga, wa) = (ops::argmax(&got), ops::argmax(expected));
        eprintln!("{label} pos {i}: argmax {ga} vs CPU {wa}, max |dlogit| {diff:.5}, range {range:.3}, ratio {ratio:.5} (limit {tol:.2})");
        assert!(
            ga == wa || expected[ga] >= expected[wa] - 2.0 * diff,
            "{label} pos {i}: argmax {ga} vs CPU {wa} too far in CPU logits"
        );
        assert!(diff <= tol * range, "{label} pos {i}: max |dlogit| {diff} exceeds {tol} * range {range}");
    }
    worst
}

fn check_model<'a>(label: &str, gm: &mut GpuModel<'a>, ids: &[u32], want: &[Vec<f32>], tol: f32) -> f32 {
    gm.adapt_every = 0;
    let t0 = std::time::Instant::now();
    let worst = check_logits(label, gm, ids, want, tol);
    eprintln!("{label}: {} token(s) in {:?}, worst ratio {worst:.5}", ids.len(), t0.elapsed());
    worst
}

#[test]
#[ignore = "requires a GGUF model (STRATA_MODEL) and an available GPU backend; run explicitly with --ignored"]
fn logits_parity() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else {
        panic!("logits_parity: no model file; set STRATA_MODEL to a GGUF model before running this ignored test");
    };
    let margin = match std::env::var("STRATA_PARITY_MARGIN") {
        Ok(v) => v.parse::<usize>().unwrap_or_else(|_| panic!("invalid STRATA_PARITY_MARGIN={v}")),
        Err(_) => usize::MAX / 2,
    };
    let steps = match std::env::var("STRATA_PARITY_STEPS") {
        Ok(v) => v.parse::<usize>().unwrap_or_else(|_| panic!("invalid STRATA_PARITY_STEPS={v}")),
        Err(_) => 0,
    };
    let split = std::env::var("STRATA_PARITY_SPLIT").ok().map(|s| s.trim().to_ascii_lowercase()).filter(|s| !s.is_empty());
    if let Some(s) = &split {
        assert!(
            matches!(s.as_str(), "cuda" | "hip+cuda"),
            "logits_parity: STRATA_PARITY_SPLIT supports 'cuda' (two CUDA devices) or 'hip+cuda' (HIP first, CUDA second)"
        );
    }

    let g = Gguf::open(&p).unwrap_or_else(|e| panic!("logits_parity: cannot open {}: {e:#}", p.display()));
    let m = Model::load(&g).unwrap_or_else(|e| panic!("logits_parity: cannot load CPU model: {e:#}"));
    let tok = Tokenizer::from_gguf(&g).unwrap_or_else(|e| panic!("logits_parity: cannot load tokenizer: {e:#}"));
    let mut ids = tok.encode("The capital of France is").unwrap_or_else(|e| panic!("logits_parity: tokenize failed: {e:#}"));
    let mut st = State::new(&m.cfg);
    let mut want: Vec<Vec<f32>> = ids.iter().map(|&t| m.step(&mut st, t)).collect();
    for step in 0..steps {
        let next = ops::argmax(want.last().unwrap_or_else(|| panic!("logits_parity: empty prompt"))) as u32;
        eprintln!("logits_parity: greedy CPU step {step}: token {next}");
        ids.push(next);
        want.push(m.step(&mut st, next));
    }
    let tol = if common::is_default_model(&p) { TOL_DEFAULT_MODEL } else { TOL_OTHER_MODEL };
    eprintln!(
        "logits_parity: model={} tokens={} steps={} threshold={tol} (max |dlogit| <= threshold * logit_range), margin={margin}",
        p.display(), ids.len(), steps
    );

    let mut ran = 0usize;
    let mut overall = 0f32;
    if split.is_none() {
        for (bk, gpu) in common::backends() {
            let label = format!("single:{bk}");
            let mut gm = GpuModel::load(&m, gpu, 256, 0, margin, 0)
                .unwrap_or_else(|e| panic!("{label}: load failed: {e:#}"));
            overall = overall.max(check_model(&label, &mut gm, &ids, &want, tol));
            ran += 1;
        }
    }
    if split.as_deref() == Some("cuda") {
        let label = "split:cuda";
        let open = |dev: usize| -> Box<dyn Backend> {
            Box::new(rusting_strata::cuda::Gpu::new(dev).unwrap_or_else(|e| panic!("{label}: cuda device {dev} open failed: {e:#}")))
        };
        let mut gm = GpuModel::load_split(&m, vec![open(0), open(1)], 256, 0, margin, 0, 1)
            .unwrap_or_else(|e| panic!("{label}: load failed: {e:#}"));
        overall = overall.max(check_model(label, &mut gm, &ids, &want, tol));
        ran += 1;
    }
    if split.as_deref() == Some("hip+cuda") {
        let label = "split:hip+cuda";
        let dev = |key: &str, default: usize| match std::env::var(key) {
            Ok(v) => v.parse::<usize>().unwrap_or_else(|_| panic!("{label}: invalid {key}={v}")),
            Err(_) => default,
        };
        let hip_dev = dev("STRATA_PARITY_HIP_DEVICE", 1);
        let cuda_dev = dev("STRATA_PARITY_CUDA_DEVICE", 0);
        let hip = rusting_strata::hip::Gpu::new(hip_dev).unwrap_or_else(|e| panic!("{label}: hip device {hip_dev} open failed: {e:#}"));
        let cuda = rusting_strata::cuda::Gpu::new(cuda_dev).unwrap_or_else(|e| panic!("{label}: cuda device {cuda_dev} open failed: {e:#}"));
        let mut gm = GpuModel::load_split(&m, vec![Box::new(hip), Box::new(cuda)], 256, 0, margin, 0, 1)
            .unwrap_or_else(|e| panic!("{label}: load failed: {e:#}"));
        overall = overall.max(check_model(label, &mut gm, &ids, &want, tol));
        ran += 1;
    }
    assert!(ran > 0, "logits_parity: no GPU configuration ran; check STRATA_TEST_BACKENDS and GPU drivers");
    eprintln!("logits_parity: {ran} configuration(s) passed; worst ratio {overall:.5} <= threshold {tol}");
}
