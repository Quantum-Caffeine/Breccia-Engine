//! P3.2: the single layer boundary between two split parts (HIP on the RX 9070 XT and CUDA on the RTX 4060 Ti) and
//! the host-memory transport of their hidden rows. No peer-to-peer access is assumed: each hand-off copies from the
//! sender device to host memory, synchronizes the sender, copies from host memory to the receiver device, and
//! synchronizes the receiver before the next part runs. `STRATA_SPLIT_CHECK=1` adds a finite-value check on the host
//! copy and a read-back comparison after the upload, naming the boundary, layer and first differing element.

use crate::backend::{Backend, Buf, SharedHost};
use anyhow::Context;

/// How the most recent hand-off crossed the layer boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BoundaryTransport {
    /// No hand-off has run yet on this boundary.
    #[default]
    Unused,
    /// The hand-off used a page-locked `SharedHost` buffer (`Backend::alloc_shared_host`).
    PinnedHost,
    /// The receiving backend offered no shared host buffer; the rows went through a pageable `Vec`.
    PageableHost,
}

impl BoundaryTransport {
    pub fn as_str(self) -> &'static str {
        match self {
            BoundaryTransport::Unused => "unused",
            BoundaryTransport::PinnedHost => "pinned host",
            BoundaryTransport::PageableHost => "pageable host",
        }
    }
}

/// The one cut of a layer split: part `from` owns layers `0..split_layer`, part `to` owns `split_layer..n_layer`.
/// It records which backends/devices meet there and the transport statistics used for diagnostics.
pub struct LayerBoundary {
    split_layer: usize,
    from: String,
    to: String,
    transport: BoundaryTransport,
    handoffs: u64,
    bytes: u64,
    corruptions: u64,
}

impl LayerBoundary {
    /// `split_layer` is the first layer of the receiving part; it must be inside `1..n_layer` for a non-empty split.
    pub fn new(split_layer: usize, from_name: &str, from_device: &str, to_name: &str, to_device: &str) -> Self {
        LayerBoundary {
            split_layer,
            from: format!("{from_name} ({from_device})"),
            to: format!("{to_name} ({to_device})"),
            transport: BoundaryTransport::Unused,
            handoffs: 0,
            bytes: 0,
            corruptions: 0,
        }
    }

    /// The first layer of the receiving part.
    pub fn split_layer(&self) -> usize { self.split_layer }
    pub fn transport(&self) -> BoundaryTransport { self.transport }
    pub fn handoffs(&self) -> u64 { self.handoffs }
    pub fn bytes(&self) -> u64 { self.bytes }
    pub fn corruptions(&self) -> u64 { self.corruptions }

    /// The boundary label used in diagnostics and errors, such as `before layer 24: hip (AMD ...) -> cuda (NVIDIA ...)`.
    pub fn label(&self) -> String {
        format!("before layer {}: {} -> {}", self.split_layer, self.from, self.to)
    }

    /// `STRATA_SPLIT_CHECK=1` (or any value except `0`) enables finite-value and round-trip diagnostics on every
    /// hand-off. The checks are off by default because the read-back copies the rows a second time.
    pub fn check_enabled() -> bool {
        std::env::var("STRATA_SPLIT_CHECK").is_ok_and(|v| v != "0")
    }

    /// FNV-1a over the raw `f32` bits: stable across runs and platforms, and sensitive to a changed bit.
    pub fn checksum(values: &[f32]) -> u64 {
        let mut hash: u64 = 0xcbf29ce484222325;
        for &v in values {
            for b in v.to_bits().to_le_bytes() {
                hash ^= u64::from(b);
                hash = hash.wrapping_mul(0x100000001b3);
            }
        }
        hash
    }

    fn record(&mut self, bytes: usize, transport: BoundaryTransport) {
        self.transport = transport;
        self.handoffs += 1;
        self.bytes = self.bytes.saturating_add(bytes as u64);
    }

    /// Records a hand-off performed by a path that owns its copy (the pipelined prefill's `HandOut`).
    pub fn record_handoff(&mut self, bytes: usize, transport: BoundaryTransport) {
        self.record(bytes, transport);
    }

    /// Rejects a non-finite value in the host copy, naming this boundary, the first bad index and the value.
    pub fn validate_host(&mut self, values: &[f32]) -> anyhow::Result<()> {
        for (i, &v) in values.iter().enumerate() {
            if !v.is_finite() {
                self.corruptions += 1;
                anyhow::bail!("split hand-off {}: non-finite activation at index {i} (value {v}, bits {:#010x})", self.label(), v.to_bits());
            }
        }
        Ok(())
    }

    /// Compares the rows read back from the receiver with the host copy. Any changed bit, or a length difference,
    /// fails with this boundary's label and the first differing element.
    pub fn verify_roundtrip(&mut self, expected: &[f32], actual: &[f32]) -> anyhow::Result<()> {
        if expected.len() != actual.len() {
            self.corruptions += 1;
            anyhow::bail!("split hand-off {}: read-back length {} != host length {}", self.label(), actual.len(), expected.len());
        }
        for (i, (&a, &b)) in expected.iter().zip(actual).enumerate() {
            if a.to_bits() != b.to_bits() {
                self.corruptions += 1;
                anyhow::bail!("split hand-off {}: read-back mismatch at index {i}: host {a} ({:#010x}) != device {b} ({:#010x})",
                    self.label(), a.to_bits(), b.to_bits());
            }
        }
        Ok(())
    }
}

/// Reuses the first shared-host buffer when it is large enough, otherwise drops the old buffers and allocates one of
/// `count` floats from the receiving backend. Returns `None` when the backend has no shared host allocation
/// (`Ok(None)`), which tells the caller to fall back to a pageable `Vec`. An allocation error is returned with the
/// boundary context.
fn ensure_handoff_buffer<'a>(
    hand: &'a mut Vec<Box<dyn SharedHost>>,
    count: usize,
    alloc: impl FnOnce(usize) -> anyhow::Result<Option<Box<dyn SharedHost>>>,
) -> anyhow::Result<Option<&'a mut Box<dyn SharedHost>>> {
    let fits = hand.first_mut().is_some_and(|b| b.f32s().len() >= count);
    if !fits {
        hand.clear();
        if let Some(b) = alloc(count)? { hand.push(b); }
    }
    Ok(hand.first_mut())
}

/// Host rows read from a sender device for a hand-off that the receiver uploads itself (sequential prefill). The
/// slice borrows the reusable shared-host buffer when one was available; `Pageable` is the fallback.
pub enum HostRows<'a> {
    Pinned(&'a mut [f32]),
    Pageable(Vec<f32>),
}

impl HostRows<'_> {
    pub fn as_slice(&self) -> &[f32] {
        match self {
            HostRows::Pinned(s) => s,
            HostRows::Pageable(v) => v,
        }
    }
}

/// Reads `count` `f32` elements from `from_buf` on `from` into host memory, reusing `hand` when the receiver
/// offers a shared host allocation. The sender is synchronized before the device-to-host copy. The receiver must
/// finish its upload before the buffer is reused; callers that pass the slice to a receiver synchronize it after
/// its upload.
#[allow(clippy::too_many_arguments)]
pub fn read_f32<'a>(
    boundary: &mut LayerBoundary,
    from: &dyn Backend,
    from_buf: &Buf,
    from_elem: usize,
    to: &dyn Backend,
    count: usize,
    hand: &'a mut Vec<Box<dyn SharedHost>>,
    check: bool,
) -> anyhow::Result<HostRows<'a>> {
    if count == 0 { return Ok(HostRows::Pageable(Vec::new())); }
    let bytes = count.checked_mul(4).with_context(|| format!("split hand-off {}: element count overflows bytes", boundary.label()))?;
    let from_off = from_elem.checked_mul(4).with_context(|| format!("split hand-off {}: source offset overflow", boundary.label()))?;
    let from_end = from_off.checked_add(bytes).with_context(|| format!("split hand-off {}: source range overflow", boundary.label()))?;
    anyhow::ensure!(from_end <= from_buf.len(), "split hand-off {}: source range {from_off}..{from_end} outside {} bytes", boundary.label(), from_buf.len());
    from.sync().with_context(|| format!("split hand-off {}: sender sync failed", boundary.label()))?;
    let buf = ensure_handoff_buffer(hand, count, |n| {
        to.alloc_shared_host(n).with_context(|| format!("split hand-off {}: shared host allocation failed", boundary.label()))
    })?;
    if let Some(b) = buf {
        let host = &mut b.f32s()[..count];
        let dst = unsafe { std::slice::from_raw_parts_mut(host.as_mut_ptr().cast::<u8>(), bytes) };
        from.dtoh(from_buf, from_off, dst).with_context(|| format!("split hand-off {}: device-to-host copy failed", boundary.label()))?;
        boundary.record(bytes, BoundaryTransport::PinnedHost);
        if check { boundary.validate_host(host)?; }
        return Ok(HostRows::Pinned(host));
    }
    let mut xs = vec![0f32; count];
    let dst = unsafe { std::slice::from_raw_parts_mut(xs.as_mut_ptr().cast::<u8>(), bytes) };
    from.dtoh(from_buf, from_off, dst).with_context(|| format!("split hand-off {}: device-to-host copy failed", boundary.label()))?;
    boundary.record(bytes, BoundaryTransport::PageableHost);
    if check { boundary.validate_host(&xs)?; }
    Ok(HostRows::Pageable(xs))
}

/// Copies `count` `f32` elements from `from_buf` on the sending backend to `to_buf` on the receiving backend through
/// host memory. Both runtimes are synchronized around the copy: the sender before reading its rows, the receiver
/// after uploading them. The pinned host buffer is reused across hand-offs; when the receiver offers none
/// (`alloc_shared_host` returns `Ok(None)`), the rows go through a pageable `Vec` so the split still works. `check` enables
/// [`LayerBoundary::validate_host`] and [`LayerBoundary::verify_roundtrip`].
#[allow(clippy::too_many_arguments)]
pub fn transfer_f32(
    boundary: &mut LayerBoundary,
    from: &dyn Backend,
    from_buf: &Buf,
    from_elem: usize,
    to: &dyn Backend,
    to_buf: &Buf,
    to_elem: usize,
    count: usize,
    hand: &mut Vec<Box<dyn SharedHost>>,
    check: bool,
) -> anyhow::Result<()> {
    if count == 0 { return Ok(()); }
    let bytes = count.checked_mul(4).with_context(|| format!("split hand-off {}: element count overflows bytes", boundary.label()))?;
    let from_off = from_elem.checked_mul(4).with_context(|| format!("split hand-off {}: source offset overflow", boundary.label()))?;
    let to_off = to_elem.checked_mul(4).with_context(|| format!("split hand-off {}: destination offset overflow", boundary.label()))?;
    let from_end = from_off.checked_add(bytes).with_context(|| format!("split hand-off {}: source range overflow", boundary.label()))?;
    let to_end = to_off.checked_add(bytes).with_context(|| format!("split hand-off {}: destination range overflow", boundary.label()))?;
    anyhow::ensure!(from_end <= from_buf.len(), "split hand-off {}: source range {from_off}..{from_end} outside {} bytes", boundary.label(), from_buf.len());
    anyhow::ensure!(to_end <= to_buf.len(), "split hand-off {}: destination range {to_off}..{to_end} outside {} bytes", boundary.label(), to_buf.len());

    from.sync().with_context(|| format!("split hand-off {}: sender sync failed", boundary.label()))?;
    let buf = ensure_handoff_buffer(hand, count, |n| {
        to.alloc_shared_host(n).with_context(|| format!("split hand-off {}: shared host allocation failed", boundary.label()))
    })?;
    if let Some(b) = buf {
        let host = &mut b.f32s()[..count];
        let dst = unsafe { std::slice::from_raw_parts_mut(host.as_mut_ptr().cast::<u8>(), bytes) };
        from.dtoh(from_buf, from_off, dst).with_context(|| format!("split hand-off {}: device-to-host copy failed", boundary.label()))?;
        boundary.record(bytes, BoundaryTransport::PinnedHost);
        if check { boundary.validate_host(host)?; }
        let src = unsafe { std::slice::from_raw_parts(host.as_ptr().cast::<u8>(), bytes) };
        to.htod(src, to_buf, to_off).with_context(|| format!("split hand-off {}: host-to-device copy failed", boundary.label()))?;
        to.sync().with_context(|| format!("split hand-off {}: receiver sync failed", boundary.label()))?;
        if check {
            let back = to.get::<f32>(to_buf, to_elem, count)?;
            boundary.verify_roundtrip(host, &back)?;
        }
        return Ok(());
    }

    let mut xs = vec![0f32; count];
    let dst = unsafe { std::slice::from_raw_parts_mut(xs.as_mut_ptr().cast::<u8>(), bytes) };
    from.dtoh(from_buf, from_off, dst).with_context(|| format!("split hand-off {}: device-to-host copy failed", boundary.label()))?;
    boundary.record(bytes, BoundaryTransport::PageableHost);
    if check { boundary.validate_host(&xs)?; }
    let src = unsafe { std::slice::from_raw_parts(xs.as_ptr().cast::<u8>(), bytes) };
    to.htod(src, to_buf, to_off).with_context(|| format!("split hand-off {}: host-to-device copy failed", boundary.label()))?;
    to.sync().with_context(|| format!("split hand-off {}: receiver sync failed", boundary.label()))?;
    if check {
        let back = to.get::<f32>(to_buf, to_elem, count)?;
        boundary.verify_roundtrip(&xs, &back)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{BoundaryTransport, LayerBoundary, ensure_handoff_buffer};
    use crate::backend::SharedHost;

    struct FakeHost(Vec<f32>);
    impl SharedHost for FakeHost {
        fn f32s(&mut self) -> &mut [f32] { &mut self.0 }
    }

    fn boundary() -> LayerBoundary {
        LayerBoundary::new(24, "hip", "AMD Radeon RX 9070 XT", "cuda", "NVIDIA GeForce RTX 4060 Ti")
    }

    #[test]
    fn boundary_label_names_layer_and_backends() {
        let b = boundary();
        assert_eq!(b.split_layer(), 24);
        assert_eq!(b.transport(), BoundaryTransport::Unused);
        assert_eq!(b.label(), "before layer 24: hip (AMD Radeon RX 9070 XT) -> cuda (NVIDIA GeForce RTX 4060 Ti)");
    }

    #[test]
    fn checksum_is_stable_and_detects_a_single_bit_flip() {
        let a = [1.0f32, -2.5, 0.0];
        let mut b = a;
        assert_eq!(LayerBoundary::checksum(&a), LayerBoundary::checksum(&b));
        b[1] = f32::from_bits(b[1].to_bits() ^ 1);
        assert_ne!(LayerBoundary::checksum(&a), LayerBoundary::checksum(&b));
    }

    #[test]
    fn validate_host_accepts_finite_and_rejects_non_finite() {
        let mut b = boundary();
        b.validate_host(&[0.0, 1.0, -3.5]).unwrap();
        let err = b.validate_host(&[1.0, f32::NAN, 2.0]).unwrap_err().to_string();
        assert!(err.contains("before layer 24"), "{err}");
        assert!(err.contains("index 1"), "{err}");
        assert!(err.contains("NaN"), "{err}");
        assert_eq!(b.corruptions(), 1);
        let err = b.validate_host(&[f32::INFINITY]).unwrap_err().to_string();
        assert!(err.contains("index 0"), "{err}");
        assert_eq!(b.corruptions(), 2);
    }

    #[test]
    fn verify_roundtrip_detects_a_changed_bit_and_length_mismatch() {
        let mut b = boundary();
        b.verify_roundtrip(&[1.0, 2.0], &[1.0, 2.0]).unwrap();
        let changed = [1.0, f32::from_bits(2.0f32.to_bits() ^ 1)];
        let err = b.verify_roundtrip(&[1.0, 2.0], &changed).unwrap_err().to_string();
        assert!(err.contains("before layer 24"), "{err}");
        assert!(err.contains("index 1"), "{err}");
        assert_eq!(b.corruptions(), 1);
        let err = b.verify_roundtrip(&[1.0], &[1.0, 2.0]).unwrap_err().to_string();
        assert!(err.contains("length 2 != host length 1"), "{err}");
        assert_eq!(b.corruptions(), 2);
    }

    #[test]
    fn handoff_buffer_is_reused_and_grown_on_demand() {
        let mut hand: Vec<Box<dyn SharedHost>> = vec![Box::new(FakeHost(vec![0.0; 8]))];
        let first = hand[0].f32s().as_mut_ptr();
        let b = ensure_handoff_buffer(&mut hand, 4, |_| panic!("must reuse the buffer")).unwrap().unwrap();
        assert_eq!(b.f32s().as_mut_ptr(), first);
        assert_eq!(hand.len(), 1);

        let b = ensure_handoff_buffer(&mut hand, 16, |n| Ok(Some(Box::new(FakeHost(vec![0.0; n])) as Box<dyn SharedHost>))).unwrap().unwrap();
        assert_eq!(b.f32s().len(), 16);
        assert_ne!(b.f32s().as_mut_ptr(), first);
        assert_eq!(hand.len(), 1);
    }

    #[test]
    fn handoff_buffer_falls_back_when_allocation_is_unavailable() {
        let mut hand: Vec<Box<dyn SharedHost>> = Vec::new();
        let b = ensure_handoff_buffer(&mut hand, 4, |_| Ok(None)).unwrap();
        assert!(b.is_none());
        assert!(hand.is_empty());

        let mut hand: Vec<Box<dyn SharedHost>> = vec![Box::new(FakeHost(vec![0.0; 2]))];
        let b = ensure_handoff_buffer(&mut hand, 4, |_| Ok(None)).unwrap();
        assert!(b.is_none());
        assert!(hand.is_empty());
    }

    use super::{read_f32, transfer_f32};
    use crate::backend::{Backend, Buf, GpuTensor};
    use crate::quant::GgmlType;
    use std::collections::HashMap;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    struct MockSharedHost(Vec<f32>);
    impl SharedHost for MockSharedHost {
        fn f32s(&mut self) -> &mut [f32] { &mut self.0 }
    }

    /// An in-memory backend with just enough of the `Backend` surface for the host hand-off paths: allocations are
    /// byte buffers in a map, copies log their order, `shared` toggles `alloc_shared_host`, and `corrupt_htod`
    /// changes the first float on upload so the read-back check has something to catch.
    struct MockBackend {
        name: &'static str,
        device: &'static str,
        next_addr: AtomicU64,
        mem: Mutex<HashMap<u64, Vec<u8>>>,
        shared: bool,
        corrupt_htod: AtomicBool,
        log: Mutex<Vec<String>>,
    }

    impl MockBackend {
        fn new(name: &'static str, device: &'static str, shared: bool) -> MockBackend {
            MockBackend {
                name,
                device,
                next_addr: AtomicU64::new(0x1000),
                mem: Mutex::new(HashMap::new()),
                shared,
                corrupt_htod: AtomicBool::new(false),
                log: Mutex::new(Vec::new()),
            }
        }

        fn take_log(&self) -> Vec<String> { std::mem::take(&mut *self.log.lock().unwrap()) }
    }

    impl Backend for MockBackend {
        fn name(&self) -> &'static str { self.name }
        fn device(&self) -> String { self.device.into() }
        fn alloc(&self, bytes: usize) -> anyhow::Result<Buf> {
            let len = bytes.max(1);
            let addr = self.next_addr.fetch_add((len as u64).next_multiple_of(256), Ordering::Relaxed);
            self.mem.lock().unwrap().insert(addr, vec![0u8; len]);
            Ok(Buf::new(addr, len, ()))
        }
        fn htod(&self, src: &[u8], dst: &Buf, off: usize) -> anyhow::Result<()> {
            self.log.lock().unwrap().push(format!("{}:htod", self.name));
            anyhow::ensure!(off + src.len() <= dst.len(), "mock htod out of range");
            let mut mem = self.mem.lock().unwrap();
            let v = mem.get_mut(&dst.addr()).expect("mock destination was not allocated here");
            v[off..off + src.len()].copy_from_slice(src);
            if self.corrupt_htod.load(Ordering::Relaxed) && src.len() >= 4 {
                let first = f32::from_le_bytes(v[off..off + 4].try_into().unwrap());
                v[off..off + 4].copy_from_slice(&(first + 1.0f32).to_le_bytes());
            }
            Ok(())
        }
        fn dtoh(&self, src: &Buf, off: usize, dst: &mut [u8]) -> anyhow::Result<()> {
            self.log.lock().unwrap().push(format!("{}:dtoh", self.name));
            let mem = self.mem.lock().unwrap();
            let v = mem.get(&src.addr()).expect("mock source was not allocated here");
            anyhow::ensure!(off + dst.len() <= v.len(), "mock dtoh out of range");
            dst.copy_from_slice(&v[off..off + dst.len()]);
            Ok(())
        }
        fn dtod(&self, _a: &Buf, _b: usize, _c: &Buf, _d: usize, _e: usize) -> anyhow::Result<()> { Ok(()) }
        fn memset(&self, dst: &Buf) -> anyhow::Result<()> {
            if let Some(v) = self.mem.lock().unwrap().get_mut(&dst.addr()) { v.fill(0); }
            Ok(())
        }
        fn mem_info(&self) -> anyhow::Result<(usize, usize)> { Ok((1 << 30, 2 << 30)) }
        fn sync(&self) -> anyhow::Result<()> {
            self.log.lock().unwrap().push(format!("{}:sync", self.name));
            Ok(())
        }
        fn alloc_shared_host(&self, n: usize) -> anyhow::Result<Option<Box<dyn SharedHost>>> {
            if !self.shared { return Ok(None); }
            Ok(Some(Box::new(MockSharedHost(vec![0.0; n]))))
        }
        fn host_mailbox(&self, words: usize) -> anyhow::Result<(Buf, *mut u32)> {
            let v = vec![0u32; words.max(1)].into_boxed_slice();
            Ok((Buf::new(0x2000, words.max(1) * 4, ()), Box::into_raw(v).cast::<u32>()))
        }
        fn kv_words(&self, n: usize, hd: usize) -> usize { n * hd }
        fn kv_rows(&self) -> bool { true }
        fn int8_gemm(&self, _ty: GgmlType) -> bool { false }
        fn graph(&self, _k: u64, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> { f() }
        fn gemm(&self, _ty: GgmlType, _r: usize, _c: usize, _t: u64, _nt: usize, _x: u64, _xs: usize, _nx: usize, _xr: u64, _y: u64, _ys: usize, _a: i32) -> anyhow::Result<()> { Ok(()) }
        fn gemm_dense(&self, _w: &GpuTensor, _n: usize, _x: u64, _xs: usize, _y: u64, _ys: usize, _a: i32) -> anyhow::Result<()> { Ok(()) }
        fn gemv(&self, _w: &GpuTensor, _x: u64, _y: u64) -> anyhow::Result<()> { Ok(()) }
        fn gemvn(&self, _w: &GpuTensor, _x: u64, _xs: usize, _y: u64, _ys: usize, _nt: usize) -> anyhow::Result<()> { Ok(()) }
        fn gemvq(&self, _w: &GpuTensor, _x: u64, _xs: usize, _xq: u64, _y: u64, _ys: usize, _nt: usize) -> anyhow::Result<()> { Ok(()) }
        fn moe_gemv(&self, _ty: GgmlType, _r: usize, _c: usize, _w: u64, _s: usize, _ids: u64, _k: usize, _x: u64, _xs: usize, _xg: usize, _y: u64, _pair: Option<(i64, i64)>, _xq: u64) -> anyhow::Result<()> { Ok(()) }
        fn dequant(&self, _w: &GpuTensor, _r: usize, _out: u64) -> anyhow::Result<()> { Ok(()) }
        fn quant_xq(&self, _x: u64, _xs: usize, _n: usize, _nt: usize, _out: u64) -> anyhow::Result<()> { Ok(()) }
        fn rms_norm(&self, _x: u64, _xs: usize, _w: u64, _o: u64, _os: usize, _n: usize, _r: usize, _e: f32) -> anyhow::Result<()> { Ok(()) }
        fn rms_norm_q(&self, _x: u64, _xs: usize, _w: u64, _o: u64, _os: usize, _n: usize, _r: usize, _e: f32, _xq: u64, _res: u64) -> anyhow::Result<()> { Ok(()) }
        fn argmax_rows(&self, _x: u64, _n: usize, _r: usize, _o: u64) -> anyhow::Result<()> { Ok(()) }
        fn l2_norm(&self, _x: u64, _n: usize, _p: usize, _s: usize, _r: usize, _e: f32) -> anyhow::Result<()> { Ok(()) }
        fn rope_pairs(&self, _x: u64, _s: usize, _h: usize, _p: usize, _nr: usize, _st: u64, _b: f32, _lo: usize, _hi: usize) -> anyhow::Result<()> { Ok(()) }
        fn rms_norm_rope_kv(&self, _x: u64, _xs: usize, _w: u64, _o: u64, _n: usize, _r: usize, _e: f32, _p: usize, _nr: usize, _st: u64, _b: f32, _v: u64, _kc: u64, _vc: u64) -> anyhow::Result<()> { Ok(()) }
        fn add(&self, _x: u64, _y: u64, _n: usize) -> anyhow::Result<()> { Ok(()) }
        fn swiglu(&self, _g: u64, _u: u64, _n: usize) -> anyhow::Result<()> { Ok(()) }
        fn ssm_gates(&self, _b: u64, _g: u64, _d: u64, _a: u64, _n: usize, _nv: usize) -> anyhow::Result<()> { Ok(()) }
        fn conv_silu(&self, _q: u64, _s: u64, _w: u64, _y: u64, _ch: usize, _kw: usize, _nn: usize, _e: f32) -> anyhow::Result<()> { Ok(()) }
        fn deltanet(&self, _y: u64, _s: u64, _b: u64, _g: u64, _d: u64, _a: u64, _o: u64, _nk: usize, _nv: usize, _i: bool, _dk: usize, _dv: usize, _sc: f32, _t: usize, _ych: usize, _snap: u64, _nsnap: usize) -> anyhow::Result<()> { Ok(()) }
        fn conv_seq(&self, _q: u64, _s: u64, _w: u64, _y: u64, _c: usize, _k: usize, _t: usize, _snap: u64, _ns: usize) -> anyhow::Result<()> { Ok(()) }
        fn dflash2_conv(&self, _x: u64, _dw: u64, _b: u64, _o: u64, _h: usize, _gs: usize, _k: usize, _t: usize, _p: usize) -> anyhow::Result<()> { Ok(()) }
        fn attn_prefill_m(&self, _q: u64, _kc: u64, _vc: u64, _qg: u64, _o: u64, _st: u64, _t: usize, _nh: usize, _nkv: usize, _hd: usize, _sc: f32, _qm: u64, _mw: usize, _sink: u64, _win: usize) -> anyhow::Result<()> { Ok(()) }
        fn moe_combine_seq(&self, _x: u64, _ye: u64, _wt: u64, _inv: u64, _k: usize, _sh: u64, _sg: u64, _n: usize, _t: usize) -> anyhow::Result<()> { Ok(()) }
        fn norm_gate(&self, _o: u64, _w: u64, _z: u64, _n: usize, _h: usize, _e: f32) -> anyhow::Result<()> { Ok(()) }
        fn kv_store(&self, _k: u64, _v: u64, _kc: u64, _vc: u64, _n: usize, _t: usize, _st: u64, _hd: usize) -> anyhow::Result<()> { Ok(()) }
        fn attn_decode_gq(&self, _q: u64, _kc: u64, _vc: u64, _qg: u64, _o: u64, _p: u64, _st: u64, _nh: usize, _nkv: usize, _hd: usize, _sc: f32, _gq: i32, _nt: usize, _sink: u64, _win: usize) -> anyhow::Result<()> { Ok(()) }
        fn router_topk(&self, _p: u64, _n: usize, _k: usize, _es: f32, _ids: u64, _wt: u64, _t: usize, _sig: bool) -> anyhow::Result<()> { Ok(()) }
        fn moe_route(&self, _p: u64, _n: usize, _k: usize, _es: f32, _tbl: u64, _ids: u64, _wt: u64, _sl: u64, _wh: u64, _h: u64, _mb: u64, _nh: usize, _ho: usize, _st: u64, _t: usize, _pid: u64, _sig: bool, _hid: u64, _hmin: i32) -> anyhow::Result<()> { Ok(()) }
        fn moe_combine(&self, _x: u64, _ye: u64, _w: u64, _k: usize, _sh: u64, _sg: u64, _mb: u64, _yo: usize, _st: u64, _sl: u64, _n: usize, _t: usize) -> anyhow::Result<()> { Ok(()) }
    }

    fn pair() -> (MockBackend, MockBackend) {
        (MockBackend::new("hip", "AMD Radeon RX 9070 XT", true), MockBackend::new("cuda", "NVIDIA GeForce RTX 4060 Ti", true))
    }

    #[test]
    fn transfer_pinned_copies_both_ways_synchronizes_in_order_and_reuses_the_buffer() {
        let (from, to) = pair();
        let src = from.alloc(16).unwrap();
        let dst = to.alloc(16).unwrap();
        (&from as &dyn Backend).put(&[1.0f32, 2.0, 3.0, 4.0], &src, 0).unwrap();
        from.take_log();
        let mut b = boundary();
        let mut hand: Vec<Box<dyn SharedHost>> = Vec::new();

        transfer_f32(&mut b, &from, &src, 0, &to, &dst, 0, 4, &mut hand, true).unwrap();
        assert_eq!((&to as &dyn Backend).get::<f32>(&dst, 0, 4).unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(b.transport(), BoundaryTransport::PinnedHost);
        assert_eq!((b.handoffs(), b.bytes(), b.corruptions()), (1, 16, 0));
        assert_eq!(hand.len(), 1);
        let log = to.take_log();
        assert_eq!(log.iter().take(3).map(String::as_str).collect::<Vec<_>>(),
            ["cuda:htod", "cuda:sync", "cuda:dtoh"]);
        assert_eq!(from.take_log(), ["hip:sync", "hip:dtoh"]);
        let ptr = hand[0].f32s().as_mut_ptr();

        transfer_f32(&mut b, &from, &src, 1, &to, &dst, 2, 2, &mut hand, false).unwrap();
        assert_eq!((&to as &dyn Backend).get::<f32>(&dst, 2, 2).unwrap(), vec![2.0, 3.0]);
        assert_eq!(hand.len(), 1);
        assert_eq!(hand[0].f32s().as_mut_ptr(), ptr);
        assert_eq!((b.handoffs(), b.bytes()), (2, 24));
        assert_eq!(b.transport(), BoundaryTransport::PinnedHost);
    }

    #[test]
    fn transfer_falls_back_to_pageable_host_without_a_shared_buffer() {
        let from = MockBackend::new("hip", "AMD Radeon RX 9070 XT", true);
        let to = MockBackend::new("cuda", "NVIDIA GeForce RTX 4060 Ti", false);
        let src = from.alloc(16).unwrap();
        let dst = to.alloc(16).unwrap();
        (&from as &dyn Backend).put(&[1.0f32, 2.0, 3.0, 4.0], &src, 0).unwrap();
        let mut b = boundary();
        let mut hand: Vec<Box<dyn SharedHost>> = Vec::new();

        transfer_f32(&mut b, &from, &src, 0, &to, &dst, 0, 4, &mut hand, true).unwrap();
        assert_eq!((&to as &dyn Backend).get::<f32>(&dst, 0, 4).unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(b.transport(), BoundaryTransport::PageableHost);
        assert_eq!((b.handoffs(), b.bytes(), b.corruptions()), (1, 16, 0));
        assert!(hand.is_empty());
    }

    #[test]
    fn transfer_reports_a_corrupted_upload_and_a_non_finite_host_row() {
        let (from, to) = pair();
        let src = from.alloc(16).unwrap();
        let dst = to.alloc(16).unwrap();
        (&from as &dyn Backend).put(&[1.0f32, 2.0, 3.0, 4.0], &src, 0).unwrap();
        let mut b = boundary();
        let mut hand: Vec<Box<dyn SharedHost>> = Vec::new();

        to.corrupt_htod.store(true, Ordering::Relaxed);
        let err = transfer_f32(&mut b, &from, &src, 0, &to, &dst, 0, 4, &mut hand, true).unwrap_err().to_string();
        assert!(err.contains("before layer 24: hip (AMD Radeon RX 9070 XT) -> cuda (NVIDIA GeForce RTX 4060 Ti)"), "{err}");
        assert!(err.contains("read-back mismatch at index 0"), "{err}");
        assert_eq!(b.corruptions(), 1);
        assert_eq!((&to as &dyn Backend).get::<f32>(&dst, 0, 1).unwrap(), vec![2.0]);

        to.corrupt_htod.store(false, Ordering::Relaxed);
        let bad = from.alloc(4).unwrap();
        (&from as &dyn Backend).put(&[f32::NAN], &bad, 0).unwrap();
        let err = transfer_f32(&mut b, &from, &bad, 0, &to, &dst, 0, 1, &mut hand, true).unwrap_err().to_string();
        assert!(err.contains("non-finite activation at index 0"), "{err}");
        assert_eq!(b.corruptions(), 2);
    }

    #[test]
    fn transfer_rejects_out_of_range_rows_before_copying() {
        let (from, to) = pair();
        let src = from.alloc(16).unwrap();
        let dst = to.alloc(8).unwrap();
        let mut b = boundary();
        let mut hand: Vec<Box<dyn SharedHost>> = Vec::new();

        let err = transfer_f32(&mut b, &from, &src, 0, &to, &dst, 0, 4, &mut hand, false).unwrap_err().to_string();
        assert!(err.contains("destination range 0..16 outside 8 bytes"), "{err}");
        let err = transfer_f32(&mut b, &from, &src, 3, &to, &dst, 0, 2, &mut hand, false).unwrap_err().to_string();
        assert!(err.contains("source range 12..20 outside 16 bytes"), "{err}");
        assert_eq!((b.handoffs(), b.bytes()), (0, 0));
        assert!(hand.is_empty());
        assert!(to.take_log().is_empty());
    }

    #[test]
    fn read_f32_uses_the_receiver_shared_buffer_and_falls_back_to_pageable() {
        let (from, to) = pair();
        let src = from.alloc(16).unwrap();
        (&from as &dyn Backend).put(&[1.0f32, 2.0, 3.0, 4.0], &src, 0).unwrap();
        let mut b = boundary();
        let mut hand: Vec<Box<dyn SharedHost>> = Vec::new();

        let rows = read_f32(&mut b, &from, &src, 0, &to, 4, &mut hand, true).unwrap();
        assert_eq!(rows.as_slice(), &[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(b.transport(), BoundaryTransport::PinnedHost);
        assert_eq!((b.handoffs(), b.bytes()), (1, 16));
        drop(rows);
        assert_eq!(hand.len(), 1);
        assert!(to.take_log().is_empty()); // allocation only; the receiver uploads later

        let plain = MockBackend::new("cuda", "NVIDIA GeForce RTX 4060 Ti", false);
        let mut hand: Vec<Box<dyn SharedHost>> = Vec::new();
        let rows = read_f32(&mut b, &from, &src, 0, &plain, 4, &mut hand, false).unwrap();
        assert_eq!(rows.as_slice(), &[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(b.transport(), BoundaryTransport::PageableHost);
        assert!(hand.is_empty());
    }
}
