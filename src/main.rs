//! Big-integer multiply with and without native add-with-carry / extended multiply.
//!
//! WGSL has neither, so a 32-bit-limb kernel written for the web has to rebuild carries and the
//! high word of every product from `u32` operations. SPIR-V has both (`OpIAddCarry`,
//! `OpUMulExtended`). This runs the same unrolled per-thread kernels three ways on the selected GPU:
//!
//!   wgsl u32   what WebGPU allows today (also valid natively)
//!   wgsl u64   `u64` arithmetic: wgpu native only (`SHADER_INT64`), not available in WebGPU
//!   spirv      the same kernel with OpIAddCarry / OpUMulExtended, loaded through wgpu's SPIR-V
//!              passthrough (Vulkan only): what a native carry / extended-multiply builtin would give
//!
//! Every kernel is checked against exact big-integer arithmetic before it is timed.
//!
//!   cargo run --release -- --limbs 8,16,32 --ops mul,montmul
//!   BENCH_ADAPTER=4070 BENCH_BACKEND=vulkan cargo run --release
//!
//! Timing: a dispatch of 2 repetitions per thread (best of 3), then repetitions doubled until a
//! dispatch takes about --budget seconds; rate = threads x (R_long - 2) / (t_long - t_short).

mod spirv;
mod wgsl;

use num_bigint::BigUint;
use num_traits::{One, Zero};
use std::time::Instant;
use wgsl::{Form, Op, WG};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Wgsl(Form),
    Spirv,
}

impl Kind {
    fn label(self) -> &'static str {
        match self {
            Kind::Wgsl(Form::U32) => "wgsl u32 (web-valid)",
            Kind::Wgsl(Form::U64) => "wgsl u64 (native only)",
            Kind::Spirv => "spirv carry+mulext",
        }
    }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn bits(&mut self, bits: u32) -> BigUint {
        let mut v = BigUint::zero();
        for i in 0..bits.div_ceil(32) {
            v |= BigUint::from(self.next() as u32) << (32 * i);
        }
        v & ((BigUint::one() << bits) - 1u32)
    }
}

fn limbs(x: &BigUint, n: usize) -> Vec<u32> {
    let mut d = x.to_u32_digits();
    d.resize(n, 0);
    d
}

/// -n^-1 mod 2^32 for odd n.
fn neg_inv(n: &BigUint) -> u32 {
    let n0 = n.to_u32_digits()[0];
    let mut inv = n0;
    for _ in 0..4 {
        inv = inv.wrapping_mul(2u32.wrapping_sub(n0.wrapping_mul(inv)));
    }
    inv.wrapping_neg()
}

/// Inputs for `threads` operations. The first threads are edge cases (all ones, zero, one, n - 1);
/// Montgomery moduli are odd with the top four bits clear so the result is below 2n.
fn make_inputs(op: Op, n: usize, threads: u32) -> (Vec<u32>, Vec<BigUint>) {
    let bits = 32 * n as u32;
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ n as u64);
    let mut words = Vec::new();
    let mut moduli = Vec::new();
    let full = (BigUint::one() << bits) - 1u32;
    for t in 0..threads {
        match op {
            Op::Mul => {
                let (a, b) = match t {
                    0 => (full.clone(), full.clone()),
                    1 => (BigUint::zero(), full.clone()),
                    2 => (BigUint::one(), full.clone()),
                    _ => (rng.bits(bits), rng.bits(bits)),
                };
                words.extend(limbs(&a, n));
                words.extend(limbs(&b, n));
            }
            Op::MontMul => {
                let m = match t {
                    0 | 1 => (BigUint::one() << (bits - 4)) - 1u32,
                    _ => rng.bits(bits - 4) | BigUint::one(),
                };
                let (a, b) = match t {
                    0 => (&m - 1u32, &m - 1u32),
                    1 => (BigUint::zero(), &m - 1u32),
                    _ => (rng.bits(bits + 64) % &m, rng.bits(bits + 64) % &m),
                };
                words.extend(limbs(&a, n));
                words.extend(limbs(&b, n));
                words.extend(limbs(&m, n));
                words.push(neg_inv(&m));
                moduli.push(m);
            }
        }
    }
    (words, moduli)
}

/// Exact check of one repetition's output for the first `check` threads.
fn verify(
    op: Op,
    n: usize,
    inp: &[u32],
    moduli: &[BigUint],
    out: &[u32],
    check: usize,
) -> Result<(), String> {
    let (is, os) = (op.in_words(n), op.out_words(n));
    for t in 0..check {
        let a = BigUint::new(inp[t * is..t * is + n].to_vec());
        let b = BigUint::new(inp[t * is + n..t * is + 2 * n].to_vec());
        let got = BigUint::new(out[t * os..(t + 1) * os].to_vec());
        let ab = &a * &b;
        let ok = match op {
            Op::Mul => got == ab,
            Op::MontMul => {
                // r R = a b + m n for some m in [0, R): the Montgomery product, unreduced (r < 2n).
                let (r, modulus) = (BigUint::one() << (32 * n), &moduli[t]);
                let lhs = &got * &r;
                lhs >= ab && {
                    let d = lhs - ab;
                    (&d % modulus).is_zero() && d / modulus < r && got < modulus * 2u32
                }
            }
        };
        if !ok {
            return Err(format!("thread {t}: wrong result for a={a:x} b={b:x}"));
        }
    }
    Ok(())
}

struct Bench {
    device: wgpu::Device,
    queue: wgpu::Queue,
    bgl: wgpu::BindGroupLayout,
    layout: wgpu::PipelineLayout,
}

impl Bench {
    fn pipeline(&self, kind: Kind, op: Op, n: usize) -> Result<wgpu::ComputePipeline, String> {
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = match kind {
            Kind::Wgsl(form) => self
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: None,
                    source: wgpu::ShaderSource::Wgsl(wgsl::kernel(form, op, n).into()),
                }),
            Kind::Spirv => {
                let words = spirv::kernel(op, n);
                // SAFETY: the SPIR-V is generated by spirv.rs for the bindings declared in `bgl`;
                // it is passed to the driver unvalidated, as the passthrough API documents.
                unsafe {
                    self.device.create_shader_module_passthrough(
                        wgpu::ShaderModuleDescriptorPassthrough {
                            entry_points: vec![wgpu::PassthroughShaderEntryPoint {
                                name: "main".into(),
                                workgroup_size: (WG, 1, 1),
                            }]
                            .into(),
                            spirv: Some(words.into()),
                            ..Default::default()
                        },
                    )
                }
            }
        };
        let pipeline = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: None,
                layout: Some(&self.layout),
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
        match pollster::block_on(scope.pop()) {
            Some(e) => Err(e.to_string()),
            None => Ok(pipeline),
        }
    }
}

struct Run<'a> {
    bench: &'a Bench,
    pipeline: wgpu::ComputePipeline,
    bind: wgpu::BindGroup,
    params: wgpu::Buffer,
    out: wgpu::Buffer,
    staging: wgpu::Buffer,
    threads: u32,
    out_bytes: u64,
}

impl<'a> Run<'a> {
    fn new(
        bench: &'a Bench,
        pipeline: wgpu::ComputePipeline,
        inp: &[u32],
        threads: u32,
        out_words: usize,
    ) -> Run<'a> {
        let d = &bench.device;
        let buf = |size: u64, usage| {
            d.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let out_bytes = 4 * out_words as u64 * u64::from(threads);
        let params = buf(
            16,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let inp_buf = buf(
            4 * inp.len() as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let out = buf(
            out_bytes,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let staging = buf(
            out_bytes,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        );
        bench
            .queue
            .write_buffer(&inp_buf, 0, bytemuck::cast_slice(inp));
        fn entry(binding: u32, b: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry {
                binding,
                resource: b.as_entire_binding(),
            }
        }
        let bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &bench.bgl,
            entries: &[entry(0, &params), entry(1, &inp_buf), entry(2, &out)],
        });
        Run {
            bench,
            pipeline,
            bind,
            params,
            out,
            staging,
            threads,
            out_bytes,
        }
    }

    fn dispatch(&self, reps: u32) -> f64 {
        let b = self.bench;
        b.queue.write_buffer(
            &self.params,
            0,
            bytemuck::cast_slice(&[self.threads, reps, 0, 0]),
        );
        let mut enc = b.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind, &[]);
            pass.dispatch_workgroups(self.threads.div_ceil(WG), 1, 1);
        }
        let start = Instant::now();
        b.queue.submit([enc.finish()]);
        b.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
        start.elapsed().as_secs_f64()
    }

    fn best(&self, reps: u32, runs: usize) -> f64 {
        (0..runs)
            .map(|_| self.dispatch(reps))
            .fold(f64::MAX, f64::min)
    }

    fn read_out(&self) -> Vec<u32> {
        let b = self.bench;
        let mut enc = b.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&self.out, 0, &self.staging, 0, self.out_bytes);
        b.queue.submit([enc.finish()]);
        let slice = self.staging.slice(..);
        slice.map_async(wgpu::MapMode::Read, |r| r.expect("map"));
        b.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
        let words = bytemuck::cast_slice(&slice.get_mapped_range().expect("mapped range")).to_vec();
        self.staging.unmap();
        words
    }

    /// Operations per second per thread-repetition, by the slope method.
    fn rate(&self, budget: f64) -> Result<f64, String> {
        let t_short = self.best(2, 3);
        let mut reps = 8;
        let mut t_long = self.best(reps, 1);
        while t_long < budget && reps < 1 << 16 {
            reps *= 2;
            t_long = self.best(reps, 1);
        }
        t_long = t_long.min(self.best(reps, 2));
        if t_long <= t_short {
            return Err("timing too noisy".into());
        }
        Ok(f64::from(self.threads) * f64::from(reps - 2) / (t_long - t_short))
    }
}

fn arg<T: std::str::FromStr>(args: &[String], name: &str) -> Option<T> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1)?.parse().ok())
}

fn main() {
    let worker = std::thread::Builder::new()
        .stack_size(256 << 20)
        .spawn(run)
        .expect("spawn");
    if worker.join().is_err() {
        std::process::exit(1);
    }
}

fn run() {
    let args: Vec<String> = std::env::args().collect();
    let limbs_list: Vec<usize> = arg::<String>(&args, "--limbs")
        .unwrap_or_else(|| "8,16,32".into())
        .split(',')
        .map(|s| s.parse().expect("--limbs"))
        .collect();
    let ops: Vec<String> = arg::<String>(&args, "--ops")
        .unwrap_or_else(|| "mul,montmul".into())
        .split(',')
        .map(str::to_string)
        .collect();
    let threads: u32 = arg(&args, "--threads").unwrap_or(1 << 16);
    let budget: f64 = arg(&args, "--budget").unwrap_or(0.25);

    if let Some(path) = arg::<String>(&args, "--dump-spirv") {
        // --dump-spirv FILE [--limbs N] [--ops mul|montmul]: write the disassembly and exit.
        let op = if ops[0] == "montmul" {
            Op::MontMul
        } else {
            Op::Mul
        };
        let words = spirv::kernel(op, limbs_list[0]);
        std::fs::write(&path, spirv::disassemble(&words)).expect("write");
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        std::fs::write(format!("{path}.spv"), bytes).expect("write");
        return;
    }
    let instance = wgpu::Instance::default();
    let (name, backend) = (
        std::env::var("BENCH_ADAPTER")
            .ok()
            .map(|s| s.to_lowercase()),
        std::env::var("BENCH_BACKEND")
            .ok()
            .map(|s| s.to_lowercase()),
    );
    let adapter = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::all()))
        .into_iter()
        .filter(|a| {
            let i = a.get_info();
            name.as_ref()
                .is_none_or(|w| i.name.to_lowercase().contains(w))
                && backend
                    .as_ref()
                    .is_none_or(|w| format!("{:?}", i.backend).to_lowercase().contains(w))
                && (i.device_type != wgpu::DeviceType::Cpu || name.is_some())
        })
        .max_by_key(|a| matches!(a.get_info().device_type, wgpu::DeviceType::DiscreteGpu))
        .expect("no adapter matches BENCH_ADAPTER / BENCH_BACKEND");
    let info = adapter.get_info();
    let want = wgpu::Features::SHADER_INT64 | wgpu::Features::PASSTHROUGH_SHADERS;
    let features = adapter.features() & want;
    let has_u64 = features.contains(wgpu::Features::SHADER_INT64);
    let has_spirv = features.contains(wgpu::Features::PASSTHROUGH_SHADERS)
        && info.backend == wgpu::Backend::Vulkan;
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: features,
        ..Default::default()
    }))
    .expect("device");
    device.set_device_lost_callback(|reason, msg| eprintln!("DEVICE LOST: {reason:?}: {msg}"));
    device.on_uncaptured_error(std::sync::Arc::new(|e| eprintln!("wgpu error: {e}")));
    let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[
            entry(0, wgpu::BufferBindingType::Uniform),
            entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
            entry(2, wgpu::BufferBindingType::Storage { read_only: false }),
        ],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let bench = Bench {
        device,
        queue,
        bgl,
        layout,
    };

    println!(
        "{} [{:?}] driver: {} {} | SHADER_INT64: {has_u64}, SPIR-V passthrough: {has_spirv} | {threads} threads",
        info.name, info.backend, info.driver, info.driver_info
    );
    println!(
        "{:<20} {:>5} {:<24} {:>12} {:>10} {:>12}",
        "operation", "bits", "kernel", "M ops/s", "G mac/s", "time vs spirv"
    );
    let mut failed = false;
    for op_name in &ops {
        let op = match op_name.as_str() {
            "mul" => Op::Mul,
            "montmul" => Op::MontMul,
            other => panic!("unknown op {other} (mul, montmul)"),
        };
        for &n in &limbs_list {
            let (inp, moduli) = make_inputs(op, n, threads);
            let mut rows: Vec<(Kind, f64)> = Vec::new();
            for kind in [Kind::Wgsl(Form::U32), Kind::Wgsl(Form::U64), Kind::Spirv] {
                let label = format!("{:<20} {:>5} {:<24}", op.name(), 32 * n, kind.label());
                if kind == Kind::Wgsl(Form::U64) && !has_u64 {
                    println!("{label} skipped: no SHADER_INT64");
                    continue;
                }
                if kind == Kind::Spirv && !has_spirv {
                    println!("{label} skipped: needs Vulkan and PASSTHROUGH_SHADERS");
                    continue;
                }
                let run = bench
                    .pipeline(kind, op, n)
                    .map(|p| Run::new(&bench, p, &inp, threads, op.out_words(n)));
                let run = match run {
                    Ok(r) => r,
                    Err(e) => {
                        println!("{label} rejected: {}", e.lines().next().unwrap_or(""));
                        failed = true;
                        continue;
                    }
                };
                run.dispatch(1);
                if let Err(e) = verify(op, n, &inp, &moduli, &run.read_out(), 256) {
                    println!("{label} FAILED the exact check: {e}");
                    failed = true;
                    continue;
                }
                match run.rate(budget) {
                    Ok(r) => {
                        println!(
                            "{label} {:>12.3} {:>10.2}",
                            r / 1e6,
                            r * op.macs(n) as f64 / 1e9
                        );
                        rows.push((kind, r));
                    }
                    Err(e) => {
                        println!("{label} {e}");
                        failed = true;
                    }
                }
            }
            if let Some(&(_, native)) = rows.iter().find(|(k, _)| *k == Kind::Spirv) {
                for (k, r) in rows.iter().filter(|(k, _)| *k != Kind::Spirv) {
                    println!(
                        "    -> {} takes {:.2}x the time of {}",
                        k.label(),
                        native / r,
                        Kind::Spirv.label()
                    );
                }
            }
        }
    }
    if failed {
        std::process::exit(1);
    }
}
