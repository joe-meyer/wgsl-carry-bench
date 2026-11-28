//! WGSL generators: per-thread unrolled big-integer kernels built from two primitives,
//! `mac(x, y, t, c) = x * y + t + c` as a (low, high) pair and `adc(x, y) = x + y` as (sum, carry).
//!
//! - `Form::U64`: `u64` arithmetic. Needs wgpu's native-only `SHADER_INT64`; WebGPU has no 64-bit integers.
//! - `Form::U32`: `u32` only. The high word of a product is rebuilt from four 16x16 products and each
//!   carry is found by comparing a sum with an operand. This is what a web page has to write today.
//!
//! The SPIR-V generator (`spirv.rs`) builds the same kernels with the carry and extended-multiply
//! instructions SPIR-V has and WGSL does not.

use std::fmt::Write as _;

pub const WG: u32 = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    /// `p = a * b`, the full `2n`-limb product.
    Mul,
    /// CIOS Montgomery multiplication, no final subtraction: `r = (a b + m n) / 2^(32 n)`, `r < 2n`.
    MontMul,
}

impl Op {
    pub fn name(self) -> &'static str {
        match self {
            Op::Mul => "multiply",
            Op::MontMul => "Montgomery multiply",
        }
    }
    pub fn in_words(self, n: usize) -> usize {
        match self {
            Op::Mul => 2 * n,
            Op::MontMul => 3 * n + 1,
        }
    }
    pub fn out_words(self, n: usize) -> usize {
        match self {
            Op::Mul => 2 * n,
            Op::MontMul => n,
        }
    }
    /// Number of `mac` steps per operation.
    pub fn macs(self, n: usize) -> usize {
        match self {
            Op::Mul => n * n,
            Op::MontMul => 2 * n * n,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Form {
    U64,
    U32,
}

impl Form {
    fn helpers(self) -> &'static str {
        match self {
            Form::U64 => {
                "\
fn mac(x: u32, y: u32, t: u32, c: u32) -> vec2<u32> {
    let p = u64(x) * u64(y) + u64(t) + u64(c);
    return vec2<u32>(u32(p), u32(p >> 32u));
}
fn adc(x: u32, y: u32) -> vec2<u32> {
    let s = u64(x) + u64(y);
    return vec2<u32>(u32(s), u32(s >> 32u));
}
"
            }
            Form::U32 => {
                "\
fn mac(x: u32, y: u32, t: u32, c: u32) -> vec2<u32> {
    let xl = x & 0xffffu;
    let xh = x >> 16u;
    let yl = y & 0xffffu;
    let yh = y >> 16u;
    let ll = xl * yl;
    let lh = xl * yh;
    let hl = xh * yl;
    let hh = xh * yh;
    let mid = (ll >> 16u) + (lh & 0xffffu) + (hl & 0xffffu);
    var hi = hh + (lh >> 16u) + (hl >> 16u) + (mid >> 16u);
    let lo = x * y;
    let lo1 = lo + t;
    hi += select(0u, 1u, lo1 < lo);
    let lo2 = lo1 + c;
    hi += select(0u, 1u, lo2 < lo1);
    return vec2<u32>(lo2, hi);
}
fn adc(x: u32, y: u32) -> vec2<u32> {
    let s = x + y;
    return vec2<u32>(s, select(0u, 1u, s < x));
}
"
            }
        }
    }
}

/// `params.x` threads, `params.y` repetitions; each repetition feeds its result back into `a`, so
/// nothing can be hoisted. With one repetition the output is exactly the operation's result.
pub fn kernel(form: Form, op: Op, n: usize) -> String {
    let mut s = String::new();
    s.push_str(
        "@group(0) @binding(0) var<uniform> params: vec4<u32>;
@group(0) @binding(1) var<storage, read> inp: array<u32>;
@group(0) @binding(2) var<storage, read_write> outp: array<u32>;
",
    );
    s.push_str(form.helpers());
    let _ = writeln!(s, "const STRIDE: u32 = {}u;", op.in_words(n));
    let _ = writeln!(s, "const OUT: u32 = {}u;", op.out_words(n));
    let _ = writeln!(s, "@compute @workgroup_size({WG})");
    s.push_str("fn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n");
    s.push_str("    let tid = gid.x;\n    if (tid >= params.x) { return; }\n    let base = tid * STRIDE;\n");
    for i in 0..n {
        let _ = writeln!(s, "    var a{i} = inp[base + {i}u];");
    }
    for i in 0..n {
        let _ = writeln!(s, "    let b{i} = inp[base + {}u];", n + i);
    }
    let width = match op {
        Op::Mul => 2 * n,
        Op::MontMul => {
            for i in 0..n {
                let _ = writeln!(s, "    let n{i} = inp[base + {}u];", 2 * n + i);
            }
            let _ = writeln!(s, "    let ninv = inp[base + {}u];", 3 * n);
            n + 2
        }
    };
    for k in 0..width {
        let _ = writeln!(s, "    var t{k} = 0u;");
    }
    s.push_str("    for (var rep = 0u; rep < params.y; rep++) {\n");
    for k in 0..width {
        let _ = writeln!(s, "        t{k} = 0u;");
    }
    match op {
        Op::Mul => {
            for i in 0..n {
                s.push_str("        { var c = 0u;\n");
                for j in 0..n {
                    let _ = writeln!(
                        s,
                        "          {{ let r = mac(a{i}, b{j}, t{}, c); t{} = r.x; c = r.y; }}",
                        i + j,
                        i + j
                    );
                }
                let _ = writeln!(s, "          t{} = c; }}", i + n);
            }
            for i in 0..n {
                let _ = writeln!(s, "        a{i} = a{i} ^ t{i};");
            }
        }
        Op::MontMul => {
            for i in 0..n {
                s.push_str("        { var c = 0u;\n");
                for j in 0..n {
                    let _ = writeln!(
                        s,
                        "          {{ let r = mac(a{j}, b{i}, t{j}, c); t{j} = r.x; c = r.y; }}"
                    );
                }
                let _ = writeln!(
                    s,
                    "          {{ let q = adc(t{n}, c); t{n} = q.x; t{} = q.y; }}",
                    n + 1
                );
                s.push_str("          let m = t0 * ninv;\n");
                s.push_str("          { let r = mac(m, n0, t0, 0u); c = r.y; }\n");
                for j in 1..n {
                    let _ = writeln!(
                        s,
                        "          {{ let r = mac(m, n{j}, t{j}, c); t{} = r.x; c = r.y; }}",
                        j - 1
                    );
                }
                let _ = writeln!(
                    s,
                    "          {{ let q = adc(t{n}, c); t{} = q.x; t{n} = t{} + q.y; }} }}",
                    n - 1,
                    n + 1
                );
            }
            for i in 0..n {
                let _ = writeln!(s, "        a{i} = t{i};");
            }
        }
    }
    s.push_str("    }\n");
    match op {
        Op::Mul => {
            for k in 0..2 * n {
                let _ = writeln!(s, "    outp[tid * OUT + {k}u] = t{k};");
            }
        }
        Op::MontMul => {
            for k in 0..n {
                let _ = writeln!(s, "    outp[tid * OUT + {k}u] = a{k};");
            }
        }
    }
    s.push_str("}\n");
    s
}
