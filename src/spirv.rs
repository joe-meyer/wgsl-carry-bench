//! The same kernels as `wgsl.rs`, written directly in SPIR-V so they can use the instructions WGSL
//! cannot express: `OpIAddCarry` (add with carry out) and `OpUMulExtended` (32x32 -> 64 multiply,
//! both halves). Same bindings, same unrolled straight-line structure, same variables as the
//! WGSL kernels, so the only difference is how `mac` and `adc` are formed.
//!
//! `mac(x, y, t, c)` = `x * y + t + c` as (low, high):
//!   (lo, hi) = UMulExtended(x, y);  (lo1, c1) = IAddCarry(lo, t);  (lo2, c2) = IAddCarry(lo1, c);
//!   high = hi + c1 + c2.

use crate::wgsl::{Op, WG};
use rspirv::dr::{Builder, Operand};
use rspirv::spirv::{
    AddressingModel, BuiltIn, Capability, Decoration, ExecutionMode, ExecutionModel,
    FunctionControl, LoopControl, MemoryModel, SelectionControl, StorageClass, Word,
};

struct Gen {
    consts: std::collections::HashMap<u32, Word>,
    b: Builder,
    u32t: Word,
    pair: Word,
    zero: Word,
}

impl Gen {
    fn cst(&mut self, v: u32) -> Word {
        let (b, ty) = (&mut self.b, self.u32t);
        *self
            .consts
            .entry(v)
            .or_insert_with(|| b.constant_bit32(ty, v))
    }
    fn ld(&mut self, var: Word) -> Word {
        self.b.load(self.u32t, None, var, None, []).unwrap()
    }
    fn st(&mut self, var: Word, val: Word) {
        self.b.store(var, val, None, []).unwrap();
    }
    fn add(&mut self, x: Word, y: Word) -> Word {
        self.b.i_add(self.u32t, None, x, y).unwrap()
    }
    fn extract(&mut self, pair: Word, i: u32) -> Word {
        self.b
            .composite_extract(self.u32t, None, pair, [i])
            .unwrap()
    }
    /// (low, high) of x * y + t + c.
    fn mac(&mut self, x: Word, y: Word, t: Word, c: Word) -> (Word, Word) {
        let prod = self.b.u_mul_extended(self.pair, None, x, y).unwrap();
        let (lo, hi) = (self.extract(prod, 0), self.extract(prod, 1));
        let s1 = self.b.i_add_carry(self.pair, None, lo, t).unwrap();
        let (lo1, c1) = (self.extract(s1, 0), self.extract(s1, 1));
        let s2 = self.b.i_add_carry(self.pair, None, lo1, c).unwrap();
        let (lo2, c2) = (self.extract(s2, 0), self.extract(s2, 1));
        let h1 = self.add(hi, c1);
        let h2 = self.add(h1, c2);
        (lo2, h2)
    }
    /// (sum, carry) of x + y.
    fn adc(&mut self, x: Word, y: Word) -> (Word, Word) {
        let s = self.b.i_add_carry(self.pair, None, x, y).unwrap();
        (self.extract(s, 0), self.extract(s, 1))
    }
}

/// SPIR-V words for `op` on `n` limbs per thread (see `wgsl::kernel` for the contract).
pub fn kernel(op: Op, n: usize) -> Vec<u32> {
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical, MemoryModel::GLSL450);
    let void = b.type_void();
    let fn_ty = b.type_function(void, []);
    let u32t = b.type_int(32, 0);
    let bool_t = b.type_bool();
    let uvec3 = b.type_vector(u32t, 3);
    let uvec4 = b.type_vector(u32t, 4);
    let pair = b.type_struct([u32t, u32t]);

    // Bindings: 0 uniform { uvec4 }, 1 readonly storage { u32[] }, 2 storage { u32[] }.
    let rt = b.type_runtime_array(u32t);
    b.decorate(rt, Decoration::ArrayStride, [Operand::LiteralBit32(4)]);
    // rspirv de-duplicates identical types, so one struct type serves both storage buffers; the input
    // one is marked NonWritable on its variable below.
    let sb = b.type_struct([rt]);
    b.decorate(sb, Decoration::Block, []);
    b.member_decorate(sb, 0, Decoration::Offset, [Operand::LiteralBit32(0)]);
    let ub = b.type_struct([uvec4]);
    b.decorate(ub, Decoration::Block, []);
    b.member_decorate(ub, 0, Decoration::Offset, [Operand::LiteralBit32(0)]);

    let p_ub = b.type_pointer(None, StorageClass::Uniform, ub);
    let p_sb = b.type_pointer(None, StorageClass::StorageBuffer, sb);
    let params = b.variable(p_ub, None, StorageClass::Uniform, None);
    let inp = b.variable(p_sb, None, StorageClass::StorageBuffer, None);
    let outp = b.variable(p_sb, None, StorageClass::StorageBuffer, None);
    b.decorate(inp, Decoration::NonWritable, []);
    for (var, binding) in [(params, 0), (inp, 1), (outp, 2)] {
        b.decorate(var, Decoration::DescriptorSet, [Operand::LiteralBit32(0)]);
        b.decorate(var, Decoration::Binding, [Operand::LiteralBit32(binding)]);
    }
    let p_in_uvec3 = b.type_pointer(None, StorageClass::Input, uvec3);
    let gid = b.variable(p_in_uvec3, None, StorageClass::Input, None);
    b.decorate(
        gid,
        Decoration::BuiltIn,
        [Operand::BuiltIn(BuiltIn::GlobalInvocationId)],
    );
    let ptr_fn_u32 = b.type_pointer(None, StorageClass::Function, u32t);
    let ptr_ub_u32 = b.type_pointer(None, StorageClass::Uniform, u32t);
    let ptr_sb_u32 = b.type_pointer(None, StorageClass::StorageBuffer, u32t);
    let p_in_u32 = b.type_pointer(None, StorageClass::Input, u32t);

    let zero = b.constant_bit32(u32t, 0);
    let mut g = Gen {
        consts: std::collections::HashMap::from([(0, zero)]),
        b,
        u32t,
        pair,
        zero,
    };

    let main =
        g.b.begin_function(void, None, FunctionControl::NONE, fn_ty)
            .unwrap();
    g.b.begin_block(None).unwrap();

    // Function-scope variables go first: a (the evolving left operand), t (the accumulator), rep.
    let width = match op {
        Op::Mul => 2 * n,
        Op::MontMul => n + 2,
    };
    let a: Vec<Word> = (0..n)
        .map(|_| g.b.variable(ptr_fn_u32, None, StorageClass::Function, None))
        .collect();
    let t: Vec<Word> = (0..width)
        .map(|_| g.b.variable(ptr_fn_u32, None, StorageClass::Function, None))
        .collect();
    let rep = g.b.variable(ptr_fn_u32, None, StorageClass::Function, None);

    // tid = gid.x; if (tid >= params.x) return;
    let c0 = g.zero;
    let c1 = g.cst(1);
    let gx_ptr = g.b.access_chain(p_in_u32, None, gid, [c0]).unwrap();
    let tid = g.b.load(u32t, None, gx_ptr, None, []).unwrap();
    let px_ptr =
        g.b.access_chain(ptr_ub_u32, None, params, [c0, c0])
            .unwrap();
    let count = g.b.load(u32t, None, px_ptr, None, []).unwrap();
    let out_of_range = g.b.u_greater_than_equal(bool_t, None, tid, count).unwrap();
    let (early, cont0) = (g.b.id(), g.b.id());
    g.b.selection_merge(cont0, SelectionControl::NONE).unwrap();
    g.b.branch_conditional(out_of_range, early, cont0, [])
        .unwrap();
    g.b.begin_block(Some(early)).unwrap();
    g.b.ret().unwrap();
    g.b.begin_block(Some(cont0)).unwrap();

    // Inputs: base = tid * STRIDE; a_i, b_i (and n_i, ninv) from inp.
    let stride = g.cst(op.in_words(n) as u32);
    let base = g.b.i_mul(u32t, None, tid, stride).unwrap();
    let load_in = |g: &mut Gen, k: usize| -> Word {
        let kc = g.cst(k as u32);
        let idx = g.add(base, kc);
        let p = g.b.access_chain(ptr_sb_u32, None, inp, [c0, idx]).unwrap();
        g.b.load(u32t, None, p, None, []).unwrap()
    };
    for (i, &ai) in a.iter().enumerate() {
        let v = load_in(&mut g, i);
        g.st(ai, v);
    }
    let bs: Vec<Word> = (0..n).map(|i| load_in(&mut g, n + i)).collect();
    let (ns, ninv) = match op {
        Op::Mul => (Vec::new(), c0),
        Op::MontMul => (
            (0..n).map(|i| load_in(&mut g, 2 * n + i)).collect(),
            load_in(&mut g, 3 * n),
        ),
    };
    for &tv in &t {
        g.st(tv, c0);
    }
    let py_ptr =
        g.b.access_chain(ptr_ub_u32, None, params, [c0, c1])
            .unwrap();
    let reps = g.b.load(u32t, None, py_ptr, None, []).unwrap();
    g.st(rep, c0);

    // for (rep = 0; rep < params.y; rep++) { ... }
    let (header, body, cont, merge) = (g.b.id(), g.b.id(), g.b.id(), g.b.id());
    g.b.branch(header).unwrap();
    g.b.begin_block(Some(header)).unwrap();
    let r = g.ld(rep);
    let more = g.b.u_less_than(bool_t, None, r, reps).unwrap();
    // OpLoopMerge must be the instruction just before the block's terminator.
    g.b.loop_merge(merge, cont, LoopControl::NONE, []).unwrap();
    g.b.branch_conditional(more, body, merge, []).unwrap();
    g.b.begin_block(Some(body)).unwrap();

    for &tv in &t {
        g.st(tv, c0);
    }
    match op {
        Op::Mul => {
            for i in 0..n {
                let ai = g.ld(a[i]);
                let mut c = c0;
                for (j, &bj) in bs.iter().enumerate() {
                    let tk = g.ld(t[i + j]);
                    let (lo, hi) = g.mac(ai, bj, tk, c);
                    g.st(t[i + j], lo);
                    c = hi;
                }
                g.st(t[i + n], c);
            }
            for i in 0..n {
                let (x, y) = (g.ld(a[i]), g.ld(t[i]));
                let v = g.b.bitwise_xor(u32t, None, x, y).unwrap();
                g.st(a[i], v);
            }
        }
        Op::MontMul => {
            for &bi in &bs {
                let mut c = c0;
                for j in 0..n {
                    let (aj, tj) = (g.ld(a[j]), g.ld(t[j]));
                    let (lo, hi) = g.mac(aj, bi, tj, c);
                    g.st(t[j], lo);
                    c = hi;
                }
                let tn = g.ld(t[n]);
                let (s, carry) = g.adc(tn, c);
                g.st(t[n], s);
                g.st(t[n + 1], carry);
                let t0 = g.ld(t[0]);
                let m = g.b.i_mul(u32t, None, t0, ninv).unwrap();
                let t0 = g.ld(t[0]);
                let (_, mut c) = g.mac(m, ns[0], t0, c0);
                for j in 1..n {
                    let tj = g.ld(t[j]);
                    let (lo, hi) = g.mac(m, ns[j], tj, c);
                    g.st(t[j - 1], lo);
                    c = hi;
                }
                let tn = g.ld(t[n]);
                let (s, carry) = g.adc(tn, c);
                g.st(t[n - 1], s);
                let tn1 = g.ld(t[n + 1]);
                let top = g.add(tn1, carry);
                g.st(t[n], top);
            }
            for i in 0..n {
                let v = g.ld(t[i]);
                g.st(a[i], v);
            }
        }
    }
    g.b.branch(cont).unwrap();
    g.b.begin_block(Some(cont)).unwrap();
    let r = g.ld(rep);
    let r1 = g.add(r, c1);
    g.st(rep, r1);
    g.b.branch(header).unwrap();
    g.b.begin_block(Some(merge)).unwrap();

    // Stores: Mul writes the 2n product limbs t, MontMul the n result limbs a.
    let out_stride = g.cst(op.out_words(n) as u32);
    let obase = g.b.i_mul(u32t, None, tid, out_stride).unwrap();
    let (src, count) = match op {
        Op::Mul => (&t, 2 * n),
        Op::MontMul => (&a, n),
    };
    for (k, &sk) in src.iter().take(count).enumerate() {
        let v = g.ld(sk);
        let kc = g.cst(k as u32);
        let idx = g.add(obase, kc);
        let p = g.b.access_chain(ptr_sb_u32, None, outp, [c0, idx]).unwrap();
        g.st(p, v);
    }
    g.b.ret().unwrap();
    g.b.end_function().unwrap();
    g.b.entry_point(ExecutionModel::GLCompute, main, "main", [gid]);
    g.b.execution_mode(main, ExecutionMode::LocalSize, [WG, 1, 1]);
    rspirv::binary::Assemble::assemble(&g.b.module())
}

/// Text disassembly of `words`, for reading the generated module.
pub fn disassemble(words: &[u32]) -> String {
    use rspirv::binary::Disassemble;
    rspirv::dr::load_words(words)
        .map(|m| m.disassemble())
        .unwrap_or_else(|e| format!("invalid module: {e:?}"))
}
