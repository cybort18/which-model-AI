// Register-tiled FP32 FMA micro-kernel seeded via packed Q4 (u32 -> 8 x 4-bit nibbles)
// dequantize-to-f32. Strictly WebGPU core / FXC Shader Model 5.1 (cs_5_1) compatible:
// uses only f32, vec4<f32>, and u32 (NO f16, NO subgroups).
//
// Exact FLOPs per thread per outer loop iteration:
//   4 unrolled steps * 8 vec4<f32> accumulators * 4 lanes * 2 FLOPs/FMA = 256 FLOPs.
//
// Anti-DCE & Numerical Stability Guarantees:
// - `d0`/`d1` in [0.996, 0.999] and `b0`/`b1` in [0.001, 0.004] are unpacked at runtime
//   from packed Q4 nibbles so FXC cannot constant-fold the loop.
// - Every lane satisfies `bias / (1 - decay) == 1.0`, converging strictly to 1.0 with
//   zero NaN, Inf, or slow denormal values for any iteration count.
// - Non-linear pairwise product reduction `(a0*a4 + a1*a5) + (a2*a6 + a3*a7)` prevents
//   fast-math algebraic collapse of independent accumulators and converges to vec4(4.0).

struct ComputeParams {
    iters: u32,
    q4_mask: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<storage, read> q4_weights: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> params: ComputeParams;

fn unpack_q4_vec4(packed: u32, shift_base: u32) -> vec4<f32> {
    let n0 = f32((packed >> (shift_base + 0u)) & 0xFu);
    let n1 = f32((packed >> (shift_base + 4u)) & 0xFu);
    let n2 = f32((packed >> (shift_base + 8u)) & 0xFu);
    let n3 = f32((packed >> (shift_base + 12u)) & 0xFu);
    return vec4<f32>(n0, n1, n2, n3);
}

@compute @workgroup_size(256, 1, 1)
fn fp32_fma_q4_tiled(@builtin(global_invocation_id) gid: vec3<u32>) {
    let packed = q4_weights[gid.x & params.q4_mask];
    let q_lo = unpack_q4_vec4(packed, 0u);
    let q_hi = unpack_q4_vec4(packed, 16u);

    let step0 = vec4<f32>(0.0002) * q_lo;
    let step1 = vec4<f32>(0.0002) * q_hi;
    let d0 = vec4<f32>(0.999) - step0;
    let b0 = vec4<f32>(0.001) + step0;
    let d1 = vec4<f32>(0.999) - step1;
    let b1 = vec4<f32>(0.001) + step1;

    let d2 = d0.yzwx;
    let b2 = b0.yzwx;
    let d3 = d1.zwxy;
    let b3 = b1.zwxy;

    var a0 = vec4<f32>(1.00) + vec4<f32>(0.01) * q_lo;
    var a1 = vec4<f32>(1.00) + vec4<f32>(0.01) * q_hi;
    var a2 = vec4<f32>(1.04) + vec4<f32>(0.01) * q_lo.yzwx;
    var a3 = vec4<f32>(1.04) + vec4<f32>(0.01) * q_hi.zwxy;
    var a4 = vec4<f32>(0.96) + vec4<f32>(0.01) * q_lo.zwxy;
    var a5 = vec4<f32>(0.96) + vec4<f32>(0.01) * q_hi.yzwx;
    var a6 = vec4<f32>(1.02) + vec4<f32>(0.01) * q_lo.wxyz;
    var a7 = vec4<f32>(0.98) + vec4<f32>(0.01) * q_hi.wxyz;

    let iters = params.iters;
    for (var i: u32 = 0u; i < iters; i = i + 1u) {
        a0 = fma(a0, d0, b0);
        a1 = fma(a1, d1, b1);
        a2 = fma(a2, d2, b2);
        a3 = fma(a3, d3, b3);
        a4 = fma(a4, d2, b2);
        a5 = fma(a5, d3, b3);
        a6 = fma(a6, d0, b0);
        a7 = fma(a7, d1, b1);

        a0 = fma(a0, d0, b0);
        a1 = fma(a1, d1, b1);
        a2 = fma(a2, d2, b2);
        a3 = fma(a3, d3, b3);
        a4 = fma(a4, d2, b2);
        a5 = fma(a5, d3, b3);
        a6 = fma(a6, d0, b0);
        a7 = fma(a7, d1, b1);

        a0 = fma(a0, d0, b0);
        a1 = fma(a1, d1, b1);
        a2 = fma(a2, d2, b2);
        a3 = fma(a3, d3, b3);
        a4 = fma(a4, d2, b2);
        a5 = fma(a5, d3, b3);
        a6 = fma(a6, d0, b0);
        a7 = fma(a7, d1, b1);

        a0 = fma(a0, d0, b0);
        a1 = fma(a1, d1, b1);
        a2 = fma(a2, d2, b2);
        a3 = fma(a3, d3, b3);
        a4 = fma(a4, d2, b2);
        a5 = fma(a5, d3, b3);
        a6 = fma(a6, d0, b0);
        a7 = fma(a7, d1, b1);
    }

    out_buf[gid.x] = (a0 * a4 + a1 * a5) + (a2 * a6 + a3 * a7);
}
