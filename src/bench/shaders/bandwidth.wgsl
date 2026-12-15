// Coalesced vec4<f32> McCalpin STREAM Triad GPU bandwidth kernel.
// Strictly WebGPU core / FXC Shader Model 5.1 (cs_5_1) compatible:
// uses only f32, vec4<f32>, and u32 (NO f16, NO subgroups).

struct TriadParams {
    num_vec4: u32,
    stride: u32,
    scalar: f32,
    _pad: u32,
};

@group(0) @binding(0) var<storage, read> src_b: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> src_c: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst_a: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> params: TriadParams;

// Fills `dst_a` on-GPU with `vec4<f32>(params.scalar)` using a grid-stride loop
// so large 192-256 MiB buffers initialize in milliseconds without PCIe upload.
@compute @workgroup_size(256, 1, 1)
fn init_fill(@builtin(global_invocation_id) gid: vec3<u32>) {
    let fill = vec4<f32>(params.scalar);
    var idx = gid.x;
    let n = params.num_vec4;
    let stride = params.stride;
    loop {
        if (idx >= n) {
            break;
        }
        dst_a[idx] = fill;
        idx = idx + stride;
    }
}

// Exact McCalpin STREAM Triad: `a[i] = b[i] + q * c[i]` (3 * 16 = 48 B per vec4<f32>).
// Adjacent threads access adjacent vec4<f32> elements for 100% coalesced DRAM bursts.
@compute @workgroup_size(256, 1, 1)
fn stream_triad(@builtin(global_invocation_id) gid: vec3<u32>) {
    let q = vec4<f32>(params.scalar);
    var idx = gid.x;
    let n = params.num_vec4;
    let stride = params.stride;
    loop {
        if (idx >= n) {
            break;
        }
        dst_a[idx] = src_b[idx] + q * src_c[idx];
        idx = idx + stride;
    }
}
