const TWO_PI: f32 = 6.283185307179586;

const FLAG_CLEAR: u32 = 1u;
const FLAG_FINALIZE: u32 = 2u;

struct Complex {
    re: f32,
    im: f32,
}

struct GpuQuadNode {
    r_hi: f32,
    r_lo: f32,
    weight_re: f32,
    weight_im: f32,
}

struct Rings1dUniforms {
    z: vec2<f32>,
    inv_lambda: vec2<f32>,
    lambda: f32,
    k: f32,
    num_rhos: u32,
    chunk_start: u32,
    chunk_count: u32,
    flags: u32,
    zero_f32: f32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: Rings1dUniforms;
@group(0) @binding(1) var<storage, read> nodes: array<GpuQuadNode>;
@group(0) @binding(2) var<storage, read> rhos: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> output: array<Complex>;

// --- Portable emulated double-float (df64 = (hi, lo)) arithmetic ---

const VELTKAMP_SPLIT: f32 = 4097.0;

fn quick_two_sum(a: f32, b: f32) -> vec2<f32> {
    let z = params.zero_f32;
    let s = (a + b) + z;
    let e = b - ((s - a) + z);
    return vec2<f32>(s, e);
}

fn two_sum(a: f32, b: f32) -> vec2<f32> {
    let z = params.zero_f32;
    let s = (a + b) + z;
    let v = (s - a) + z;
    let e = (a - ((s - v) + z)) + (b - v);
    return vec2<f32>(s, e);
}

fn split_f32(a: f32) -> vec2<f32> {
    let z = params.zero_f32;
    let t = (VELTKAMP_SPLIT * a) + z;
    let hi = t - ((t - a) + z);
    let lo = a - hi;
    return vec2<f32>(hi, lo);
}

fn two_prod(a: f32, b: f32) -> vec2<f32> {
    let p = a * b;
    let sa = split_f32(a);
    let sb = split_f32(b);
    let e = ((sa.x * sb.x - p) + sa.x * sb.y + sa.y * sb.x) + sa.y * sb.y;
    return vec2<f32>(p, e);
}

fn df64_add(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let s = two_sum(a.x, b.x);
    let t = two_sum(a.y, b.y);
    let c = vec2<f32>(s.x, s.y + t.x);
    let v = quick_two_sum(c.x, c.y);
    return quick_two_sum(v.x, v.y + t.y);
}

fn df64_sub(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return df64_add(a, vec2<f32>(-b.x, -b.y));
}

fn df64_mul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let p = two_prod(a.x, b.x);
    let e = p.y + a.x * b.y + a.y * b.x;
    return quick_two_sum(p.x, e);
}

fn df64_sqr(a: vec2<f32>) -> vec2<f32> {
    let p = two_prod(a.x, a.x);
    let e = p.y + 2.0 * a.x * a.y;
    return quick_two_sum(p.x, e);
}

fn df64_div(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let q1 = a.x / b.x;
    let r = df64_sub(a, df64_mul(vec2<f32>(q1, 0.0), b));
    let q2 = r.x / b.x;
    let r2 = df64_sub(r, df64_mul(vec2<f32>(q2, 0.0), b));
    let q3 = r2.x / b.x;
    return df64_add(quick_two_sum(q1, q2), vec2<f32>(q3, 0.0));
}

fn df64_sqrt(a: vec2<f32>) -> vec2<f32> {
    if (a.x <= 0.0) {
        return vec2<f32>(0.0, 0.0);
    }
    let x = sqrt(a.x);
    let x_sq = two_prod(x, x);
    let diff = df64_sub(a, x_sq);
    let dx = (diff.x + diff.y) / (2.0 * x);
    return quick_two_sum(x, dx);
}

fn df64_fract_phase(delta_r_df: vec2<f32>, inv_lambda_df: vec2<f32>) -> f32 {
    let waves = df64_mul(delta_r_df, inv_lambda_df);
    let f_hi = waves.x - floor(waves.x);
    let f_lo = waves.y - trunc(waves.y);
    let frac = fract(f_hi + f_lo);
    return TWO_PI * frac;
}

// --- J_0(u) with double-float phase accuracy for large D/lambda ---

fn bessel_j0_df64(dr_amp_df: vec2<f32>, inv_lambda_df: vec2<f32>) -> f32 {
    let u = TWO_PI * abs(dr_amp_df.x * inv_lambda_df.x);
    if (u <= 3.0) {
        let y = u / 3.0;
        let t = y * y;
        return 1.0 + t * (
            -2.2499997 + t * (
                1.2656208 + t * (
                    -0.3163866 + t * (
                        0.0444479 + t * (-0.0039444 + 0.0002100 * t)
                    )
                )
            )
        );
    } else {
        let y = 3.0 / u;
        let f0 = 0.79788456 + y * (
            -0.00000077 + y * (
                -0.00552740 + y * (
                    -0.00009512 + y * (
                        0.00137237 + y * (-0.00072805 + 0.00014476 * y)
                    )
                )
            )
        );
        let t0 = -0.78539816 + y * (
            -0.04166397 + y * (
                -0.00003954 + y * (
                    0.00262573 + y * (
                        -0.00054125 + y * (-0.00029333 + 0.00013558 * y)
                    )
                )
            )
        );
        let abs_dr = select(dr_amp_df, vec2<f32>(-dr_amp_df.x, -dr_amp_df.y), dr_amp_df.x < 0.0);
        let phase_u = df64_fract_phase(abs_dr, inv_lambda_df);
        return f0 * cos(phase_u + t0) / sqrt(u);
    }
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.num_rhos) {
        return;
    }

    let rho_raw = rhos[gid.x];
    let rho_df = select(rho_raw, vec2<f32>(-rho_raw.x, -rho_raw.y), rho_raw.x < 0.0);
    let z_df = select(params.z, vec2<f32>(1e-6, 0.0), params.z.x < 1e-6);
    let z_sq_df = df64_sqr(z_df);

    var acc_re: f32 = 0.0;
    var acc_im: f32 = 0.0;
    var c_re: f32 = 0.0;
    var c_im: f32 = 0.0;
    if ((params.flags & FLAG_CLEAR) == 0u) {
        let prev = output[gid.x];
        acc_re = prev.re;
        acc_im = prev.im;
    }

    let end_idx = params.chunk_start + params.chunk_count;
    for (var q: u32 = params.chunk_start; q < end_idx; q = q + 1u) {
        let node = nodes[q];
        let r_df = vec2<f32>(node.r_hi, node.r_lo);
        let r_minus = df64_sub(r_df, rho_df);
        let r_minus_sq = df64_sqr(r_minus);
        let rm_df = df64_sqrt(df64_add(r_minus_sq, z_sq_df));
        let drm_df = df64_div(r_minus_sq, df64_add(rm_df, z_df));

        let r_plus = df64_add(r_df, rho_df);
        let r_plus_sq = df64_sqr(r_plus);
        let rp_df = df64_sqrt(df64_add(r_plus_sq, z_sq_df));
        let drp_df = df64_div(r_plus_sq, df64_add(rp_df, z_df));

        let dr_avg_df = 0.5 * df64_add(drp_df, drm_df);
        let phase = df64_fract_phase(dr_avg_df, params.inv_lambda);

        let r_avg_df = 0.5 * df64_add(rp_df, rm_df);
        let r_avg = max(r_avg_df.x, 1e-9);
        let dr_amp_df = df64_div(df64_mul(r_df, rho_df), r_avg_df);
        let j0 = bessel_j0_df64(dr_amp_df, params.inv_lambda);
        let scale = j0 / (r_avg * r_avg);

        let c = cos(phase) * scale;
        let s = sin(phase) * scale;
        let term_re = node.weight_re * c - node.weight_im * s;
        let term_im = node.weight_re * s + node.weight_im * c;
        let y_re = term_re - c_re;
        let t_re = acc_re + y_re;
        c_re = (t_re - acc_re) - y_re;
        acc_re = t_re;

        let y_im = term_im - c_im;
        let t_im = acc_im + y_im;
        c_im = (t_im - acc_im) - y_im;
        acc_im = t_im;
    }

    if ((params.flags & FLAG_FINALIZE) != 0u) {
        // Multiply by (2 * pi * z) / (i * lambda) = -i * (2 * pi * z / lambda)
        let pf = TWO_PI * z_df.x / params.lambda;
        let out_re = acc_im * pf;
        let out_im = -acc_re * pf;
        acc_re = out_re;
        acc_im = out_im;
    }

    output[gid.x] = Complex(acc_re, acc_im);
}
