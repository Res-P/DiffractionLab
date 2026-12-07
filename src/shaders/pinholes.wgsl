const TWO_PI: f32 = 6.283185307179586;

const FLAG_CLEAR: u32 = 1u;
const FLAG_FINALIZE: u32 = 2u;

const MODE_XY: u32 = 0u;
const MODE_XZ: u32 = 1u;

struct Complex {
    re: f32,
    im: f32,
}

struct GpuPinhole {
    x: f32,
    y: f32,
    radius: f32,
    _pad: f32,
    weight_re: f32,
    weight_im: f32,
    alpha: f32,
    beta: f32,
}

struct PinholeUniforms {
    x_min: vec2<f32>,
    dx: vec2<f32>,
    y_min: vec2<f32>,
    dy: vec2<f32>,
    z_fixed: vec2<f32>,
    inv_lambda: vec2<f32>,
    lambda: f32,
    k: f32,
    nx: u32,
    ny: u32,
    chunk_start: u32,
    chunk_count: u32,
    mode: u32,
    flags: u32,
}

@group(0) @binding(0) var<uniform> params: PinholeUniforms;
@group(0) @binding(1) var<storage, read> pinholes: array<GpuPinhole>;
@group(0) @binding(2) var<storage, read_write> output: array<Complex>;

// --- Emulated double-float (df64 = (hi, lo)) arithmetic ---

fn quick_two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = a + b;
    let e = b - (s - a);
    return vec2<f32>(s, e);
}

fn two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = a + b;
    let v = s - a;
    let e = (a - (s - v)) + (b - v);
    return vec2<f32>(s, e);
}

fn two_prod(a: f32, b: f32) -> vec2<f32> {
    let p = a * b;
    let e = fma(a, b, -p);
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

// --- jinc(u) = 2 * J_1(u) / u (Section 6.2) ---

fn jinc(u: f32) -> f32 {
    let ax = abs(u);
    if (ax <= 3.0) {
        let t = ax * ax;
        return 1.0 + t * (
            -0.125 + t * (
                5.20833333e-3 + t * (
                    -1.08506944e-4 + t * (
                        1.35633681e-6 + t * (
                            -1.13028067e-8 + t * 6.72786114e-11
                        )
                    )
                )
            )
        );
    } else {
        let y = 3.0 / ax;
        let f1 = 0.79788456 + y * (
            0.00000156 + y * (
                0.01659667 + y * (
                    0.00017105 + y * (
                        -0.00249511 + y * (0.00113653 - 0.00020033 * y)
                    )
                )
            )
        );
        let t1 = -2.35619449 + y * (
            0.12499612 + y * (
                0.00005650 + y * (
                    -0.00637879 + y * (
                        0.00074348 + y * (0.00079824 - 0.00029166 * y)
                    )
                )
            )
        );
        let j1 = f1 * cos(ax + t1) / sqrt(ax);
        return 2.0 * j1 / ax;
    }
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.nx || gid.y >= params.ny) {
        return;
    }

    let x_df = df64_add(params.x_min, df64_mul(params.dx, vec2<f32>(f32(gid.x), 0.0)));
    var y_df: vec2<f32>;
    var z_df: vec2<f32>;

    if (params.mode == MODE_XY) {
        y_df = df64_add(params.y_min, df64_mul(params.dy, vec2<f32>(f32(gid.y), 0.0)));
        z_df = select(params.z_fixed, vec2<f32>(1e-6, 0.0), abs(params.z_fixed.x) < 1e-6);
    } else {
        y_df = params.z_fixed;
        let z_raw_df = df64_add(params.y_min, df64_mul(params.dy, vec2<f32>(f32(gid.y), 0.0)));
        z_df = select(z_raw_df, vec2<f32>(1e-6, 0.0), z_raw_df.x < 1e-6);
    }

    let z_sq_df = df64_mul(z_df, z_df);
    let idx = gid.y * params.nx + gid.x;

    var acc_re: f32 = 0.0;
    var acc_im: f32 = 0.0;
    if ((params.flags & FLAG_CLEAR) == 0u) {
        let prev = output[idx];
        acc_re = prev.re;
        acc_im = prev.im;
    }

    let end_idx = params.chunk_start + params.chunk_count;
    for (var j: u32 = params.chunk_start; j < end_idx; j = j + 1u) {
        let p = pinholes[j];
        let dx_df = df64_sub(x_df, vec2<f32>(p.x, 0.0));
        let dy_df = df64_sub(y_df, vec2<f32>(p.y, 0.0));
        let r_perp_sq = df64_add(df64_mul(dx_df, dx_df), df64_mul(dy_df, dy_df));
        let r_j_df = df64_sqrt(df64_add(r_perp_sq, z_sq_df));
        let dr_j_df = df64_div(r_perp_sq, df64_add(r_j_df, z_df));

        let phase = df64_fract_phase(dr_j_df, params.inv_lambda);
        let r_j = max(r_j_df.x, 1e-9);
        let qx = params.k * (dx_df.x / r_j - p.alpha);
        let qy = params.k * (dy_df.x / r_j - p.beta);
        let u_j = p.radius * sqrt(qx * qx + qy * qy);
        let scale = jinc(u_j) / (r_j * r_j);

        let c = cos(phase) * scale;
        let s = sin(phase) * scale;
        acc_re = acc_re + (p.weight_re * c - p.weight_im * s);
        acc_im = acc_im + (p.weight_re * s + p.weight_im * c);
    }

    if ((params.flags & FLAG_FINALIZE) != 0u) {
        // Multiply by z / (i * lambda) = -i * (z / lambda)
        let pf = z_df.x / params.lambda;
        let out_re = acc_im * pf;
        let out_im = -acc_re * pf;
        acc_re = out_re;
        acc_im = out_im;
    }

    output[idx] = Complex(acc_re, acc_im);
}
