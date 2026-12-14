use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};
use std::ops::{Add, AddAssign, Div, Mul, MulAssign, Neg, Sub, SubAssign};

/// Double-precision complex number for analytical diffraction calculations.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Complex64 {
    pub re: f64,
    pub im: f64,
}

impl Complex64 {
    pub const ZERO: Self = Self { re: 0.0, im: 0.0 };
    pub const ONE: Self = Self { re: 1.0, im: 0.0 };
    pub const I: Self = Self { re: 0.0, im: 1.0 };

    #[inline]
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    #[inline]
    pub fn from_polar(r: f64, theta: f64) -> Self {
        let (s, c) = theta.sin_cos();
        Self {
            re: r * c,
            im: r * s,
        }
    }

    #[inline]
    pub fn cis(theta: f64) -> Self {
        let (s, c) = theta.sin_cos();
        Self { re: c, im: s }
    }

    #[inline]
    pub const fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    #[inline]
    pub fn norm_sqr(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    #[inline]
    pub fn norm(self) -> f64 {
        self.re.hypot(self.im)
    }

    #[inline]
    pub fn arg(self) -> f64 {
        self.im.atan2(self.re)
    }

    #[inline]
    pub fn scale(self, s: f64) -> Self {
        Self {
            re: self.re * s,
            im: self.im * s,
        }
    }
}

impl Add for Complex64 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }
}

impl AddAssign for Complex64 {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.re += rhs.re;
        self.im += rhs.im;
    }
}

impl Sub for Complex64 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }
}

impl SubAssign for Complex64 {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.re -= rhs.re;
        self.im -= rhs.im;
    }
}

impl Mul for Complex64 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }
}

impl MulAssign for Complex64 {
    #[inline]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

impl Mul<f64> for Complex64 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: f64) -> Self {
        self.scale(rhs)
    }
}

impl Mul<Complex64> for f64 {
    type Output = Complex64;
    #[inline]
    fn mul(self, rhs: Complex64) -> Complex64 {
        rhs.scale(self)
    }
}

impl Div for Complex64 {
    type Output = Self;
    #[inline]
    fn div(self, rhs: Self) -> Self {
        // Smith's algorithm to avoid intermediate overflow/underflow
        if rhs.re.abs() >= rhs.im.abs() {
            let r = rhs.im / rhs.re;
            let denom = rhs.re + rhs.im * r;
            Self {
                re: (self.re + self.im * r) / denom,
                im: (self.im - self.re * r) / denom,
            }
        } else {
            let r = rhs.re / rhs.im;
            let denom = rhs.re * r + rhs.im;
            Self {
                re: (self.re * r + self.im) / denom,
                im: (self.im * r - self.re) / denom,
            }
        }
    }
}

impl Neg for Complex64 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self {
            re: -self.re,
            im: -self.im,
        }
    }
}

/// Deterministic 64-bit PRNG (SplitMix64) for reproducible photon sieve generation.
#[derive(Debug, Clone)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    #[inline]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform `f64` in `[0.0, 1.0)`.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

/// Optical path difference `R - z = r_perp_sq / (R + z)` avoiding catastrophic cancellation.
#[inline]
pub fn delta_r(r_perp_sq: f64, z: f64) -> (f64, f64) {
    let r = (r_perp_sq + z * z).sqrt();
    let dr = if z >= 0.0 {
        if r + z > 0.0 {
            r_perp_sq / (r + z)
        } else {
            0.0
        }
    } else {
        r - z
    };
    (r, dr)
}

/// Hankel asymptotic expansion for `J_nu(x)` when `x > 15.0`.
#[inline]
fn hankel_bessel_j(x: f64, mu: f64, chi: f64) -> f64 {
    let inv_8x = 1.0 / (8.0 * x);
    let mut p = 1.0;
    let mut q = 0.0;
    let mut a_m = 1.0;
    let mut prev_abs = f64::INFINITY;

    for m in 1..=40 {
        let odd = (2 * m - 1) as f64;
        a_m *= (mu - odd * odd) * inv_8x / (m as f64);
        let abs_a = a_m.abs();
        if abs_a > prev_abs || abs_a < 1e-16 {
            break;
        }
        prev_abs = abs_a;
        if m % 2 == 1 {
            let sign = if ((m - 1) / 2) % 2 == 0 { 1.0 } else { -1.0 };
            q += sign * a_m;
        } else {
            let sign = if (m / 2) % 2 == 0 { 1.0 } else { -1.0 };
            p += sign * a_m;
        }
    }

    let (sin_c, cos_c) = chi.sin_cos();
    (2.0 / (PI * x)).sqrt() * (p * cos_c - q * sin_c)
}

/// Bessel function of the first kind `J_0(x)` in `f64`.
#[inline]
pub fn bessel_j0(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let ax = x.abs();
    if ax <= 12.0 {
        let half_sq = -0.25 * ax * ax;
        let mut sum = 1.0;
        let mut term = 1.0;
        for k in 1..=64 {
            let kf = k as f64;
            term *= half_sq / (kf * kf);
            sum += term;
            if term.abs() <= 1e-16 * sum.abs().max(1.0) {
                break;
            }
        }
        sum
    } else {
        hankel_bessel_j(ax, 0.0, ax - FRAC_PI_4)
    }
}

#[inline]
fn jinc_series(ax: f64) -> f64 {
    let half_sq = -0.25 * ax * ax;
    let mut sum = 1.0;
    let mut term = 1.0;
    for k in 1..=64 {
        let kf = k as f64;
        term *= half_sq / (kf * (kf + 1.0));
        sum += term;
        if term.abs() <= 1e-16 * sum.abs().max(1.0) {
            break;
        }
    }
    sum
}

/// Bessel function of the first kind `J_1(x)` in `f64`.
#[inline]
pub fn bessel_j1(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 {
        return 0.0;
    }
    let sign = x.signum();
    let ax = x.abs();
    if ax <= 12.0 {
        sign * 0.5 * ax * jinc_series(ax)
    } else {
        sign * hankel_bessel_j(ax, 4.0, ax - 3.0 * FRAC_PI_4)
    }
}

/// Normalized Airy function `jinc(x) = 2 * J_1(x) / x`, with `jinc(0) = 1`.
#[inline]
pub fn jinc(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let ax = x.abs();
    if ax <= 12.0 {
        jinc_series(ax)
    } else {
        2.0 * hankel_bessel_j(ax, 4.0, ax - 3.0 * FRAC_PI_4) / ax
    }
}

/// 8-point Gauss-Legendre quadrature nodes on `[-1, 1]`.
pub const GL8_NODES: [f64; 8] = [
    -0.960_289_856_497_536_2,
    -0.796_666_477_413_626_7,
    -0.525_532_409_916_329,
    -0.183_434_642_495_649_8,
    0.183_434_642_495_649_8,
    0.525_532_409_916_329,
    0.796_666_477_413_626_7,
    0.960_289_856_497_536_2,
];

/// 8-point Gauss-Legendre quadrature weights on `[-1, 1]`.
pub const GL8_WEIGHTS: [f64; 8] = [
    0.101_228_536_290_376_26,
    0.222_381_034_453_374_47,
    0.313_706_645_877_887_3,
    0.362_683_783_378_362,
    0.362_683_783_378_362,
    0.313_706_645_877_887_3,
    0.222_381_034_453_374_47,
    0.101_228_536_290_376_26,
];

/// Integrate a real function over `[a, b]` using 8-point Gauss-Legendre quadrature.
#[inline]
pub fn gl8_integrate_f64<F: FnMut(f64) -> f64>(a: f64, b: f64, mut f: F) -> f64 {
    let mid = 0.5 * (a + b);
    let half = 0.5 * (b - a);
    let mut sum = 0.0;
    for i in 0..8 {
        sum += GL8_WEIGHTS[i] * f(mid + half * GL8_NODES[i]);
    }
    half * sum
}

/// Integrate a complex function over `[a, b]` using 8-point Gauss-Legendre quadrature.
#[inline]
pub fn gl8_integrate_complex<F: FnMut(f64) -> Complex64>(a: f64, b: f64, mut f: F) -> Complex64 {
    let mid = 0.5 * (a + b);
    let half = 0.5 * (b - a);
    let mut sum = Complex64::ZERO;
    for i in 0..8 {
        sum += f(mid + half * GL8_NODES[i]).scale(GL8_WEIGHTS[i]);
    }
    sum.scale(half)
}

/// Fresnel cosine and sine integrals `(C(u), S(u))`:
/// `C(u) = \int_0^u cos(pi * t^2 / 2) dt`, `S(u) = \int_0^u sin(pi * t^2 / 2) dt`.
pub fn fresnel_cs(u: f64) -> (f64, f64) {
    if u.is_nan() {
        return (f64::NAN, f64::NAN);
    }
    if u == 0.0 {
        return (0.0, 0.0);
    }
    let sign = u.signum();
    let x = u.abs();
    if x.is_infinite() || x > 1e75 {
        return (0.5 * sign, 0.5 * sign);
    }

    let (c, s) = if x <= 2.5 {
        let x2 = x * x;
        let arg = FRAC_PI_2 * x2;
        let arg2 = arg * arg;

        let mut c_sum = x;
        let mut c_term = x;
        for k in 1..=30 {
            let kf = k as f64;
            c_term *= -arg2 / ((2.0 * kf - 1.0) * (2.0 * kf));
            let contrib = c_term / (4.0 * kf + 1.0);
            c_sum += contrib;
            if contrib.abs() <= 1e-16 * c_sum.abs().max(1.0) {
                break;
            }
        }

        let mut s_term = x * arg;
        let mut s_sum = s_term / 3.0;
        for k in 1..=30 {
            let kf = k as f64;
            s_term *= -arg2 / ((2.0 * kf) * (2.0 * kf + 1.0));
            let contrib = s_term / (4.0 * kf + 3.0);
            s_sum += contrib;
            if contrib.abs() <= 1e-16 * s_sum.abs().max(1.0) {
                break;
            }
        }
        (c_sum, s_sum)
    } else if x < 6.0 {
        let n_sub = ((x * x).ceil() as usize).max(8);
        let h = x / (n_sub as f64);
        let mut sum = Complex64::ZERO;
        for j in 0..n_sub {
            let a = (j as f64) * h;
            let b = a + h;
            sum += gl8_integrate_complex(a, b, |t| Complex64::cis(FRAC_PI_2 * t * t));
        }
        (sum.re, sum.im)
    } else {
        // Asymptotic expansion for x >= 6.0
        let z = PI * x * x;
        let inv_z2 = 1.0 / (z * z);
        let mut f_sum = 1.0;
        let mut g_sum = 1.0;
        let mut term = 1.0;
        let mut prev = f64::INFINITY;
        for k in 1..=12 {
            let kf = k as f64;
            let factor = -(4.0 * kf - 3.0) * (4.0 * kf - 1.0) * inv_z2;
            term *= factor;
            if term.abs() > prev {
                break;
            }
            prev = term.abs();
            f_sum += term;
        }

        let mut g_term = 1.0;
        let mut g_prev = f64::INFINITY;
        for k in 1..=12 {
            let kf = k as f64;
            let factor = -(4.0 * kf - 1.0) * (4.0 * kf + 1.0) * inv_z2;
            g_term *= factor;
            if g_term.abs() > g_prev {
                break;
            }
            g_prev = g_term.abs();
            g_sum += g_term;
        }

        let f = f_sum / (PI * x);
        let g = g_sum / (PI * z * x);
        let (sin_p, cos_p) = (FRAC_PI_2 * x * x).sin_cos();
        (0.5 + f * sin_p - g * cos_p, 0.5 - f * cos_p - g * sin_p)
    };

    (sign * c, sign * s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bessel_zeros_and_crossover() {
        // Known zeros of J_0 and J_1 to high precision
        assert!(bessel_j0(0.0) == 1.0);
        assert!(bessel_j0(2.404_825_557_695_773).abs() < 1e-14);
        assert!(bessel_j0(14.930_917_708_487_785).abs() < 1e-13);
        assert!(bessel_j0(18.071_063_967_910_923).abs() < 1e-13);

        assert!(bessel_j1(0.0) == 0.0);
        assert!(bessel_j1(3.831_705_970_207_512_5).abs() < 1e-14);
        assert!(bessel_j1(16.470_630_050_877_633).abs() < 1e-13);

        assert!((jinc(0.0) - 1.0).abs() < 1e-15);
        assert!(jinc(3.831_705_970_207_512_5).abs() < 1e-14);

        // Continuity across series/asymptotic crossover at x = 12.0
        let j0_left = bessel_j0(12.0);
        let j0_right = hankel_bessel_j(12.0, 0.0, 12.0 - FRAC_PI_4);
        assert!((j0_left - j0_right).abs() < 1e-11);

        let j1_left = bessel_j1(12.0);
        let j1_right = hankel_bessel_j(12.0, 4.0, 12.0 - 3.0 * FRAC_PI_4);
        assert!((j1_left - j1_right).abs() < 1e-11);
    }

    #[test]
    fn fresnel_cs_known_values() {
        let (c0, s0) = fresnel_cs(0.0);
        assert_eq!(c0, 0.0);
        assert_eq!(s0, 0.0);

        // C(1) ≈ 0.7798934003768228, S(1) ≈ 0.43825914739035476
        let (c1, s1) = fresnel_cs(1.0);
        assert!((c1 - 0.779_893_400_376_822_8).abs() < 1e-13);
        assert!((s1 - 0.438_259_147_390_354_76).abs() < 1e-13);

        // Continuity across x = 2.5 and x = 6.0 (verify against direct GL8 integration)
        let (c_mid, s_mid) = fresnel_cs(3.0);
        let (c_6, s_6) = fresnel_cs(6.0);
        let c6_ref: f64 = (0..64)
            .map(|j| {
                let a = 6.0 * (j as f64) / 64.0;
                let b = 6.0 * ((j + 1) as f64) / 64.0;
                gl8_integrate_f64(a, b, |t| (FRAC_PI_2 * t * t).cos())
            })
            .sum();
        let s6_ref: f64 = (0..64)
            .map(|j| {
                let a = 6.0 * (j as f64) / 64.0;
                let b = 6.0 * ((j + 1) as f64) / 64.0;
                gl8_integrate_f64(a, b, |t| (FRAC_PI_2 * t * t).sin())
            })
            .sum();
        assert!((c_mid - 0.605_720_789_297_685_6).abs() < 1e-11);
        assert!((s_mid - 0.496_312_998_967_375).abs() < 1e-11);
        assert!((c_6 - c6_ref).abs() < 1e-7);
        assert!((s_6 - s6_ref).abs() < 1e-7);

        let (c_inf, s_inf) = fresnel_cs(f64::INFINITY);
        assert_eq!((c_inf, s_inf), (0.5, 0.5));
        let (c_ninf, s_ninf) = fresnel_cs(f64::NEG_INFINITY);
        assert_eq!((c_ninf, s_ninf), (-0.5, -0.5));
        let (c_nan, s_nan) = fresnel_cs(f64::NAN);
        assert!(c_nan.is_nan() && s_nan.is_nan());
    }

    #[test]
    fn delta_r_negative_z_and_complex_div_extreme() {
        let (r_neg, dr_neg) = delta_r(0.0, -0.05);
        assert!((r_neg - 0.05).abs() < 1e-15);
        assert!((dr_neg - 0.10).abs() < 1e-15);

        let a = Complex64::new(2.0e200, -4.0e200);
        let b = Complex64::new(1.0e200, 1.0e200);
        let q = a / b;
        assert!(q.re.is_finite() && q.im.is_finite());
        assert!((q.re - (-1.0)).abs() < 1e-12 && (q.im - (-3.0)).abs() < 1e-12);
    }
}
