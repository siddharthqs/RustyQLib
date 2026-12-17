//! Special functions the pricing formulas need beyond the normal
//! distribution: the log-gamma function, the regularized incomplete
//! gamma `P(a, x)` (the chi-square CDF in disguise), the noncentral
//! chi-square CDF that prices bond options under square-root (CIR)
//! dynamics, and the regularized incomplete beta `I_x(a, b)` behind the
//! Student-t CDF that the volatility econometrics
//! ([`equity::volatility`](crate::equity::volatility)) and its Student-t innovations
//! need.

/// `ln Gamma(x)` for `x > 0` (Lanczos, ~1e-15 relative).
pub fn ln_gamma(x: f64) -> f64 {
    const G: f64 = 7.0;
    const COEF: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x < 0.5 {
        // reflection
        let pi = std::f64::consts::PI;
        return (pi / (pi * x).sin()).ln() - ln_gamma(1.0 - x);
    }
    let x = x - 1.0;
    let mut sum = COEF[0];
    for (i, &c) in COEF.iter().enumerate().skip(1) {
        sum += c / (x + i as f64);
    }
    let t = x + G + 0.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (x + 0.5) * t.ln() - t + sum.ln()
}

/// The regularized lower incomplete gamma `P(a, x) = gamma(a, x) / Gamma(a)`
/// for `a > 0`, `x >= 0`: series for `x < a + 1`, Lentz continued
/// fraction otherwise (Numerical Recipes `gammp`). The chi-square CDF
/// with `k` degrees of freedom at `x` is `P(k/2, x/2)`.
pub fn regularized_gamma_p(a: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if !(a > 0.0) || !x.is_finite() {
        return f64::NAN;
    }
    let ln_prefactor = a * x.ln() - x - ln_gamma(a);
    if x < a + 1.0 {
        // series: sum x^n / (a (a+1) ... (a+n))
        let mut term = 1.0 / a;
        let mut sum = term;
        let mut ap = a;
        for _ in 0..10_000 {
            ap += 1.0;
            term *= x / ap;
            sum += term;
            if term.abs() < sum.abs() * 1e-16 {
                break;
            }
        }
        (sum * ln_prefactor.exp()).clamp(0.0, 1.0)
    } else {
        // continued fraction for Q = 1 - P (modified Lentz)
        let tiny = 1e-300;
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / tiny;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..10_000 {
            let an = -(i as f64) * (i as f64 - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < tiny {
                d = tiny;
            }
            c = b + an / c;
            if c.abs() < tiny {
                c = tiny;
            }
            d = 1.0 / d;
            let delta = d * c;
            h *= delta;
            if (delta - 1.0).abs() < 1e-16 {
                break;
            }
        }
        (1.0 - ln_prefactor.exp() * h).clamp(0.0, 1.0)
    }
}

/// The chi-square CDF with `k` degrees of freedom.
pub fn chi_square_cdf(x: f64, k: f64) -> f64 {
    regularized_gamma_p(0.5 * k, 0.5 * x)
}

/// The noncentral chi-square CDF `F(x; k, lambda)` with `k` degrees of
/// freedom and noncentrality `lambda`: the Poisson mixture of central
/// chi-squares `sum_j Pois(j; lambda/2) chi2(x; k + 2j)`, summed
/// outward from the Poisson mode so large noncentralities (the usual
/// case in CIR bond options) converge in `O(sqrt(lambda))` terms.
pub fn noncentral_chi_square_cdf(x: f64, k: f64, lambda: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if !(k > 0.0) || !(lambda >= 0.0) || !x.is_finite() {
        return f64::NAN;
    }
    if lambda == 0.0 {
        return chi_square_cdf(x, k);
    }
    let half = 0.5 * lambda;
    let log_weight = |j: f64| -half + j * half.ln() - ln_gamma(j + 1.0);
    let mode = half.floor();
    let mut total = 0.0;
    // upward from the mode
    let mut j = mode;
    loop {
        let w = log_weight(j).exp();
        let term = w * chi_square_cdf(x, k + 2.0 * j);
        total += term;
        if w < 1e-18 && j > mode {
            break;
        }
        j += 1.0;
        if j > mode + 2_000_000.0 {
            break;
        }
    }
    // downward
    let mut j = mode - 1.0;
    while j >= 0.0 {
        let w = log_weight(j).exp();
        let term = w * chi_square_cdf(x, k + 2.0 * j);
        total += term;
        if w < 1e-18 {
            break;
        }
        j -= 1.0;
    }
    total.clamp(0.0, 1.0)
}

/// `ln B(a, b) = ln Gamma(a) + ln Gamma(b) - ln Gamma(a + b)` for
/// `a, b > 0`.
pub fn ln_beta(a: f64, b: f64) -> f64 {
    ln_gamma(a) + ln_gamma(b) - ln_gamma(a + b)
}

/// Lentz continued fraction for the incomplete beta (Numerical Recipes
/// `betacf`), valid and fast for `x < (a + 1) / (a + b + 2)`.
fn beta_continued_fraction(a: f64, b: f64, x: f64) -> f64 {
    let tiny = 1e-300;
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < tiny {
        d = tiny;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..=10_000 {
        let m = m as f64;
        let m2 = 2.0 * m;
        // even step
        let aa = m * (b - m) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < tiny {
            d = tiny;
        }
        c = 1.0 + aa / c;
        if c.abs() < tiny {
            c = tiny;
        }
        d = 1.0 / d;
        h *= d * c;
        // odd step
        let aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if d.abs() < tiny {
            d = tiny;
        }
        c = 1.0 + aa / c;
        if c.abs() < tiny {
            c = tiny;
        }
        d = 1.0 / d;
        let delta = d * c;
        h *= delta;
        if (delta - 1.0).abs() < 1e-15 {
            break;
        }
    }
    h
}

/// The regularized incomplete beta `I_x(a, b) = B(x; a, b) / B(a, b)`
/// for `a, b > 0` and `x` in `[0, 1]`: the continued fraction on
/// whichever side of the seam `x = (a + 1) / (a + b + 2)` converges,
/// through the symmetry `I_x(a, b) = 1 - I_{1-x}(b, a)`. NaN on an
/// invalid shape or a NaN `x`.
pub fn regularized_incomplete_beta(a: f64, b: f64, x: f64) -> f64 {
    if !(a > 0.0 && b > 0.0) || x.is_nan() {
        return f64::NAN;
    }
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let ln_front = a * x.ln() + b * (1.0 - x).ln() - ln_beta(a, b);
    if x < (a + 1.0) / (a + b + 2.0) {
        (ln_front.exp() * beta_continued_fraction(a, b, x) / a).clamp(0.0, 1.0)
    } else {
        (1.0 - ln_front.exp() * beta_continued_fraction(b, a, 1.0 - x) / b).clamp(0.0, 1.0)
    }
}

/// The Student-t CDF with `nu > 0` degrees of freedom (the classical,
/// non-standardized t), through the incomplete beta:
/// `P(T <= t) = 1 - I_{nu / (nu + t^2)}(nu / 2, 1 / 2) / 2` for `t >= 0`.
pub fn student_t_cdf(t: f64, nu: f64) -> f64 {
    if !(nu > 0.0) || t.is_nan() {
        return f64::NAN;
    }
    if t.is_infinite() {
        return if t > 0.0 { 1.0 } else { 0.0 };
    }
    let x = nu / (nu + t * t);
    let tail = 0.5 * regularized_incomplete_beta(0.5 * nu, 0.5, x);
    if t >= 0.0 {
        1.0 - tail
    } else {
        tail
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::utils::norm_cdf;

    #[test]
    fn incomplete_beta_matches_closed_forms_and_symmetry() {
        // I_x(1, b) = 1 - (1 - x)^b, I_x(a, 1) = x^a
        for x in [0.05_f64, 0.3, 0.5, 0.8, 0.99] {
            assert!(
                (regularized_incomplete_beta(1.0, 3.5, x) - (1.0 - (1.0 - x).powf(3.5))).abs()
                    < 1e-13,
                "x={x}"
            );
            assert!(
                (regularized_incomplete_beta(2.5, 1.0, x) - x.powf(2.5)).abs() < 1e-13,
                "x={x}"
            );
            // symmetry across the seam
            let lhs = regularized_incomplete_beta(2.0, 7.0, x);
            let rhs = 1.0 - regularized_incomplete_beta(7.0, 2.0, 1.0 - x);
            assert!((lhs - rhs).abs() < 1e-13, "x={x}: {lhs} vs {rhs}");
        }
        // I_{1/2}(a, a) = 1/2 by symmetry
        assert!((regularized_incomplete_beta(4.3, 4.3, 0.5) - 0.5).abs() < 1e-13);
        assert_eq!(regularized_incomplete_beta(2.0, 3.0, 0.0), 0.0);
        assert_eq!(regularized_incomplete_beta(2.0, 3.0, 1.0), 1.0);
        assert!(regularized_incomplete_beta(0.0, 3.0, 0.5).is_nan());
        assert!(regularized_incomplete_beta(2.0, 3.0, f64::NAN).is_nan());
        // ln B(2, 3) = ln(1/12)
        assert!((ln_beta(2.0, 3.0) - (1.0_f64 / 12.0).ln()).abs() < 1e-13);
    }

    #[test]
    fn student_t_cdf_hits_cauchy_tabulated_and_normal_limits() {
        // nu = 1 is the Cauchy distribution: F(t) = 1/2 + atan(t) / pi
        for t in [-5.0_f64, -1.0, 0.0, 0.3, 2.0, 40.0] {
            let cauchy = 0.5 + t.atan() / std::f64::consts::PI;
            assert!((student_t_cdf(t, 1.0) - cauchy).abs() < 1e-13, "t={t}");
        }
        // tabulated: P(T_3 <= 1) = 0.80449889..., P(T_5 <= 2.015) ~ 0.95
        assert!((student_t_cdf(1.0, 3.0) - 0.804_498_890_522_114_8).abs() < 1e-12);
        assert!((student_t_cdf(2.015_048_372_669_157, 5.0) - 0.95).abs() < 1e-9);
        // large nu approaches the normal
        for t in [-2.0_f64, -0.5, 1.0, 2.5] {
            assert!((student_t_cdf(t, 1e7) - norm_cdf(t)).abs() < 1e-6, "t={t}");
        }
        assert_eq!(student_t_cdf(f64::INFINITY, 4.0), 1.0);
        assert_eq!(student_t_cdf(f64::NEG_INFINITY, 4.0), 0.0);
        assert!(student_t_cdf(1.0, 0.0).is_nan());
    }

    #[test]
    fn ln_gamma_hits_factorials_and_the_half_integers() {
        for (n, fact) in [(1.0, 1.0), (2.0, 1.0), (5.0, 24.0), (11.0, 3_628_800.0)] {
            assert!(
                (ln_gamma(n) - (fact as f64).ln()).abs() < 1e-12,
                "Gamma({n})"
            );
        }
        // Gamma(1/2) = sqrt(pi)
        assert!((ln_gamma(0.5) - 0.5 * std::f64::consts::PI.ln()).abs() < 1e-13);
        // large argument against Stirling
        let x = 500.0_f64;
        let stirling =
            (x - 0.5) * x.ln() - x + 0.5 * (2.0 * std::f64::consts::PI).ln() + 1.0 / (12.0 * x);
        assert!((ln_gamma(x) - stirling).abs() < 1e-9);
    }

    #[test]
    fn incomplete_gamma_is_the_chi_square_cdf() {
        // two degrees of freedom: exponential, F(x) = 1 - e^{-x/2}
        for x in [0.1_f64, 1.0, 3.7, 12.0, 40.0] {
            let expected = 1.0 - (-0.5 * x).exp();
            assert!(
                (chi_square_cdf(x, 2.0) - expected).abs() < 1e-14,
                "k=2, x={x}"
            );
        }
        // one degree of freedom: 2 Phi(sqrt x) - 1
        for x in [0.2_f64, 1.0, 4.0, 9.0] {
            let expected = 2.0 * norm_cdf(x.sqrt()) - 1.0;
            assert!(
                (chi_square_cdf(x, 1.0) - expected).abs() < 1e-12,
                "k=1, x={x}"
            );
        }
        // both branches (series / continued fraction) agree at the seam
        let a = 30.0;
        let left = regularized_gamma_p(a, a + 0.999_999);
        let right = regularized_gamma_p(a, a + 1.000_001);
        assert!((left - right).abs() < 1e-6);
        assert_eq!(regularized_gamma_p(2.0, 0.0), 0.0);
        assert!((regularized_gamma_p(2.0, 1e6) - 1.0).abs() < 1e-15);
    }

    #[test]
    fn noncentral_chi_square_matches_the_one_degree_identity() {
        // with k = 1, (Z + sqrt(lambda))^2 <= x  <=>  |Z + sqrt(lambda)| <= sqrt(x)
        for (lambda, x) in [
            (0.5_f64, 1.0_f64),
            (4.0, 3.0),
            (25.0, 30.0),
            (400.0, 420.0),
            (2500.0, 2450.0),
        ] {
            let s = lambda.sqrt();
            let expected = norm_cdf(x.sqrt() - s) - norm_cdf(-x.sqrt() - s);
            let got = noncentral_chi_square_cdf(x, 1.0, lambda);
            assert!(
                (got - expected).abs() < 1e-10,
                "lambda={lambda}, x={x}: {got} vs {expected}"
            );
        }
        // zero noncentrality is the central distribution
        assert!(
            (noncentral_chi_square_cdf(3.0, 4.0, 0.0) - chi_square_cdf(3.0, 4.0)).abs() < 1e-15
        );
        // the mean is k + lambda: the CDF there sits near one half and
        // grows monotonically in x
        let (k, lambda) = (6.0_f64, 50.0_f64);
        let mid = noncentral_chi_square_cdf(k + lambda, k, lambda);
        assert!(mid > 0.45 && mid < 0.55, "{mid}");
        let mut previous = 0.0;
        for i in 1..40 {
            let f = noncentral_chi_square_cdf(5.0 * i as f64, k, lambda);
            assert!(f >= previous);
            previous = f;
        }
        assert!((previous - 1.0).abs() < 1e-9);
    }
}
