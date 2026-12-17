//! Innovation distributions for the conditional-variance models: the
//! law of the **standardized** shock `z_t = eps_t / sigma_t`, always
//! with mean zero and unit variance so the variance recursion carries
//! the whole scale.
//!
//! - [`Distribution::Normal`]: the Gaussian quasi-likelihood baseline;
//! - [`Distribution::StudentT`]: the standardized Student-t with
//!   `nu > 2` degrees of freedom — the standard remedy for the fat
//!   tails that remain in GARCH residuals;
//! - [`Distribution::Ged`]: the generalized error distribution of
//!   Nelson (1991), shape `nu > 0` (`nu = 2` is the normal, `nu = 1`
//!   the Laplace), tails lighter or heavier than the normal by one
//!   parameter.
//!
//! All three are symmetric, so `E[z^2 1(z < 0)] = 1/2` — the identity
//! the GJR analytic forecasts rely on.

use rand::Rng;
use rand_distr::{Gamma as GammaDist, StandardNormal, StudentT as StudentTDist};
use serde::{Deserialize, Serialize};

use crate::core::errors::RustyQLibError;
use crate::core::solvers::solver_1d::Solver1d;
use crate::core::special::{ln_gamma, regularized_gamma_p, student_t_cdf};
use crate::core::utils::{inv_norm_cdf, norm_cdf, norm_pdf};

/// An innovation family whose shape parameter (if any) is estimated by
/// maximum likelihood alongside the variance parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DistributionFamily {
    Normal,
    /// Standardized Student-t, degrees of freedom estimated (`nu > 2`).
    StudentT,
    /// Generalized error distribution, shape estimated (`nu > 0`).
    Ged,
}

impl DistributionFamily {
    /// Number of shape parameters the family estimates.
    pub fn n_shape_params(&self) -> usize {
        match self {
            DistributionFamily::Normal => 0,
            DistributionFamily::StudentT | DistributionFamily::Ged => 1,
        }
    }

    /// The family's display name.
    pub fn name(&self) -> &'static str {
        match self {
            DistributionFamily::Normal => "normal",
            DistributionFamily::StudentT => "student-t",
            DistributionFamily::Ged => "ged",
        }
    }
}

/// A fully specified standardized innovation law (unit variance).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum Distribution {
    Normal,
    /// Standardized Student-t: `z = t sqrt((nu - 2) / nu)` with
    /// `t ~ t_nu`, `nu > 2`.
    StudentT {
        nu: f64,
    },
    /// Generalized error distribution with shape `nu > 0`, scaled to
    /// unit variance.
    Ged {
        nu: f64,
    },
}

impl Distribution {
    /// The family this law belongs to.
    pub fn family(&self) -> DistributionFamily {
        match self {
            Distribution::Normal => DistributionFamily::Normal,
            Distribution::StudentT { .. } => DistributionFamily::StudentT,
            Distribution::Ged { .. } => DistributionFamily::Ged,
        }
    }

    /// The shape parameter, if the family has one.
    pub fn shape(&self) -> Option<f64> {
        match self {
            Distribution::Normal => None,
            Distribution::StudentT { nu } | Distribution::Ged { nu } => Some(*nu),
        }
    }

    /// Reject a shape outside the family's domain (`nu > 2` for the
    /// Student-t so the variance exists, `nu > 0` for the GED).
    pub fn validate(&self) -> Result<(), RustyQLibError> {
        match self {
            Distribution::Normal => Ok(()),
            Distribution::StudentT { nu } if nu.is_finite() && *nu > 2.0 => Ok(()),
            Distribution::StudentT { nu } => Err(RustyQLibError::invalid_input(
                "nu",
                format!("Student-t degrees of freedom must be finite and > 2, got {nu}"),
            )),
            Distribution::Ged { nu } if nu.is_finite() && *nu > 0.0 => Ok(()),
            Distribution::Ged { nu } => Err(RustyQLibError::invalid_input(
                "nu",
                format!("GED shape must be finite and positive, got {nu}"),
            )),
        }
    }

    /// `ln lambda` of the unit-variance GED: `lambda^2 = 2^(-2/nu)
    /// Gamma(1/nu) / Gamma(3/nu)`.
    fn ged_ln_lambda(nu: f64) -> f64 {
        0.5 * (-(2.0 / nu) * std::f64::consts::LN_2 + ln_gamma(1.0 / nu) - ln_gamma(3.0 / nu))
    }

    /// Log-density of the standardized innovation at `z` (the likelihood
    /// loops use a kernel with the normalizing constants precomputed).
    pub fn log_density(&self, z: f64) -> f64 {
        LogDensity::new(self).eval(z)
    }

    /// Density of the standardized innovation at `z`.
    pub fn density(&self, z: f64) -> f64 {
        self.log_density(z).exp()
    }

    /// Cumulative distribution function `P(Z <= z)`.
    pub fn cdf(&self, z: f64) -> f64 {
        match *self {
            Distribution::Normal => norm_cdf(z),
            Distribution::StudentT { nu } => student_t_cdf(z * (nu / (nu - 2.0)).sqrt(), nu),
            Distribution::Ged { nu } => {
                if z.is_nan() {
                    return f64::NAN;
                }
                // |z| / lambda raised to nu, halved, is Gamma(1/nu, 1)
                let lambda = Self::ged_ln_lambda(nu).exp();
                let p_abs = regularized_gamma_p(1.0 / nu, 0.5 * (z.abs() / lambda).powf(nu));
                if z >= 0.0 {
                    0.5 + 0.5 * p_abs
                } else {
                    0.5 - 0.5 * p_abs
                }
            }
        }
    }

    /// Quantile function (inverse CDF) for `p` in `(0, 1)`; NaN outside.
    pub fn quantile(&self, p: f64) -> f64 {
        if !(p > 0.0 && p < 1.0) {
            return f64::NAN;
        }
        if let Distribution::Normal = self {
            return inv_norm_cdf(p);
        }
        // symmetric laws: solve on the upper half and reflect
        let upper = p.max(1.0 - p);
        if upper == 0.5 {
            return 0.0;
        }
        // bracket by doubling until the CDF passes the target
        let mut hi = 1.0;
        while self.cdf(hi) < upper && hi < 1e12 {
            hi *= 2.0;
        }
        let solver = Solver1d::new(1e-14, 200);
        let root = solver.newton_safeguarded(
            |x| self.cdf(x) - upper,
            |x| self.density(x),
            0.0,
            hi,
            0.5 * hi,
        );
        if p >= 0.5 {
            root.x
        } else {
            -root.x
        }
    }

    /// The lower-tail conditional mean `E[z | z <= q]` — the shape
    /// factor of a conditional Expected Shortfall. Closed forms: normal
    /// `-phi(q) / Phi(q)`; Student-t through the classical identity
    /// `int_{-inf}^t x f_nu(x) dx = -(nu + t^2) f_nu(t) / (nu - 1)`; GED
    /// through the upper incomplete gamma of `|q|`.
    pub fn lower_tail_mean(&self, q: f64) -> f64 {
        if q.is_nan() {
            return f64::NAN;
        }
        if q == f64::NEG_INFINITY {
            return f64::NEG_INFINITY;
        }
        if q == f64::INFINITY {
            return 0.0;
        }
        match *self {
            Distribution::Normal => {
                let cdf = norm_cdf(q);
                if cdf < 1e-300 {
                    // Mills-ratio asymptotics once Phi(q) underflows
                    return q + 1.0 / q;
                }
                -norm_pdf(q) / cdf
            }
            Distribution::StudentT { nu } => {
                let k = (nu / (nu - 2.0)).sqrt();
                let t = q * k;
                // classical t density at t
                let ln_f = ln_gamma(0.5 * (nu + 1.0))
                    - ln_gamma(0.5 * nu)
                    - 0.5 * (nu * std::f64::consts::PI).ln()
                    - 0.5 * (nu + 1.0) * (1.0 + t * t / nu).ln();
                let partial = -(nu + t * t) / (nu - 1.0) * ln_f.exp();
                partial / student_t_cdf(t, nu) / k
            }
            Distribution::Ged { nu } => {
                // int_{-inf}^q z f(z) dz = -(E|z| / 2) Q(2/nu, (|q|/lambda)^nu / 2)
                let lambda = Self::ged_ln_lambda(nu).exp();
                let cdf = self.cdf(q);
                if cdf < 1e-300 {
                    // the Mills-type asymptote of a density ~ exp(-(|z|/lambda)^nu / 2)
                    return q - 2.0 * lambda.powf(nu) / (nu * q.abs().powf(nu - 1.0));
                }
                let s = 0.5 * (q.abs() / lambda).powf(nu);
                let upper = 1.0 - regularized_gamma_p(2.0 / nu, s);
                -0.5 * self.abs_moment() * upper / cdf
            }
        }
    }

    /// `E|z|`: the centering constant of the EGARCH magnitude term.
    pub fn abs_moment(&self) -> f64 {
        match *self {
            Distribution::Normal => (2.0 / std::f64::consts::PI).sqrt(),
            Distribution::StudentT { nu } => {
                // 2 sqrt(nu - 2) Gamma((nu + 1)/2) / (sqrt(pi) (nu - 1) Gamma(nu/2))
                2.0 * (nu - 2.0).sqrt() * (ln_gamma(0.5 * (nu + 1.0)) - ln_gamma(0.5 * nu)).exp()
                    / (std::f64::consts::PI.sqrt() * (nu - 1.0))
            }
            Distribution::Ged { nu } => {
                // lambda 2^(1/nu) Gamma(2/nu) / Gamma(1/nu)
                (Self::ged_ln_lambda(nu) + std::f64::consts::LN_2 / nu + ln_gamma(2.0 / nu)
                    - ln_gamma(1.0 / nu))
                .exp()
            }
        }
    }

    /// Excess kurtosis of the standardized innovation (`None` when it
    /// does not exist, i.e. the Student-t with `nu <= 4`).
    pub fn excess_kurtosis(&self) -> Option<f64> {
        match *self {
            Distribution::Normal => Some(0.0),
            Distribution::StudentT { nu } if nu > 4.0 => Some(6.0 / (nu - 4.0)),
            Distribution::StudentT { .. } => None,
            Distribution::Ged { nu } => {
                // Gamma(5/nu) Gamma(1/nu) / Gamma(3/nu)^2 - 3
                Some(
                    (ln_gamma(5.0 / nu) + ln_gamma(1.0 / nu) - 2.0 * ln_gamma(3.0 / nu)).exp()
                        - 3.0,
                )
            }
        }
    }

    /// One standardized draw.
    pub fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> f64 {
        match *self {
            Distribution::Normal => rng.sample(StandardNormal),
            Distribution::StudentT { nu } => {
                let t: f64 = rng.sample(StudentTDist::new(nu).expect("validated nu > 2"));
                t * ((nu - 2.0) / nu).sqrt()
            }
            Distribution::Ged { nu } => {
                // |z|^nu / (2 lambda^nu) ~ Gamma(1/nu, 1)
                let gamma = GammaDist::new(1.0 / nu, 1.0).expect("validated nu > 0");
                let y: f64 = rng.sample(gamma);
                let magnitude = (2.0 * y).powf(1.0 / nu) * Self::ged_ln_lambda(nu).exp();
                if rng.gen_bool(0.5) {
                    magnitude
                } else {
                    -magnitude
                }
            }
        }
    }

    /// Display name with the shape, e.g. `student-t(nu = 4.8)`.
    pub fn describe(&self) -> String {
        match self {
            Distribution::Normal => "normal".to_string(),
            Distribution::StudentT { nu } => format!("student-t(nu = {nu:.3})"),
            Distribution::Ged { nu } => format!("ged(nu = {nu:.3})"),
        }
    }
}

/// A standardized log-density with its normalizing constants
/// precomputed — the per-observation kernel of a likelihood evaluation
/// (no gamma functions inside the loop).
#[derive(Debug, Clone, Copy)]
pub(crate) struct LogDensity {
    kind: DistributionFamily,
    constant: f64,
    /// Student-t: `1 / (nu - 2)`; GED: `1 / lambda`.
    a: f64,
    /// Student-t: `(nu + 1) / 2`; GED: `nu`.
    b: f64,
}

impl LogDensity {
    pub(crate) fn new(dist: &Distribution) -> Self {
        match *dist {
            Distribution::Normal => Self {
                kind: DistributionFamily::Normal,
                constant: -0.5 * (2.0 * std::f64::consts::PI).ln(),
                a: 0.0,
                b: 0.0,
            },
            Distribution::StudentT { nu } => Self {
                kind: DistributionFamily::StudentT,
                constant: ln_gamma(0.5 * (nu + 1.0))
                    - ln_gamma(0.5 * nu)
                    - 0.5 * (std::f64::consts::PI * (nu - 2.0)).ln(),
                a: 1.0 / (nu - 2.0),
                b: 0.5 * (nu + 1.0),
            },
            Distribution::Ged { nu } => {
                let ln_lambda = Distribution::ged_ln_lambda(nu);
                Self {
                    kind: DistributionFamily::Ged,
                    constant: nu.ln()
                        - ln_lambda
                        - (1.0 + 1.0 / nu) * std::f64::consts::LN_2
                        - ln_gamma(1.0 / nu),
                    a: (-ln_lambda).exp(),
                    b: nu,
                }
            }
        }
    }

    #[inline]
    pub(crate) fn eval(&self, z: f64) -> f64 {
        match self.kind {
            DistributionFamily::Normal => self.constant - 0.5 * z * z,
            DistributionFamily::StudentT => self.constant - self.b * (1.0 + z * z * self.a).ln(),
            DistributionFamily::Ged => self.constant - 0.5 * (z.abs() * self.a).powf(self.b),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::montecarlo::path_rng;

    fn integrate(f: impl Fn(f64) -> f64, lo: f64, hi: f64, n: usize) -> f64 {
        // composite Simpson
        let h = (hi - lo) / n as f64;
        let mut s = f(lo) + f(hi);
        for i in 1..n {
            let x = lo + i as f64 * h;
            s += if i % 2 == 1 { 4.0 } else { 2.0 } * f(x);
        }
        s * h / 3.0
    }

    #[test]
    fn densities_integrate_to_one_with_unit_variance() {
        for dist in [
            Distribution::Normal,
            Distribution::StudentT { nu: 4.5 },
            Distribution::StudentT { nu: 30.0 },
            Distribution::Ged { nu: 1.2 },
            Distribution::Ged { nu: 2.0 },
            Distribution::Ged { nu: 3.5 },
        ] {
            let mass = integrate(|z| dist.density(z), -60.0, 60.0, 120_000);
            let var = integrate(|z| z * z * dist.density(z), -60.0, 60.0, 120_000);
            let abs = integrate(|z| z.abs() * dist.density(z), -60.0, 60.0, 120_000);
            assert!((mass - 1.0).abs() < 1e-6, "{dist:?}: mass {mass}");
            assert!((var - 1.0).abs() < 2e-4, "{dist:?}: variance {var}");
            // (the |z| f(z) tail beyond the integration range is ~1e-6 for nu = 4.5)
            assert!(
                (abs - dist.abs_moment()).abs() < 1e-5,
                "{dist:?}: E|z| {abs} vs {}",
                dist.abs_moment()
            );
        }
        // the GED at nu = 2 is exactly the normal
        for z in [-2.0, -0.3, 0.0, 1.7] {
            assert!(
                (Distribution::Ged { nu: 2.0 }.log_density(z)
                    - Distribution::Normal.log_density(z))
                .abs()
                    < 1e-12
            );
        }
        // the standardized t with huge nu approaches the normal
        let t = Distribution::StudentT { nu: 1e6 };
        assert!((t.log_density(1.3) - Distribution::Normal.log_density(1.3)).abs() < 1e-5);
    }

    #[test]
    fn cdf_and_quantile_invert_each_other() {
        for dist in [
            Distribution::Normal,
            Distribution::StudentT { nu: 3.0 },
            Distribution::StudentT { nu: 12.0 },
            Distribution::Ged { nu: 1.0 },
            Distribution::Ged { nu: 2.7 },
        ] {
            for p in [0.001, 0.01, 0.05, 0.3, 0.5, 0.77, 0.95, 0.99, 0.999] {
                let q = dist.quantile(p);
                let back = dist.cdf(q);
                assert!((back - p).abs() < 1e-10, "{dist:?} p={p}: q={q} cdf={back}");
            }
            assert!(dist.quantile(0.0).is_nan() && dist.quantile(1.0).is_nan());
            // symmetry
            assert!((dist.quantile(0.1) + dist.quantile(0.9)).abs() < 1e-10);
            // the CDF is the integral of the density (over a finite interval,
            // so a fat tail beyond the range cannot bias the check)
            let numeric = integrate(|z| dist.density(z), -3.0, 0.8, 80_000);
            assert!(
                (numeric - (dist.cdf(0.8) - dist.cdf(-3.0))).abs() < 1e-9,
                "{dist:?}"
            );
        }
        // Laplace (GED nu = 1) quantile in closed form: unit variance means
        // scale b = 1/sqrt(2); q(p) = -b ln(2(1 - p)) for p > 1/2
        let laplace = Distribution::Ged { nu: 1.0 };
        let expected = -(1.0 / 2.0_f64.sqrt()) * (2.0_f64 * (1.0 - 0.9)).ln();
        assert!((laplace.quantile(0.9) - expected).abs() < 1e-9);
        // standardized t(5) 99% quantile = t_5(0.99) sqrt(3/5)
        let t5 = Distribution::StudentT { nu: 5.0 };
        assert!((t5.quantile(0.99) - 3.364_929_999_070_7 * (3.0_f64 / 5.0).sqrt()).abs() < 1e-7);
    }

    #[test]
    fn lower_tail_means_match_numeric_integration() {
        for dist in [
            Distribution::Normal,
            Distribution::StudentT { nu: 4.0 },
            Distribution::StudentT { nu: 9.0 },
            Distribution::Ged { nu: 1.1 },
            Distribution::Ged { nu: 2.5 },
        ] {
            // int_a^q z f(z) dz = m(q) F(q) - m(a) F(a) with m the tail mean:
            // a finite interval, so the fat tails cannot bias the check
            let a = -6.0;
            for q in [-3.0, -1.5, -0.4, 0.3, 1.2] {
                let numeric = integrate(|z| z * dist.density(z), a, q, 120_000);
                let closed =
                    dist.lower_tail_mean(q) * dist.cdf(q) - dist.lower_tail_mean(a) * dist.cdf(a);
                assert!(
                    (numeric - closed).abs() < 1e-9,
                    "{dist:?} q={q}: numeric {numeric} vs {closed}"
                );
            }
            // far out in the tail the conditional mean sits just below q
            // and stays finite even once the CDF underflows
            let far = dist.lower_tail_mean(-40.0);
            assert!(
                far.is_finite() && far < -40.0 && far > -60.0,
                "{dist:?}: {far}"
            );
            assert!(dist.lower_tail_mean(-400.0).is_finite(), "{dist:?}");
            // ES exceeds VaR in the tail: E[z | z <= q] < q
            assert!(dist.lower_tail_mean(-2.0) < -2.0);
        }
        // normal 99% ES factor = phi(q)/0.01 = 2.6652...
        let q = Distribution::Normal.quantile(0.01);
        assert!((Distribution::Normal.lower_tail_mean(q) + 2.665_214_1).abs() < 1e-6);
        assert!(Distribution::Normal.lower_tail_mean(f64::NAN).is_nan());
        assert_eq!(Distribution::Normal.lower_tail_mean(f64::INFINITY), 0.0);
    }

    #[test]
    fn samples_have_the_right_moments() {
        let n = 200_000;
        for dist in [
            Distribution::Normal,
            Distribution::StudentT { nu: 6.0 },
            Distribution::Ged { nu: 1.3 },
        ] {
            let mut rng = path_rng(11, 0);
            let (mut m1, mut m2, mut abs) = (0.0, 0.0, 0.0);
            for _ in 0..n {
                let z = dist.sample(&mut rng);
                m1 += z;
                m2 += z * z;
                abs += z.abs();
            }
            let n = n as f64;
            assert!((m1 / n).abs() < 0.01, "{dist:?} mean {}", m1 / n);
            assert!((m2 / n - 1.0).abs() < 0.03, "{dist:?} var {}", m2 / n);
            assert!(
                (abs / n - dist.abs_moment()).abs() < 0.01,
                "{dist:?} E|z| {}",
                abs / n
            );
        }
        // excess kurtosis: t(6) = 3, GED(2) = 0, Laplace = 3
        assert!(
            (Distribution::StudentT { nu: 6.0 }
                .excess_kurtosis()
                .unwrap()
                - 3.0)
                .abs()
                < 1e-12
        );
        assert!(Distribution::StudentT { nu: 4.0 }
            .excess_kurtosis()
            .is_none());
        assert!(
            Distribution::Ged { nu: 2.0 }
                .excess_kurtosis()
                .unwrap()
                .abs()
                < 1e-10
        );
        assert!((Distribution::Ged { nu: 1.0 }.excess_kurtosis().unwrap() - 3.0).abs() < 1e-10);
    }

    #[test]
    fn invalid_shapes_are_rejected() {
        assert!(Distribution::StudentT { nu: 2.0 }.validate().is_err());
        assert!(Distribution::StudentT { nu: f64::NAN }.validate().is_err());
        assert!(Distribution::Ged { nu: 0.0 }.validate().is_err());
        assert!(Distribution::Ged { nu: -1.0 }.validate().is_err());
        assert!(Distribution::StudentT { nu: 2.5 }.validate().is_ok());
        assert!(Distribution::Ged { nu: 0.7 }.validate().is_ok());
        assert_eq!(DistributionFamily::StudentT.n_shape_params(), 1);
        assert_eq!(DistributionFamily::Normal.n_shape_params(), 0);
        assert_eq!(
            Distribution::StudentT { nu: 4.0 }.family(),
            DistributionFamily::StudentT
        );
        assert_eq!(Distribution::Ged { nu: 1.5 }.shape(), Some(1.5));
    }
}
