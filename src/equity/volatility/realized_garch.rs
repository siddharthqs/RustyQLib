//! The log-linear Realized GARCH(1,1) of Hansen, Huang & Shek (2012):
//! a GARCH-type variance equation driven by a realized measure `x_t`
//! (realized variance, a range estimator) instead of the squared
//! return, closed by a measurement equation tying the measure to the
//! latent variance:
//!
//! ```text
//! r_t     = mu + sqrt(h_t) z_t
//! ln h_t  = omega + beta ln h_{t-1} + gamma ln x_{t-1}
//! ln x_t  = xi + phi ln h_t + tau_1 z_t + tau_2 (z_t^2 - 1) + u_t,   u_t ~ N(0, sigma_u^2)
//! ```
//!
//! The joint likelihood is the return part (comparable with a GARCH
//! fit) plus the Gaussian measurement part. Because the realized measure
//! is a far less noisy variance signal than `r_t^2`, the variance path
//! adapts within a day or two of a regime change, where GARCH needs
//! weeks; the leverage function `tau(z)` captures the asymmetry.
//! Persistence is `pi = beta + phi gamma`.

use rand::Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::core::errors::RustyQLibError;
use crate::core::montecarlo::path_rng;
use crate::core::optimization::{bfgs, nelder_mead, OptimConfig};

use super::distribution::{Distribution, DistributionFamily, LogDensity};
use super::fit::{MeanSpec, ParamEstimate};
use super::forecast::{ForecastMethod, ForwardPaths, VarianceForecast};
use super::garch::{validate_series, VarianceInit};
use super::inference::{ml_covariances, sandwich_transform, std_errors_from};

/// Parameters of the log-linear Realized GARCH(1,1).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RealizedGarchParams {
    pub mu: f64,
    pub omega: f64,
    pub beta: f64,
    pub gamma: f64,
    pub xi: f64,
    pub phi: f64,
    pub tau1: f64,
    pub tau2: f64,
    /// Standard deviation of the measurement noise `u_t`.
    pub sigma_u: f64,
    /// The return innovation law.
    pub distribution: Distribution,
}

impl RealizedGarchParams {
    /// Reject non-finite values, a non-positive `sigma_u` or an invalid
    /// innovation shape.
    pub fn validate(&self) -> Result<(), RustyQLibError> {
        for (name, v) in self.names().iter().zip(self.to_vec()) {
            if !v.is_finite() {
                return Err(RustyQLibError::invalid_input(
                    name.clone(),
                    format!("is not finite ({v})"),
                ));
            }
        }
        if self.sigma_u <= 0.0 {
            return Err(RustyQLibError::invalid_input(
                "sigma_u",
                format!("must be positive, got {}", self.sigma_u),
            ));
        }
        self.distribution.validate()
    }

    /// `beta + phi gamma`: below one means stationary.
    pub fn persistence(&self) -> f64 {
        self.beta + self.phi * self.gamma
    }

    /// `E[ln h_t] = (omega + gamma xi) / (1 - pi)` when stationary.
    pub fn unconditional_log_variance(&self) -> Option<f64> {
        let pi = self.persistence();
        if pi.abs() < 1.0 {
            Some((self.omega + self.gamma * self.xi) / (1.0 - pi))
        } else {
            None
        }
    }

    /// Parameter names in the order of [`to_vec`](Self::to_vec).
    pub fn names(&self) -> Vec<String> {
        let mut names: Vec<String> = [
            "mu", "omega", "beta", "gamma", "xi", "phi", "tau1", "tau2", "sigma_u",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        if self.distribution.shape().is_some() {
            names.push("nu".to_string());
        }
        names
    }

    pub fn to_vec(&self) -> Vec<f64> {
        let mut v = vec![
            self.mu,
            self.omega,
            self.beta,
            self.gamma,
            self.xi,
            self.phi,
            self.tau1,
            self.tau2,
            self.sigma_u,
        ];
        if let Some(nu) = self.distribution.shape() {
            v.push(nu);
        }
        v
    }

    /// Build from a vector in [`names`](Self::names) order, taking the
    /// family (and the shape when the vector has none) from `family`.
    fn from_vec(v: &[f64], family: DistributionFamily) -> Self {
        let distribution = match family {
            DistributionFamily::Normal => Distribution::Normal,
            DistributionFamily::StudentT => Distribution::StudentT { nu: v[9] },
            DistributionFamily::Ged => Distribution::Ged { nu: v[9] },
        };
        Self {
            mu: v[0],
            omega: v[1],
            beta: v[2],
            gamma: v[3],
            xi: v[4],
            phi: v[5],
            tau1: v[6],
            tau2: v[7],
            sigma_u: v[8],
            distribution,
        }
    }

    /// The leverage function `tau(z) = tau_1 z + tau_2 (z^2 - 1)`.
    fn leverage(&self, z: f64) -> f64 {
        self.tau1 * z + self.tau2 * (z * z - 1.0)
    }
}

/// The filter output: latent variances, both residual series, the exact
/// one-step-ahead variance and the likelihood split.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RealizedGarchFiltered {
    pub sigma2: Vec<f64>,
    pub residuals: Vec<f64>,
    pub std_residuals: Vec<f64>,
    /// Measurement-equation residuals `u_t`.
    pub measurement_residuals: Vec<f64>,
    /// `exp(omega + beta ln h_T + gamma ln x_T)`.
    pub next_variance: f64,
    /// Joint log-likelihood (returns plus measurement).
    pub log_likelihood: f64,
    /// The return part alone — comparable with a GARCH log-likelihood.
    pub partial_log_likelihood: f64,
    pub init_variance: f64,
}

/// A simulated Realized GARCH sample: returns, their realized measure
/// and the latent variances.
#[derive(Debug, Clone, PartialEq)]
pub struct RealizedGarchSeries {
    pub returns: Vec<f64>,
    pub measure: Vec<f64>,
    pub sigma2: Vec<f64>,
}

/// A complete Realized GARCH model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RealizedGarchModel {
    pub params: RealizedGarchParams,
}

const LN_CAP: f64 = 700.0;

impl RealizedGarchModel {
    pub fn new(params: RealizedGarchParams) -> Result<Self, RustyQLibError> {
        params.validate()?;
        Ok(Self { params })
    }

    pub fn persistence(&self) -> f64 {
        self.params.persistence()
    }

    /// Run the filter over returns and their realized measure (same
    /// length, measures strictly positive).
    pub fn filter(
        &self,
        returns: &[f64],
        measure: &[f64],
        init: &VarianceInit,
    ) -> Result<RealizedGarchFiltered, RustyQLibError> {
        validate_inputs(returns, measure)?;
        let residuals: Vec<f64> = returns.iter().map(|r| r - self.params.mu).collect();
        let uncond = self.params.unconditional_log_variance().map(f64::exp);
        let init_variance = init.resolve(&residuals, uncond)?;
        let ln_x: Vec<f64> = measure.iter().map(|x| x.ln()).collect();
        let (sigma2, std_residuals, measurement_residuals, next_variance) =
            filter_raw(&self.params, &residuals, &ln_x, init_variance);
        let (partial, joint) = log_likelihood_parts(
            &self.params,
            &std_residuals,
            &sigma2,
            &measurement_residuals,
        );
        Ok(RealizedGarchFiltered {
            sigma2,
            residuals,
            std_residuals,
            measurement_residuals,
            next_variance,
            log_likelihood: joint,
            partial_log_likelihood: partial,
            init_variance,
        })
    }

    /// Simulate `n` periods after a burn-in, from the unconditional
    /// log-variance. Deterministic per seed.
    pub fn simulate(
        &self,
        n: usize,
        burn_in: usize,
        seed: u64,
    ) -> Result<RealizedGarchSeries, RustyQLibError> {
        if n == 0 {
            return Err(RustyQLibError::invalid_input(
                "n",
                "need at least one period",
            ));
        }
        let p = &self.params;
        let mut ln_h = p.unconditional_log_variance().unwrap_or(0.0);
        let mut rng = path_rng(seed, 0);
        // the first realized measure, at the unconditional level
        let mut ln_x = p.xi + p.phi * ln_h;
        let (mut rets, mut xs, mut vars) = (
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
        );
        for t in 0..burn_in + n {
            if t > 0 {
                ln_h = (p.omega + p.beta * ln_h + p.gamma * ln_x).clamp(-LN_CAP, LN_CAP);
            }
            let h = ln_h.exp();
            let z = p.distribution.sample(&mut rng);
            let u: f64 = rng.sample::<f64, _>(rand_distr::StandardNormal) * p.sigma_u;
            ln_x = p.xi + p.phi * ln_h + p.leverage(z) + u;
            if t >= burn_in {
                rets.push(p.mu + h.sqrt() * z);
                xs.push(ln_x.exp());
                vars.push(h);
            }
        }
        Ok(RealizedGarchSeries {
            returns: rets,
            measure: xs,
            sigma2: vars,
        })
    }

    /// Simulated continuations beyond a filtered sample, one RNG stream
    /// per path. The state is the last latent variance and realized
    /// measure; `bootstrap` resamples the return shocks from the
    /// standardized residuals (the measurement noise stays Gaussian).
    pub fn simulate_forward(
        &self,
        filtered: &RealizedGarchFiltered,
        last_measure: f64,
        horizon: usize,
        paths: usize,
        seed: u64,
        bootstrap: bool,
    ) -> Result<ForwardPaths, RustyQLibError> {
        if horizon == 0 {
            return Err(RustyQLibError::invalid_input(
                "horizon",
                "must be at least one period",
            ));
        }
        if paths == 0 {
            return Err(RustyQLibError::invalid_input(
                "paths",
                "need at least one path",
            ));
        }
        if !(last_measure > 0.0 && last_measure.is_finite()) {
            return Err(RustyQLibError::invalid_input(
                "last_measure",
                "must be finite and positive",
            ));
        }
        let pool = &filtered.std_residuals;
        let p = &self.params;
        let ln_h_last = filtered
            .sigma2
            .last()
            .copied()
            .unwrap_or(filtered.init_variance)
            .ln();
        let ln_x_last = last_measure.ln();
        let sims: Vec<(Vec<f64>, Vec<f64>)> = (0..paths)
            .into_par_iter()
            .map(|i| {
                let mut rng = path_rng(seed, i as u64);
                let (mut ln_h, mut ln_x) = (ln_h_last, ln_x_last);
                let mut rets = Vec::with_capacity(horizon);
                let mut vars = Vec::with_capacity(horizon);
                for _ in 0..horizon {
                    ln_h = (p.omega + p.beta * ln_h + p.gamma * ln_x).clamp(-LN_CAP, LN_CAP);
                    let h = ln_h.exp();
                    let z = if bootstrap {
                        pool[rng.gen_range(0..pool.len())]
                    } else {
                        p.distribution.sample(&mut rng)
                    };
                    let u: f64 = rng.sample::<f64, _>(rand_distr::StandardNormal) * p.sigma_u;
                    ln_x = p.xi + p.phi * ln_h + p.leverage(z) + u;
                    rets.push(p.mu + h.sqrt() * z);
                    vars.push(h);
                }
                (rets, vars)
            })
            .collect();
        let (returns, sigma2): (Vec<Vec<f64>>, Vec<Vec<f64>>) = sims.into_iter().unzip();
        Ok(ForwardPaths { returns, sigma2 })
    }

    /// Variance forecasts after a filtered sample whose last realized
    /// measure was `last_measure`. The one-step forecast is exact. For
    /// `h >= 2` the analytic method (normal innovations only) uses the
    /// exponential moment of the quadratic leverage function; it errors
    /// when that moment is infinite (`2 gamma tau_2 >= 1`) or the
    /// innovations are fat-tailed — simulate there.
    pub fn forecast(
        &self,
        filtered: &RealizedGarchFiltered,
        last_measure: f64,
        horizon: usize,
        method: ForecastMethod,
    ) -> Result<VarianceForecast, RustyQLibError> {
        if horizon == 0 {
            return Err(RustyQLibError::invalid_input(
                "horizon",
                "must be at least one period",
            ));
        }
        let variance = match method {
            ForecastMethod::Analytic => self.analytic_forecast(filtered, horizon)?,
            ForecastMethod::Simulation { paths, seed } => self
                .simulate_forward(filtered, last_measure, horizon, paths, seed, false)?
                .mean_variance(),
            ForecastMethod::Bootstrap { paths, seed } => self
                .simulate_forward(filtered, last_measure, horizon, paths, seed, true)?
                .mean_variance(),
        };
        Ok(VarianceForecast {
            variance,
            mean: self.params.mu,
            method,
        })
    }

    /// True when the analytic multi-step forecast exists.
    pub fn has_analytic_forecast(&self) -> bool {
        self.params.distribution == Distribution::Normal
            && 2.0 * self.params.gamma * self.params.tau2 < 1.0
    }

    fn analytic_forecast(
        &self,
        filtered: &RealizedGarchFiltered,
        horizon: usize,
    ) -> Result<Vec<f64>, RustyQLibError> {
        let mut out = vec![filtered.next_variance];
        if horizon == 1 {
            return Ok(out);
        }
        if !self.has_analytic_forecast() {
            return Err(RustyQLibError::UnsupportedEngine(format!(
                "analytic multi-step Realized GARCH forecasts need normal innovations and 2 gamma tau_2 < 1 \
                 (have {} and {:.4}) — use ForecastMethod::Simulation or Bootstrap",
                self.params.distribution.describe(),
                2.0 * self.params.gamma * self.params.tau2
            )));
        }
        let p = &self.params;
        // ln h_{T+k} = c + pi ln h_{T+k-1} + gamma (tau(z) + u),  c = omega + gamma xi
        let c = p.omega + p.gamma * p.xi;
        let pi = p.persistence();
        let ln_h1 = filtered.next_variance.ln();
        let mut geometric = 0.0;
        let mut pi_pow = 1.0;
        let mut ln_moments = 0.0;
        for _ in 2..=horizon {
            geometric += pi_pow;
            ln_moments += quadratic_normal_log_moment(pi_pow * p.gamma, p.tau1, p.tau2, p.sigma_u)?;
            pi_pow *= pi;
            out.push((c * geometric + pi_pow * ln_h1 + ln_moments).exp());
        }
        Ok(out)
    }
}

/// `ln E[exp(a (tau_1 z + tau_2 (z^2 - 1) + u))]` for standard normal
/// `z` and independent `u ~ N(0, s^2)`: `a^2 s^2 / 2 - a tau_2 - ln(1 -
/// 2 a tau_2) / 2 + (a tau_1)^2 / (2 (1 - 2 a tau_2))`, finite for
/// `2 a tau_2 < 1`.
fn quadratic_normal_log_moment(
    a: f64,
    tau1: f64,
    tau2: f64,
    sigma_u: f64,
) -> Result<f64, RustyQLibError> {
    let b = a * tau2;
    if 2.0 * b >= 1.0 {
        return Err(RustyQLibError::NumericalError(format!(
            "the exponential moment of the leverage function is infinite (2 a tau_2 = {} >= 1)",
            2.0 * b
        )));
    }
    let aa = a * tau1;
    Ok(
        0.5 * a * a * sigma_u * sigma_u - b - 0.5 * (1.0 - 2.0 * b).ln()
            + aa * aa / (2.0 * (1.0 - 2.0 * b)),
    )
}

fn validate_inputs(returns: &[f64], measure: &[f64]) -> Result<(), RustyQLibError> {
    validate_series("returns", returns)?;
    validate_series("measure", measure)?;
    if returns.len() != measure.len() {
        return Err(RustyQLibError::invalid_input(
            "measure",
            format!(
                "{} returns vs {} realized measures",
                returns.len(),
                measure.len()
            ),
        ));
    }
    if let Some((i, x)) = measure.iter().enumerate().find(|(_, x)| **x <= 0.0) {
        return Err(RustyQLibError::invalid_input(
            "measure",
            format!("realized measures must be positive, measure[{i}] = {x}"),
        ));
    }
    Ok(())
}

/// The recursion: `(sigma2, z, u, next_variance)`.
fn filter_raw(
    p: &RealizedGarchParams,
    eps: &[f64],
    ln_x: &[f64],
    init_variance: f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, f64) {
    let n = eps.len();
    let mut sigma2 = Vec::with_capacity(n);
    let mut z = Vec::with_capacity(n);
    let mut u = Vec::with_capacity(n);
    let mut ln_h = init_variance.ln();
    for t in 0..n {
        if t > 0 {
            ln_h = (p.omega + p.beta * ln_h + p.gamma * ln_x[t - 1]).clamp(-LN_CAP, LN_CAP);
        }
        let h = ln_h.exp();
        let zt = eps[t] / h.sqrt();
        sigma2.push(h);
        z.push(zt);
        u.push(ln_x[t] - p.xi - p.phi * ln_h - p.leverage(zt));
    }
    let next = (p.omega + p.beta * ln_h + p.gamma * ln_x[n - 1])
        .clamp(-LN_CAP, LN_CAP)
        .exp();
    (sigma2, z, u, next)
}

/// `(partial, joint)` log-likelihoods.
fn log_likelihood_parts(
    p: &RealizedGarchParams,
    z: &[f64],
    sigma2: &[f64],
    u: &[f64],
) -> (f64, f64) {
    let kernel = LogDensity::new(&p.distribution);
    let partial: f64 = z
        .iter()
        .zip(sigma2)
        .map(|(zt, h)| kernel.eval(*zt) - 0.5 * h.ln())
        .sum();
    let s2 = p.sigma_u * p.sigma_u;
    let measurement: f64 = u
        .iter()
        .map(|ut| -0.5 * ((2.0 * std::f64::consts::PI * s2).ln() + ut * ut / s2))
        .sum();
    (partial, partial + measurement)
}

fn log_likelihood_terms(p: &RealizedGarchParams, z: &[f64], sigma2: &[f64], u: &[f64]) -> Vec<f64> {
    let s2 = p.sigma_u * p.sigma_u;
    let c = -0.5 * (2.0 * std::f64::consts::PI * s2).ln();
    let kernel = LogDensity::new(&p.distribution);
    z.iter()
        .zip(sigma2)
        .zip(u)
        .map(|((zt, h), ut)| kernel.eval(*zt) - 0.5 * h.ln() + c - 0.5 * ut * ut / s2)
        .collect()
}

/// What to estimate for a Realized GARCH fit.
#[derive(Debug, Clone)]
pub struct RealizedGarchSpec {
    pub mean: MeanSpec,
    pub distribution: DistributionFamily,
    pub init: VarianceInit,
    pub optim: OptimConfig,
}

impl Default for RealizedGarchSpec {
    fn default() -> Self {
        Self::new()
    }
}

impl RealizedGarchSpec {
    /// Constant mean, normal innovations, the default start rule.
    pub fn new() -> Self {
        Self {
            mean: MeanSpec::Constant,
            distribution: DistributionFamily::Normal,
            init: VarianceInit::default(),
            optim: OptimConfig::new(1e-5, 300),
        }
    }

    pub fn with_mean(mut self, mean: MeanSpec) -> Self {
        self.mean = mean;
        self
    }

    pub fn with_distribution(mut self, distribution: DistributionFamily) -> Self {
        self.distribution = distribution;
        self
    }

    pub fn with_init(mut self, init: VarianceInit) -> Self {
        self.init = init;
        self
    }

    pub fn with_optim(mut self, optim: OptimConfig) -> Self {
        self.optim = optim;
        self
    }

    /// Number of estimated parameters.
    pub fn n_params(&self) -> usize {
        8 + usize::from(self.mean == MeanSpec::Constant) + self.distribution.n_shape_params()
    }

    /// Fit by maximum likelihood on returns and a positive realized
    /// measure of the same length (both in consistent units: a decimal
    /// return goes with a decimal variance). Internally the returns are
    /// scaled to unit variance and the measure by the square of that
    /// factor.
    pub fn fit(
        &self,
        returns: &[f64],
        measure: &[f64],
    ) -> Result<RealizedGarchFit, RustyQLibError> {
        validate_inputs(returns, measure)?;
        let n = returns.len();
        let k = self.n_params();
        if n < (3 * k).max(30) {
            return Err(RustyQLibError::invalid_input(
                "returns",
                format!(
                    "need at least {} observations to fit {k} parameters, got {n}",
                    (3 * k).max(30)
                ),
            ));
        }
        let mean = returns.iter().sum::<f64>() / n as f64;
        let var = returns.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / (n as f64 - 1.0);
        if super::fit::is_degenerate(mean, var) {
            return Err(RustyQLibError::invalid_input(
                "returns",
                "the series has zero variance",
            ));
        }
        let scale = var.sqrt();
        let r_s: Vec<f64> = returns.iter().map(|r| r / scale).collect();
        let ln_x_s: Vec<f64> = measure.iter().map(|x| (x / var).ln()).collect();
        let mean_ln_x = ln_x_s.iter().sum::<f64>() / n as f64;
        let family = self.distribution;
        let mean_free = self.mean == MeanSpec::Constant;
        let init = self.init.scaled(1.0 / var);
        // theta: [mu?] m beta gamma xi phi tau1 tau2 ln(sigma_u) [shape]
        let to_params = |theta: &[f64]| -> RealizedGarchParams {
            let mut v = Vec::with_capacity(10);
            let mut idx = 0;
            if mean_free {
                v.push(theta[0]);
                idx = 1;
            } else {
                v.push(0.0);
            }
            // the intercept is carried as the long-run log variance m:
            // omega = (1 - beta - gamma phi) m - gamma xi, which decouples
            // it from the persistence and measurement parameters
            let (m, beta, gamma, xi, phi) = (
                theta[idx],
                theta[idx + 1],
                theta[idx + 2],
                theta[idx + 3],
                theta[idx + 4],
            );
            v.push((1.0 - beta - gamma * phi) * m - gamma * xi);
            v.extend_from_slice(&theta[idx + 1..idx + 7]);
            v.push(theta[idx + 7].exp());
            match family {
                DistributionFamily::Normal => {}
                DistributionFamily::StudentT => v.push(2.0 + theta[idx + 8].exp()),
                DistributionFamily::Ged => v.push(theta[idx + 8].exp()),
            }
            RealizedGarchParams::from_vec(&v, family)
        };
        let nll = |theta: &[f64]| -> f64 {
            let p = to_params(theta);
            match loglik_scaled(&p, &r_s, &ln_x_s, &init) {
                Some(ll) if ll.is_finite() => -ll / n as f64,
                _ => f64::INFINITY,
            }
        };
        let starts: Vec<Vec<f64>> = [(0.55, 0.40), (0.70, 0.25), (0.30, 0.60)]
            .iter()
            .map(|&(beta, gamma): &(f64, f64)| {
                let mut theta = Vec::new();
                if mean_free {
                    theta.push(mean / scale);
                }
                let xi = mean_ln_x; // measurement centered on ln h ~ 0
                let m = 0.0; // unconditional ln h of the unit-variance series
                theta.extend_from_slice(&[m, beta, gamma, xi, 1.0, -0.05, 0.05, 0.4_f64.ln()]);
                match family {
                    DistributionFamily::Normal => {}
                    DistributionFamily::StudentT => theta.push(6.0_f64.ln()),
                    DistributionFamily::Ged => theta.push(1.5_f64.ln()),
                }
                theta
            })
            .collect();
        let mut best: Option<(Vec<f64>, f64, bool, usize)> = None;
        for theta0 in starts {
            if !nll(&theta0).is_finite() {
                continue;
            }
            let r = bfgs(&self.optim, &nll, None, &theta0);
            let (mut x, mut v, mut converged, mut iterations) =
                (r.x, r.value, r.converged, r.iterations);
            if !converged || !v.is_finite() {
                let polish = nelder_mead(&OptimConfig::new(1e-10, 3000), &nll, &x);
                if polish.value.is_finite() && (!v.is_finite() || polish.value <= v) {
                    x = polish.x;
                    v = polish.value;
                    converged = polish.converged;
                    iterations += polish.iterations;
                }
            }
            let improves = match &best {
                None => true,
                Some(b) => v < b.1,
            };
            if v.is_finite() && improves {
                best = Some((x, v, converged, iterations));
            }
        }
        let (theta, _, converged, iterations) =
            best.ok_or_else(|| RustyQLibError::CalibrationFailed {
                iterations: 0,
                residual: f64::NAN,
                reason: "Realized GARCH likelihood is not finite at any starting point".to_string(),
            })?;
        let params_scaled = to_params(&theta);
        let params = unscale(&params_scaled, scale);
        let model = RealizedGarchModel::new(params)?;
        let filtered = model.filter(returns, measure, &self.init)?;
        if !filtered.log_likelihood.is_finite() {
            return Err(RustyQLibError::CalibrationFailed {
                iterations,
                residual: f64::NAN,
                reason: "Realized GARCH log-likelihood is not finite at the optimum".to_string(),
            });
        }
        // standard errors in the scaled natural space, mapped back
        let free_names: Vec<String> = model
            .params
            .names()
            .into_iter()
            .filter(|n| mean_free || n != "mu")
            .collect();
        let x_free: Vec<f64> = params_scaled
            .to_vec()
            .into_iter()
            .zip(model.params.names())
            .filter(|(_, n)| mean_free || n != "mu")
            .map(|(v, _)| v)
            .collect();
        let template = params_scaled.clone();
        let natural = |v: &[f64]| -> RealizedGarchParams {
            let mut full = template.to_vec();
            let mut idx = 0;
            for (i, name) in template.names().iter().enumerate() {
                if mean_free || name != "mu" {
                    full[i] = v[idx];
                    idx += 1;
                }
            }
            RealizedGarchParams::from_vec(&full, family)
        };
        let ll = |v: &[f64]| {
            loglik_scaled(&natural(v), &r_s, &ln_x_s, &init).unwrap_or(f64::NEG_INFINITY)
        };
        let terms = |v: &[f64]| {
            loglik_terms_scaled(&natural(v), &r_s, &ln_x_s, &init)
                .unwrap_or_else(|| vec![f64::NEG_INFINITY; n])
        };
        let (cov_h, cov_r) = ml_covariances(&ll, &terms, &x_free);
        let jac = unscale_jacobian(&free_names, scale);
        let se = |cov: Option<Vec<Vec<f64>>>| -> Vec<Option<f64>> {
            match cov {
                Some(c) => std_errors_from(&sandwich_transform(&jac, &c)),
                None => vec![None; x_free.len()],
            }
        };
        let (se_h, se_r) = (se(cov_h), se(cov_r));
        let estimates = model
            .params
            .names()
            .into_iter()
            .zip(model.params.to_vec())
            .map(|(name, value)| {
                let idx = free_names.iter().position(|f| *f == name);
                ParamEstimate {
                    std_error: idx.and_then(|i| se_h[i]),
                    robust_std_error: idx.and_then(|i| se_r[i]),
                    name,
                    value,
                }
            })
            .collect();
        let ll_total = filtered.log_likelihood;
        let kf = k as f64;
        Ok(RealizedGarchFit {
            model,
            mean: self.mean,
            init: self.init,
            n_obs: n,
            n_params: k,
            log_likelihood: ll_total,
            partial_log_likelihood: filtered.partial_log_likelihood,
            aic: 2.0 * kf - 2.0 * ll_total,
            bic: kf * (n as f64).ln() - 2.0 * ll_total,
            last_measure: measure[n - 1],
            filtered,
            estimates,
            converged,
            iterations,
        })
    }
}

fn loglik_scaled(
    p: &RealizedGarchParams,
    r: &[f64],
    ln_x: &[f64],
    init: &VarianceInit,
) -> Option<f64> {
    if p.sigma_u <= 0.0 {
        return None;
    }
    let eps: Vec<f64> = r.iter().map(|v| v - p.mu).collect();
    let init_var = init
        .resolve(&eps, p.unconditional_log_variance().map(f64::exp))
        .ok()?;
    let (sigma2, z, u, _) = filter_raw(p, &eps, ln_x, init_var);
    Some(log_likelihood_parts(p, &z, &sigma2, &u).1)
}

fn loglik_terms_scaled(
    p: &RealizedGarchParams,
    r: &[f64],
    ln_x: &[f64],
    init: &VarianceInit,
) -> Option<Vec<f64>> {
    if p.sigma_u <= 0.0 {
        return None;
    }
    let eps: Vec<f64> = r.iter().map(|v| v - p.mu).collect();
    let init_var = init
        .resolve(&eps, p.unconditional_log_variance().map(f64::exp))
        .ok()?;
    let (sigma2, z, u, _) = filter_raw(p, &eps, ln_x, init_var);
    Some(log_likelihood_terms(p, &z, &sigma2, &u))
}

/// Parameters fitted on `(r / s, x / s^2)` expressed for `(r, x)`:
/// `mu` scales by `s`, `omega` shifts by `L (1 - beta - gamma)` and
/// `xi` by `L (1 - phi)` with `L = ln s^2`.
fn unscale(p: &RealizedGarchParams, scale: f64) -> RealizedGarchParams {
    let l = (scale * scale).ln();
    RealizedGarchParams {
        mu: p.mu * scale,
        omega: p.omega + l * (1.0 - p.beta - p.gamma),
        xi: p.xi + l * (1.0 - p.phi),
        ..p.clone()
    }
}

fn unscale_jacobian(names: &[String], scale: f64) -> Vec<Vec<f64>> {
    let k = names.len();
    let l = (scale * scale).ln();
    let pos = |n: &str| names.iter().position(|x| x == n);
    let mut j: Vec<Vec<f64>> = (0..k)
        .map(|i| (0..k).map(|c| if i == c { 1.0 } else { 0.0 }).collect())
        .collect();
    if let Some(i) = pos("mu") {
        j[i][i] = scale;
    }
    if let (Some(w), Some(b), Some(g)) = (pos("omega"), pos("beta"), pos("gamma")) {
        j[w][b] = -l;
        j[w][g] = -l;
    }
    if let (Some(x), Some(f)) = (pos("xi"), pos("phi")) {
        j[x][f] = -l;
    }
    j
}

/// A fitted Realized GARCH model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RealizedGarchFit {
    pub model: RealizedGarchModel,
    pub mean: MeanSpec,
    pub init: VarianceInit,
    pub n_obs: usize,
    pub n_params: usize,
    /// Joint log-likelihood.
    pub log_likelihood: f64,
    /// Return-equation log-likelihood, comparable with a GARCH fit.
    pub partial_log_likelihood: f64,
    pub aic: f64,
    pub bic: f64,
    /// The realized measure of the last observation (the forecast
    /// state alongside the last latent variance).
    pub last_measure: f64,
    pub filtered: RealizedGarchFiltered,
    pub estimates: Vec<ParamEstimate>,
    pub converged: bool,
    pub iterations: usize,
}

impl RealizedGarchFit {
    pub fn params(&self) -> &RealizedGarchParams {
        &self.model.params
    }

    pub fn sigma2(&self) -> &[f64] {
        &self.filtered.sigma2
    }

    pub fn std_residuals(&self) -> &[f64] {
        &self.filtered.std_residuals
    }

    /// The exact one-step-ahead variance.
    pub fn next_variance(&self) -> f64 {
        self.filtered.next_variance
    }

    pub fn persistence(&self) -> f64 {
        self.model.persistence()
    }

    pub fn estimate(&self, name: &str) -> Option<&ParamEstimate> {
        self.estimates.iter().find(|e| e.name == name)
    }

    /// Variance forecasts: analytic when available, else a 10,000-path
    /// simulation.
    pub fn forecast(&self, horizon: usize) -> Result<VarianceForecast, RustyQLibError> {
        let method = if self.model.has_analytic_forecast() {
            ForecastMethod::Analytic
        } else {
            ForecastMethod::Simulation {
                paths: 10_000,
                seed: 42,
            }
        };
        self.forecast_with(horizon, method)
    }

    pub fn forecast_with(
        &self,
        horizon: usize,
        method: ForecastMethod,
    ) -> Result<VarianceForecast, RustyQLibError> {
        self.model
            .forecast(&self.filtered, self.last_measure, horizon, method)
    }

    /// Simulated continuations (see [`RealizedGarchModel::simulate_forward`]).
    pub fn simulate_forward(
        &self,
        horizon: usize,
        paths: usize,
        seed: u64,
        bootstrap: bool,
    ) -> Result<ForwardPaths, RustyQLibError> {
        self.model.simulate_forward(
            &self.filtered,
            self.last_measure,
            horizon,
            paths,
            seed,
            bootstrap,
        )
    }

    /// Run the fitted model over new data with the same start rule.
    pub fn filter(
        &self,
        returns: &[f64],
        measure: &[f64],
    ) -> Result<RealizedGarchFiltered, RustyQLibError> {
        self.model.filter(returns, measure, &self.init)
    }

    /// A printable summary.
    pub fn summary(&self) -> String {
        let mut s = format!(
            "Realized GARCH(1,1) log-linear | mean: {} | innovations: {} | {} obs, {} params\n",
            match self.mean {
                MeanSpec::Zero => "zero",
                MeanSpec::Constant => "constant",
            },
            self.params().distribution.describe(),
            self.n_obs,
            self.n_params
        );
        s += &format!(
            "joint log-likelihood {:.4} (returns part {:.4})  AIC {:.4}  BIC {:.4}  converged: {}\n",
            self.log_likelihood, self.partial_log_likelihood, self.aic, self.bic, self.converged
        );
        s += &format!(
            "{:<10} {:>14} {:>12} {:>12}\n",
            "param", "estimate", "std.err", "robust"
        );
        for e in &self.estimates {
            let fmt = |v: Option<f64>| v.map_or("-".to_string(), |x| format!("{x:.6}"));
            s += &format!(
                "{:<10} {:>14.6} {:>12} {:>12}\n",
                e.name,
                e.value,
                fmt(e.std_error),
                fmt(e.robust_std_error)
            );
        }
        s += &format!(
            "persistence {:.6}  next variance {:.6e}\n",
            self.persistence(),
            self.next_variance()
        );
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn truth() -> RealizedGarchModel {
        RealizedGarchModel::new(RealizedGarchParams {
            mu: 0.0003,
            omega: -0.45,
            beta: 0.55,
            gamma: 0.40,
            xi: -0.2,
            phi: 1.0,
            tau1: -0.07,
            tau2: 0.07,
            sigma_u: 0.38,
            distribution: Distribution::Normal,
        })
        .unwrap()
    }

    #[test]
    fn filter_matches_a_hand_computation_and_the_likelihood_splits() {
        let m = truth();
        let p = &m.params;
        let returns = [0.01, -0.02, 0.005];
        let measure = [1.2e-4, 3.0e-4, 1.0e-4];
        let f = m
            .filter(&returns, &measure, &VarianceInit::Fixed(1e-4))
            .unwrap();
        let ln_h0 = (1e-4_f64).ln();
        let ln_h1 = p.omega + p.beta * ln_h0 + p.gamma * measure[0].ln();
        let ln_h2 = p.omega + p.beta * ln_h1 + p.gamma * measure[1].ln();
        assert!((f.sigma2[0].ln() - ln_h0).abs() < 1e-12);
        assert!((f.sigma2[1].ln() - ln_h1).abs() < 1e-12);
        assert!((f.sigma2[2].ln() - ln_h2).abs() < 1e-12);
        let next = (p.omega + p.beta * ln_h2 + p.gamma * measure[2].ln()).exp();
        assert!((f.next_variance - next).abs() < 1e-18);
        let z0 = (returns[0] - p.mu) / ln_h0.exp().sqrt();
        let u0 = measure[0].ln() - p.xi - p.phi * ln_h0 - p.tau1 * z0 - p.tau2 * (z0 * z0 - 1.0);
        assert!((f.measurement_residuals[0] - u0).abs() < 1e-12);
        // joint = partial + Gaussian measurement part
        let s2 = p.sigma_u * p.sigma_u;
        let meas: f64 = f
            .measurement_residuals
            .iter()
            .map(|u| -0.5 * ((2.0 * std::f64::consts::PI * s2).ln() + u * u / s2))
            .sum();
        assert!((f.log_likelihood - f.partial_log_likelihood - meas).abs() < 1e-12);
        assert!((m.persistence() - 0.95).abs() < 1e-12);
        assert!((p.unconditional_log_variance().unwrap() - (-0.45 - 0.08) / 0.05).abs() < 1e-12);
        assert_eq!(p.names().len(), 9);
    }

    #[test]
    fn recovers_simulated_parameters_and_tracks_the_latent_variance() {
        let m = truth();
        let RealizedGarchSeries {
            returns: r,
            measure: x,
            sigma2: h,
        } = m.simulate(3000, 500, 77).unwrap();
        assert!(x.iter().all(|v| *v > 0.0));
        let fit = RealizedGarchSpec::new().fit(&r, &x).unwrap();
        assert!(fit.converged, "{}", fit.summary());
        let p = fit.params();
        let t = &m.params;
        for (name, est, truth) in [
            ("beta", p.beta, t.beta),
            ("gamma", p.gamma, t.gamma),
            ("phi", p.phi, t.phi),
            ("tau1", p.tau1, t.tau1),
            ("tau2", p.tau2, t.tau2),
            ("sigma_u", p.sigma_u, t.sigma_u),
        ] {
            let se = fit.estimate(name).unwrap().std_error.expect(name);
            assert!(
                (est - truth).abs() < 3.5 * se.max(0.01),
                "{name}: {est} vs {truth} (se {se})"
            );
        }
        // omega and xi are weakly identified separately (only the level
        // omega + gamma xi drives the variance equation); check the level
        // tightly and the pieces against their own standard errors
        let level = p.omega + p.gamma * p.xi;
        let true_level = t.omega + t.gamma * t.xi;
        assert!(
            (level - true_level).abs() < 0.1,
            "level {level} vs {true_level}\n{}",
            fit.summary()
        );
        for (name, est, truth) in [("omega", p.omega, t.omega), ("xi", p.xi, t.xi)] {
            let se = fit.estimate(name).unwrap().std_error.expect(name);
            assert!(
                (est - truth).abs() < 3.5 * se.max(0.05),
                "{name}: {est} vs {truth} (se {se})\n{}",
                fit.summary()
            );
        }
        assert!((fit.persistence() - 0.95).abs() < 0.03);
        // the filtered variance is nearly the latent one (the realized
        // measure is informative), far closer than GARCH could be
        let corr = {
            let a = fit.sigma2();
            let n = a.len() as f64;
            let (ma, mb) = (a.iter().sum::<f64>() / n, h.iter().sum::<f64>() / n);
            let cov: f64 = a.iter().zip(&h).map(|(x, y)| (x - ma) * (y - mb)).sum();
            let va: f64 = a.iter().map(|x| (x - ma).powi(2)).sum();
            let vb: f64 = h.iter().map(|y| (y - mb).powi(2)).sum();
            cov / (va * vb).sqrt()
        };
        assert!(corr > 0.97, "latent variance correlation {corr}");
        assert!(fit.summary().contains("Realized GARCH"));
        assert_eq!(fit.n_params, 9);
        assert!(fit.partial_log_likelihood > fit.log_likelihood - 1e4);
    }

    #[test]
    fn analytic_forecast_matches_simulation_and_the_long_run_level() {
        let m = truth();
        let RealizedGarchSeries {
            returns: r,
            measure: x,
            ..
        } = m.simulate(600, 300, 5).unwrap();
        let f = m.filter(&r, &x, &VarianceInit::default()).unwrap();
        let last = x[x.len() - 1];
        let analytic = m.forecast(&f, last, 15, ForecastMethod::Analytic).unwrap();
        let mc = m
            .forecast(
                &f,
                last,
                15,
                ForecastMethod::Simulation {
                    paths: 60_000,
                    seed: 3,
                },
            )
            .unwrap();
        assert!((analytic.variance[0] - f.next_variance).abs() < 1e-18);
        for h in [1usize, 4, 9, 14] {
            assert!(
                (mc.variance[h] / analytic.variance[h] - 1.0).abs() < 0.025,
                "h={}: mc {} vs analytic {}",
                h + 1,
                mc.variance[h],
                analytic.variance[h]
            );
        }
        let boot = m
            .forecast(
                &f,
                last,
                5,
                ForecastMethod::Bootstrap {
                    paths: 20_000,
                    seed: 4,
                },
            )
            .unwrap();
        assert!((boot.variance[4] / analytic.variance[4] - 1.0).abs() < 0.08);
        // far ahead the forecast settles at the stationary mean of h,
        // which exceeds exp(E ln h) by Jensen
        let far = m
            .forecast(&f, last, 1500, ForecastMethod::Analytic)
            .unwrap();
        let geometric = m.params.unconditional_log_variance().unwrap().exp();
        assert!(far.variance[1499] > geometric);
        assert!(
            (far.variance[1499] / far.variance[1400] - 1.0).abs() < 1e-6,
            "converged"
        );
        // fat tails: no analytic moment
        let t_model = RealizedGarchModel::new(RealizedGarchParams {
            distribution: Distribution::StudentT { nu: 5.0 },
            ..m.params.clone()
        })
        .unwrap();
        assert!(!t_model.has_analytic_forecast());
        assert!(t_model
            .forecast(&f, last, 2, ForecastMethod::Analytic)
            .is_err());
        assert!(t_model
            .forecast(&f, last, 1, ForecastMethod::Analytic)
            .is_ok());
        assert!(t_model
            .forecast(
                &f,
                last,
                3,
                ForecastMethod::Simulation {
                    paths: 100,
                    seed: 1
                }
            )
            .is_ok());
        // the quadratic moment formula against a direct Monte Carlo
        let (a, t1, t2, s) = (0.3, -0.07, 0.07, 0.38);
        let formula = quadratic_normal_log_moment(a, t1, t2, s).unwrap();
        let mut rng = path_rng(9, 0);
        let n = 150_000;
        let mut acc = 0.0;
        for _ in 0..n {
            let z: f64 = rng.sample(rand_distr::StandardNormal);
            let u: f64 = rng.sample::<f64, _>(rand_distr::StandardNormal) * s;
            acc += (a * (t1 * z + t2 * (z * z - 1.0) + u)).exp();
        }
        assert!(((acc / n as f64).ln() - formula).abs() < 0.01);
        assert!(quadratic_normal_log_moment(10.0, 0.0, 0.07, 0.1).is_err());
    }

    #[test]
    fn validation_and_fit_guards() {
        let m = truth();
        assert!(
            m.filter(&[0.01, 0.02], &[1e-4], &VarianceInit::default())
                .is_err(),
            "length mismatch"
        );
        assert!(
            m.filter(&[0.01, 0.02], &[1e-4, 0.0], &VarianceInit::default())
                .is_err(),
            "non-positive measure"
        );
        assert!(m.filter(&[], &[], &VarianceInit::default()).is_err());
        assert!(RealizedGarchModel::new(RealizedGarchParams {
            sigma_u: 0.0,
            ..m.params.clone()
        })
        .is_err());
        assert!(RealizedGarchModel::new(RealizedGarchParams {
            beta: f64::NAN,
            ..m.params.clone()
        })
        .is_err());
        let RealizedGarchSeries {
            returns: r,
            measure: x,
            ..
        } = m.simulate(20, 10, 1).unwrap();
        assert!(RealizedGarchSpec::new().fit(&r, &x).is_err(), "too short");
        assert_eq!(RealizedGarchSpec::new().n_params(), 9);
        assert_eq!(
            RealizedGarchSpec::new()
                .with_mean(MeanSpec::Zero)
                .with_distribution(DistributionFamily::StudentT)
                .n_params(),
            9
        );
        let f = m.filter(&r, &x, &VarianceInit::default()).unwrap();
        assert!(m.forecast(&f, x[19], 0, ForecastMethod::Analytic).is_err());
        assert!(m.simulate_forward(&f, -1.0, 2, 10, 1, false).is_err());
        assert!(m.simulate(0, 0, 1).is_err());
    }

    use crate::core::montecarlo::path_rng;
    use rand::Rng;
}
