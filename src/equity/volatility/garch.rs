//! The GARCH family: the variance recursions, their stationarity
//! algebra, path simulation, and analytic / simulated variance
//! forecasts. Estimation lives in [`fit`](super::fit).
//!
//! Three functional forms share one engine, all of general order:
//!
//! - **GARCH(p, q)** (Bollerslev 1986): `sigma2_t = omega + sum_i
//!   alpha_i eps2_{t-i} + sum_j beta_j sigma2_{t-j}`;
//! - **GJR-GARCH(p, o, q)** (Glosten, Jagannathan & Runkle 1993): adds
//!   `sum_k gamma_k eps2_{t-k} 1(eps_{t-k} < 0)` — the leverage effect,
//!   negative shocks raising variance more than positive ones;
//! - **EGARCH(p, o, q)** (Nelson 1991): `ln sigma2_t = omega + sum_i
//!   alpha_i (|z_{t-i}| - E|z|) + sum_k gamma_k z_{t-k} + sum_j beta_j
//!   ln sigma2_{t-j}` on standardized shocks `z = eps / sigma`, positive
//!   by construction with no parameter constraints.
//!
//! Order convention: `p` lags of the squared (or absolute) shock, `o`
//! asymmetric lags, `q` lags of the variance — as in the Python `arch`
//! package, so GARCH(1,1) has one of each. Pre-sample values follow the
//! same package: squared shocks and variances before the first
//! observation are set to the initial variance (half of it for the
//! asymmetric term), standardized-shock terms to zero.

use rand::Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::core::errors::RustyQLibError;
use crate::core::montecarlo::path_rng;
use crate::core::utils::norm_cdf;

use super::distribution::{Distribution, LogDensity};
use super::forecast::{ForecastMethod, ForwardPaths, VarianceForecast};

/// The functional form and lag orders of a conditional-variance
/// recursion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VarianceSpec {
    /// Symmetric GARCH with `p` ARCH lags and `q` GARCH lags.
    Garch { p: usize, q: usize },
    /// GJR-GARCH with `p` symmetric, `o` asymmetric and `q` variance
    /// lags (`o <= p`).
    Gjr { p: usize, o: usize, q: usize },
    /// EGARCH with `p` magnitude, `o` sign and `q` log-variance lags.
    Egarch { p: usize, o: usize, q: usize },
}

impl VarianceSpec {
    /// GARCH(p, q).
    pub fn garch(p: usize, q: usize) -> Self {
        VarianceSpec::Garch { p, q }
    }

    /// ARCH(p) — GARCH(p, 0).
    pub fn arch(p: usize) -> Self {
        VarianceSpec::Garch { p, q: 0 }
    }

    /// GJR-GARCH(1, 1, 1).
    pub fn gjr() -> Self {
        VarianceSpec::Gjr { p: 1, o: 1, q: 1 }
    }

    /// EGARCH(1, 1, 1).
    pub fn egarch() -> Self {
        VarianceSpec::Egarch { p: 1, o: 1, q: 1 }
    }

    /// `(p, o, q)`: symmetric, asymmetric and variance lag counts.
    pub fn orders(&self) -> (usize, usize, usize) {
        match *self {
            VarianceSpec::Garch { p, q } => (p, 0, q),
            VarianceSpec::Gjr { p, o, q } | VarianceSpec::Egarch { p, o, q } => (p, o, q),
        }
    }

    /// True for the log-variance (EGARCH) recursion.
    pub fn is_log(&self) -> bool {
        matches!(self, VarianceSpec::Egarch { .. })
    }

    /// The longest lag the recursion looks back, at least one.
    pub fn max_lag(&self) -> usize {
        let (p, o, q) = self.orders();
        p.max(o).max(q).max(1)
    }

    /// Number of variance parameters: `omega` plus one per lag.
    pub fn n_variance_params(&self) -> usize {
        let (p, o, q) = self.orders();
        1 + p + o + q
    }

    /// Reject an order combination with no shock term, or an asymmetric
    /// order exceeding the symmetric one in a GJR model.
    pub fn validate(&self) -> Result<(), RustyQLibError> {
        let (p, o, q) = self.orders();
        if p == 0 {
            return Err(RustyQLibError::invalid_input(
                "variance_spec",
                "need at least one shock lag (p >= 1)",
            ));
        }
        if let VarianceSpec::Gjr { .. } = self {
            if o > p {
                return Err(RustyQLibError::invalid_input(
                    "variance_spec",
                    format!("GJR asymmetric order o = {o} must not exceed p = {p}"),
                ));
            }
        }
        if p + o + q > 64 {
            return Err(RustyQLibError::invalid_input(
                "variance_spec",
                "lag orders are unreasonably large",
            ));
        }
        Ok(())
    }

    /// Display name, e.g. `GARCH(1,1)`, `GJR-GARCH(1,1,1)`,
    /// `EGARCH(1,1,1)`, `ARCH(2)`.
    pub fn name(&self) -> String {
        match *self {
            VarianceSpec::Garch { p, q: 0 } => format!("ARCH({p})"),
            VarianceSpec::Garch { p, q } => format!("GARCH({p},{q})"),
            VarianceSpec::Gjr { p, o, q } => format!("GJR-GARCH({p},{o},{q})"),
            VarianceSpec::Egarch { p, o, q } => format!("EGARCH({p},{o},{q})"),
        }
    }
}

/// How the recursion is started: the variance assigned to the
/// pre-sample lags.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum VarianceInit {
    /// The mean squared residual over the whole sample.
    SampleVariance,
    /// Exponentially weighted mean of the first `horizon` squared
    /// residuals with weights `decay^i` (the `arch` package default
    /// with `decay = 0.94`, `horizon = 75`): the start of the sample is
    /// the best proxy for what preceded it.
    Backcast { decay: f64, horizon: usize },
    /// The model-implied unconditional variance (needs a stationary
    /// model with a finite one).
    Unconditional,
    /// A user-supplied variance.
    Fixed(f64),
}

impl Default for VarianceInit {
    fn default() -> Self {
        VarianceInit::Backcast {
            decay: 0.94,
            horizon: 75,
        }
    }
}

impl VarianceInit {
    /// The same rule expressed for a series multiplied by `sqrt(factor)`:
    /// only a fixed variance changes, by `factor`.
    pub(crate) fn scaled(&self, factor: f64) -> Self {
        match *self {
            VarianceInit::Fixed(v) => VarianceInit::Fixed(v * factor),
            other => other,
        }
    }

    /// The initial variance for a residual series, given the model's
    /// unconditional variance when it has one.
    pub fn resolve(
        &self,
        residuals: &[f64],
        unconditional: Option<f64>,
    ) -> Result<f64, RustyQLibError> {
        if residuals.is_empty() {
            return Err(RustyQLibError::invalid_input(
                "returns",
                "the sample is empty".to_string(),
            ));
        }
        let value = match *self {
            VarianceInit::SampleVariance => {
                residuals.iter().map(|e| e * e).sum::<f64>() / residuals.len() as f64
            }
            VarianceInit::Backcast { decay, horizon } => {
                if !(decay > 0.0 && decay <= 1.0) || horizon == 0 {
                    return Err(RustyQLibError::invalid_input(
                        "variance_init",
                        format!("backcast needs decay in (0, 1] and horizon >= 1, got {decay}, {horizon}"),
                    ));
                }
                let tau = horizon.min(residuals.len());
                let mut weight_sum = 0.0;
                let mut acc = 0.0;
                let mut w = 1.0;
                for e in &residuals[..tau] {
                    acc += w * e * e;
                    weight_sum += w;
                    w *= decay;
                }
                acc / weight_sum
            }
            VarianceInit::Unconditional => unconditional.ok_or_else(|| {
                RustyQLibError::invalid_input(
                    "variance_init",
                    "the model has no finite unconditional variance to start from",
                )
            })?,
            VarianceInit::Fixed(v) => v,
        };
        if !(value.is_finite() && value > 0.0) {
            return Err(RustyQLibError::invalid_input(
                "variance_init",
                format!("initial variance must be finite and positive, got {value}"),
            ));
        }
        Ok(value)
    }
}

/// The parameters of a [`GarchModel`]: the constant mean, the variance
/// recursion coefficients and the innovation law.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GarchParams {
    /// Constant conditional mean of the returns.
    pub mu: f64,
    /// Variance intercept (`ln`-variance intercept for EGARCH).
    pub omega: f64,
    /// Coefficients on the lagged squared shocks (EGARCH: on
    /// `|z| - E|z|`), one per `p`.
    pub alpha: Vec<f64>,
    /// Asymmetry coefficients, one per `o` (empty for symmetric GARCH).
    pub gamma: Vec<f64>,
    /// Coefficients on the lagged (log-)variances, one per `q`.
    pub beta: Vec<f64>,
    /// The standardized innovation law.
    pub distribution: Distribution,
}

impl GarchParams {
    /// Reject coefficient vectors that do not match the spec's orders,
    /// non-finite values, a negative-variance configuration (GARCH / GJR
    /// need `omega >= 0`, `alpha_i >= 0`, `beta_j >= 0`,
    /// `alpha_k + gamma_k >= 0`) or an invalid innovation shape.
    pub fn validate(&self, spec: &VarianceSpec) -> Result<(), RustyQLibError> {
        let (p, o, q) = spec.orders();
        if self.alpha.len() != p || self.gamma.len() != o || self.beta.len() != q {
            return Err(RustyQLibError::invalid_input(
                "garch_params",
                format!(
                    "{} expects {p} alpha, {o} gamma and {q} beta coefficients, got {}, {}, {}",
                    spec.name(),
                    self.alpha.len(),
                    self.gamma.len(),
                    self.beta.len()
                ),
            ));
        }
        let all = std::iter::once(self.mu)
            .chain(std::iter::once(self.omega))
            .chain(self.alpha.iter().copied())
            .chain(self.gamma.iter().copied())
            .chain(self.beta.iter().copied());
        for (i, v) in all.enumerate() {
            if !v.is_finite() {
                return Err(RustyQLibError::invalid_input(
                    "garch_params",
                    format!("parameter {i} is not finite ({v})"),
                ));
            }
        }
        if !spec.is_log() {
            if self.omega < 0.0 {
                return Err(RustyQLibError::invalid_input(
                    "omega",
                    format!("must be non-negative, got {}", self.omega),
                ));
            }
            if let Some(a) = self.alpha.iter().find(|a| **a < 0.0) {
                return Err(RustyQLibError::invalid_input(
                    "alpha",
                    format!("must be non-negative, got {a}"),
                ));
            }
            if let Some(b) = self.beta.iter().find(|b| **b < 0.0) {
                return Err(RustyQLibError::invalid_input(
                    "beta",
                    format!("must be non-negative, got {b}"),
                ));
            }
            for (k, g) in self.gamma.iter().enumerate() {
                if self.alpha[k] + g < 0.0 {
                    return Err(RustyQLibError::invalid_input(
                        "gamma",
                        format!(
                            "alpha[{}] + gamma[{}] = {} must be non-negative",
                            k + 1,
                            k + 1,
                            self.alpha[k] + g
                        ),
                    ));
                }
            }
        }
        self.distribution.validate()
    }

    /// The persistence of variance shocks: `sum alpha + sum gamma / 2 +
    /// sum beta` for GARCH / GJR (symmetric innovations), `sum beta`
    /// for EGARCH. Below one means covariance stationary.
    pub fn persistence(&self, spec: &VarianceSpec) -> f64 {
        let beta: f64 = self.beta.iter().sum();
        if spec.is_log() {
            beta
        } else {
            self.alpha.iter().sum::<f64>() + 0.5 * self.gamma.iter().sum::<f64>() + beta
        }
    }

    /// The unconditional variance `E[sigma2_t]`, when finite: `omega /
    /// (1 - persistence)` for GARCH / GJR; for EGARCH(1,1,1) with normal
    /// innovations the exact infinite product
    /// `exp(omega / (1 - beta)) prod_k E[exp(beta^k g(z))]`; `None` for a
    /// non-stationary model or an EGARCH whose moment has no closed
    /// form (higher orders, or fat-tailed innovations under which the
    /// exponential moment is infinite).
    pub fn unconditional_variance(&self, spec: &VarianceSpec) -> Option<f64> {
        let rho = self.persistence(spec);
        if !(rho < 1.0) {
            return None;
        }
        if !spec.is_log() {
            return Some(self.omega / (1.0 - rho));
        }
        let (p, o, q) = spec.orders();
        if (p, o, q) != (1, 1, 1) || self.distribution != Distribution::Normal {
            return None;
        }
        let beta = self.beta[0];
        if beta <= -1.0 {
            return None;
        }
        let abs_moment = self.distribution.abs_moment();
        let mut ln_product = 0.0;
        let mut c = 1.0;
        for _ in 0..100_000 {
            let term = egarch_log_moment(c, self.alpha[0], self.gamma[0], abs_moment);
            ln_product += term;
            c *= beta;
            if term.abs() < 1e-17 {
                break;
            }
        }
        Some((self.omega / (1.0 - beta) + ln_product).exp())
    }

    /// Half-life of a variance shock in periods, `ln(1/2) / ln(rho)`;
    /// `None` when the model is not stationary.
    pub fn half_life(&self, spec: &VarianceSpec) -> Option<f64> {
        let rho = self.persistence(spec);
        if rho > 0.0 && rho < 1.0 {
            Some(0.5_f64.ln() / rho.ln())
        } else {
            None
        }
    }

    /// Parameter names in the order of [`to_vec`](Self::to_vec):
    /// `mu, omega, alpha[1..], gamma[1..], beta[1..], nu`.
    pub fn names(&self) -> Vec<String> {
        let mut names = vec!["mu".to_string(), "omega".to_string()];
        names.extend((1..=self.alpha.len()).map(|i| format!("alpha[{i}]")));
        names.extend((1..=self.gamma.len()).map(|i| format!("gamma[{i}]")));
        names.extend((1..=self.beta.len()).map(|i| format!("beta[{i}]")));
        if self.distribution.shape().is_some() {
            names.push("nu".to_string());
        }
        names
    }

    /// All parameters as one vector, in the order of
    /// [`names`](Self::names).
    pub fn to_vec(&self) -> Vec<f64> {
        let mut v = vec![self.mu, self.omega];
        v.extend_from_slice(&self.alpha);
        v.extend_from_slice(&self.gamma);
        v.extend_from_slice(&self.beta);
        if let Some(nu) = self.distribution.shape() {
            v.push(nu);
        }
        v
    }
}

/// `ln E[exp(c g(z))]` for a standard normal `z` and the EGARCH news
/// impact `g(z) = alpha (|z| - E|z|) + gamma z`:
/// `E[exp(a|z| + b z)] = e^{(a+b)^2/2} Phi(a+b) + e^{(a-b)^2/2} Phi(a-b)`.
pub(crate) fn egarch_log_moment(c: f64, alpha: f64, gamma: f64, abs_moment: f64) -> f64 {
    let a = c * alpha;
    let b = c * gamma;
    let t1 = 0.5 * (a + b) * (a + b) + norm_cdf(a + b).ln();
    let t2 = 0.5 * (a - b) * (a - b) + norm_cdf(a - b).ln();
    let m = t1.max(t2);
    m + ((t1 - m).exp() + (t2 - m).exp()).ln() - a * abs_moment
}

/// The output of running a model over a return series: conditional
/// variances, residuals, the one-step-ahead variance and the
/// log-likelihood.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Filtered {
    /// Conditional variance `sigma2_t` for each observation.
    pub sigma2: Vec<f64>,
    /// Mean-adjusted returns `eps_t = r_t - mu`.
    pub residuals: Vec<f64>,
    /// Standardized residuals `z_t = eps_t / sigma_t`.
    pub std_residuals: Vec<f64>,
    /// The variance the recursion assigns to the period after the last
    /// observation.
    pub next_variance: f64,
    /// Log-likelihood of the series under the model.
    pub log_likelihood: f64,
    /// The pre-sample variance the recursion started from.
    pub init_variance: f64,
}

/// A simulated return series with its conditional variances.
#[derive(Debug, Clone, PartialEq)]
pub struct SimulatedSeries {
    pub returns: Vec<f64>,
    pub sigma2: Vec<f64>,
}

/// A complete conditional-variance model: a [`VarianceSpec`] with
/// [`GarchParams`]. Filters return series, simulates paths and
/// forecasts variance; obtained from data through
/// [`GarchSpec::fit`](super::fit::GarchSpec::fit).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GarchModel {
    pub spec: VarianceSpec,
    pub params: GarchParams,
}

/// Floor for a variance the recursion drives to zero (ill-posed
/// parameters); keeps the log-likelihood finite and hugely negative
/// rather than NaN.
const VARIANCE_FLOOR: f64 = 1e-300;
/// Caps on the EGARCH log-variance so `exp` neither overflows nor
/// underflows to zero.
const LN_VARIANCE_CAP: f64 = 700.0;

impl GarchModel {
    /// A validated model.
    pub fn new(spec: VarianceSpec, params: GarchParams) -> Result<Self, RustyQLibError> {
        spec.validate()?;
        params.validate(&spec)?;
        Ok(Self { spec, params })
    }

    /// The shock persistence (see [`GarchParams::persistence`]).
    pub fn persistence(&self) -> f64 {
        self.params.persistence(&self.spec)
    }

    /// The unconditional variance when finite (see
    /// [`GarchParams::unconditional_variance`]).
    pub fn unconditional_variance(&self) -> Option<f64> {
        self.params.unconditional_variance(&self.spec)
    }

    /// Shock half-life in periods (see [`GarchParams::half_life`]).
    pub fn half_life(&self) -> Option<f64> {
        self.params.half_life(&self.spec)
    }

    /// Run the recursion over `returns`, starting from `init`. Errors on
    /// an empty or non-finite series or an initial variance that cannot
    /// be formed.
    pub fn filter(&self, returns: &[f64], init: &VarianceInit) -> Result<Filtered, RustyQLibError> {
        validate_series("returns", returns)?;
        let residuals: Vec<f64> = returns.iter().map(|r| r - self.params.mu).collect();
        let init_variance = init.resolve(&residuals, self.unconditional_variance())?;
        let (sigma2, next_variance) =
            filter_raw(&self.spec, &self.params, &residuals, init_variance);
        let std_residuals: Vec<f64> = residuals
            .iter()
            .zip(&sigma2)
            .map(|(e, v)| e / v.sqrt())
            .collect();
        let log_likelihood =
            log_likelihood_from(&self.params.distribution, &std_residuals, &sigma2);
        Ok(Filtered {
            sigma2,
            residuals,
            std_residuals,
            next_variance,
            log_likelihood,
            init_variance,
        })
    }

    /// The log-likelihood of `returns` under the model.
    pub fn log_likelihood(
        &self,
        returns: &[f64],
        init: &VarianceInit,
    ) -> Result<f64, RustyQLibError> {
        Ok(self.filter(returns, init)?.log_likelihood)
    }

    /// Simulate `n` returns after discarding `burn_in` draws, started at
    /// the unconditional variance (or the intercept-implied level when
    /// the model is not stationary). Deterministic per `seed`.
    pub fn simulate(
        &self,
        n: usize,
        burn_in: usize,
        seed: u64,
    ) -> Result<SimulatedSeries, RustyQLibError> {
        if n == 0 {
            return Err(RustyQLibError::invalid_input(
                "n",
                "need at least one period",
            ));
        }
        let start = self.unconditional_variance().unwrap_or_else(|| {
            if self.spec.is_log() {
                let beta: f64 = self.params.beta.iter().sum();
                (self.params.omega / (1.0 - beta.min(0.999))).exp()
            } else {
                self.params.omega / (1.0 - self.persistence().min(0.999)).max(1e-3)
            }
        });
        let mut state = LagState::presample(&self.spec, start);
        let mut rng = path_rng(seed, 0);
        let abs_moment = self.params.distribution.abs_moment();
        let mut returns = Vec::with_capacity(n);
        let mut sigma2 = Vec::with_capacity(n);
        for t in 0..burn_in + n {
            let v = state.next_variance(&self.spec, &self.params);
            let z = self.params.distribution.sample(&mut rng);
            let eps = v.sqrt() * z;
            state.push(v, eps, abs_moment);
            if t >= burn_in {
                returns.push(self.params.mu + eps);
                sigma2.push(v);
            }
        }
        Ok(SimulatedSeries { returns, sigma2 })
    }

    /// Simulate `paths` continuations of `horizon` periods beyond a
    /// filtered sample, each path on its own RNG stream (bit-reproducible
    /// per `seed` under any thread scheduling). With `bootstrap`, shocks
    /// are resampled from the standardized residuals instead of drawn
    /// from the fitted distribution.
    pub fn simulate_forward(
        &self,
        filtered: &Filtered,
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
        let pool = &filtered.std_residuals;
        if bootstrap && pool.is_empty() {
            return Err(RustyQLibError::invalid_input(
                "filtered",
                "bootstrap needs a non-empty residual sample",
            ));
        }
        let state0 = LagState::from_filtered(&self.spec, &self.params, filtered);
        let abs_moment = self.params.distribution.abs_moment();
        let sims: Vec<(Vec<f64>, Vec<f64>)> = (0..paths)
            .into_par_iter()
            .map(|i| {
                let mut rng = path_rng(seed, i as u64);
                let mut state = state0.clone();
                let mut rets = Vec::with_capacity(horizon);
                let mut vars = Vec::with_capacity(horizon);
                for _ in 0..horizon {
                    let v = state.next_variance(&self.spec, &self.params);
                    let z = if bootstrap {
                        pool[rng.gen_range(0..pool.len())]
                    } else {
                        self.params.distribution.sample(&mut rng)
                    };
                    let eps = v.sqrt() * z;
                    state.push(v, eps, abs_moment);
                    rets.push(self.params.mu + eps);
                    vars.push(v);
                }
                (rets, vars)
            })
            .collect();
        let (returns, sigma2): (Vec<Vec<f64>>, Vec<Vec<f64>>) = sims.into_iter().unzip();
        Ok(ForwardPaths { returns, sigma2 })
    }

    /// Variance forecasts `E_T[sigma2_{T+h}]`, `h = 1..=horizon`, after
    /// a filtered sample.
    ///
    /// [`ForecastMethod::Analytic`] is exact for GARCH / GJR of any order
    /// (the recursion on expected squared shocks, with `E[eps2 1(eps <
    /// 0)] = sigma2 / 2` for the symmetric innovation laws) and for
    /// EGARCH(1,1,1) with normal innovations (the lognormal product
    /// formula); it errors for other EGARCH configurations, where the
    /// exponential moment is infinite under fat tails or has no closed
    /// form — use simulation or the bootstrap there. The one-step
    /// forecast is always exact.
    pub fn forecast(
        &self,
        filtered: &Filtered,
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
                .simulate_forward(filtered, horizon, paths, seed, false)?
                .mean_variance(),
            ForecastMethod::Bootstrap { paths, seed } => self
                .simulate_forward(filtered, horizon, paths, seed, true)?
                .mean_variance(),
        };
        Ok(VarianceForecast {
            variance,
            mean: self.params.mu,
            method,
        })
    }

    /// True when [`ForecastMethod::Analytic`] is available for this
    /// model at horizons beyond one.
    pub fn has_analytic_forecast(&self) -> bool {
        !self.spec.is_log()
            || (self.spec.orders() == (1, 1, 1) && self.params.distribution == Distribution::Normal)
    }

    fn analytic_forecast(
        &self,
        filtered: &Filtered,
        horizon: usize,
    ) -> Result<Vec<f64>, RustyQLibError> {
        let mut out = Vec::with_capacity(horizon);
        if !self.spec.is_log() {
            let mut state = LagState::from_filtered(&self.spec, &self.params, filtered);
            for _ in 0..horizon {
                let v = state.next_variance(&self.spec, &self.params);
                state.push_expected(v);
                out.push(v);
            }
            return Ok(out);
        }
        // EGARCH: h = 1 is exact for any order and law
        out.push(filtered.next_variance);
        if horizon == 1 {
            return Ok(out);
        }
        if !self.has_analytic_forecast() {
            return Err(RustyQLibError::UnsupportedEngine(format!(
                "analytic multi-step forecasts exist for EGARCH(1,1,1) with normal innovations only, \
                 not {} with {} — use ForecastMethod::Simulation or Bootstrap",
                self.spec.name(),
                self.params.distribution.describe()
            )));
        }
        let (omega, alpha, gamma, beta) = (
            self.params.omega,
            self.params.alpha[0],
            self.params.gamma[0],
            self.params.beta[0],
        );
        let abs_moment = self.params.distribution.abs_moment();
        let ln_s1 = filtered.next_variance.ln();
        // ln E[sigma2_{T+h}] = omega sum_{j<h-1} beta^j + beta^{h-1} ln sigma2_{T+1}
        //                     + sum_{j<h-1} ln M(beta^j)
        let mut geometric = 0.0; // sum_{j<h-1} beta^j
        let mut beta_pow = 1.0; // beta^{h-1}
        let mut ln_moments = 0.0;
        for _ in 2..=horizon {
            geometric += beta_pow;
            ln_moments += egarch_log_moment(beta_pow, alpha, gamma, abs_moment);
            beta_pow *= beta;
            out.push((omega * geometric + beta_pow * ln_s1 + ln_moments).exp());
        }
        Ok(out)
    }
}

/// Reject an empty series or one carrying a non-finite observation.
pub(crate) fn validate_series(what: &str, series: &[f64]) -> Result<(), RustyQLibError> {
    if series.is_empty() {
        return Err(RustyQLibError::invalid_input(
            what,
            "the sample is empty".to_string(),
        ));
    }
    if let Some((i, bad)) = series.iter().enumerate().find(|(_, x)| !x.is_finite()) {
        return Err(RustyQLibError::invalid_input(
            what,
            format!("sample[{i}] is not finite ({bad})"),
        ));
    }
    Ok(())
}

/// Sum of the per-observation log-likelihoods `ln f(z_t) - ln(sigma_t)`.
pub(crate) fn log_likelihood_from(
    dist: &Distribution,
    std_residuals: &[f64],
    sigma2: &[f64],
) -> f64 {
    let kernel = LogDensity::new(dist);
    std_residuals
        .iter()
        .zip(sigma2)
        .map(|(z, v)| kernel.eval(*z) - 0.5 * v.ln())
        .sum()
}

/// Per-observation log-likelihood contributions.
pub(crate) fn log_likelihood_terms(
    dist: &Distribution,
    std_residuals: &[f64],
    sigma2: &[f64],
) -> Vec<f64> {
    let kernel = LogDensity::new(dist);
    std_residuals
        .iter()
        .zip(sigma2)
        .map(|(z, v)| kernel.eval(*z) - 0.5 * v.ln())
        .collect()
}

/// The variance recursion over mean-adjusted residuals: returns the
/// conditional variances and the one-step-ahead variance after the
/// sample. No validation (the estimation hot loop).
pub(crate) fn filter_raw(
    spec: &VarianceSpec,
    params: &GarchParams,
    eps: &[f64],
    init_variance: f64,
) -> (Vec<f64>, f64) {
    let n = eps.len();
    let mut sigma2: Vec<f64> = Vec::with_capacity(n);
    let mut next = 0.0;
    if !spec.is_log() {
        for t in 0..=n {
            let mut v = params.omega;
            for (i, a) in params.alpha.iter().enumerate() {
                v += a * if t > i {
                    eps[t - 1 - i] * eps[t - 1 - i]
                } else {
                    init_variance
                };
            }
            for (k, g) in params.gamma.iter().enumerate() {
                v += g * if t > k {
                    let e = eps[t - 1 - k];
                    if e < 0.0 {
                        e * e
                    } else {
                        0.0
                    }
                } else {
                    0.5 * init_variance
                };
            }
            for (j, b) in params.beta.iter().enumerate() {
                v += b * if t > j {
                    sigma2[t - 1 - j]
                } else {
                    init_variance
                };
            }
            if !(v > VARIANCE_FLOOR) {
                v = VARIANCE_FLOOR;
            }
            if t < n {
                sigma2.push(v);
            } else {
                next = v;
            }
        }
    } else {
        let abs_moment = params.distribution.abs_moment();
        let ln_init = init_variance.ln();
        let mut ln_sigma2: Vec<f64> = Vec::with_capacity(n);
        let mut z: Vec<f64> = Vec::with_capacity(n);
        for t in 0..=n {
            let mut lv = params.omega;
            for (i, a) in params.alpha.iter().enumerate() {
                if t > i {
                    lv += a * (z[t - 1 - i].abs() - abs_moment);
                }
            }
            for (k, g) in params.gamma.iter().enumerate() {
                if t > k {
                    lv += g * z[t - 1 - k];
                }
            }
            for (j, b) in params.beta.iter().enumerate() {
                lv += b * if t > j { ln_sigma2[t - 1 - j] } else { ln_init };
            }
            if !lv.is_finite() {
                lv = LN_VARIANCE_CAP;
            }
            let lv = lv.clamp(-LN_VARIANCE_CAP, LN_VARIANCE_CAP);
            let v = lv.exp();
            if t < n {
                ln_sigma2.push(lv);
                z.push(eps[t] / v.sqrt());
                sigma2.push(v);
            } else {
                next = v;
            }
        }
    }
    (sigma2, next)
}

/// The lag window a forward recursion needs, oldest first: squared
/// shocks, negative-shock squares, variances, and for EGARCH the
/// centered absolute and signed standardized shocks.
#[derive(Debug, Clone)]
pub(crate) struct LagState {
    eps2: Vec<f64>,
    neg_eps2: Vec<f64>,
    sigma2: Vec<f64>,
    abs_dev: Vec<f64>,
    z: Vec<f64>,
}

impl LagState {
    /// Pre-sample state: every lag at the initial variance (the EGARCH
    /// shock terms at their zero mean).
    fn presample(spec: &VarianceSpec, init_variance: f64) -> Self {
        let m = spec.max_lag();
        Self {
            eps2: vec![init_variance; m],
            neg_eps2: vec![0.5 * init_variance; m],
            sigma2: vec![init_variance; m],
            abs_dev: vec![0.0; m],
            z: vec![0.0; m],
        }
    }

    /// The state at the end of a filtered sample, padded with the
    /// pre-sample conventions when the sample is shorter than the window.
    fn from_filtered(spec: &VarianceSpec, params: &GarchParams, filtered: &Filtered) -> Self {
        let mut state = Self::presample(spec, filtered.init_variance);
        let abs_moment = params.distribution.abs_moment();
        let m = spec.max_lag();
        let n = filtered.residuals.len();
        let start = n.saturating_sub(m);
        for t in start..n {
            state.push(filtered.sigma2[t], filtered.residuals[t], abs_moment);
        }
        state
    }

    /// Advance by one observed period.
    fn push(&mut self, sigma2: f64, eps: f64, abs_moment: f64) {
        let z = eps / sigma2.sqrt();
        rotate(&mut self.eps2, eps * eps);
        rotate(&mut self.neg_eps2, if eps < 0.0 { eps * eps } else { 0.0 });
        rotate(&mut self.sigma2, sigma2);
        rotate(&mut self.abs_dev, z.abs() - abs_moment);
        rotate(&mut self.z, z);
    }

    /// Advance by one period in expectation (GARCH / GJR analytic
    /// forecasts): `E[eps2] = sigma2`, `E[eps2 1(eps < 0)] = sigma2 / 2`.
    fn push_expected(&mut self, sigma2: f64) {
        rotate(&mut self.eps2, sigma2);
        rotate(&mut self.neg_eps2, 0.5 * sigma2);
        rotate(&mut self.sigma2, sigma2);
        rotate(&mut self.abs_dev, 0.0);
        rotate(&mut self.z, 0.0);
    }

    /// The variance the recursion assigns to the next period.
    fn next_variance(&self, spec: &VarianceSpec, params: &GarchParams) -> f64 {
        let m = self.sigma2.len();
        if !spec.is_log() {
            let mut v = params.omega;
            for (i, a) in params.alpha.iter().enumerate() {
                v += a * self.eps2[m - 1 - i];
            }
            for (k, g) in params.gamma.iter().enumerate() {
                v += g * self.neg_eps2[m - 1 - k];
            }
            for (j, b) in params.beta.iter().enumerate() {
                v += b * self.sigma2[m - 1 - j];
            }
            v.max(VARIANCE_FLOOR)
        } else {
            let mut lv = params.omega;
            for (i, a) in params.alpha.iter().enumerate() {
                lv += a * self.abs_dev[m - 1 - i];
            }
            for (k, g) in params.gamma.iter().enumerate() {
                lv += g * self.z[m - 1 - k];
            }
            for (j, b) in params.beta.iter().enumerate() {
                lv += b * self.sigma2[m - 1 - j].ln();
            }
            lv.clamp(-LN_VARIANCE_CAP, LN_VARIANCE_CAP).exp()
        }
    }
}

/// Drop the oldest entry and append `value`.
fn rotate(window: &mut [f64], value: f64) {
    window.rotate_left(1);
    if let Some(last) = window.last_mut() {
        *last = value;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn garch11(omega: f64, alpha: f64, beta: f64) -> GarchModel {
        GarchModel::new(
            VarianceSpec::garch(1, 1),
            GarchParams {
                mu: 0.0,
                omega,
                alpha: vec![alpha],
                gamma: vec![],
                beta: vec![beta],
                distribution: Distribution::Normal,
            },
        )
        .unwrap()
    }

    #[test]
    fn garch_recursion_matches_a_hand_computation() {
        let model = garch11(1e-6, 0.1, 0.8);
        let returns = [0.01, -0.02, 0.015];
        let init = VarianceInit::Fixed(1e-4);
        let f = model.filter(&returns, &init).unwrap();
        let s0 = 1e-6 + 0.1 * 1e-4 + 0.8 * 1e-4;
        let s1 = 1e-6 + 0.1 * 0.01 * 0.01 + 0.8 * s0;
        let s2 = 1e-6 + 0.1 * 0.02 * 0.02 + 0.8 * s1;
        let next = 1e-6 + 0.1 * 0.015 * 0.015 + 0.8 * s2;
        assert!((f.sigma2[0] - s0).abs() < 1e-18);
        assert!((f.sigma2[1] - s1).abs() < 1e-18);
        assert!((f.sigma2[2] - s2).abs() < 1e-18);
        assert!((f.next_variance - next).abs() < 1e-18);
        let ll: f64 = returns
            .iter()
            .zip(&f.sigma2)
            .map(|(r, v)| -0.5 * ((2.0 * std::f64::consts::PI).ln() + v.ln() + r * r / v))
            .sum();
        assert!((f.log_likelihood - ll).abs() < 1e-12);
        // persistence algebra
        assert!((model.persistence() - 0.9).abs() < 1e-15);
        assert!((model.unconditional_variance().unwrap() - 1e-5).abs() < 1e-18);
        assert!((model.half_life().unwrap() - 0.5_f64.ln() / 0.9_f64.ln()).abs() < 1e-12);
        assert_eq!(model.spec.name(), "GARCH(1,1)");
        assert_eq!(VarianceSpec::arch(2).name(), "ARCH(2)");
        assert_eq!(VarianceSpec::gjr().name(), "GJR-GARCH(1,1,1)");
    }

    #[test]
    fn gjr_and_egarch_recursions_match_hand_computations() {
        let gjr = GarchModel::new(
            VarianceSpec::gjr(),
            GarchParams {
                mu: 0.001,
                omega: 2e-6,
                alpha: vec![0.05],
                gamma: vec![0.1],
                beta: vec![0.85],
                distribution: Distribution::StudentT { nu: 5.0 },
            },
        )
        .unwrap();
        let returns = [0.011, -0.019, 0.016];
        let f = gjr.filter(&returns, &VarianceInit::Fixed(1e-4)).unwrap();
        let e: Vec<f64> = returns.iter().map(|r| r - 0.001).collect();
        let s0 = 2e-6 + 0.05 * 1e-4 + 0.1 * 0.5e-4 + 0.85 * 1e-4;
        let s1 = 2e-6 + 0.05 * e[0] * e[0] + 0.85 * s0; // positive shock: no gamma
        let s2 = 2e-6 + (0.05 + 0.1) * e[1] * e[1] + 0.85 * s1; // negative shock
        assert!((f.sigma2[0] - s0).abs() < 1e-18);
        assert!((f.sigma2[1] - s1).abs() < 1e-18);
        assert!((f.sigma2[2] - s2).abs() < 1e-18);
        assert!((gjr.persistence() - (0.05 + 0.05 + 0.85)).abs() < 1e-15);

        let eg = GarchModel::new(
            VarianceSpec::egarch(),
            GarchParams {
                mu: 0.0,
                omega: -0.2,
                alpha: vec![0.15],
                gamma: vec![-0.05],
                beta: vec![0.97],
                distribution: Distribution::Normal,
            },
        )
        .unwrap();
        let f = eg.filter(&returns, &VarianceInit::Fixed(1e-4)).unwrap();
        let k = (2.0 / std::f64::consts::PI).sqrt();
        let l0 = -0.2 + 0.97 * (1e-4_f64).ln();
        let z0 = returns[0] / l0.exp().sqrt();
        let l1 = -0.2 + 0.15 * (z0.abs() - k) - 0.05 * z0 + 0.97 * l0;
        let z1 = returns[1] / l1.exp().sqrt();
        let l2 = -0.2 + 0.15 * (z1.abs() - k) - 0.05 * z1 + 0.97 * l1;
        assert!((f.sigma2[0].ln() - l0).abs() < 1e-12);
        assert!((f.sigma2[1].ln() - l1).abs() < 1e-12);
        assert!((f.sigma2[2].ln() - l2).abs() < 1e-12);
        assert!((eg.persistence() - 0.97).abs() < 1e-15);
    }

    #[test]
    fn analytic_forecast_converges_to_the_unconditional_variance() {
        let model = garch11(2e-6, 0.08, 0.90);
        let sim = model.simulate(400, 200, 7).unwrap();
        let f = model
            .filter(&sim.returns, &VarianceInit::default())
            .unwrap();
        let fc = model.forecast(&f, 2000, ForecastMethod::Analytic).unwrap();
        assert!((fc.variance[0] - f.next_variance).abs() < 1e-18);
        let uncond = model.unconditional_variance().unwrap();
        assert!(
            (fc.variance[1999] - uncond).abs() < 1e-9,
            "{}",
            fc.variance[1999]
        );
        // the h-step forecast follows the textbook recursion
        let h2 = 2e-6 + 0.98 * fc.variance[0];
        assert!((fc.variance[1] - h2).abs() < 1e-18);
        // simulation and bootstrap agree with the analytic path within MC error
        let sim_fc = model
            .forecast(
                &f,
                5,
                ForecastMethod::Simulation {
                    paths: 20_000,
                    seed: 3,
                },
            )
            .unwrap();
        let boot_fc = model
            .forecast(
                &f,
                5,
                ForecastMethod::Bootstrap {
                    paths: 20_000,
                    seed: 3,
                },
            )
            .unwrap();
        for h in 0..5 {
            assert!(
                (sim_fc.variance[h] / fc.variance[h] - 1.0).abs() < 0.03,
                "h={h}: {} vs {}",
                sim_fc.variance[h],
                fc.variance[h]
            );
            assert!((boot_fc.variance[h] / fc.variance[h] - 1.0).abs() < 0.05);
        }
        assert!(
            (sim_fc.variance[0] / fc.variance[0] - 1.0).abs() < 1e-12,
            "h = 1 is deterministic"
        );
    }

    #[test]
    fn egarch_analytic_forecast_matches_simulation_and_product_formula() {
        let eg = GarchModel::new(
            VarianceSpec::egarch(),
            GarchParams {
                mu: 0.0,
                omega: -0.4,
                alpha: vec![0.2],
                gamma: vec![-0.08],
                beta: vec![0.95],
                distribution: Distribution::Normal,
            },
        )
        .unwrap();
        let sim = eg.simulate(300, 300, 5).unwrap();
        let f = eg.filter(&sim.returns, &VarianceInit::default()).unwrap();
        let analytic = eg.forecast(&f, 20, ForecastMethod::Analytic).unwrap();
        let mc = eg
            .forecast(
                &f,
                20,
                ForecastMethod::Simulation {
                    paths: 60_000,
                    seed: 9,
                },
            )
            .unwrap();
        for h in [0usize, 1, 4, 9, 19] {
            assert!(
                (mc.variance[h] / analytic.variance[h] - 1.0).abs() < 0.02,
                "h={}: mc {} vs analytic {}",
                h + 1,
                mc.variance[h],
                analytic.variance[h]
            );
        }
        // far out, the forecast approaches the exact unconditional variance
        let long = eg.forecast(&f, 3000, ForecastMethod::Analytic).unwrap();
        let uncond = eg.unconditional_variance().unwrap();
        assert!((long.variance[2999] / uncond - 1.0).abs() < 1e-8);
        // and the unconditional variance exceeds exp(E ln sigma2) (Jensen)
        assert!(uncond > (-0.4_f64 / 0.05).exp());
        // fat tails: no analytic moment, simulation still works
        let eg_t = GarchModel::new(
            VarianceSpec::egarch(),
            GarchParams {
                distribution: Distribution::StudentT { nu: 5.0 },
                ..eg.params.clone()
            },
        )
        .unwrap();
        assert!(eg_t.unconditional_variance().is_none());
        assert!(!eg_t.has_analytic_forecast());
        let err = eg_t.forecast(&f, 2, ForecastMethod::Analytic).unwrap_err();
        assert!(matches!(err, RustyQLibError::UnsupportedEngine(_)), "{err}");
        assert!(
            eg_t.forecast(&f, 1, ForecastMethod::Analytic).is_ok(),
            "one step is exact"
        );
        assert!(eg_t
            .forecast(
                &f,
                3,
                ForecastMethod::Simulation {
                    paths: 100,
                    seed: 1
                }
            )
            .is_ok());
    }

    #[test]
    fn simulation_recovers_the_unconditional_variance_and_is_reproducible() {
        let model = garch11(2e-6, 0.08, 0.90);
        let a = model.simulate(50_000, 500, 42).unwrap();
        let b = model.simulate(50_000, 500, 42).unwrap();
        assert_eq!(a.returns, b.returns);
        let var = a.returns.iter().map(|r| r * r).sum::<f64>() / a.returns.len() as f64;
        assert!((var / 1e-4 - 1.0).abs() < 0.1, "sample variance {var}");
        let mean_sigma2 = a.sigma2.iter().sum::<f64>() / a.sigma2.len() as f64;
        assert!((mean_sigma2 / 1e-4 - 1.0).abs() < 0.1);
        // forward paths are deterministic per seed and h = 1 is degenerate
        let f = model
            .filter(&a.returns[..500], &VarianceInit::default())
            .unwrap();
        let p1 = model.simulate_forward(&f, 3, 64, 1, false).unwrap();
        let p2 = model.simulate_forward(&f, 3, 64, 1, false).unwrap();
        assert_eq!(p1.sigma2, p2.sigma2);
        assert!(p1
            .sigma2
            .iter()
            .all(|path| (path[0] - f.next_variance).abs() < 1e-18));
    }

    #[test]
    fn variance_init_conventions() {
        let eps = [0.01, -0.02, 0.03, 0.0];
        let sample = VarianceInit::SampleVariance.resolve(&eps, None).unwrap();
        assert!((sample - (1e-4 + 4e-4 + 9e-4) / 4.0).abs() < 1e-18);
        let back = VarianceInit::Backcast {
            decay: 0.5,
            horizon: 2,
        }
        .resolve(&eps, None)
        .unwrap();
        assert!((back - (1e-4 + 0.5 * 4e-4) / 1.5).abs() < 1e-18);
        assert!((VarianceInit::Fixed(3.0).resolve(&eps, None).unwrap() - 3.0).abs() < 1e-15);
        assert!(VarianceInit::Fixed(0.0).resolve(&eps, None).is_err());
        assert!(VarianceInit::Unconditional.resolve(&eps, None).is_err());
        assert!(
            (VarianceInit::Unconditional
                .resolve(&eps, Some(2.0))
                .unwrap()
                - 2.0)
                .abs()
                < 1e-15
        );
        assert!(VarianceInit::Backcast {
            decay: 0.0,
            horizon: 5
        }
        .resolve(&eps, None)
        .is_err());
        assert!(VarianceInit::SampleVariance.resolve(&[], None).is_err());
        assert!(
            VarianceInit::SampleVariance
                .resolve(&[0.0, 0.0], None)
                .is_err(),
            "zero variance"
        );
    }

    #[test]
    fn invalid_specs_and_params_are_rejected() {
        assert!(VarianceSpec::garch(0, 1).validate().is_err());
        assert!(VarianceSpec::Gjr { p: 1, o: 2, q: 1 }.validate().is_err());
        assert!(VarianceSpec::garch(2, 2).validate().is_ok());
        let bad_len = GarchParams {
            mu: 0.0,
            omega: 1e-6,
            alpha: vec![0.1, 0.1],
            gamma: vec![],
            beta: vec![0.8],
            distribution: Distribution::Normal,
        };
        assert!(GarchModel::new(VarianceSpec::garch(1, 1), bad_len).is_err());
        let negative = GarchParams {
            mu: 0.0,
            omega: 1e-6,
            alpha: vec![-0.1],
            gamma: vec![],
            beta: vec![0.8],
            distribution: Distribution::Normal,
        };
        assert!(GarchModel::new(VarianceSpec::garch(1, 1), negative).is_err());
        let gjr_bad = GarchParams {
            mu: 0.0,
            omega: 1e-6,
            alpha: vec![0.05],
            gamma: vec![-0.1],
            beta: vec![0.8],
            distribution: Distribution::Normal,
        };
        let err = GarchModel::new(VarianceSpec::gjr(), gjr_bad).unwrap_err();
        assert!(err.to_string().contains("gamma"), "{err}");
        let bad_nu = GarchParams {
            mu: 0.0,
            omega: 1e-6,
            alpha: vec![0.05],
            gamma: vec![],
            beta: vec![0.8],
            distribution: Distribution::StudentT { nu: 1.5 },
        };
        assert!(GarchModel::new(VarianceSpec::garch(1, 1), bad_nu).is_err());
        // EGARCH takes negative coefficients freely
        let eg = GarchParams {
            mu: 0.0,
            omega: -0.3,
            alpha: vec![-0.1],
            gamma: vec![-0.2],
            beta: vec![0.9],
            distribution: Distribution::Normal,
        };
        assert!(GarchModel::new(VarianceSpec::egarch(), eg).is_ok());
        let model = garch11(1e-6, 0.1, 0.8);
        assert!(model.filter(&[], &VarianceInit::default()).is_err());
        assert!(model
            .filter(&[0.01, f64::NAN], &VarianceInit::default())
            .is_err());
        let f = model
            .filter(&[0.01, 0.02], &VarianceInit::default())
            .unwrap();
        assert!(model.forecast(&f, 0, ForecastMethod::Analytic).is_err());
        assert!(model.simulate(0, 0, 1).is_err());
        // a non-stationary model has no unconditional variance or half-life
        let igarch = garch11(1e-6, 0.1, 0.9);
        assert!(igarch.unconditional_variance().is_none());
        assert!(igarch.half_life().is_none());
        assert_eq!(
            igarch.params.names(),
            vec!["mu", "omega", "alpha[1]", "beta[1]"]
        );
    }
}
