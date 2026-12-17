//! Maximum-likelihood estimation of the GARCH family.
//!
//! [`GarchSpec`] describes what to fit — the variance recursion, the
//! mean, the innovation law, how the recursion is started and whether
//! the intercept is variance-targeted — and [`GarchSpec::fit`] returns a
//! [`GarchFit`]: the estimated [`GarchModel`], the filtered variances
//! and residuals, the log-likelihood with its information criteria,
//! and the parameter table with Hessian-based and sandwich (QML)
//! standard errors.
//!
//! The optimizer works on an unconstrained reparameterization that
//! enforces positivity and covariance stationarity by construction —
//! `omega = exp(.)`, persistence `rho = sigmoid(.)` split over the
//! lag coefficients by a softmax (the GJR asymmetry through the
//! positive- and negative-shock coefficients `alpha` and
//! `alpha + gamma`, both kept non-negative), `beta = tanh(.)` for
//! EGARCH(., ., 1) with the intercept carried as the long-run log
//! variance `omega / (1 - sum beta)`, `nu = 2 + exp(.)` for the Student-t
//! — and on returns
//! rescaled to unit variance, so a daily return in decimals and one in
//! percent converge identically. BFGS from three starting points,
//! polished by Nelder-Mead where the gradient search stalls (the GED
//! density has a kink at zero that defeats a gradient method's
//! convergence test); the best likelihood wins.

use serde::{Deserialize, Serialize};

use crate::core::errors::RustyQLibError;
use crate::core::optimization::{bfgs, nelder_mead, OptimConfig};

use super::distribution::{Distribution, DistributionFamily};
use super::evaluation::{residual_diagnostics, ResidualDiagnostics};
use super::forecast::{ForecastMethod, ForwardPaths, VarianceForecast};
use super::garch::{
    filter_raw, log_likelihood_from, log_likelihood_terms, validate_series, Filtered, GarchModel,
    GarchParams, VarianceInit, VarianceSpec,
};
use super::inference::{ml_covariances, sandwich_transform, std_errors_from};

/// The conditional mean of the returns.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MeanSpec {
    /// Returns are already centered: `mu = 0`.
    Zero,
    /// A constant `mu` estimated jointly with the variance.
    Constant,
}

/// What to estimate: variance dynamics, mean, innovation family and the
/// estimation settings. Build with [`GarchSpec::new`] or the shortcuts
/// ([`garch`](Self::garch), [`gjr`](Self::gjr), [`egarch`](Self::egarch))
/// and the `with_*` setters, then [`fit`](Self::fit).
#[derive(Debug, Clone)]
pub struct GarchSpec {
    pub variance: VarianceSpec,
    pub mean: MeanSpec,
    pub distribution: DistributionFamily,
    /// How the recursion is started (default: the `arch`-style backcast).
    pub init: VarianceInit,
    /// Fix `omega` so the unconditional variance equals the sample
    /// variance (one parameter fewer; stabilizes short samples).
    pub variance_targeting: bool,
    /// Gradient tolerance (on the per-observation negative
    /// log-likelihood) and iteration cap for BFGS; a Nelder-Mead polish
    /// follows whenever BFGS stops short of it. The `|z|` term of EGARCH
    /// and the GED density both have kinks that cap the attainable
    /// gradient accuracy, so a tighter tolerance mostly buys iterations.
    pub optim: OptimConfig,
    /// Optional starting values in natural units; the defaults are
    /// three textbook configurations.
    pub starting_values: Option<GarchParams>,
}

impl GarchSpec {
    /// A spec with a constant mean, normal innovations, the default
    /// recursion start and no variance targeting.
    pub fn new(variance: VarianceSpec) -> Self {
        Self {
            variance,
            mean: MeanSpec::Constant,
            distribution: DistributionFamily::Normal,
            init: VarianceInit::default(),
            variance_targeting: false,
            optim: OptimConfig::new(1e-5, 200),
            starting_values: None,
        }
    }

    /// GARCH(p, q) with the default settings.
    pub fn garch(p: usize, q: usize) -> Self {
        Self::new(VarianceSpec::garch(p, q))
    }

    /// ARCH(p) with the default settings.
    pub fn arch(p: usize) -> Self {
        Self::new(VarianceSpec::arch(p))
    }

    /// GJR-GARCH(1,1,1) with the default settings.
    pub fn gjr() -> Self {
        Self::new(VarianceSpec::gjr())
    }

    /// EGARCH(1,1,1) with the default settings.
    pub fn egarch() -> Self {
        Self::new(VarianceSpec::egarch())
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

    pub fn with_variance_targeting(mut self, on: bool) -> Self {
        self.variance_targeting = on;
        self
    }

    pub fn with_optim(mut self, optim: OptimConfig) -> Self {
        self.optim = optim;
        self
    }

    pub fn with_starting_values(mut self, params: GarchParams) -> Self {
        self.starting_values = Some(params);
        self
    }

    /// Number of parameters the fit estimates.
    pub fn n_params(&self) -> usize {
        let (p, o, q) = self.variance.orders();
        usize::from(self.mean == MeanSpec::Constant)
            + usize::from(!self.variance_targeting)
            + p
            + o
            + q
            + self.distribution.n_shape_params()
    }

    /// Fit the model to a per-period return series (decimals or
    /// percent — the scale is immaterial). Errors on a degenerate or
    /// too-short series, or when no starting point yields a finite
    /// likelihood.
    pub fn fit(&self, returns: &[f64]) -> Result<GarchFit, RustyQLibError> {
        self.variance.validate()?;
        validate_series("returns", returns)?;
        let n = returns.len();
        let k = self.n_params();
        if n < (2 * k).max(10) {
            return Err(RustyQLibError::invalid_input(
                "returns",
                format!(
                    "need at least {} observations to fit {} parameters, got {n}",
                    (2 * k).max(10),
                    k
                ),
            ));
        }
        let sample_mean = returns.iter().sum::<f64>() / n as f64;
        let sample_var = returns
            .iter()
            .map(|r| (r - sample_mean).powi(2))
            .sum::<f64>()
            / (n as f64 - 1.0);
        if is_degenerate(sample_mean, sample_var) {
            return Err(RustyQLibError::invalid_input(
                "returns",
                "the series has zero variance; nothing to fit",
            ));
        }
        let scale = sample_var.sqrt();
        let scaled: Vec<f64> = returns.iter().map(|r| r / scale).collect();
        // a user-fixed initial variance lives in the returns' units
        let init = self.init.scaled(1.0 / (scale * scale));
        let transform = Transform {
            spec: self.variance,
            mean: self.mean,
            family: self.distribution,
            targeting: self.variance_targeting,
            sample_var: 1.0,
        };
        let spec = self.variance;
        let nll = |theta: &[f64]| -> f64 {
            let params = transform.to_params(theta);
            match loglik_scaled(&spec, &params, &scaled, &init) {
                Some(ll) if ll.is_finite() => -ll / n as f64,
                _ => f64::INFINITY,
            }
        };
        let starts = match &self.starting_values {
            Some(p) => {
                p.validate(&spec)?;
                vec![transform.to_theta(&scale_params(&spec, p, 1.0 / scale))]
            }
            None => transform.default_starts(sample_mean / scale),
        };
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
        let (theta, value, converged, iterations) =
            best.ok_or_else(|| RustyQLibError::CalibrationFailed {
                iterations: 0,
                residual: f64::NAN,
                reason: format!(
                    "{} likelihood is not finite at any starting point",
                    spec.name()
                ),
            })?;
        let params_scaled = transform.to_params(&theta);
        let params = scale_params(&spec, &params_scaled, scale);
        let model = GarchModel::new(spec, params)?;
        let filtered = model.filter(returns, &self.init)?;
        if !filtered.log_likelihood.is_finite() {
            return Err(RustyQLibError::CalibrationFailed {
                iterations,
                residual: value,
                reason: format!(
                    "{} log-likelihood is not finite at the optimum",
                    spec.name()
                ),
            });
        }
        let estimates = self.parameter_table(&model, &params_scaled, &scaled, scale, &init);
        let ll = filtered.log_likelihood;
        let kf = k as f64;
        Ok(GarchFit {
            model,
            mean: self.mean,
            variance_targeting: self.variance_targeting,
            init: self.init,
            n_obs: n,
            n_params: k,
            log_likelihood: ll,
            aic: 2.0 * kf - 2.0 * ll,
            bic: kf * (n as f64).ln() - 2.0 * ll,
            filtered,
            estimates,
            converged,
            iterations,
        })
    }

    /// Standard errors from the Hessian and the sandwich in the scaled
    /// natural parameter space, mapped back to original units.
    fn parameter_table(
        &self,
        model: &GarchModel,
        params_scaled: &GarchParams,
        scaled_returns: &[f64],
        scale: f64,
        init: &VarianceInit,
    ) -> Vec<ParamEstimate> {
        let spec = self.variance;
        let layout = FreeLayout::new(&spec, self.mean, self.variance_targeting, self.distribution);
        let x: Vec<f64> = layout.natural_values(params_scaled);
        let init = *init;
        let to_params = |v: &[f64]| layout.to_params(v, params_scaled, 1.0);
        let ll = |v: &[f64]| {
            loglik_scaled(&spec, &to_params(v), scaled_returns, &init).unwrap_or(f64::NEG_INFINITY)
        };
        let terms = |v: &[f64]| {
            loglik_terms_scaled(&spec, &to_params(v), scaled_returns, &init)
                .unwrap_or_else(|| vec![f64::NEG_INFINITY; scaled_returns.len()])
        };
        let (cov_h, cov_r) = ml_covariances(&ll, &terms, &x);
        let jac = layout.unscale_jacobian(&spec, scale);
        let se = |cov: Option<Vec<Vec<f64>>>| -> Vec<Option<f64>> {
            match cov {
                Some(c) => std_errors_from(&sandwich_transform(&jac, &c)),
                None => vec![None; x.len()],
            }
        };
        let se_h = se(cov_h);
        let se_r = se(cov_r);
        let names = model.params.names();
        let values = model.params.to_vec();
        names
            .into_iter()
            .zip(values)
            .map(|(name, value)| {
                let idx = layout.position(&name);
                ParamEstimate {
                    std_error: idx.and_then(|i| se_h[i]),
                    robust_std_error: idx.and_then(|i| se_r[i]),
                    name,
                    value,
                }
            })
            .collect()
    }
}

/// One row of the parameter table.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParamEstimate {
    pub name: String,
    pub value: f64,
    /// Inverse-Hessian standard error; `None` for a fixed parameter or
    /// an uninvertible Hessian.
    pub std_error: Option<f64>,
    /// Bollerslev-Wooldridge sandwich (QML) standard error.
    pub robust_std_error: Option<f64>,
}

impl ParamEstimate {
    /// `value / std_error`.
    pub fn t_stat(&self) -> Option<f64> {
        self.std_error.filter(|s| *s > 0.0).map(|s| self.value / s)
    }

    /// `value / robust_std_error`.
    pub fn robust_t_stat(&self) -> Option<f64> {
        self.robust_std_error
            .filter(|s| *s > 0.0)
            .map(|s| self.value / s)
    }
}

/// A fitted GARCH-family model: the [`GarchModel`], the in-sample
/// filter, the likelihood and the parameter table.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GarchFit {
    pub model: GarchModel,
    pub mean: MeanSpec,
    pub variance_targeting: bool,
    pub init: VarianceInit,
    pub n_obs: usize,
    /// Number of estimated parameters (the `k` of AIC / BIC).
    pub n_params: usize,
    pub log_likelihood: f64,
    pub aic: f64,
    pub bic: f64,
    /// Conditional variances, residuals and the one-step-ahead variance.
    pub filtered: Filtered,
    pub estimates: Vec<ParamEstimate>,
    /// True when the optimizer met its convergence criterion.
    pub converged: bool,
    pub iterations: usize,
}

impl GarchFit {
    /// The fitted parameters.
    pub fn params(&self) -> &GarchParams {
        &self.model.params
    }

    /// In-sample conditional variances.
    pub fn sigma2(&self) -> &[f64] {
        &self.filtered.sigma2
    }

    /// In-sample conditional volatilities `sqrt(sigma2_t)`.
    pub fn volatility(&self) -> Vec<f64> {
        self.filtered.sigma2.iter().map(|v| v.sqrt()).collect()
    }

    /// Mean-adjusted returns.
    pub fn residuals(&self) -> &[f64] {
        &self.filtered.residuals
    }

    /// Standardized residuals `eps_t / sigma_t`.
    pub fn std_residuals(&self) -> &[f64] {
        &self.filtered.std_residuals
    }

    /// The one-step-ahead variance `sigma2_{T+1}`.
    pub fn next_variance(&self) -> f64 {
        self.filtered.next_variance
    }

    /// The one-step-ahead volatility annualized by `periods_per_year`.
    pub fn next_volatility_annualized(&self, periods_per_year: f64) -> Result<f64, RustyQLibError> {
        super::forecast::validate_periods(periods_per_year)?;
        Ok((self.filtered.next_variance * periods_per_year).sqrt())
    }

    /// Shock persistence (see [`GarchParams::persistence`]).
    pub fn persistence(&self) -> f64 {
        self.model.persistence()
    }

    /// Unconditional variance when finite.
    pub fn unconditional_variance(&self) -> Option<f64> {
        self.model.unconditional_variance()
    }

    /// Shock half-life in periods.
    pub fn half_life(&self) -> Option<f64> {
        self.model.half_life()
    }

    /// The row of the parameter table named `name` (`"omega"`,
    /// `"alpha[1]"`, `"nu"`, ...).
    pub fn estimate(&self, name: &str) -> Option<&ParamEstimate> {
        self.estimates.iter().find(|e| e.name == name)
    }

    /// Variance forecasts for `h = 1..=horizon`: analytic where the
    /// model has a closed form, otherwise a 10,000-path simulation with
    /// a fixed seed. Use [`forecast_with`](Self::forecast_with) to choose.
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

    /// Variance forecasts by an explicit [`ForecastMethod`].
    pub fn forecast_with(
        &self,
        horizon: usize,
        method: ForecastMethod,
    ) -> Result<VarianceForecast, RustyQLibError> {
        self.model.forecast(&self.filtered, horizon, method)
    }

    /// Simulated continuations beyond the sample (see
    /// [`GarchModel::simulate_forward`]).
    pub fn simulate_forward(
        &self,
        horizon: usize,
        paths: usize,
        seed: u64,
        bootstrap: bool,
    ) -> Result<ForwardPaths, RustyQLibError> {
        self.model
            .simulate_forward(&self.filtered, horizon, paths, seed, bootstrap)
    }

    /// Run the fitted model over another (typically longer or newer)
    /// return series with the same start rule — the one-step-ahead
    /// variance of the extended sample is `next_variance`, which is how
    /// a rolling out-of-sample forecast proceeds between refits.
    pub fn filter(&self, returns: &[f64]) -> Result<Filtered, RustyQLibError> {
        self.model.filter(returns, &self.init)
    }

    /// One-step-ahead conditional Value-at-Risk at `confidence` as a
    /// positive loss fraction: `-(mu + sigma_{T+1} q_{1 - c})` under the
    /// fitted innovation law, floored at zero.
    pub fn conditional_var(&self, confidence: f64) -> Result<f64, RustyQLibError> {
        validate_confidence(confidence)?;
        let q = self.model.params.distribution.quantile(1.0 - confidence);
        Ok((-(self.model.params.mu + self.filtered.next_variance.sqrt() * q)).max(0.0))
    }

    /// One-step-ahead conditional Expected Shortfall at `confidence`:
    /// `-(mu + sigma_{T+1} E[z | z <= q_{1 - c}])`, floored at zero.
    pub fn conditional_expected_shortfall(&self, confidence: f64) -> Result<f64, RustyQLibError> {
        validate_confidence(confidence)?;
        let dist = self.model.params.distribution;
        let q = dist.quantile(1.0 - confidence);
        let tail_mean = dist.lower_tail_mean(q);
        Ok((-(self.model.params.mu + self.filtered.next_variance.sqrt() * tail_mean)).max(0.0))
    }

    /// Residual diagnostics on the standardized residuals: Ljung-Box on
    /// levels and squares, Engle's ARCH-LM and Jarque-Bera, with `lags`
    /// lags.
    pub fn diagnostics(&self, lags: usize) -> Result<ResidualDiagnostics, RustyQLibError> {
        residual_diagnostics(&self.filtered.std_residuals, lags)
    }

    /// A printable summary: header, parameter table, persistence.
    pub fn summary(&self) -> String {
        let p = &self.model.params;
        let mut s = format!(
            "{} | mean: {} | innovations: {} | {} obs, {} params\n",
            self.model.spec.name(),
            match self.mean {
                MeanSpec::Zero => "zero",
                MeanSpec::Constant => "constant",
            },
            p.distribution.describe(),
            self.n_obs,
            self.n_params,
        );
        s += &format!(
            "log-likelihood {:.4}  AIC {:.4}  BIC {:.4}  converged: {} ({} iterations)\n",
            self.log_likelihood, self.aic, self.bic, self.converged, self.iterations
        );
        s += &format!(
            "{:<10} {:>14} {:>12} {:>12} {:>9}\n",
            "param", "estimate", "std.err", "robust", "t"
        );
        for e in &self.estimates {
            let fmt = |v: Option<f64>| v.map_or("-".to_string(), |x| format!("{x:.6}"));
            s += &format!(
                "{:<10} {:>14.8} {:>12} {:>12} {:>9}\n",
                e.name,
                e.value,
                fmt(e.std_error),
                fmt(e.robust_std_error),
                e.robust_t_stat()
                    .or(e.t_stat())
                    .map_or("-".to_string(), |t| format!("{t:.2}")),
            );
        }
        s +=
            &format!(
            "persistence {:.6}  half-life {}  unconditional variance {}  next variance {:.6e}\n",
            self.persistence(),
            self.half_life().map_or("-".to_string(), |h| format!("{h:.1} periods")),
            self.unconditional_variance().map_or("-".to_string(), |v| format!("{v:.6e}")),
            self.next_variance()
        );
        s
    }
}

/// A series whose variance is zero up to rounding noise (a constant
/// series sums to a mean that differs from its values by an ulp).
pub(crate) fn is_degenerate(sample_mean: f64, sample_var: f64) -> bool {
    !(sample_var > 0.0) || sample_var <= 1e-20 * sample_mean * sample_mean
}

fn validate_confidence(confidence: f64) -> Result<(), RustyQLibError> {
    if !(confidence > 0.5 && confidence < 1.0) {
        return Err(RustyQLibError::invalid_input(
            "confidence",
            format!("must be strictly between 0.5 and 1, got {confidence}"),
        ));
    }
    Ok(())
}

/// Log-likelihood of a scaled series under `params`, with the recursion
/// started by `init`; `None` when the start cannot be formed.
fn loglik_scaled(
    spec: &VarianceSpec,
    params: &GarchParams,
    returns: &[f64],
    init: &VarianceInit,
) -> Option<f64> {
    let eps: Vec<f64> = returns.iter().map(|r| r - params.mu).collect();
    let init_var = init
        .resolve(&eps, params.unconditional_variance(spec))
        .ok()?;
    let (sigma2, _) = filter_raw(spec, params, &eps, init_var);
    let z: Vec<f64> = eps.iter().zip(&sigma2).map(|(e, v)| e / v.sqrt()).collect();
    Some(log_likelihood_from(&params.distribution, &z, &sigma2))
}

fn loglik_terms_scaled(
    spec: &VarianceSpec,
    params: &GarchParams,
    returns: &[f64],
    init: &VarianceInit,
) -> Option<Vec<f64>> {
    let eps: Vec<f64> = returns.iter().map(|r| r - params.mu).collect();
    let init_var = init
        .resolve(&eps, params.unconditional_variance(spec))
        .ok()?;
    let (sigma2, _) = filter_raw(spec, params, &eps, init_var);
    let z: Vec<f64> = eps.iter().zip(&sigma2).map(|(e, v)| e / v.sqrt()).collect();
    Some(log_likelihood_terms(&params.distribution, &z, &sigma2))
}

/// Parameters of a model fitted on `returns / s`, expressed for
/// `returns` (`factor = s`), or the reverse (`factor = 1 / s`): the mean
/// scales by `s`, the GARCH intercept by `s^2`, the EGARCH intercept
/// shifts by `(1 - sum beta) ln s^2`, everything else is invariant.
fn scale_params(spec: &VarianceSpec, p: &GarchParams, factor: f64) -> GarchParams {
    let beta_sum: f64 = p.beta.iter().sum();
    GarchParams {
        mu: p.mu * factor,
        omega: if spec.is_log() {
            p.omega + (1.0 - beta_sum) * (factor * factor).ln()
        } else {
            p.omega * factor * factor
        },
        alpha: p.alpha.clone(),
        gamma: p.gamma.clone(),
        beta: p.beta.clone(),
        distribution: p.distribution,
    }
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn logit(p: f64) -> f64 {
    let p = p.clamp(1e-9, 1.0 - 1e-9);
    (p / (1.0 - p)).ln()
}

/// Softmax over `[0, theta_1, ..., theta_{m-1}]`: `m` positive weights
/// summing to one.
fn softmax_ref(theta: &[f64]) -> Vec<f64> {
    let mx = theta.iter().fold(0.0_f64, |m, t| m.max(*t));
    let mut w: Vec<f64> = std::iter::once(0.0)
        .chain(theta.iter().copied())
        .map(|t| (t - mx).exp())
        .collect();
    let sum: f64 = w.iter().sum();
    w.iter_mut().for_each(|x| *x /= sum);
    w
}

/// The unconstrained parameterization used by the optimizer.
struct Transform {
    spec: VarianceSpec,
    mean: MeanSpec,
    family: DistributionFamily,
    targeting: bool,
    /// Sample variance of the (scaled) returns, for variance targeting.
    sample_var: f64,
}

impl Transform {
    fn to_params(&self, theta: &[f64]) -> GarchParams {
        let (p, o, q) = self.spec.orders();
        let mut idx = 0;
        let mu = if self.mean == MeanSpec::Constant {
            idx += 1;
            theta[idx - 1]
        } else {
            0.0
        };
        let omega_free = if self.targeting {
            None
        } else {
            idx += 1;
            Some(theta[idx - 1])
        };
        let (omega, alpha, gamma, beta);
        if self.spec.is_log() {
            alpha = theta[idx..idx + p].to_vec();
            idx += p;
            gamma = theta[idx..idx + o].to_vec();
            idx += o;
            beta = if q == 1 {
                vec![theta[idx].tanh()]
            } else {
                theta[idx..idx + q].to_vec()
            };
            idx += q;
            let beta_sum: f64 = beta.iter().sum();
            // the intercept is carried as the long-run log variance
            omega = (1.0 - beta_sum) * omega_free.unwrap_or(self.sample_var.ln());
        } else {
            let rho = sigmoid(theta[idx]);
            idx += 1;
            let m = p + o + q;
            let w = softmax_ref(&theta[idx..idx + m - 1]);
            idx += m - 1;
            // items: alpha+_1..p, alpha-_1..o, beta_1..q
            let a: Vec<f64> = (0..p)
                .map(|k| if k < o { 2.0 * rho * w[k] } else { rho * w[k] })
                .collect();
            gamma = (0..o).map(|k| 2.0 * rho * w[p + k] - a[k]).collect();
            beta = (0..q).map(|j| rho * w[p + o + j]).collect();
            alpha = a;
            omega = omega_free.map_or(self.sample_var * (1.0 - rho), f64::exp);
        }
        let distribution = match self.family {
            DistributionFamily::Normal => Distribution::Normal,
            DistributionFamily::StudentT => Distribution::StudentT {
                nu: 2.0 + theta[idx].exp(),
            },
            DistributionFamily::Ged => Distribution::Ged {
                nu: theta[idx].exp(),
            },
        };
        GarchParams {
            mu,
            omega,
            alpha,
            gamma,
            beta,
            distribution,
        }
    }

    /// The inverse map, for starting values given in natural units.
    fn to_theta(&self, params: &GarchParams) -> Vec<f64> {
        let (p, o, q) = self.spec.orders();
        let mut theta = Vec::new();
        if self.mean == MeanSpec::Constant {
            theta.push(params.mu);
        }
        if self.spec.is_log() {
            if !self.targeting {
                let scale = 1.0 - params.beta.iter().sum::<f64>();
                theta.push(if scale.abs() > 1e-9 {
                    params.omega / scale
                } else {
                    params.omega
                });
            }
            theta.extend_from_slice(&params.alpha);
            theta.extend_from_slice(&params.gamma);
            if q == 1 {
                theta.push(params.beta[0].clamp(-0.999_999, 0.999_999).atanh());
            } else {
                theta.extend_from_slice(&params.beta);
            }
        } else {
            if !self.targeting {
                theta.push(params.omega.max(1e-300).ln());
            }
            let rho = params.persistence(&self.spec).clamp(1e-6, 1.0 - 1e-6);
            theta.push(logit(rho));
            let mut w = Vec::with_capacity(p + o + q);
            for k in 0..p {
                w.push(if k < o {
                    params.alpha[k] / (2.0 * rho)
                } else {
                    params.alpha[k] / rho
                });
            }
            for k in 0..o {
                w.push((params.alpha[k] + params.gamma[k]) / (2.0 * rho));
            }
            for j in 0..q {
                w.push(params.beta[j] / rho);
            }
            let w0 = w[0].max(1e-8);
            theta.extend(w.iter().skip(1).map(|wi| (wi.max(1e-8) / w0).ln()));
        }
        match (self.family, params.distribution.shape()) {
            (DistributionFamily::StudentT, Some(nu)) => theta.push((nu - 2.0).max(1e-6).ln()),
            (DistributionFamily::Ged, Some(nu)) => theta.push(nu.max(1e-6).ln()),
            (DistributionFamily::StudentT, None) => theta.push(6.0_f64.ln()),
            (DistributionFamily::Ged, None) => theta.push(1.5_f64.ln()),
            (DistributionFamily::Normal, _) => {}
        }
        theta
    }

    /// Three textbook starting configurations, in the scaled space.
    fn default_starts(&self, sample_mean: f64) -> Vec<Vec<f64>> {
        let (p, o, q) = self.spec.orders();
        let sets: [(f64, f64, f64); 3] = if self.spec.is_log() {
            [(0.10, -0.05, 0.95), (0.20, -0.10, 0.90), (0.05, 0.0, 0.98)]
        } else {
            [(0.05, 0.05, 0.90), (0.10, 0.0, 0.80), (0.02, 0.02, 0.96)]
        };
        let distribution = match self.family {
            DistributionFamily::Normal => Distribution::Normal,
            DistributionFamily::StudentT => Distribution::StudentT { nu: 8.0 },
            DistributionFamily::Ged => Distribution::Ged { nu: 1.5 },
        };
        sets.iter()
            .map(|&(a, g, b)| {
                let alpha = vec![a / p as f64; p];
                let gamma = if o > 0 { vec![g / o as f64; o] } else { vec![] };
                let beta = if q > 0 { vec![b / q as f64; q] } else { vec![] };
                let mut params = GarchParams {
                    mu: if self.mean == MeanSpec::Constant {
                        sample_mean
                    } else {
                        0.0
                    },
                    omega: 0.0,
                    alpha,
                    gamma,
                    beta,
                    distribution,
                };
                let rho = params.persistence(&self.spec);
                params.omega = if self.spec.is_log() {
                    (1.0 - rho) * self.sample_var.ln()
                } else {
                    self.sample_var * (1.0 - rho).max(0.01)
                };
                self.to_theta(&params)
            })
            .collect()
    }
}

/// Which natural parameters are free, in table order, for the
/// covariance computation.
struct FreeLayout {
    spec: VarianceSpec,
    names: Vec<String>,
    mean_free: bool,
    omega_free: bool,
}

impl FreeLayout {
    fn new(
        spec: &VarianceSpec,
        mean: MeanSpec,
        targeting: bool,
        family: DistributionFamily,
    ) -> Self {
        let (p, o, q) = spec.orders();
        let mut names = Vec::new();
        if mean == MeanSpec::Constant {
            names.push("mu".to_string());
        }
        if !targeting {
            names.push("omega".to_string());
        }
        names.extend((1..=p).map(|i| format!("alpha[{i}]")));
        names.extend((1..=o).map(|i| format!("gamma[{i}]")));
        names.extend((1..=q).map(|i| format!("beta[{i}]")));
        if family.n_shape_params() == 1 {
            names.push("nu".to_string());
        }
        Self {
            spec: *spec,
            names,
            mean_free: mean == MeanSpec::Constant,
            omega_free: !targeting,
        }
    }

    fn position(&self, name: &str) -> Option<usize> {
        self.names.iter().position(|n| n == name)
    }

    /// The free parameters' values.
    fn natural_values(&self, params: &GarchParams) -> Vec<f64> {
        let mut v = Vec::with_capacity(self.names.len());
        if self.mean_free {
            v.push(params.mu);
        }
        if self.omega_free {
            v.push(params.omega);
        }
        v.extend_from_slice(&params.alpha);
        v.extend_from_slice(&params.gamma);
        v.extend_from_slice(&params.beta);
        if let Some(nu) = params.distribution.shape() {
            v.push(nu);
        }
        v
    }

    /// Rebuild parameters from the free values, taking fixed ones (and
    /// the targeted intercept with `sample_var`) from `template`.
    fn to_params(&self, v: &[f64], template: &GarchParams, sample_var: f64) -> GarchParams {
        let mut idx = 0;
        let mu = if self.mean_free {
            idx += 1;
            v[idx - 1]
        } else {
            template.mu
        };
        let omega_free = if self.omega_free {
            idx += 1;
            Some(v[idx - 1])
        } else {
            None
        };
        let (p, o, q) = (
            template.alpha.len(),
            template.gamma.len(),
            template.beta.len(),
        );
        let alpha = v[idx..idx + p].to_vec();
        idx += p;
        let gamma = v[idx..idx + o].to_vec();
        idx += o;
        let beta = v[idx..idx + q].to_vec();
        idx += q;
        let distribution = match template.distribution {
            Distribution::Normal => Distribution::Normal,
            Distribution::StudentT { .. } => Distribution::StudentT { nu: v[idx] },
            Distribution::Ged { .. } => Distribution::Ged { nu: v[idx] },
        };
        let mut params = GarchParams {
            mu,
            omega: 0.0,
            alpha,
            gamma,
            beta,
            distribution,
        };
        params.omega = match omega_free {
            Some(w) => w,
            None if self.spec.is_log() => (1.0 - params.beta.iter().sum::<f64>()) * sample_var.ln(),
            None => sample_var * (1.0 - params.persistence(&self.spec)),
        };
        params
    }

    /// Jacobian of original-unit free parameters with respect to the
    /// scaled ones.
    fn unscale_jacobian(&self, spec: &VarianceSpec, scale: f64) -> Vec<Vec<f64>> {
        let k = self.names.len();
        let mut j: Vec<Vec<f64>> = (0..k)
            .map(|i| (0..k).map(|c| if i == c { 1.0 } else { 0.0 }).collect())
            .collect();
        if let Some(i) = self.position("mu") {
            j[i][i] = scale;
        }
        if let Some(i) = self.position("omega") {
            if spec.is_log() {
                let l = (scale * scale).ln();
                for (c, name) in self.names.iter().enumerate() {
                    if name.starts_with("beta") {
                        j[i][c] = -l;
                    }
                }
            } else {
                j[i][i] = scale * scale;
            }
        }
        j
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::equity::volatility::garch::VarianceInit;

    /// The synthetic fixture: 1500 daily returns from a GARCH(1,1) with
    /// standardized t(5) innovations, `omega = 2e-6`, `alpha = 0.08`,
    /// `beta = 0.90`, `mu = 3e-4` (see `tests/fixtures/volatility_reference.py`).
    pub(crate) fn fixture_returns() -> Vec<f64> {
        include_str!("../../../tests/fixtures/volatility_returns.csv")
            .lines()
            .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
            .map(|l| l.trim().parse().unwrap())
            .collect()
    }

    /// Reference fits from the Python `arch` package (6.3.0) on the
    /// fixture in percent units: parameters, log-likelihood and the
    /// backcast it started from — the one `arch` forms from the
    /// starting-value (sample-mean) residuals and holds fixed through
    /// its optimization. `mu` and `omega` are in percent units.
    struct Reference {
        name: &'static str,
        spec: VarianceSpec,
        family: DistributionFamily,
        mu: f64,
        omega: f64,
        alpha: Vec<f64>,
        gamma: Vec<f64>,
        beta: Vec<f64>,
        nu: Option<f64>,
        loglik: f64,
        backcast: f64,
        sigma2_first: f64,
        sigma2_last: f64,
        forecast: Vec<f64>,
    }

    fn references() -> Vec<Reference> {
        vec![
            Reference {
                name: "garch11_normal",
                spec: VarianceSpec::garch(1, 1),
                family: DistributionFamily::Normal,
                mu: 0.034104235395448275,
                omega: 0.030422030671959876,
                alpha: vec![0.07212923845318076],
                gamma: vec![],
                beta: vec![0.892152969107814],
                nu: None,
                loglik: -1898.2805237223174,
                backcast: 1.4732211908268316,
                sigma2_first: 1.4510230127880945,
                sigma2_last: 0.9044186865600607,
                forecast: vec![
                    0.8402316886123483,
                    0.8406424982297775,
                    0.8410386346345594,
                    0.8414206219214577,
                    0.8417889654657283,
                ],
            },
            Reference {
                name: "garch11_t",
                spec: VarianceSpec::garch(1, 1),
                family: DistributionFamily::StudentT,
                mu: 0.037128346904315906,
                omega: 0.022877020297563826,
                alpha: vec![0.08784035341914968],
                gamma: vec![],
                beta: vec![0.8887451480395493],
                nu: Some(4.807108322912407),
                loglik: -1808.8411696926985,
                backcast: 1.4732211908268316,
                sigma2_first: 1.461603475700767,
                sigma2_last: 0.9432991445446861,
                forecast: vec![
                    0.864691302829304,
                    0.8673220098780954,
                    0.8698911202405303,
                    0.8724000761721316,
                    0.8748502861587322,
                ],
            },
            Reference {
                name: "garch11_ged",
                spec: VarianceSpec::garch(1, 1),
                family: DistributionFamily::Ged,
                mu: 0.030773830212214224,
                omega: 0.023628223107871448,
                alpha: vec![0.08193242431684174],
                gamma: vec![],
                beta: vec![0.8906983822735834],
                nu: Some(1.1989120122907237),
                loglik: -1820.821981605576,
                backcast: 1.4732211908268316,
                sigma2_first: 1.456528538227879,
                sigma2_last: 0.9121317431503999,
                forecast: vec![
                    0.8395014291753795,
                    0.8401531753005356,
                    0.8407870836599383,
                    0.8414036424588485,
                    0.842003326540743,
                ],
            },
            Reference {
                name: "gjr111_normal",
                spec: VarianceSpec::gjr(),
                family: DistributionFamily::Normal,
                mu: 0.041213121968959134,
                omega: 0.026613575871450683,
                alpha: vec![0.09965261841360491],
                gamma: vec![-0.0533205696001793],
                beta: vec![0.8975265263408021],
                nu: None,
                loglik: -1896.120673637658,
                backcast: 1.4732211908268316,
                sigma2_first: 1.4564025264532494,
                sigma2_last: 0.7519060101140737,
                forecast: vec![
                    0.7052364710569692,
                    0.7110588717598664,
                    0.7167096214522394,
                    0.7221937806015684,
                    0.7275162604869831,
                ],
            },
            Reference {
                name: "gjr111_t",
                spec: VarianceSpec::gjr(),
                family: DistributionFamily::StudentT,
                mu: 0.039953605275746734,
                omega: 0.02168967859963378,
                alpha: vec![0.11068702566420703],
                gamma: vec![-0.04032521810455429],
                beta: vec![0.8887230227085825],
                nu: Some(4.815160783179262),
                loglik: -1808.0312834682443,
                backcast: 1.4732211908268316,
                sigma2_first: 1.4643377572695244,
                sigma2_last: 0.8339846739657638,
                forecast: vec![
                    0.7671099020716533,
                    0.7728800858807092,
                    0.778530523600136,
                    0.7840637002679247,
                    0.7894820493511647,
                ],
            },
            Reference {
                name: "egarch111_normal",
                spec: VarianceSpec::egarch(),
                family: DistributionFamily::Normal,
                mu: 0.04087685585323198,
                omega: -0.0013264974220322436,
                alpha: vec![0.1959827237439217],
                gamma: vec![0.01636752443472272],
                beta: vec![0.953651940308719],
                nu: None,
                loglik: -1891.9233127912892,
                backcast: 0.3874512897011994_f64.exp(),
                sigma2_first: 1.445083603200099,
                sigma2_last: 0.8938583858503739,
                forecast: vec![0.8017493682172765],
            },
            Reference {
                name: "egarch111_t",
                spec: VarianceSpec::egarch(),
                family: DistributionFamily::StudentT,
                mu: 0.037971581576262965,
                omega: -1.811854963128826e-05,
                alpha: vec![0.2255396412745897],
                gamma: vec![0.025007886999317955],
                beta: vec![0.9585170690024922],
                nu: Some(4.949202664747346),
                loglik: -1806.1450352877473,
                backcast: 0.3874512897011994_f64.exp(),
                sigma2_first: 1.4497056792997165,
                sigma2_last: 0.8809996516785666,
                forecast: vec![0.7798536774113605],
            },
            Reference {
                name: "garch21_normal",
                spec: VarianceSpec::garch(2, 1),
                family: DistributionFamily::Normal,
                mu: 0.03467421649392541,
                omega: 0.032595723133486396,
                alpha: vec![0.053140808130945356, 0.021766517854931167],
                gamma: vec![],
                beta: vec![0.8866085237655461],
                nu: None,
                loglik: -1898.030634043198,
                backcast: 1.4732211908268316,
                sigma2_first: 1.4491212483031504,
                sigma2_last: 0.9265115851207605,
                forecast: vec![
                    0.8564729886462659,
                    0.8383447895928702,
                    0.839072113651926,
                    0.8393610281821225,
                    0.8396483667309677,
                ],
            },
            Reference {
                name: "arch1_normal",
                spec: VarianceSpec::arch(1),
                family: DistributionFamily::Normal,
                mu: 0.03535344886764583,
                omega: 0.7399023298022765,
                alpha: vec![0.07493204576670771],
                gamma: vec![],
                beta: vec![],
                nu: None,
                loglik: -1953.1957560431656,
                backcast: 1.4732211908268316,
                sigma2_first: 0.8502938074977964,
                sigma2_last: 0.7408473539921505,
                forecast: vec![
                    0.7429084051025927,
                    0.7955699764138958,
                    0.7995160156855412,
                    0.7998117004808414,
                    0.7998338567474552,
                ],
            },
        ]
    }

    fn reference_params(r: &Reference) -> GarchParams {
        let distribution = match (r.family, r.nu) {
            (DistributionFamily::Normal, _) => Distribution::Normal,
            (DistributionFamily::StudentT, Some(nu)) => Distribution::StudentT { nu },
            (DistributionFamily::Ged, Some(nu)) => Distribution::Ged { nu },
            _ => unreachable!(),
        };
        // arch centers the EGARCH magnitude term on sqrt(2/pi) whatever
        // the innovation law; this library uses the law's own E|z|, so the
        // same variance path needs omega + alpha (E|z| - sqrt(2/pi))
        let omega = if r.spec.is_log() {
            let e_abs = distribution.abs_moment();
            r.omega + r.alpha[0] * (e_abs - (2.0 / std::f64::consts::PI).sqrt())
        } else {
            r.omega
        };
        GarchParams {
            mu: r.mu,
            omega,
            alpha: r.alpha.clone(),
            gamma: r.gamma.clone(),
            beta: r.beta.clone(),
            distribution,
        }
    }

    #[test]
    fn log_likelihood_matches_the_arch_package_at_its_estimates() {
        let pct: Vec<f64> = fixture_returns().iter().map(|r| 100.0 * r).collect();
        for r in references() {
            let model = GarchModel::new(r.spec, reference_params(&r)).unwrap();
            // arch starts EGARCH with the magnitude term at zero around its
            // sqrt(2/pi) centering, this library around E|z|: under a non-
            // normal law the first step differs by the intercept shift, so
            // start from the backcast that makes ln sigma2_0 coincide
            let start = if r.spec.is_log() {
                let shift = model.params.omega - r.omega;
                (r.backcast.ln() - shift / r.beta[0]).exp()
            } else {
                r.backcast
            };
            let f = model.filter(&pct, &VarianceInit::Fixed(start)).unwrap();
            assert!(
                (f.log_likelihood - r.loglik).abs() < 1e-6,
                "{}: {} vs arch {}",
                r.name,
                f.log_likelihood,
                r.loglik
            );
            assert!(
                (f.sigma2[0] - r.sigma2_first).abs() < 1e-9,
                "{}: sigma2[0] {} vs {}",
                r.name,
                f.sigma2[0],
                r.sigma2_first
            );
            assert!(
                (f.sigma2[pct.len() - 1] - r.sigma2_last).abs() < 1e-9,
                "{}: sigma2[-1] {} vs {}",
                r.name,
                f.sigma2[pct.len() - 1],
                r.sigma2_last
            );
            // the default init rule is arch's backcast; this library forms
            // it from the fitted residuals rather than the sample-mean ones,
            // which moves it by a fraction of a percent
            let own = model.filter(&pct, &VarianceInit::default()).unwrap();
            assert!(
                (own.init_variance / r.backcast - 1.0).abs() < 5e-3,
                "{}: backcast {} vs {}",
                r.name,
                own.init_variance,
                r.backcast
            );
            // analytic forecasts agree with arch's (exact one-step for EGARCH)
            let fc = model
                .forecast(&f, r.forecast.len(), ForecastMethod::Analytic)
                .unwrap();
            for (h, (mine, theirs)) in fc.variance.iter().zip(&r.forecast).enumerate() {
                assert!(
                    (mine - theirs).abs() < 1e-9,
                    "{} h={}: {mine} vs {theirs}",
                    r.name,
                    h + 1
                );
            }
        }
    }

    #[test]
    fn fits_reach_the_arch_package_likelihood_in_decimal_units() {
        // fitted on decimal returns; the likelihood converts by n ln 100
        // and the parameters by their scale dimension
        let returns = fixture_returns();
        let n = returns.len() as f64;
        for r in references() {
            let spec = GarchSpec::new(r.spec)
                .with_distribution(r.family)
                .with_init(VarianceInit::Fixed(r.backcast / 1e4));
            let fit = spec.fit(&returns).unwrap();
            let ll_pct = fit.log_likelihood - n * 100.0_f64.ln();
            // an EGARCH with fat-tailed innovations starts its first step
            // differently from arch (see the test above), which moves the
            // attainable likelihood by a few thousandths
            let slack = if r.spec.is_log() && r.family != DistributionFamily::Normal {
                0.02
            } else {
                1e-3
            };
            assert!(
                ll_pct >= r.loglik - slack,
                "{}: {} below arch's {}",
                r.name,
                ll_pct,
                r.loglik
            );
            assert!(
                ll_pct <= r.loglik + 0.05,
                "{}: {} implausibly above arch's {}",
                r.name,
                ll_pct,
                r.loglik
            );
            let p = fit.params();
            let tol = 2e-3;
            assert!(
                (p.mu * 100.0 - r.mu).abs() < tol,
                "{}: mu {}",
                r.name,
                p.mu * 100.0
            );
            for (i, a) in r.alpha.iter().enumerate() {
                assert!(
                    (p.alpha[i] - a).abs() < tol,
                    "{}: alpha[{i}] {}",
                    r.name,
                    p.alpha[i]
                );
            }
            for (i, g) in r.gamma.iter().enumerate() {
                assert!(
                    (p.gamma[i] - g).abs() < tol,
                    "{}: gamma[{i}] {}",
                    r.name,
                    p.gamma[i]
                );
            }
            for (i, b) in r.beta.iter().enumerate() {
                assert!(
                    (p.beta[i] - b).abs() < tol,
                    "{}: beta[{i}] {}",
                    r.name,
                    p.beta[i]
                );
            }
            if r.spec.is_log() {
                let expected = reference_params(&r).omega - (1.0 - r.beta[0]) * 1e4_f64.ln();
                assert!(
                    (p.omega - expected).abs() < 5e-3,
                    "{}: omega {} vs {expected}",
                    r.name,
                    p.omega
                );
            } else {
                assert!(
                    (p.omega * 1e4 - r.omega).abs() < tol,
                    "{}: omega {}",
                    r.name,
                    p.omega * 1e4
                );
            }
            if let Some(nu) = r.nu {
                assert!(
                    (p.distribution.shape().unwrap() - nu).abs() < 0.05,
                    "{}: nu",
                    r.name
                );
            }
            assert!(fit.converged, "{}: did not converge", r.name);
            assert_eq!(fit.estimates.len(), p.names().len());
            // every free parameter has finite standard errors
            for e in &fit.estimates {
                assert!(
                    e.std_error.is_some(),
                    "{}: no std error for {}",
                    r.name,
                    e.name
                );
                assert!(
                    e.robust_std_error.is_some(),
                    "{}: no robust se for {}",
                    r.name,
                    e.name
                );
            }
            // standard errors are scale-consistent: refit in percent and compare
            // (three models cover the mean, the two intercept scalings and a shape)
            if !matches!(r.name, "garch11_t" | "gjr111_normal" | "egarch111_normal") {
                continue;
            }
            let pct: Vec<f64> = returns.iter().map(|r| 100.0 * r).collect();
            let fit_pct = GarchSpec::new(r.spec)
                .with_distribution(r.family)
                .with_init(VarianceInit::Fixed(r.backcast))
                .fit(&pct)
                .unwrap();
            for (a, b) in fit.estimates.iter().zip(&fit_pct.estimates) {
                let factor = match a.name.as_str() {
                    "mu" => 100.0,
                    "omega" if !r.spec.is_log() => 1e4,
                    "omega" => continue,
                    _ => 1.0,
                };
                let (sa, sb) = (a.std_error.unwrap(), b.std_error.unwrap());
                assert!(
                    (sa * factor / sb - 1.0).abs() < 0.02,
                    "{} {}: se {} vs {} (pct)",
                    r.name,
                    a.name,
                    sa * factor,
                    sb
                );
            }
        }
    }

    #[test]
    fn student_t_standard_errors_are_in_the_textbook_range_and_summary_prints() {
        let fit = GarchSpec::garch(1, 1)
            .with_distribution(DistributionFamily::StudentT)
            .fit(&fixture_returns())
            .unwrap();
        // on 1500 observations GARCH(1,1) coefficients carry standard
        // errors of a few hundredths; nu of about one
        let alpha = fit.estimate("alpha[1]").unwrap();
        let beta = fit.estimate("beta[1]").unwrap();
        let nu = fit.estimate("nu").unwrap();
        assert!(
            alpha.std_error.unwrap() > 0.01 && alpha.std_error.unwrap() < 0.06,
            "{alpha:?}"
        );
        assert!(
            beta.std_error.unwrap() > 0.01 && beta.std_error.unwrap() < 0.08,
            "{beta:?}"
        );
        assert!(
            nu.std_error.unwrap() > 0.3 && nu.std_error.unwrap() < 1.5,
            "{nu:?}"
        );
        assert!(beta.t_stat().unwrap() > 10.0);
        assert!(beta.robust_t_stat().unwrap() > 5.0);
        // the true parameters sit within about two standard errors
        assert!((alpha.value - 0.08).abs() < 2.5 * alpha.std_error.unwrap());
        assert!((beta.value - 0.90).abs() < 2.5 * beta.std_error.unwrap());
        assert!((nu.value - 5.0).abs() < 2.5 * nu.std_error.unwrap());
        let text = fit.summary();
        assert!(
            text.contains("GARCH(1,1)") && text.contains("student-t") && text.contains("alpha[1]")
        );
        assert!(
            fit.aic > fit.log_likelihood * -2.0 && fit.bic > fit.aic,
            "{text}"
        );
        assert_eq!(fit.n_params, 5);
        assert_eq!(fit.n_obs, 1500);
    }

    #[test]
    fn variance_targeting_and_zero_mean_drop_parameters() {
        let returns = fixture_returns();
        let full = GarchSpec::garch(1, 1).fit(&returns).unwrap();
        let targeted = GarchSpec::garch(1, 1)
            .with_variance_targeting(true)
            .fit(&returns)
            .unwrap();
        assert_eq!(targeted.n_params, full.n_params - 1);
        assert!(
            targeted.estimate("omega").unwrap().std_error.is_none(),
            "omega is implied"
        );
        // the implied unconditional variance is the sample variance
        let n = returns.len() as f64;
        let mean = returns.iter().sum::<f64>() / n;
        let sample_var = returns.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / (n - 1.0);
        assert!(
            (targeted.unconditional_variance().unwrap() / sample_var - 1.0).abs() < 1e-9,
            "{} vs {}",
            targeted.unconditional_variance().unwrap(),
            sample_var
        );
        assert!(targeted.log_likelihood <= full.log_likelihood + 1e-6);
        assert!(
            targeted.log_likelihood > full.log_likelihood - 5.0,
            "targeting costs little here"
        );

        let zero = GarchSpec::garch(1, 1)
            .with_mean(MeanSpec::Zero)
            .fit(&returns)
            .unwrap();
        assert_eq!(zero.params().mu, 0.0);
        assert!(zero.estimate("mu").unwrap().std_error.is_none());
        assert_eq!(zero.n_params, 3);
        // EGARCH with targeting fixes the intercept to the geometric level
        let eg = GarchSpec::egarch()
            .with_variance_targeting(true)
            .fit(&returns)
            .unwrap();
        let p = eg.params();
        assert!((p.omega - (1.0 - p.beta[0]) * sample_var.ln()).abs() < 1e-9);
        assert_eq!(eg.n_params, 4);
    }

    #[test]
    fn user_starting_values_and_rescaling_invariance() {
        let returns = fixture_returns();
        let default = GarchSpec::garch(1, 1).fit(&returns).unwrap();
        let start = GarchParams {
            mu: 0.0,
            omega: 1e-5,
            alpha: vec![0.2],
            gamma: vec![],
            beta: vec![0.5],
            distribution: Distribution::Normal,
        };
        let from_user = GarchSpec::garch(1, 1)
            .with_starting_values(start)
            .fit(&returns)
            .unwrap();
        assert!((from_user.log_likelihood - default.log_likelihood).abs() < 1e-3);
        assert!((from_user.params().beta[0] - default.params().beta[0]).abs() < 1e-3);
        // percent returns give the same model up to units
        let pct: Vec<f64> = returns.iter().map(|r| r * 100.0).collect();
        let fit_pct = GarchSpec::garch(1, 1).fit(&pct).unwrap();
        assert!((fit_pct.params().alpha[0] - default.params().alpha[0]).abs() < 1e-4);
        assert!((fit_pct.params().omega / 1e4 - default.params().omega).abs() < 1e-9);
        assert!(
            (fit_pct.log_likelihood - (default.log_likelihood - 1500.0 * 100.0_f64.ln())).abs()
                < 1e-3
        );
        // mismatched starting values are rejected up front
        let wrong = GarchParams {
            mu: 0.0,
            omega: 1e-5,
            alpha: vec![0.2, 0.1],
            gamma: vec![],
            beta: vec![0.5],
            distribution: Distribution::Normal,
        };
        assert!(GarchSpec::garch(1, 1)
            .with_starting_values(wrong)
            .fit(&returns)
            .is_err());
    }

    #[test]
    fn recovers_simulated_parameters_within_sampling_error() {
        let truth = GarchModel::new(
            VarianceSpec::gjr(),
            GarchParams {
                mu: 0.0005,
                omega: 1.5e-6,
                alpha: vec![0.03],
                gamma: vec![0.10],
                beta: vec![0.88],
                distribution: Distribution::StudentT { nu: 6.0 },
            },
        )
        .unwrap();
        let sim = truth.simulate(5000, 500, 2026).unwrap();
        let fit = GarchSpec::gjr()
            .with_distribution(DistributionFamily::StudentT)
            .fit(&sim.returns)
            .unwrap();
        let p = fit.params();
        for (name, true_value) in [
            ("alpha[1]", 0.03),
            ("gamma[1]", 0.10),
            ("beta[1]", 0.88),
            ("nu", 6.0),
            ("mu", 0.0005),
        ] {
            let e = fit.estimate(name).unwrap();
            let se = e.std_error.unwrap();
            assert!(
                (e.value - true_value).abs() < 3.0 * se.max(1e-3),
                "{name}: {} vs {true_value} (se {se})",
                e.value
            );
        }
        assert!((p.omega / 1.5e-6 - 1.0).abs() < 0.5, "omega {}", p.omega);
        assert!(fit.converged);
        // the in-sample filter tracks the true variance path
        let corr = correlation(fit.sigma2(), &sim.sigma2);
        assert!(corr > 0.9, "variance path correlation {corr}");
        // EGARCH on the same data picks up the leverage sign
        let eg = GarchSpec::egarch()
            .with_distribution(DistributionFamily::StudentT)
            .fit(&sim.returns)
            .unwrap();
        assert!(
            eg.params().gamma[0] < 0.0,
            "negative shocks raise variance: {}",
            eg.params().gamma[0]
        );
        assert!(eg.params().beta[0] > 0.9);
    }

    fn correlation(a: &[f64], b: &[f64]) -> f64 {
        let n = a.len() as f64;
        let ma = a.iter().sum::<f64>() / n;
        let mb = b.iter().sum::<f64>() / n;
        let cov: f64 = a.iter().zip(b).map(|(x, y)| (x - ma) * (y - mb)).sum();
        let va: f64 = a.iter().map(|x| (x - ma).powi(2)).sum();
        let vb: f64 = b.iter().map(|y| (y - mb).powi(2)).sum();
        cov / (va * vb).sqrt()
    }

    #[test]
    fn conditional_risk_measures_and_forecast_helpers() {
        let returns = fixture_returns();
        let fit = GarchSpec::garch(1, 1)
            .with_distribution(DistributionFamily::StudentT)
            .fit(&returns)
            .unwrap();
        let var99 = fit.conditional_var(0.99).unwrap();
        let es99 = fit.conditional_expected_shortfall(0.99).unwrap();
        let var95 = fit.conditional_var(0.95).unwrap();
        assert!(var99 > var95 && es99 > var99, "{var95} {var99} {es99}");
        // VaR = -(mu + sigma q): check against the quantile directly
        let sigma = fit.next_variance().sqrt();
        let q = fit.params().distribution.quantile(0.01);
        assert!((var99 - (-(fit.params().mu + sigma * q))).abs() < 1e-15);
        assert!(fit.conditional_var(0.5).is_err() && fit.conditional_var(1.0).is_err());
        // a one-day 99% VaR on a ~1% daily vol series is a few percent
        assert!(var99 > 0.015 && var99 < 0.05, "{var99}");
        // forecast helpers
        let fc = fit.forecast(10).unwrap();
        assert_eq!(fc.horizon(), 10);
        assert!((fc.variance[0] - fit.next_variance()).abs() < 1e-18);
        let term = fc.term_volatility(252.0).unwrap();
        assert!(term[0] > 0.1 && term[0] < 0.3, "{}", term[0]);
        let ann = fit.next_volatility_annualized(252.0).unwrap();
        assert!((ann - term[0]).abs() < 1e-12);
        let paths = fit.simulate_forward(5, 2000, 1, false).unwrap();
        assert_eq!(paths.paths(), 2000);
        let cum = paths.cumulative_returns();
        assert_eq!(cum.len(), 2000);
        // filtering a longer series continues the recursion
        let longer: Vec<f64> = returns.iter().copied().chain([0.01, -0.02]).collect();
        let f = fit.filter(&longer).unwrap();
        assert_eq!(f.sigma2.len(), 1502);
        assert!((f.sigma2[1500] - fit.next_variance()).abs() < 1e-18);
        let diag = fit.diagnostics(10).unwrap();
        assert!(
            diag.ljung_box_squared.p_value > 0.01,
            "no ARCH left: {diag:?}"
        );
    }

    #[test]
    fn conditional_var_has_nominal_coverage_on_a_long_sample() {
        let truth = GarchModel::new(
            VarianceSpec::gjr(),
            GarchParams {
                mu: 0.0003,
                omega: 1.5e-6,
                alpha: vec![0.03],
                gamma: vec![0.10],
                beta: vec![0.88],
                distribution: Distribution::StudentT { nu: 5.0 },
            },
        )
        .unwrap();
        let n = 12_000;
        let sim = truth.simulate(n, 500, 99).unwrap();
        // the true model's one-step VaR breaches 1% of the time: a pure
        // check of the quantile and of the simulation's consistency
        let q = truth.params.distribution.quantile(0.01);
        let breaches = sim
            .returns
            .iter()
            .zip(&sim.sigma2)
            .filter(|(r, v)| **r < truth.params.mu + v.sqrt() * q)
            .count();
        let rate = breaches as f64 / n as f64;
        assert!((rate - 0.01).abs() < 0.003, "true-model breach rate {rate}");
        // the fitted model inherits the coverage in sample
        let fit = GarchSpec::gjr()
            .with_distribution(DistributionFamily::StudentT)
            .fit(&sim.returns)
            .unwrap();
        let qf = fit.params().distribution.quantile(0.01);
        let fitted_breaches = sim
            .returns
            .iter()
            .zip(fit.sigma2())
            .filter(|(r, v)| **r < fit.params().mu + v.sqrt() * qf)
            .count();
        let fitted_rate = fitted_breaches as f64 / n as f64;
        assert!(
            (fitted_rate - 0.01).abs() < 0.003,
            "fitted-model breach rate {fitted_rate}"
        );
        // ES exceeds VaR, and the average breach is about the ES
        let var = fit.conditional_var(0.99).unwrap();
        let es = fit.conditional_expected_shortfall(0.99).unwrap();
        assert!(es > var);
        let sigma_next = fit.next_variance().sqrt();
        let tail_mean = fit.params().distribution.lower_tail_mean(qf);
        assert!((es - (-(fit.params().mu + sigma_next * tail_mean))).abs() < 1e-15);
        assert!(
            es / var > 1.2 && es / var < 1.8,
            "t(5) ES/VaR ratio {}",
            es / var
        );
    }

    #[test]
    fn fit_rejects_bad_series() {
        assert!(GarchSpec::garch(1, 1).fit(&[]).is_err());
        assert!(
            GarchSpec::garch(1, 1).fit(&[0.01; 50]).is_err(),
            "zero variance"
        );
        assert!(
            GarchSpec::garch(1, 1).fit(&[0.01, -0.01, 0.02]).is_err(),
            "too short"
        );
        let mut bad = fixture_returns();
        bad[10] = f64::NAN;
        assert!(GarchSpec::garch(1, 1).fit(&bad).is_err());
        assert!(GarchSpec::new(VarianceSpec::garch(0, 1))
            .fit(&fixture_returns())
            .is_err());
        assert_eq!(
            GarchSpec::gjr()
                .with_distribution(DistributionFamily::Ged)
                .n_params(),
            6
        );
        assert_eq!(GarchSpec::arch(2).with_mean(MeanSpec::Zero).n_params(), 3);
    }

    #[test]
    fn transform_round_trips() {
        for spec in [
            VarianceSpec::garch(2, 1),
            VarianceSpec::Gjr { p: 2, o: 1, q: 2 },
            VarianceSpec::egarch(),
        ] {
            let t = Transform {
                spec,
                mean: MeanSpec::Constant,
                family: DistributionFamily::StudentT,
                targeting: false,
                sample_var: 1.0,
            };
            let (p, o, q) = spec.orders();
            let params = GarchParams {
                mu: 0.1,
                omega: if spec.is_log() { -0.2 } else { 0.05 },
                alpha: (0..p).map(|i| 0.03 + 0.01 * i as f64).collect(),
                gamma: (0..o)
                    .map(|i| {
                        if spec.is_log() {
                            -0.1
                        } else {
                            0.05 + 0.01 * i as f64
                        }
                    })
                    .collect(),
                beta: (0..q).map(|j| 0.8 / q as f64 - 0.05 * j as f64).collect(),
                distribution: Distribution::StudentT { nu: 7.0 },
            };
            let back = t.to_params(&t.to_theta(&params));
            for (a, b) in params.to_vec().iter().zip(back.to_vec()) {
                assert!((a - b).abs() < 1e-9, "{spec:?}: {a} vs {b}");
            }
            assert_eq!(
                t.to_theta(&params).len(),
                GarchSpec::new(spec)
                    .with_distribution(DistributionFamily::StudentT)
                    .n_params()
            );
        }
    }
}
