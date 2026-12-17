//! The HAR-RV model of Corsi (2009): realized variance regressed on its
//! own daily, weekly and monthly averages,
//!
//! `RV_t = c + b_d RV_{t-1} + b_w mean(RV_{t-5..t-1}) + b_m
//! mean(RV_{t-22..t-1}) + e_t`,
//!
//! a three-coefficient approximation to long memory that is fitted by
//! ordinary least squares in microseconds and, given a realized measure
//! from intraday data or ranges, forecasts volatility better than the
//! GARCH family on most liquid stocks and indices (Andersen, Bollerslev
//! & Diebold 2007; Corsi 2009). The log-HAR variant regresses `ln RV` and converts
//! back with the lognormal bias correction `exp(f + s^2 / 2)`.
//!
//! Multi-step forecasts are iterated: each forecast is appended to the
//! history and the regressors recomputed.

use serde::{Deserialize, Serialize};

use crate::core::errors::RustyQLibError;

use super::garch::validate_series;
use super::ols::ols;

/// The HAR specification: the averaging windows (in periods, strictly
/// increasing) and whether to model the log of the realized variance.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HarSpec {
    /// Averaging windows, e.g. `[1, 5, 22]` for daily / weekly / monthly.
    pub lags: Vec<usize>,
    /// Regress `ln RV` instead of `RV`.
    pub log: bool,
}

impl Default for HarSpec {
    fn default() -> Self {
        Self::standard()
    }
}

impl HarSpec {
    /// Corsi's daily / weekly / monthly windows `[1, 5, 22]` on levels.
    pub fn standard() -> Self {
        Self {
            lags: vec![1, 5, 22],
            log: false,
        }
    }

    /// `[1, 5, 22]` on log realized variance.
    pub fn log_har() -> Self {
        Self {
            lags: vec![1, 5, 22],
            log: true,
        }
    }

    /// Custom windows on levels.
    pub fn new(lags: Vec<usize>) -> Self {
        Self { lags, log: false }
    }

    pub fn with_log(mut self, log: bool) -> Self {
        self.log = log;
        self
    }

    fn validate(&self) -> Result<(), RustyQLibError> {
        if self.lags.is_empty() {
            return Err(RustyQLibError::invalid_input(
                "lags",
                "need at least one window",
            ));
        }
        if self.lags[0] == 0 || self.lags.windows(2).any(|w| w[1] <= w[0]) {
            return Err(RustyQLibError::invalid_input(
                "lags",
                format!(
                    "windows must be positive and strictly increasing, got {:?}",
                    self.lags
                ),
            ));
        }
        Ok(())
    }

    /// The longest window.
    pub fn max_lag(&self) -> usize {
        *self.lags.last().unwrap_or(&0)
    }

    /// Number of coefficients, intercept included.
    pub fn n_params(&self) -> usize {
        self.lags.len() + 1
    }

    /// The transformed series the regression runs on.
    fn transform(&self, rv: &[f64]) -> Result<Vec<f64>, RustyQLibError> {
        validate_series("realized_variance", rv)?;
        if let Some((i, v)) = rv.iter().enumerate().find(|(_, v)| **v <= 0.0) {
            if self.log || *v < 0.0 {
                return Err(RustyQLibError::invalid_input(
                    "realized_variance",
                    format!("realized variances must be positive, series[{i}] = {v}"),
                ));
            }
        }
        Ok(if self.log {
            rv.iter().map(|v| v.ln()).collect()
        } else {
            rv.to_vec()
        })
    }

    /// Regressor row for target index `t` of the transformed series:
    /// intercept, then the trailing means over each window.
    fn regressors(&self, y: &[f64], t: usize) -> Vec<f64> {
        let mut row = Vec::with_capacity(self.lags.len() + 1);
        row.push(1.0);
        for &l in &self.lags {
            row.push(y[t - l..t].iter().sum::<f64>() / l as f64);
        }
        row
    }

    /// Fit by OLS on a realized-variance series (one value per period,
    /// strictly positive for the log variant). Errors on a series
    /// shorter than the longest window plus the coefficients.
    pub fn fit(&self, rv: &[f64]) -> Result<HarFit, RustyQLibError> {
        self.validate()?;
        let y = self.transform(rv)?;
        let m = self.max_lag();
        let n = y.len();
        if n < m + self.n_params() + 2 {
            return Err(RustyQLibError::invalid_input(
                "realized_variance",
                format!(
                    "need at least {} observations for windows up to {m}, got {n}",
                    m + self.n_params() + 2
                ),
            ));
        }
        let rows: Vec<Vec<f64>> = (m..n).map(|t| self.regressors(&y, t)).collect();
        let fit = ols(&rows, &y[m..])?;
        let fitted = if self.log {
            let half = 0.5 * fit.sigma2;
            fit.fitted.iter().map(|f| (f + half).exp()).collect()
        } else {
            fit.fitted.clone()
        };
        Ok(HarFit {
            spec: self.clone(),
            coefficients: fit.coef.clone(),
            std_errors: fit.std_errors(),
            residual_variance: fit.sigma2,
            r_squared: fit.r_squared,
            n_obs: fit.n,
            series: rv.to_vec(),
            fitted,
        })
    }
}

/// A fitted HAR model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HarFit {
    pub spec: HarSpec,
    /// Intercept first, then one coefficient per window in order.
    pub coefficients: Vec<f64>,
    /// Classical OLS standard errors, aligned with `coefficients`.
    pub std_errors: Vec<f64>,
    /// Residual variance (of the log series for log-HAR).
    pub residual_variance: f64,
    pub r_squared: f64,
    /// Regression rows used (`n - max_lag`).
    pub n_obs: usize,
    /// The realized-variance series the model was fitted on.
    pub series: Vec<f64>,
    /// In-sample fitted variances aligned with `series[max_lag..]`
    /// (bias-corrected for log-HAR).
    pub fitted: Vec<f64>,
}

impl HarFit {
    /// Sum of the window coefficients: the persistence of the implied
    /// autoregression (below one for a mean-reverting fit).
    pub fn persistence(&self) -> f64 {
        self.coefficients[1..].iter().sum()
    }

    /// `coefficient / std_error` per coefficient.
    pub fn t_stats(&self) -> Vec<f64> {
        self.coefficients
            .iter()
            .zip(&self.std_errors)
            .map(|(c, s)| if *s > 0.0 { c / s } else { f64::NAN })
            .collect()
    }

    /// Iterated forecasts `h = 1..=horizon` from the end of a
    /// realized-variance history (the fitted series by default, see
    /// [`forecast_from`](Self::forecast_from)).
    pub fn forecast(&self, horizon: usize) -> Result<Vec<f64>, RustyQLibError> {
        self.forecast_from(&self.series, horizon)
    }

    /// Iterated forecasts from an arbitrary history (at least the longest
    /// window long) with the fitted coefficients — the rolling
    /// evaluation entry point.
    pub fn forecast_from(&self, rv: &[f64], horizon: usize) -> Result<Vec<f64>, RustyQLibError> {
        if horizon == 0 {
            return Err(RustyQLibError::invalid_input(
                "horizon",
                "must be at least one period",
            ));
        }
        let mut y = self.spec.transform(rv)?;
        let m = self.spec.max_lag();
        if y.len() < m {
            return Err(RustyQLibError::invalid_input(
                "realized_variance",
                format!("need at least {m} observations of history, got {}", y.len()),
            ));
        }
        // level forecasts are floored at a sliver of the sample mean so a
        // QLIKE evaluation never divides by zero
        let floor = 1e-6 * rv.iter().sum::<f64>() / rv.len() as f64;
        let half = 0.5 * self.residual_variance;
        let mut out = Vec::with_capacity(horizon);
        for _ in 0..horizon {
            let row = self.spec.regressors(&y, y.len());
            let f: f64 = row.iter().zip(&self.coefficients).map(|(x, b)| x * b).sum();
            y.push(f);
            out.push(if self.spec.log {
                (f + half).exp()
            } else {
                f.max(floor)
            });
        }
        Ok(out)
    }

    /// The one-step-ahead forecast after the fitted series.
    pub fn next_variance(&self) -> f64 {
        self.forecast(1).map_or(f64::NAN, |f| f[0])
    }

    /// A printable summary.
    pub fn summary(&self) -> String {
        let mut s = format!(
            "{}HAR-RV windows {:?} | {} regression rows | R^2 {:.4} | residual variance {:.4e}\n",
            if self.spec.log { "log-" } else { "" },
            self.spec.lags,
            self.n_obs,
            self.r_squared,
            self.residual_variance
        );
        let names = std::iter::once("intercept".to_string())
            .chain(self.spec.lags.iter().map(|l| format!("mean[{l}]")));
        for ((name, c), (se, t)) in names
            .zip(&self.coefficients)
            .zip(self.std_errors.iter().zip(self.t_stats()))
        {
            s += &format!("{name:<12} {c:>14.6e} {se:>12.4e} {t:>8.2}\n");
        }
        s += &format!(
            "persistence {:.4}  next variance {:.6e}\n",
            self.persistence(),
            self.next_variance()
        );
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::montecarlo::path_rng;
    use rand::Rng;

    /// A realized-variance series generated by an exact HAR recursion
    /// with a tiny noise, so OLS must recover the coefficients.
    fn har_series(n: usize, noise: f64, seed: u64) -> Vec<f64> {
        let (c, bd, bw, bm) = (0.1, 0.35, 0.3, 0.25);
        let mut rng = path_rng(seed, 0);
        let mut rv = vec![1.0; 22];
        for t in 22..n {
            let d = rv[t - 1];
            let w = rv[t - 5..t].iter().sum::<f64>() / 5.0;
            let m = rv[t - 22..t].iter().sum::<f64>() / 22.0;
            let e: f64 = rng.sample(rand_distr::StandardNormal);
            rv.push((c + bd * d + bw * w + bm * m + noise * e).max(1e-3));
        }
        rv
    }

    #[test]
    fn recovers_har_coefficients_and_forecasts_by_iteration() {
        let rv = har_series(3000, 0.05, 1);
        let fit = HarSpec::standard().fit(&rv).unwrap();
        let c = &fit.coefficients;
        assert!(
            (c[0] - 0.1).abs() < 0.02 && (c[1] - 0.35).abs() < 0.04,
            "{c:?}"
        );
        assert!(
            (c[2] - 0.3).abs() < 0.08 && (c[3] - 0.25).abs() < 0.12,
            "{c:?}"
        );
        assert!(fit.r_squared > 0.4, "{}", fit.r_squared);
        assert_eq!(fit.n_obs, 3000 - 22);
        assert_eq!(fit.fitted.len(), fit.n_obs);
        assert!(fit.persistence() < 1.0 && fit.persistence() > 0.8);
        assert!(fit.t_stats()[1] > 10.0);
        // one-step forecast equals the regression applied to the tail
        let n = rv.len();
        let d = rv[n - 1];
        let w = rv[n - 5..].iter().sum::<f64>() / 5.0;
        let m = rv[n - 22..].iter().sum::<f64>() / 22.0;
        let expected = c[0] + c[1] * d + c[2] * w + c[3] * m;
        let fc = fit.forecast(30).unwrap();
        assert!((fc[0] - expected).abs() < 1e-12);
        assert!((fit.next_variance() - expected).abs() < 1e-12);
        // long-run forecast converges to the unconditional mean c / (1 - persistence)
        let far = fit.forecast(2000).unwrap();
        let uncond = c[0] / (1.0 - fit.persistence());
        assert!(
            (far[1999] / uncond - 1.0).abs() < 1e-6,
            "{} vs {uncond}",
            far[1999]
        );
        // forecasting from a different history uses the same coefficients
        let alt = fit.forecast_from(&rv[..100], 1).unwrap();
        let d = rv[99];
        let w = rv[95..100].iter().sum::<f64>() / 5.0;
        let m = rv[78..100].iter().sum::<f64>() / 22.0;
        assert!((alt[0] - (c[0] + c[1] * d + c[2] * w + c[3] * m)).abs() < 1e-12);
        assert!(fit.summary().contains("HAR-RV"));
    }

    #[test]
    fn log_har_applies_the_lognormal_correction() {
        let rv = har_series(2000, 0.08, 3);
        let fit = HarSpec::log_har().fit(&rv).unwrap();
        assert!(fit.spec.log);
        let n = rv.len();
        let ln: Vec<f64> = rv.iter().map(|v| v.ln()).collect();
        let c = &fit.coefficients;
        let d = ln[n - 1];
        let w = ln[n - 5..].iter().sum::<f64>() / 5.0;
        let m = ln[n - 22..].iter().sum::<f64>() / 22.0;
        let f = c[0] + c[1] * d + c[2] * w + c[3] * m;
        let fc = fit.forecast(2).unwrap();
        assert!((fc[0] - (f + 0.5 * fit.residual_variance).exp()).abs() < 1e-12);
        assert!(fc[1] > 0.0);
        // fitted values are corrected the same way
        assert!(fit.fitted.iter().all(|v| *v > 0.0));
        // in-sample mean of fitted values is close to the mean of the series
        let mean_fit = fit.fitted.iter().sum::<f64>() / fit.fitted.len() as f64;
        let mean_rv = rv[22..].iter().sum::<f64>() / (rv.len() - 22) as f64;
        assert!(
            (mean_fit / mean_rv - 1.0).abs() < 0.05,
            "{mean_fit} vs {mean_rv}"
        );
        assert!(fit.summary().starts_with("log-HAR-RV"));
    }

    #[test]
    fn validation_of_specs_and_series() {
        let rv = har_series(300, 0.05, 2);
        assert!(HarSpec::new(vec![]).fit(&rv).is_err());
        assert!(HarSpec::new(vec![0, 5]).fit(&rv).is_err());
        assert!(HarSpec::new(vec![5, 5]).fit(&rv).is_err());
        assert!(HarSpec::new(vec![5, 1]).fit(&rv).is_err());
        assert!(HarSpec::standard().fit(&rv[..20]).is_err(), "too short");
        let mut neg = rv.clone();
        neg[10] = -1.0;
        assert!(HarSpec::standard().fit(&neg).is_err());
        let mut zero = rv.clone();
        zero[10] = 0.0;
        assert!(
            HarSpec::standard().fit(&zero).is_ok(),
            "zero is fine on levels"
        );
        assert!(HarSpec::log_har().fit(&zero).is_err(), "but not in logs");
        let fit = HarSpec::new(vec![1, 10]).fit(&rv).unwrap();
        assert_eq!(fit.coefficients.len(), 3);
        assert!(fit.forecast(0).is_err());
        assert!(
            fit.forecast_from(&rv[..5], 1).is_err(),
            "history shorter than the window"
        );
        assert_eq!(HarSpec::default(), HarSpec::standard());
        assert_eq!(HarSpec::standard().max_lag(), 22);
        assert_eq!(HarSpec::standard().with_log(true), HarSpec::log_har());
    }
}
