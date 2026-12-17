//! Variance forecast containers: the term structure of expected
//! variance from a fitted model, and the simulated continuation paths
//! behind the Monte Carlo and bootstrap methods.

use serde::{Deserialize, Serialize};

use crate::core::errors::RustyQLibError;

/// How multi-step variance forecasts are formed.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum ForecastMethod {
    /// Closed-form expectations (exact where available, see
    /// [`GarchModel::forecast`](super::garch::GarchModel::forecast)).
    Analytic,
    /// Monte Carlo over `paths` continuations with shocks drawn from
    /// the fitted innovation law, deterministic per `seed`.
    Simulation { paths: usize, seed: u64 },
    /// Monte Carlo with shocks resampled from the standardized
    /// residuals — distribution-free, keeps the empirical skew and
    /// kurtosis the parametric law may miss.
    Bootstrap { paths: usize, seed: u64 },
}

/// `E_T[sigma2_{T+h}]` for `h = 1..=horizon`, per period, after the last
/// observation of the fitted sample.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VarianceForecast {
    /// Expected variance per period, `variance[h - 1]` for step `h`.
    pub variance: Vec<f64>,
    /// Expected return per period (the model's conditional mean).
    pub mean: f64,
    /// The method that produced it.
    pub method: ForecastMethod,
}

impl VarianceForecast {
    /// Number of forecast periods.
    pub fn horizon(&self) -> usize {
        self.variance.len()
    }

    /// Per-period expected volatility `sqrt(E[sigma2_{T+h}])`.
    pub fn volatility(&self) -> Vec<f64> {
        self.variance.iter().map(|v| v.sqrt()).collect()
    }

    /// Per-period volatility annualized by `periods_per_year`.
    pub fn annualized_volatility(&self, periods_per_year: f64) -> Result<Vec<f64>, RustyQLibError> {
        validate_periods(periods_per_year)?;
        Ok(self
            .variance
            .iter()
            .map(|v| (v * periods_per_year).sqrt())
            .collect())
    }

    /// Cumulative variance of the `h`-period return, `sum_{k<=h}
    /// E[sigma2_{T+k}]`, for each `h`.
    pub fn cumulative_variance(&self) -> Vec<f64> {
        self.variance
            .iter()
            .scan(0.0, |acc, v| {
                *acc += v;
                Some(*acc)
            })
            .collect()
    }

    /// The forecast **term structure** of volatility: the annualized
    /// volatility of the `h`-period return,
    /// `sqrt(periods_per_year * cumulative_variance_h / h)` — the
    /// number to put next to an implied volatility of the same tenor.
    pub fn term_volatility(&self, periods_per_year: f64) -> Result<Vec<f64>, RustyQLibError> {
        validate_periods(periods_per_year)?;
        Ok(self
            .cumulative_variance()
            .iter()
            .enumerate()
            .map(|(i, cum)| (periods_per_year * cum / (i + 1) as f64).sqrt())
            .collect())
    }
}

/// Simulated continuations beyond a fitted sample: `paths x horizon`
/// returns and conditional variances.
#[derive(Debug, Clone, PartialEq)]
pub struct ForwardPaths {
    /// `returns[path][h - 1]`: the simulated return in period `h`.
    pub returns: Vec<Vec<f64>>,
    /// `sigma2[path][h - 1]`: the conditional variance in period `h`.
    pub sigma2: Vec<Vec<f64>>,
}

impl ForwardPaths {
    /// Number of simulated paths.
    pub fn paths(&self) -> usize {
        self.returns.len()
    }

    /// Forecast horizon in periods.
    pub fn horizon(&self) -> usize {
        self.returns.first().map_or(0, Vec::len)
    }

    /// The cross-path mean variance per period: the simulated variance
    /// forecast.
    pub fn mean_variance(&self) -> Vec<f64> {
        let h = self.horizon();
        let mut out = vec![0.0; h];
        for path in &self.sigma2 {
            for (o, v) in out.iter_mut().zip(path) {
                *o += v;
            }
        }
        let n = self.paths().max(1) as f64;
        out.iter_mut().for_each(|o| *o /= n);
        out
    }

    /// The cumulative return of each path over the whole horizon — the
    /// sample a multi-period VaR or Expected Shortfall is read from
    /// (e.g. with [`historical_var`](crate::risk::historical_var)).
    pub fn cumulative_returns(&self) -> Vec<f64> {
        self.returns.iter().map(|path| path.iter().sum()).collect()
    }

    /// The cumulative return of each path up to and including step `h`
    /// (1-based). Errors when `h` exceeds the horizon.
    pub fn cumulative_returns_at(&self, h: usize) -> Result<Vec<f64>, RustyQLibError> {
        if h == 0 || h > self.horizon() {
            return Err(RustyQLibError::invalid_input(
                "h",
                format!("step must be in 1..={}, got {h}", self.horizon()),
            ));
        }
        Ok(self
            .returns
            .iter()
            .map(|path| path[..h].iter().sum())
            .collect())
    }
}

/// Reject a `periods_per_year` scaling that is not finite and positive.
pub(crate) fn validate_periods(periods_per_year: f64) -> Result<(), RustyQLibError> {
    if !(periods_per_year.is_finite() && periods_per_year > 0.0) {
        return Err(RustyQLibError::invalid_input(
            "periods_per_year",
            format!("must be finite and positive, got {periods_per_year}"),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn term_structure_and_cumulative_variance() {
        let fc = VarianceForecast {
            variance: vec![4.0, 2.0, 3.0],
            mean: 0.0,
            method: ForecastMethod::Analytic,
        };
        assert_eq!(fc.horizon(), 3);
        assert_eq!(fc.volatility(), vec![2.0, 2.0_f64.sqrt(), 3.0_f64.sqrt()]);
        assert_eq!(fc.cumulative_variance(), vec![4.0, 6.0, 9.0]);
        let term = fc.term_volatility(1.0).unwrap();
        assert!((term[0] - 2.0).abs() < 1e-15);
        assert!((term[1] - 3.0_f64.sqrt()).abs() < 1e-15);
        assert!((term[2] - 3.0_f64.sqrt()).abs() < 1e-15);
        let ann = fc.annualized_volatility(252.0).unwrap();
        assert!((ann[0] - (4.0 * 252.0_f64).sqrt()).abs() < 1e-12);
        assert!(fc.term_volatility(0.0).is_err());
        assert!(fc.annualized_volatility(f64::NAN).is_err());
    }

    #[test]
    fn forward_paths_aggregate_across_paths() {
        let paths = ForwardPaths {
            returns: vec![vec![0.01, -0.02, 0.03], vec![-0.01, 0.0, 0.01]],
            sigma2: vec![vec![1.0, 2.0, 3.0], vec![3.0, 2.0, 1.0]],
        };
        assert_eq!(paths.paths(), 2);
        assert_eq!(paths.horizon(), 3);
        assert_eq!(paths.mean_variance(), vec![2.0, 2.0, 2.0]);
        let cum = paths.cumulative_returns();
        assert!((cum[0] - 0.02).abs() < 1e-15 && cum[1].abs() < 1e-15);
        let at2 = paths.cumulative_returns_at(2).unwrap();
        assert!((at2[0] + 0.01).abs() < 1e-15 && (at2[1] + 0.01).abs() < 1e-15);
        assert!(paths.cumulative_returns_at(0).is_err());
        assert!(paths.cumulative_returns_at(4).is_err());
        let empty = ForwardPaths {
            returns: vec![],
            sigma2: vec![],
        };
        assert_eq!(empty.horizon(), 0);
        assert!(empty.mean_variance().is_empty());
    }
}
