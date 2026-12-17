//! Realized measures: model-free variance estimators built from
//! intraday returns or from OHLC bars, far more efficient than the
//! squared daily return they replace as the proxy for "the variance
//! that actually happened". They feed the realized-measure models
//! ([`har`](super::har), [`realized_garch`](super::realized_garch)) and
//! the forecast evaluation losses.
//!
//! **Intraday-return estimators** (one trading day of `m` returns):
//!
//! - [`realized_variance`]: `sum r_i^2`, the integrated variance plus
//!   jumps (Andersen & Bollerslev 1998);
//! - [`bipower_variation`]: `(pi/2) m/(m-1) sum |r_i||r_{i-1}|`, robust
//!   to jumps (Barndorff-Nielsen & Shephard 2004);
//! - [`jump_variation`]: `max(RV - BPV, 0)`, the jump contribution;
//! - [`realized_semivariance`]: the squared negative and positive
//!   returns separately (Barndorff-Nielsen, Kinnebrock & Shephard 2010).
//!
//! **Range-based estimators** from [`OhlcBar`]s: Parkinson (1980),
//! Garman-Klass (1980), Rogers-Satchell (1991) and Yang-Zhang (2000),
//! each a per-bar variance several times as efficient as the
//! close-to-close squared return. Yang-Zhang is a window estimator
//! (it uses the dispersion of overnight and open-to-close returns
//! across bars), so it has no per-bar series.

use serde::{Deserialize, Serialize};

use crate::core::errors::RustyQLibError;

use super::forecast::validate_periods;
use super::garch::validate_series;

/// Realized variance of one period from its intraday returns:
/// `sum r_i^2`.
pub fn realized_variance(intraday_returns: &[f64]) -> Result<f64, RustyQLibError> {
    validate_series("intraday_returns", intraday_returns)?;
    Ok(intraday_returns.iter().map(|r| r * r).sum())
}

/// Realized variance of each period in a sequence of intraday return
/// sets, e.g. one `Vec` per trading day.
pub fn realized_variance_series(periods: &[Vec<f64>]) -> Result<Vec<f64>, RustyQLibError> {
    if periods.is_empty() {
        return Err(RustyQLibError::invalid_input("periods", "no periods given"));
    }
    periods.iter().map(|day| realized_variance(day)).collect()
}

/// Jump-robust bipower variation `(pi/2) (m/(m-1)) sum_{i>=2}
/// |r_i||r_{i-1}|`; needs at least two returns.
pub fn bipower_variation(intraday_returns: &[f64]) -> Result<f64, RustyQLibError> {
    validate_series("intraday_returns", intraday_returns)?;
    let m = intraday_returns.len();
    if m < 2 {
        return Err(RustyQLibError::invalid_input(
            "intraday_returns",
            "bipower variation needs at least two returns",
        ));
    }
    let sum: f64 = intraday_returns
        .windows(2)
        .map(|w| w[0].abs() * w[1].abs())
        .sum();
    Ok(std::f64::consts::FRAC_PI_2 * (m as f64 / (m as f64 - 1.0)) * sum)
}

/// The jump component `max(RV - BPV, 0)`.
pub fn jump_variation(intraday_returns: &[f64]) -> Result<f64, RustyQLibError> {
    let rv = realized_variance(intraday_returns)?;
    let bpv = bipower_variation(intraday_returns)?;
    Ok((rv - bpv).max(0.0))
}

/// Realized semivariances `(negative, positive)`: the squared returns
/// below and above zero, summing to the realized variance.
pub fn realized_semivariance(intraday_returns: &[f64]) -> Result<(f64, f64), RustyQLibError> {
    validate_series("intraday_returns", intraday_returns)?;
    Ok(intraday_returns.iter().fold((0.0, 0.0), |(neg, pos), r| {
        if *r < 0.0 {
            (neg + r * r, pos)
        } else {
            (neg, pos + r * r)
        }
    }))
}

/// One price bar: open, high, low and close, all strictly positive with
/// `low <= min(open, close)` and `max(open, close) <= high`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OhlcBar {
    pub open: f64,
    pub high: f64,
    pub low: f64,
    pub close: f64,
}

impl OhlcBar {
    pub fn new(open: f64, high: f64, low: f64, close: f64) -> Self {
        Self {
            open,
            high,
            low,
            close,
        }
    }

    fn validate(&self, i: usize) -> Result<(), RustyQLibError> {
        let ok = [self.open, self.high, self.low, self.close]
            .iter()
            .all(|v| v.is_finite() && *v > 0.0)
            && self.low <= self.open.min(self.close)
            && self.high >= self.open.max(self.close);
        if ok {
            Ok(())
        } else {
            Err(RustyQLibError::invalid_input(
                "bars",
                format!(
                    "bar {i} is not a valid OHLC bar (positive, low <= open/close <= high): {self:?}"
                ),
            ))
        }
    }

    /// `ln(high / open)`.
    fn u(&self) -> f64 {
        (self.high / self.open).ln()
    }

    /// `ln(low / open)`.
    fn d(&self) -> f64 {
        (self.low / self.open).ln()
    }

    /// `ln(close / open)`.
    fn c(&self) -> f64 {
        (self.close / self.open).ln()
    }
}

/// Which range-based variance estimator to apply to OHLC bars.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RangeEstimator {
    /// `ln(H/L)^2 / (4 ln 2)` — the high-low range only; biased down
    /// by discrete sampling, ignores opening jumps.
    Parkinson,
    /// `0.5 (u - d)^2 - (2 ln 2 - 1) c^2` — adds the close; about eight
    /// times as efficient as close-to-close under continuous paths.
    GarmanKlass,
    /// `u (u - c) + d (d - c)` — drift-independent.
    RogersSatchell,
    /// `sigma2_overnight + k sigma2_open_to_close + (1 - k)
    /// sigma2_RS` over the window — drift-independent and handles
    /// opening jumps; the minimum-variance combination.
    YangZhang,
}

impl RangeEstimator {
    fn per_bar(&self, bar: &OhlcBar) -> f64 {
        let (u, d, c) = (bar.u(), bar.d(), bar.c());
        match self {
            RangeEstimator::Parkinson => {
                let range = (bar.high / bar.low).ln();
                range * range / (4.0 * std::f64::consts::LN_2)
            }
            RangeEstimator::GarmanKlass => {
                0.5 * (u - d) * (u - d) - (2.0 * std::f64::consts::LN_2 - 1.0) * c * c
            }
            RangeEstimator::RogersSatchell => u * (u - c) + d * (d - c),
            RangeEstimator::YangZhang => {
                unreachable!("window estimator, handled in range_variance")
            }
        }
    }

    /// The estimator's display name.
    pub fn name(&self) -> &'static str {
        match self {
            RangeEstimator::Parkinson => "Parkinson",
            RangeEstimator::GarmanKlass => "Garman-Klass",
            RangeEstimator::RogersSatchell => "Rogers-Satchell",
            RangeEstimator::YangZhang => "Yang-Zhang",
        }
    }
}

fn validate_bars(bars: &[OhlcBar]) -> Result<(), RustyQLibError> {
    if bars.is_empty() {
        return Err(RustyQLibError::invalid_input("bars", "no bars given"));
    }
    bars.iter().enumerate().try_for_each(|(i, b)| b.validate(i))
}

/// Per-bar variance estimates for the per-bar estimators (Parkinson,
/// Garman-Klass, Rogers-Satchell) — the realized-measure input to HAR
/// when intraday returns are unavailable. Errors for Yang-Zhang, which
/// is defined over a window only.
pub fn range_variance_series(
    bars: &[OhlcBar],
    estimator: RangeEstimator,
) -> Result<Vec<f64>, RustyQLibError> {
    validate_bars(bars)?;
    if estimator == RangeEstimator::YangZhang {
        return Err(RustyQLibError::invalid_input(
            "estimator",
            "Yang-Zhang is a window estimator with no per-bar series; use range_variance",
        ));
    }
    Ok(bars.iter().map(|b| estimator.per_bar(b)).collect())
}

/// The per-bar variance estimated over a window of bars: the mean of
/// the per-bar estimates, or the Yang-Zhang combination (needs at least
/// three bars).
pub fn range_variance(bars: &[OhlcBar], estimator: RangeEstimator) -> Result<f64, RustyQLibError> {
    validate_bars(bars)?;
    let n = bars.len();
    if estimator != RangeEstimator::YangZhang {
        return Ok(bars.iter().map(|b| estimator.per_bar(b)).sum::<f64>() / n as f64);
    }
    if n < 3 {
        return Err(RustyQLibError::invalid_input(
            "bars",
            format!("Yang-Zhang needs at least three bars, got {n}"),
        ));
    }
    // overnight (close-to-open) returns, n - 1 of them
    let overnight: Vec<f64> = bars
        .windows(2)
        .map(|w| (w[1].open / w[0].close).ln())
        .collect();
    let open_close: Vec<f64> = bars.iter().map(OhlcBar::c).collect();
    let var_o = sample_variance(&overnight);
    let var_c = sample_variance(&open_close);
    let var_rs = bars
        .iter()
        .map(|b| RangeEstimator::RogersSatchell.per_bar(b))
        .sum::<f64>()
        / n as f64;
    let k = 0.34 / (1.34 + (n as f64 + 1.0) / (n as f64 - 1.0));
    Ok(var_o + k * var_c + (1.0 - k) * var_rs)
}

/// Annualized volatility from a window of bars: `sqrt(range_variance *
/// periods_per_year)`.
pub fn range_volatility(
    bars: &[OhlcBar],
    estimator: RangeEstimator,
    periods_per_year: f64,
) -> Result<f64, RustyQLibError> {
    validate_periods(periods_per_year)?;
    Ok((range_variance(bars, estimator)? * periods_per_year).sqrt())
}

/// Close-to-close log returns of a bar series (`n - 1` values).
pub fn close_to_close_returns(bars: &[OhlcBar]) -> Result<Vec<f64>, RustyQLibError> {
    validate_bars(bars)?;
    Ok(bars
        .windows(2)
        .map(|w| (w[1].close / w[0].close).ln())
        .collect())
}

fn sample_variance(x: &[f64]) -> f64 {
    let n = x.len() as f64;
    if n < 2.0 {
        return 0.0;
    }
    let mean = x.iter().sum::<f64>() / n;
    x.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (n - 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::montecarlo::path_rng;
    use rand::Rng;

    #[test]
    fn intraday_measures_match_hand_computations() {
        let r = [0.01, -0.02, 0.015, -0.005];
        let rv = realized_variance(&r).unwrap();
        assert!((rv - (1e-4 + 4e-4 + 2.25e-4 + 0.25e-4)).abs() < 1e-18);
        let bpv = bipower_variation(&r).unwrap();
        let expect = std::f64::consts::FRAC_PI_2 * (4.0 / 3.0) * (2e-4 + 3e-4 + 0.75e-4);
        assert!((bpv - expect).abs() < 1e-18);
        let (neg, pos) = realized_semivariance(&r).unwrap();
        assert!((neg - 4.25e-4).abs() < 1e-18 && (pos - 3.25e-4).abs() < 1e-18);
        assert!((neg + pos - rv).abs() < 1e-18);
        assert!((jump_variation(&r).unwrap() - (rv - bpv).max(0.0)).abs() < 1e-18);
        let series = realized_variance_series(&[vec![0.01, 0.02], vec![0.03]]).unwrap();
        assert!((series[0] - 5e-4).abs() < 1e-18 && (series[1] - 9e-4).abs() < 1e-18);
        assert!(realized_variance(&[]).is_err());
        assert!(bipower_variation(&[0.01]).is_err());
        assert!(realized_variance(&[0.01, f64::NAN]).is_err());
        assert!(realized_variance_series(&[]).is_err());
    }

    #[test]
    fn bipower_is_unbiased_without_jumps_and_robust_with_them() {
        // Brownian intraday returns: RV and BPV both estimate sigma2;
        // a single jump inflates RV but not BPV
        let sigma2 = 1e-4;
        let m = 390;
        let mut rng = path_rng(5, 0);
        let (mut rv_sum, mut bpv_sum, mut rv_jump_sum, mut bpv_jump_sum) = (0.0, 0.0, 0.0, 0.0);
        let days = 400;
        for _ in 0..days {
            let mut r: Vec<f64> = (0..m)
                .map(|_| {
                    (sigma2 / m as f64).sqrt() * rng.sample::<f64, _>(rand_distr::StandardNormal)
                })
                .collect();
            rv_sum += realized_variance(&r).unwrap();
            bpv_sum += bipower_variation(&r).unwrap();
            r[200] += 0.02; // a 2% jump
            rv_jump_sum += realized_variance(&r).unwrap();
            bpv_jump_sum += bipower_variation(&r).unwrap();
        }
        let d = days as f64;
        assert!((rv_sum / d / sigma2 - 1.0).abs() < 0.03, "{}", rv_sum / d);
        assert!((bpv_sum / d / sigma2 - 1.0).abs() < 0.03, "{}", bpv_sum / d);
        assert!(rv_jump_sum / d > 4.0 * sigma2, "RV picks up the jump");
        // BPV is only asymptotically jump-free: with 390 returns the two
        // cross terms touching a 40-sigma jump still add ~25%
        assert!(
            (bpv_jump_sum / d / sigma2 - 1.0) < 0.35,
            "BPV mostly ignores it: {}",
            bpv_jump_sum / d
        );
        assert!(bpv_jump_sum < 0.4 * rv_jump_sum);
    }

    #[test]
    fn range_estimators_recover_the_diffusion_variance_more_efficiently() {
        // simulate 400 days of a driftless GBM on a fine intraday grid,
        // build OHLC bars, and compare estimators against sigma2
        let sigma = 0.2 / 252.0_f64.sqrt();
        let steps = 2_000;
        let mut rng = path_rng(17, 0);
        let mut price = 100.0_f64;
        let mut bars = Vec::new();
        for _ in 0..400 {
            let open = price;
            let (mut high, mut low) = (open, open);
            for _ in 0..steps {
                price *= (sigma / (steps as f64).sqrt()
                    * rng.sample::<f64, _>(rand_distr::StandardNormal))
                .exp();
                high = high.max(price);
                low = low.min(price);
            }
            bars.push(OhlcBar::new(open, high, low, price));
        }
        let cc = close_to_close_returns(&bars).unwrap();
        let cc_var = cc.iter().map(|r| r * r).sum::<f64>() / cc.len() as f64;
        for est in [
            RangeEstimator::Parkinson,
            RangeEstimator::GarmanKlass,
            RangeEstimator::RogersSatchell,
            RangeEstimator::YangZhang,
        ] {
            let v = range_variance(&bars, est).unwrap();
            assert!(
                (v / (sigma * sigma) - 1.0).abs() < 0.08,
                "{}: {v}",
                est.name()
            );
            let vol = range_volatility(&bars, est, 252.0).unwrap();
            assert!((vol - 0.2).abs() < 0.02, "{}: {vol}", est.name());
        }
        assert!((cc_var / (sigma * sigma) - 1.0).abs() < 0.2);
        // efficiency: the per-bar range estimates scatter less than squared returns
        let scatter = |x: &[f64]| {
            let m = x.iter().sum::<f64>() / x.len() as f64;
            x.iter().map(|v| (v - m).powi(2)).sum::<f64>() / x.len() as f64
        };
        let cc2: Vec<f64> = cc.iter().map(|r| r * r).collect();
        for est in [
            RangeEstimator::Parkinson,
            RangeEstimator::GarmanKlass,
            RangeEstimator::RogersSatchell,
        ] {
            let series = range_variance_series(&bars, est).unwrap();
            assert_eq!(series.len(), bars.len());
            assert!(
                scatter(&series) < 0.5 * scatter(&cc2),
                "{} should be at least twice as efficient",
                est.name()
            );
        }
        // Parkinson on a known bar: ln(110/100)^2 / (4 ln 2)
        let one = [OhlcBar::new(100.0, 110.0, 100.0, 105.0)];
        let p = range_variance(&one, RangeEstimator::Parkinson).unwrap();
        assert!((p - (1.1_f64).ln().powi(2) / (4.0 * std::f64::consts::LN_2)).abs() < 1e-15);
        let gk = range_variance(&one, RangeEstimator::GarmanKlass).unwrap();
        let (u, c) = ((1.1_f64).ln(), (1.05_f64).ln());
        assert!((gk - (0.5 * u * u - (2.0 * std::f64::consts::LN_2 - 1.0) * c * c)).abs() < 1e-15);
        let rs = range_variance(&one, RangeEstimator::RogersSatchell).unwrap();
        assert!((rs - u * (u - c)).abs() < 1e-15);
    }

    #[test]
    fn bars_are_validated() {
        assert!(range_variance(&[], RangeEstimator::Parkinson).is_err());
        let bad = [OhlcBar::new(100.0, 99.0, 98.0, 100.5)]; // high below open
        assert!(range_variance(&bad, RangeEstimator::Parkinson).is_err());
        let neg = [OhlcBar::new(-1.0, 2.0, -2.0, 1.0)];
        assert!(range_variance(&neg, RangeEstimator::Parkinson).is_err());
        let ok = [
            OhlcBar::new(100.0, 101.0, 99.0, 100.5),
            OhlcBar::new(100.5, 102.0, 100.0, 101.0),
        ];
        assert!(
            range_variance(&ok, RangeEstimator::YangZhang).is_err(),
            "needs three bars"
        );
        assert!(range_variance_series(&ok, RangeEstimator::YangZhang).is_err());
        assert!(range_variance(&ok, RangeEstimator::GarmanKlass).is_ok());
        assert!(range_volatility(&ok, RangeEstimator::GarmanKlass, 0.0).is_err());
        assert_eq!(close_to_close_returns(&ok).unwrap().len(), 1);
        assert_eq!(RangeEstimator::YangZhang.name(), "Yang-Zhang");
    }
}
