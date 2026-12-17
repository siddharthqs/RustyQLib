//! Forecast evaluation and residual diagnostics: the statistics that
//! say whether a volatility model is adequate in sample and whether one
//! forecast beats another out of sample.
//!
//! **Losses** against a realized proxy (squared return, realized
//! variance): [`qlike`] — the robust choice of Patton (2011), the only
//! loss besides MSE whose ranking survives a noisy proxy, and far less
//! sensitive to the occasional huge squared return — and [`mse`].
//!
//! **Comparisons**: the Diebold-Mariano test ([`diebold_mariano`]) with
//! the Harvey-Leybourne-Newbold small-sample correction, and the
//! Mincer-Zarnowitz calibration regression ([`mincer_zarnowitz`]).
//!
//! **Residual diagnostics** on standardized residuals: Ljung-Box on
//! levels and squares, Engle's ARCH-LM and Jarque-Bera, bundled by
//! [`residual_diagnostics`].
//!
//! **Out-of-sample harness**: [`rolling_forecast`] produces one-step
//! forecasts over an expanding or rolling window, refitting every so
//! many periods, for any model with a fit and a predict closure.

use serde::{Deserialize, Serialize};

use crate::core::errors::RustyQLibError;
use crate::core::special::{chi_square_cdf, student_t_cdf};

use super::garch::validate_series;
use super::ols::ols;

/// A forecast loss function on variances.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Loss {
    /// `proxy / forecast - ln(proxy / forecast) - 1` (non-negative, zero
    /// at a perfect forecast).
    Qlike,
    /// `(proxy - forecast)^2`.
    Mse,
}

fn validate_pair(forecast: &[f64], proxy: &[f64]) -> Result<(), RustyQLibError> {
    validate_series("forecast", forecast)?;
    validate_series("proxy", proxy)?;
    if forecast.len() != proxy.len() {
        return Err(RustyQLibError::invalid_input(
            "proxy",
            format!("{} forecasts vs {} proxies", forecast.len(), proxy.len()),
        ));
    }
    Ok(())
}

/// Per-period losses of a variance forecast series against a realized
/// proxy. QLIKE needs strictly positive forecasts and proxies.
pub fn loss_series(
    forecast: &[f64],
    proxy: &[f64],
    loss: Loss,
) -> Result<Vec<f64>, RustyQLibError> {
    validate_pair(forecast, proxy)?;
    match loss {
        Loss::Mse => Ok(forecast
            .iter()
            .zip(proxy)
            .map(|(f, p)| (p - f) * (p - f))
            .collect()),
        Loss::Qlike => {
            if let Some((i, _)) = forecast.iter().enumerate().find(|(_, f)| **f <= 0.0) {
                return Err(RustyQLibError::invalid_input(
                    "forecast",
                    format!(
                        "QLIKE needs positive forecasts, forecast[{i}] = {}",
                        forecast[i]
                    ),
                ));
            }
            if let Some((i, _)) = proxy.iter().enumerate().find(|(_, p)| **p <= 0.0) {
                return Err(RustyQLibError::invalid_input(
                    "proxy",
                    format!("QLIKE needs positive proxies, proxy[{i}] = {}", proxy[i]),
                ));
            }
            Ok(forecast
                .iter()
                .zip(proxy)
                .map(|(f, p)| {
                    let r = p / f;
                    r - r.ln() - 1.0
                })
                .collect())
        }
    }
}

/// Mean QLIKE loss.
pub fn qlike(forecast: &[f64], proxy: &[f64]) -> Result<f64, RustyQLibError> {
    let l = loss_series(forecast, proxy, Loss::Qlike)?;
    Ok(l.iter().sum::<f64>() / l.len() as f64)
}

/// Mean squared error.
pub fn mse(forecast: &[f64], proxy: &[f64]) -> Result<f64, RustyQLibError> {
    let l = loss_series(forecast, proxy, Loss::Mse)?;
    Ok(l.iter().sum::<f64>() / l.len() as f64)
}

/// The Diebold-Mariano comparison of two loss series.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DieboldMariano {
    /// Mean of `loss_a - loss_b`: negative favors `a`.
    pub mean_loss_difference: f64,
    /// The HLN-corrected statistic, `t`-distributed with `n - 1`
    /// degrees of freedom under equal accuracy.
    pub statistic: f64,
    /// Two-sided p-value.
    pub p_value: f64,
    pub n: usize,
    pub horizon: usize,
}

/// Diebold-Mariano (1995) test of equal forecast accuracy between two
/// loss series, with a Bartlett-kernel HAC variance truncated at
/// `horizon - 1` lags and the Harvey-Leybourne-Newbold (1997)
/// small-sample correction and `t_{n-1}` reference. A negative
/// statistic favors the first series. Errors on mismatched or too-short
/// series, or identical losses (no variance to test against).
pub fn diebold_mariano(
    loss_a: &[f64],
    loss_b: &[f64],
    horizon: usize,
) -> Result<DieboldMariano, RustyQLibError> {
    validate_pair(loss_a, loss_b)?;
    let n = loss_a.len();
    if horizon == 0 {
        return Err(RustyQLibError::invalid_input(
            "horizon",
            "must be at least one",
        ));
    }
    if n < 2 * horizon.max(5) {
        return Err(RustyQLibError::invalid_input(
            "loss_a",
            format!(
                "need at least {} loss observations for horizon {horizon}, got {n}",
                2 * horizon.max(5)
            ),
        ));
    }
    let d: Vec<f64> = loss_a.iter().zip(loss_b).map(|(a, b)| a - b).collect();
    let nf = n as f64;
    let mean = d.iter().sum::<f64>() / nf;
    let autocov = |k: usize| -> f64 {
        d[k..]
            .iter()
            .zip(&d[..n - k])
            .map(|(x, y)| (x - mean) * (y - mean))
            .sum::<f64>()
            / nf
    };
    let mut long_run = autocov(0);
    for k in 1..horizon {
        let w = 1.0 - k as f64 / horizon as f64;
        long_run += 2.0 * w * autocov(k);
    }
    if !(long_run > 0.0) {
        return Err(RustyQLibError::invalid_input(
            "loss_b",
            "the loss differential has no variance (identical forecasts?)",
        ));
    }
    let dm = mean / (long_run / nf).sqrt();
    let h = horizon as f64;
    let correction = ((nf + 1.0 - 2.0 * h + h * (h - 1.0) / nf) / nf)
        .max(0.0)
        .sqrt();
    let statistic = dm * correction;
    let p_value = 2.0 * (1.0 - student_t_cdf(statistic.abs(), nf - 1.0));
    Ok(DieboldMariano {
        mean_loss_difference: mean,
        statistic,
        p_value,
        n,
        horizon,
    })
}

/// The Mincer-Zarnowitz regression `proxy = a + b forecast + e`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MincerZarnowitz {
    pub intercept: f64,
    pub slope: f64,
    pub intercept_se: f64,
    pub slope_se: f64,
    pub r_squared: f64,
    /// Wald statistic of `(a, b) = (0, 1)`, chi-square(2) under
    /// unbiasedness and efficiency.
    pub wald_statistic: f64,
    pub p_value: f64,
    pub n: usize,
}

/// Mincer-Zarnowitz calibration regression of the realized proxy on the
/// forecast: an unbiased, efficient forecast has intercept 0 and slope 1.
/// Classical (homoskedastic) standard errors.
pub fn mincer_zarnowitz(
    forecast: &[f64],
    proxy: &[f64],
) -> Result<MincerZarnowitz, RustyQLibError> {
    validate_pair(forecast, proxy)?;
    let x: Vec<Vec<f64>> = forecast.iter().map(|f| vec![1.0, *f]).collect();
    let fit = ols(&x, proxy)?;
    let cov = fit.covariance();
    let d = [fit.coef[0], fit.coef[1] - 1.0];
    let inv = super::inference::invert(&cov).ok_or_else(|| {
        RustyQLibError::NumericalError("singular coefficient covariance".to_string())
    })?;
    let wald =
        d[0] * (inv[0][0] * d[0] + inv[0][1] * d[1]) + d[1] * (inv[1][0] * d[0] + inv[1][1] * d[1]);
    let se = fit.std_errors();
    Ok(MincerZarnowitz {
        intercept: fit.coef[0],
        slope: fit.coef[1],
        intercept_se: se[0],
        slope_se: se[1],
        r_squared: fit.r_squared,
        wald_statistic: wald,
        p_value: 1.0 - chi_square_cdf(wald, 2.0),
        n: fit.n,
    })
}

/// A chi-square test result.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ChiSquareTest {
    pub statistic: f64,
    pub p_value: f64,
    pub df: usize,
}

/// Ljung-Box portmanteau test of no autocorrelation up to `lags`:
/// `Q = n (n + 2) sum_k rho_k^2 / (n - k)`, chi-square(`lags`).
pub fn ljung_box(x: &[f64], lags: usize) -> Result<ChiSquareTest, RustyQLibError> {
    validate_series("x", x)?;
    let n = x.len();
    if lags == 0 || lags >= n {
        return Err(RustyQLibError::invalid_input(
            "lags",
            format!("need 1 <= lags < n, got lags {lags} for n {n}"),
        ));
    }
    let nf = n as f64;
    let mean = x.iter().sum::<f64>() / nf;
    let denom: f64 = x.iter().map(|v| (v - mean) * (v - mean)).sum();
    if !(denom > 0.0) {
        return Err(RustyQLibError::invalid_input("x", "the series is constant"));
    }
    let mut q = 0.0;
    for k in 1..=lags {
        let num: f64 = x[k..]
            .iter()
            .zip(&x[..n - k])
            .map(|(a, b)| (a - mean) * (b - mean))
            .sum();
        let rho = num / denom;
        q += rho * rho / (nf - k as f64);
    }
    q *= nf * (nf + 2.0);
    Ok(ChiSquareTest {
        statistic: q,
        p_value: 1.0 - chi_square_cdf(q, lags as f64),
        df: lags,
    })
}

/// Engle's (1982) ARCH-LM test: regress `x_t^2` on a constant and its
/// first `lags` lags; `(n - lags) R^2` is chi-square(`lags`) under no
/// ARCH. Apply to (standardized) residuals.
pub fn arch_lm(x: &[f64], lags: usize) -> Result<ChiSquareTest, RustyQLibError> {
    validate_series("x", x)?;
    let n = x.len();
    if lags == 0 || n < lags + lags + 2 {
        return Err(RustyQLibError::invalid_input(
            "lags",
            format!("need 1 <= lags and n >= 2 lags + 2, got lags {lags} for n {n}"),
        ));
    }
    let sq: Vec<f64> = x.iter().map(|v| v * v).collect();
    let rows: Vec<Vec<f64>> = (lags..n)
        .map(|t| {
            let mut row = Vec::with_capacity(lags + 1);
            row.push(1.0);
            row.extend((1..=lags).map(|k| sq[t - k]));
            row
        })
        .collect();
    let fit = ols(&rows, &sq[lags..])?;
    let statistic = (n - lags) as f64 * fit.r_squared;
    Ok(ChiSquareTest {
        statistic,
        p_value: 1.0 - chi_square_cdf(statistic, lags as f64),
        df: lags,
    })
}

/// The Jarque-Bera normality test with the sample moments behind it.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct JarqueBera {
    pub statistic: f64,
    /// Chi-square(2) p-value.
    pub p_value: f64,
    pub skewness: f64,
    pub excess_kurtosis: f64,
}

/// Jarque-Bera test of normality: `n/6 (S^2 + K^2/4)`.
pub fn jarque_bera(x: &[f64]) -> Result<JarqueBera, RustyQLibError> {
    validate_series("x", x)?;
    let n = x.len();
    if n < 4 {
        return Err(RustyQLibError::invalid_input(
            "x",
            "need at least four observations",
        ));
    }
    let nf = n as f64;
    let mean = x.iter().sum::<f64>() / nf;
    let m2 = x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / nf;
    if !(m2 > 0.0) {
        return Err(RustyQLibError::invalid_input("x", "the series is constant"));
    }
    let m3 = x.iter().map(|v| (v - mean).powi(3)).sum::<f64>() / nf;
    let m4 = x.iter().map(|v| (v - mean).powi(4)).sum::<f64>() / nf;
    let skewness = m3 / m2.powf(1.5);
    let excess_kurtosis = m4 / (m2 * m2) - 3.0;
    let statistic = nf / 6.0 * (skewness * skewness + excess_kurtosis * excess_kurtosis / 4.0);
    Ok(JarqueBera {
        statistic,
        p_value: 1.0 - chi_square_cdf(statistic, 2.0),
        skewness,
        excess_kurtosis,
    })
}

/// The standard battery on standardized residuals.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ResidualDiagnostics {
    pub n: usize,
    pub mean: f64,
    pub variance: f64,
    /// Ljung-Box on the residuals: remaining mean dynamics.
    pub ljung_box: ChiSquareTest,
    /// Ljung-Box on the squared residuals: remaining variance dynamics.
    pub ljung_box_squared: ChiSquareTest,
    /// Engle's ARCH-LM on the residuals.
    pub arch_lm: ChiSquareTest,
    /// Normality of the residuals (expected to reject when a Gaussian
    /// likelihood was used on fat-tailed data).
    pub jarque_bera: JarqueBera,
}

/// Run the diagnostics battery on standardized residuals with `lags`
/// lags for the portmanteau and LM tests.
pub fn residual_diagnostics(
    std_residuals: &[f64],
    lags: usize,
) -> Result<ResidualDiagnostics, RustyQLibError> {
    validate_series("std_residuals", std_residuals)?;
    let n = std_residuals.len();
    let nf = n as f64;
    let mean = std_residuals.iter().sum::<f64>() / nf;
    let variance = std_residuals
        .iter()
        .map(|z| (z - mean) * (z - mean))
        .sum::<f64>()
        / (nf - 1.0).max(1.0);
    let sq: Vec<f64> = std_residuals.iter().map(|z| z * z).collect();
    Ok(ResidualDiagnostics {
        n,
        mean,
        variance,
        ljung_box: ljung_box(std_residuals, lags)?,
        ljung_box_squared: ljung_box(&sq, lags)?,
        arch_lm: arch_lm(std_residuals, lags)?,
        jarque_bera: jarque_bera(std_residuals)?,
    })
}

/// One-step-ahead out-of-sample forecasts of `series[t]` for `t` in
/// `start..n`, each formed from data strictly before `t`: `fit` is
/// called on the estimation sample every `refit_every` periods (an
/// expanding window from the first observation, or the last `window`
/// observations when given) and `predict` turns the current model and
/// the full history up to `t` into the forecast for `t`.
///
/// For a GARCH model: `fit = |r| spec.fit(r)`, `predict = |m, r|
/// Ok(m.filter(r)?.next_variance)`. The forecasts align with
/// `series[start..]`, ready for [`loss_series`].
pub fn rolling_forecast<M>(
    series: &[f64],
    start: usize,
    refit_every: usize,
    window: Option<usize>,
    fit: impl Fn(&[f64]) -> Result<M, RustyQLibError>,
    predict: impl Fn(&M, &[f64]) -> Result<f64, RustyQLibError>,
) -> Result<Vec<f64>, RustyQLibError> {
    validate_series("series", series)?;
    let n = series.len();
    if start == 0 || start >= n {
        return Err(RustyQLibError::invalid_input(
            "start",
            format!("need 0 < start < n, got start {start} for n {n}"),
        ));
    }
    if refit_every == 0 {
        return Err(RustyQLibError::invalid_input(
            "refit_every",
            "must be at least one",
        ));
    }
    if let Some(w) = window {
        if w == 0 || w > start {
            return Err(RustyQLibError::invalid_input(
                "window",
                format!("need 0 < window <= start, got window {w} for start {start}"),
            ));
        }
    }
    let mut out = Vec::with_capacity(n - start);
    let mut model: Option<M> = None;
    let mut since_refit = refit_every;
    for t in start..n {
        let lo = window.map_or(0, |w| t - w);
        if since_refit >= refit_every {
            model = Some(fit(&series[lo..t])?);
            since_refit = 0;
        }
        let m = model.as_ref().expect("fitted on the first step");
        out.push(predict(m, &series[lo..t])?);
        since_refit += 1;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::montecarlo::path_rng;
    use rand::Rng;

    fn normals(n: usize, seed: u64) -> Vec<f64> {
        let mut rng = path_rng(seed, 0);
        (0..n)
            .map(|_| rng.sample(rand_distr::StandardNormal))
            .collect()
    }

    #[test]
    fn losses_are_zero_at_perfect_forecasts_and_qlike_is_scale_free() {
        let f = [1.0, 2.0, 0.5];
        assert_eq!(qlike(&f, &f).unwrap(), 0.0);
        assert_eq!(mse(&f, &f).unwrap(), 0.0);
        let p = [2.0, 1.0, 1.0];
        let q = qlike(&f, &p).unwrap();
        let expected = ((2.0_f64 - 2.0_f64.ln() - 1.0)
            + (0.5 - 0.5_f64.ln() - 1.0)
            + (2.0 - 2.0_f64.ln() - 1.0))
            / 3.0;
        assert!((q - expected).abs() < 1e-15);
        let scaled_f: Vec<f64> = f.iter().map(|v| v * 1e-4).collect();
        let scaled_p: Vec<f64> = p.iter().map(|v| v * 1e-4).collect();
        assert!(
            (qlike(&scaled_f, &scaled_p).unwrap() - q).abs() < 1e-14,
            "scale invariant"
        );
        assert!((mse(&f, &p).unwrap() - (1.0 + 1.0 + 0.25) / 3.0).abs() < 1e-15);
        assert!(qlike(&[1.0, 0.0], &[1.0, 1.0]).is_err());
        assert!(qlike(&[1.0, 1.0], &[1.0, -1.0]).is_err());
        assert!(mse(&[1.0], &[1.0, 2.0]).is_err());
        assert!(loss_series(&[], &[], Loss::Mse).is_err());
    }

    #[test]
    fn diebold_mariano_detects_a_better_forecast_and_not_a_tie() {
        let n = 500;
        let truth: Vec<f64> = normals(n, 1).iter().map(|z| 1.0 + 0.2 * z).collect();
        let good: Vec<f64> = truth
            .iter()
            .zip(normals(n, 2))
            .map(|(t, e)| t + 0.05 * e)
            .collect();
        let bad: Vec<f64> = truth
            .iter()
            .zip(normals(n, 3))
            .map(|(t, e)| t + 0.5 * e)
            .collect();
        let proxy: Vec<f64> = truth
            .iter()
            .zip(normals(n, 4))
            .map(|(t, e)| (t + 0.1 * e).max(0.05))
            .collect();
        let good_pos: Vec<f64> = good.iter().map(|v| v.max(0.05)).collect();
        let bad_pos: Vec<f64> = bad.iter().map(|v| v.max(0.05)).collect();
        let la = loss_series(&good_pos, &proxy, Loss::Mse).unwrap();
        let lb = loss_series(&bad_pos, &proxy, Loss::Mse).unwrap();
        let dm = diebold_mariano(&la, &lb, 1).unwrap();
        assert!(dm.statistic < -5.0, "{dm:?}");
        assert!(dm.p_value < 1e-6);
        assert!(dm.mean_loss_difference < 0.0);
        // two equally noisy forecasts: no rejection at 1%
        let other: Vec<f64> = truth
            .iter()
            .zip(normals(n, 5))
            .map(|(t, e)| (t + 0.5 * e).max(0.05))
            .collect();
        let lc = loss_series(&other, &proxy, Loss::Mse).unwrap();
        let tie = diebold_mariano(&lb, &lc, 1).unwrap();
        assert!(tie.p_value > 0.01, "{tie:?}");
        // multi-step horizon widens the HAC window and shrinks |t|
        let dm5 = diebold_mariano(&la, &lb, 5).unwrap();
        assert!(dm5.statistic.abs() < dm.statistic.abs() * 1.5);
        assert_eq!(dm5.horizon, 5);
        assert!(diebold_mariano(&la, &la, 1).is_err(), "identical losses");
        assert!(diebold_mariano(&la[..4], &lb[..4], 1).is_err(), "too short");
        assert!(diebold_mariano(&la, &lb, 0).is_err());
    }

    #[test]
    fn mincer_zarnowitz_accepts_an_unbiased_forecast_and_flags_a_biased_one() {
        let n = 1000;
        let f: Vec<f64> = normals(n, 7).iter().map(|z| 2.0 + 0.3 * z).collect();
        let unbiased: Vec<f64> = f
            .iter()
            .zip(normals(n, 8))
            .map(|(x, e)| x + 0.2 * e)
            .collect();
        let mz = mincer_zarnowitz(&f, &unbiased).unwrap();
        assert!((mz.intercept).abs() < 3.0 * mz.intercept_se, "{mz:?}");
        assert!((mz.slope - 1.0).abs() < 3.0 * mz.slope_se, "{mz:?}");
        assert!(mz.p_value > 0.001, "{mz:?}");
        assert!(mz.r_squared > 0.5);
        assert_eq!(mz.n, n);
        // a forecast that is half the truth: slope 2, rejected
        let halved: Vec<f64> = f.iter().map(|x| x / 2.0).collect();
        let mz2 = mincer_zarnowitz(&halved, &unbiased).unwrap();
        assert!((mz2.slope - 2.0).abs() < 0.1, "{mz2:?}");
        assert!(mz2.p_value < 1e-6);
        assert!(
            mincer_zarnowitz(&[1.0, 1.0, 1.0], &[1.0, 2.0, 3.0]).is_err(),
            "constant regressor"
        );
    }

    #[test]
    fn portmanteau_and_lm_tests_behave_on_white_noise_and_dependence() {
        let z = normals(2000, 11);
        let lb = ljung_box(&z, 10).unwrap();
        assert!(lb.p_value > 0.01, "{lb:?}");
        assert_eq!(lb.df, 10);
        let sq: Vec<f64> = z.iter().map(|v| v * v).collect();
        assert!(ljung_box(&sq, 10).unwrap().p_value > 0.01);
        assert!(arch_lm(&z, 5).unwrap().p_value > 0.01);
        // an AR(1) with coefficient 0.5 is strongly autocorrelated
        let mut ar = vec![0.0; 2000];
        for t in 1..2000 {
            ar[t] = 0.5 * ar[t - 1] + z[t];
        }
        let lb_ar = ljung_box(&ar, 10).unwrap();
        assert!(lb_ar.p_value < 1e-10, "{lb_ar:?}");
        // an ARCH(1) process has conditional heteroskedasticity
        let mut arch: Vec<f64> = vec![0.0; 2000];
        for t in 1..2000 {
            let var = 0.2 + 0.7 * arch[t - 1] * arch[t - 1];
            arch[t] = var.sqrt() * z[t];
        }
        let lm = arch_lm(&arch, 5).unwrap();
        assert!(lm.p_value < 1e-6, "{lm:?}");
        assert!(
            ljung_box(&arch.iter().map(|v| v * v).collect::<Vec<_>>(), 5)
                .unwrap()
                .p_value
                < 1e-6
        );
        // the Ljung-Box statistic on a hand-sized series
        let x = [1.0, 2.0, 3.0, 4.0, 5.0];
        let q = ljung_box(&x, 1).unwrap();
        // rho_1 = sum (x_t - 3)(x_{t-1} - 3) / sum (x_t - 3)^2 = 4/10
        let expected = 5.0 * 7.0 * (0.4_f64 * 0.4) / 4.0;
        assert!((q.statistic - expected).abs() < 1e-12, "{q:?}");
        assert!(ljung_box(&x, 5).is_err() && ljung_box(&x, 0).is_err());
        assert!(ljung_box(&[1.0; 10], 2).is_err(), "constant");
        assert!(arch_lm(&z[..5], 3).is_err());
    }

    #[test]
    fn jarque_bera_and_the_diagnostics_bundle() {
        let z = normals(3000, 13);
        let jb = jarque_bera(&z).unwrap();
        assert!(jb.p_value > 0.01, "{jb:?}");
        assert!(jb.skewness.abs() < 0.1 && jb.excess_kurtosis.abs() < 0.2);
        // Student-t(4) draws are leptokurtic
        let t4: Vec<f64> = {
            let mut rng = path_rng(14, 0);
            let d = crate::equity::volatility::distribution::Distribution::StudentT { nu: 4.0 };
            (0..3000).map(|_| d.sample(&mut rng)).collect()
        };
        let jb_t = jarque_bera(&t4).unwrap();
        assert!(
            jb_t.p_value < 1e-6 && jb_t.excess_kurtosis > 1.0,
            "{jb_t:?}"
        );
        let diag = residual_diagnostics(&z, 10).unwrap();
        assert!(diag.mean.abs() < 0.05 && (diag.variance - 1.0).abs() < 0.05);
        assert_eq!(diag.n, 3000);
        assert!(diag.ljung_box.p_value > 0.01 && diag.ljung_box_squared.p_value > 0.01);
        assert!(diag.arch_lm.p_value > 0.01 && diag.jarque_bera.p_value > 0.01);
        assert!(jarque_bera(&[1.0, 2.0, 3.0]).is_err());
        assert!(jarque_bera(&[2.0; 10]).is_err());
    }

    #[test]
    fn rolling_forecast_refits_on_schedule_and_aligns_with_the_series() {
        // the "model" is the sample mean of the estimation window; the
        // prediction is the model value plus the last observation, which
        // lets the test see both the refit schedule and the history passed
        let series: Vec<f64> = (0..20).map(|i| i as f64).collect();
        let fit = |r: &[f64]| -> Result<f64, RustyQLibError> {
            Ok(r.iter().sum::<f64>() / r.len() as f64)
        };
        let predict =
            |m: &f64, r: &[f64]| -> Result<f64, RustyQLibError> { Ok(m + r[r.len() - 1]) };
        let out = rolling_forecast(&series, 10, 5, None, fit, predict).unwrap();
        assert_eq!(out.len(), 10);
        // t = 10: fit on 0..10 (mean 4.5), last obs 9
        assert!((out[0] - (4.5 + 9.0)).abs() < 1e-12);
        // t = 12: still the t = 10 model, last obs 11
        assert!((out[2] - (4.5 + 11.0)).abs() < 1e-12);
        // t = 15: refit on 0..15 (mean 7), last obs 14
        assert!((out[5] - (7.0 + 14.0)).abs() < 1e-12);
        // rolling window of 5: t = 10 fits on 5..10 (mean 7)
        let rolled = rolling_forecast(&series, 10, 1, Some(5), fit, predict).unwrap();
        assert!((rolled[0] - (7.0 + 9.0)).abs() < 1e-12);
        assert!((rolled[9] - (16.0 + 18.0)).abs() < 1e-12);
        assert!(rolling_forecast(&series, 0, 1, None, fit, predict).is_err());
        assert!(rolling_forecast(&series, 20, 1, None, fit, predict).is_err());
        assert!(rolling_forecast(&series, 10, 0, None, fit, predict).is_err());
        assert!(rolling_forecast(&series, 10, 1, Some(11), fit, predict).is_err());
        let failing = |_: &[f64]| -> Result<f64, RustyQLibError> {
            Err(RustyQLibError::NumericalError("boom".into()))
        };
        assert!(rolling_forecast(&series, 10, 1, None, failing, predict).is_err());
    }
}
