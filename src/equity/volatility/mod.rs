//! Volatility econometrics for **equity spot**: estimating and
//! forecasting the volatility of a stock or index from its own return
//! history — the statistical counterpart of the implied-volatility
//! surfaces in [`core::vols`](crate::core::vols) and the model
//! calibrations in [`models`](crate::equity::models). The input is the
//! series of daily (or any fixed-period) spot returns, optionally with
//! the day's OHLC bar or intraday returns for the realized measures.
//!
//! Two families, one toolkit:
//!
//! **Conditional-variance models on returns** — the GARCH family,
//! fitted by maximum likelihood:
//!
//! - [`garch`]: GARCH(p, q), GJR-GARCH(p, o, q) with the leverage
//!   effect, and EGARCH(p, o, q), with normal, Student-t or GED
//!   innovations ([`distribution`]); filtering, simulation, analytic
//!   and simulated multi-step forecasts;
//! - [`fit`]: the estimator ([`GarchSpec`] → [`GarchFit`]) with
//!   variance targeting, `arch`-compatible initialization, information
//!   criteria, Hessian and sandwich (QML) standard errors, conditional
//!   VaR / Expected Shortfall and residual diagnostics.
//!
//! **Realized-measure models** — the better family when the stock's
//! intraday prints or OHLC bars exist, because a realized measure is a
//! far less noisy variance signal than the squared daily return:
//!
//! - [`realized`]: realized variance, bipower variation (jump-robust),
//!   semivariances, and the Parkinson / Garman-Klass / Rogers-Satchell
//!   / Yang-Zhang range estimators from OHLC bars;
//! - [`har`]: the HAR-RV cascade of Corsi (2009), levels or logs, by
//!   OLS — the benchmark that GARCH rarely beats on liquid stocks and
//!   indices;
//! - [`realized_garch`]: the log-linear Realized GARCH of Hansen,
//!   Huang & Shek (2012), a GARCH recursion driven by the realized
//!   measure with a measurement equation, by joint maximum likelihood.
//!
//! **Evaluation** ([`evaluation`]): QLIKE and MSE losses against a
//! realized proxy, the Diebold-Mariano and Mincer-Zarnowitz tests,
//! Ljung-Box / ARCH-LM / Jarque-Bera residual diagnostics, and a
//! rolling out-of-sample forecasting harness. [`forecast`] holds the
//! forecast containers, including the volatility term structure to set
//! against implied vols.
//!
//! Conventions: returns are per period (daily, say) in any unit — the
//! fits rescale internally — and variances are per period; annualize
//! with `periods_per_year` where offered. Every estimator validates its
//! input and returns [`Result`](crate::core::errors::RustyQLibError):
//! empty or non-finite series, invalid orders or shapes are errors, not
//! panics. Simulations are deterministic per seed, and bit-reproducible
//! across thread schedules.
//!
//! ```
//! use rustyqlib::equity::volatility::{DistributionFamily, GarchSpec};
//! # let returns: Vec<f64> = (0..600).map(|i| 0.01 * ((i as f64) * 0.7).sin() * (1.0 + 0.5 * ((i as f64) * 0.05).cos())).collect();
//! let fit = GarchSpec::garch(1, 1)
//!     .with_distribution(DistributionFamily::StudentT)
//!     .fit(&returns)?;
//! let next_vol = fit.next_volatility_annualized(252.0)?;
//! let term = fit.forecast(21)?.term_volatility(252.0)?; // 1..21-day annualized vol
//! let var_99 = fit.conditional_var(0.99)?;
//! assert!(next_vol > 0.0 && term.len() == 21 && var_99 > 0.0);
//! # Ok::<(), rustyqlib::RustyQLibError>(())
//! ```

pub mod distribution;
pub mod evaluation;
pub mod fit;
pub mod forecast;
pub mod garch;
pub mod har;
pub(crate) mod inference;
pub(crate) mod ols;
pub mod realized;
pub mod realized_garch;

pub use distribution::{Distribution, DistributionFamily};
pub use evaluation::{
    arch_lm, diebold_mariano, jarque_bera, ljung_box, loss_series, mincer_zarnowitz, mse, qlike,
    residual_diagnostics, rolling_forecast, ChiSquareTest, DieboldMariano, JarqueBera, Loss,
    MincerZarnowitz, ResidualDiagnostics,
};
pub use fit::{GarchFit, GarchSpec, MeanSpec, ParamEstimate};
pub use forecast::{ForecastMethod, ForwardPaths, VarianceForecast};
pub use garch::{Filtered, GarchModel, GarchParams, SimulatedSeries, VarianceInit, VarianceSpec};
pub use har::{HarFit, HarSpec};
pub use realized::{
    bipower_variation, close_to_close_returns, jump_variation, range_variance,
    range_variance_series, range_volatility, realized_semivariance, realized_variance,
    realized_variance_series, OhlcBar, RangeEstimator,
};
pub use realized_garch::{
    RealizedGarchFiltered, RealizedGarchFit, RealizedGarchModel, RealizedGarchParams,
    RealizedGarchSeries, RealizedGarchSpec,
};

/// The close-to-close and EWMA (RiskMetrics) point estimators from
/// [`risk::volatility`](crate::risk::volatility), indexed here as the
/// simplest members of the family.
pub use crate::risk::volatility::{ewma_volatility, realized_volatility};
