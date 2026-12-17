# `src/equity/volatility` — Volatility Econometrics for Equity Spot

Estimating and forecasting the volatility of a stock or index **from its own
return history** — the statistical counterpart of the implied-volatility
surfaces in `core::vols` and the model calibrations in `equity::models`. The
input is the daily (or any fixed-period) spot return series, plus the day's
OHLC bar or intraday returns where a realized measure is wanted.

```
equity/volatility/
├── distribution.rs    innovation laws: normal, Student-t, GED (density, CDF, quantile, tail mean, sampling)
├── garch.rs           GARCH(p,q) / GJR-GARCH(p,o,q) / EGARCH(p,o,q): recursions, simulation, forecasts
├── fit.rs             maximum likelihood: GarchSpec -> GarchFit (standard errors, VaR/ES, diagnostics)
├── forecast.rs        VarianceForecast (term structure) and ForwardPaths (simulated continuations)
├── realized.rs        realized variance, bipower variation, semivariances; Parkinson / Garman-Klass /
│                      Rogers-Satchell / Yang-Zhang range estimators from OHLC bars
├── har.rs             HAR-RV (Corsi 2009), levels or logs, by OLS
├── realized_garch.rs  log-linear Realized GARCH(1,1) (Hansen, Huang & Shek 2012), joint MLE
├── evaluation.rs      QLIKE / MSE, Diebold-Mariano, Mincer-Zarnowitz, Ljung-Box / ARCH-LM / Jarque-Bera,
│                      rolling out-of-sample harness
├── inference.rs       (crate) numeric Hessian, inverse-Hessian and sandwich covariances
└── ols.rs             (crate) small-design OLS by the normal equations
```

---

## Two families

### Conditional-variance models on returns — the GARCH family

| Model | Recursion | Captures |
|---|---|---|
| GARCH(p, q) | `s2_t = w + sum a_i e2_{t-i} + sum b_j s2_{t-j}` | clustering, mean reversion |
| GJR-GARCH(p, o, q) | `+ sum g_k e2_{t-k} 1(e_{t-k} < 0)` | the leverage effect |
| EGARCH(p, o, q) | `ln s2_t = w + sum a_i (|z| - E|z|) + sum g_k z + sum b_j ln s2_{t-j}` | leverage, no positivity constraints |

Innovations: normal, standardized Student-t (`nu > 2`) or GED (`nu > 0`), the
shape estimated jointly. Orders follow the Python `arch` package (`p` shock
lags, `o` asymmetric lags, `q` variance lags), as does the default start of the
recursion (an exponentially weighted backcast of the first squared residuals),
so results line up with that package to machine precision at equal parameters —
the unit tests check exactly that on a fixed synthetic series
(`tests/fixtures/volatility_returns.csv`, generated and fitted by
`tests/fixtures/volatility_reference.py`).

```rust
use rustyqlib::equity::volatility::{DistributionFamily, GarchSpec, VarianceSpec};

let fit = GarchSpec::gjr()                                  // GJR-GARCH(1,1,1)
    .with_distribution(DistributionFamily::StudentT)
    .fit(&daily_returns)?;
println!("{}", fit.summary());                              // table with Hessian + robust (QML) std errors
let term = fit.forecast(21)?.term_volatility(252.0)?;       // annualized 1..21-day vol, next to implied
let var_99 = fit.conditional_var(0.99)?;                    // one-day conditional VaR under the fitted t
let es_99 = fit.conditional_expected_shortfall(0.99)?;
let diag = fit.diagnostics(10)?;                            // Ljung-Box (levels, squares), ARCH-LM, Jarque-Bera
```

Estimation runs on an unconstrained reparameterization (positivity and
stationarity hold by construction) and on returns rescaled to unit variance, so
decimals and percent converge identically; three starting points, BFGS with a
Nelder-Mead polish where it stalls. Variance targeting pins the intercept to
the sample variance when the sample is short.

Forecasts: analytic for GARCH / GJR of any order and EGARCH(1,1,1) with normal
innovations; Monte Carlo (fitted law) or bootstrap (resampled standardized
residuals) for everything, each path on its own RNG stream. Multi-day VaR reads
off `simulate_forward(...).cumulative_returns()` with `risk::historical_var`.

### Realized-measure models — the better family when the stock's intraday prints or OHLC bars exist

A realized measure is a far less noisy variance signal than one squared daily
return, and models built on it adapt within a day or two of a regime change
where GARCH needs weeks.

| Estimator / model | Input | Notes |
|---|---|---|
| `realized_variance`, `bipower_variation`, `jump_variation`, `realized_semivariance` | intraday returns | BPV is jump-robust; RV - BPV isolates jumps |
| `range_variance` with `Parkinson` / `GarmanKlass` / `RogersSatchell` / `YangZhang` | OHLC bars | several times as efficient as close-to-close; Yang-Zhang handles drift and opening jumps |
| `HarSpec` → `HarFit` | a realized-variance series | Corsi's daily / weekly / monthly cascade by OLS, levels or logs (lognormal-corrected); iterated multi-step forecasts; the benchmark GARCH rarely beats on liquid stocks and indices |
| `RealizedGarchSpec` → `RealizedGarchFit` | returns + realized measure | GARCH recursion driven by `ln x_{t-1}`, measurement equation with the quadratic leverage function `tau(z)`; analytic (normal) or simulated forecasts |

```rust
use rustyqlib::equity::volatility::{HarSpec, RealizedGarchSpec, OhlcBar, RangeEstimator, range_variance_series};

let rv = range_variance_series(&bars, RangeEstimator::GarmanKlass)?;   // one variance per bar
let har = HarSpec::log_har().fit(&rv)?;
let next_week = har.forecast(5)?;                                        // iterated, bias-corrected

let rg = RealizedGarchSpec::new().fit(&daily_returns, &rv)?;
println!("{}", rg.summary());                                            // persistence = beta + phi gamma
```

## Evaluation

- **Losses**: `qlike` (Patton's robust loss, the one whose ranking survives a
  noisy proxy) and `mse` against squared returns or a realized measure.
- **Tests**: `diebold_mariano` (HAC variance, Harvey-Leybourne-Newbold
  correction, `t_{n-1}` p-value), `mincer_zarnowitz` (calibration regression
  with the Wald test of intercept 0 / slope 1).
- **Residual diagnostics**: `ljung_box`, `arch_lm`, `jarque_bera`, bundled by
  `residual_diagnostics` / `GarchFit::diagnostics`.
- **Harness**: `rolling_forecast` — one-step out-of-sample forecasts over an
  expanding or rolling window, refitting every `k` periods, for any model with
  a fit and a predict closure.

```rust
use rustyqlib::equity::volatility::{rolling_forecast, loss_series, diebold_mariano, GarchSpec, Loss};

let garch = rolling_forecast(&r, 1000, 20, None,
    |x| GarchSpec::garch(1, 1).fit(x),
    |m, x| Ok(m.filter(x)?.next_variance))?;
let gjr = rolling_forecast(&r, 1000, 20, None,
    |x| GarchSpec::gjr().fit(x),
    |m, x| Ok(m.filter(x)?.next_variance))?;
let proxy: Vec<f64> = r[1000..].iter().map(|x| x * x).collect();
let dm = diebold_mariano(
    &loss_series(&garch, &proxy, Loss::Qlike)?,
    &loss_series(&gjr, &proxy, Loss::Qlike)?, 1)?;       // negative statistic favors GARCH
```

## Conventions

- Equity spot only: the models are specified for the returns of a stock or
  index (and its bars); nothing here knows about carry, curves or
  other asset classes.
- Returns are per period in any unit; variances are per period; annualize
  with `periods_per_year` where offered (`term_volatility`,
  `next_volatility_annualized`, `range_volatility`).
- Every estimator validates its input and returns `Result` — empty or
  non-finite series, invalid orders or shapes are errors, never panics.
- Simulations are deterministic per seed and bit-reproducible under any thread
  scheduling (per-path RNG streams, as in `core::montecarlo`).
- `risk::volatility` keeps the two point estimators (close-to-close and EWMA);
  they are re-exported here as the simplest members of the family.

## Not (yet) here

FIGARCH / long memory in the GARCH family, Hansen's skewed-t innovations, an
ARMA conditional mean, HAR extensions with jump or semivariance regressors,
the HEAVY model, and QML stochastic volatility by Kalman filter.
