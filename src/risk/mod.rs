//! Risk analytics: Value-at-Risk, Expected Shortfall and the
//! surrounding toolkit, one concern per file.
//!
//! - [`measures`]: VaR and ES — historical (empirical quantile / tail
//!   mean), parametric normal, Cornish-Fisher higher-moment corrected,
//!   and delta-normal multi-asset VaR with the exact Euler
//!   component/marginal decomposition;
//! - [`portfolio_risk`]: scenario VaR/ES for an options book
//!   ([`EquityPortfolio`](crate::equity::portfolio::EquityPortfolio)) —
//!   **delta-gamma-vega-theta** from the aggregated Greeks and **full
//!   revaluation** through the book's repricer, on shared spot/vol
//!   scenarios so their difference isolates the Taylor error;
//! - [`volatility`]: realized and EWMA (RiskMetrics) point estimators
//!   (the full GARCH / realized-measure toolkit lives in
//!   [`crate::equity::volatility`]);
//! - [`performance`]: max drawdown, Sharpe and Sortino ratios;
//! - [`backtest`]: the Kupiec proportion-of-failures VaR backtest;
//! - [`stress`]: TOML-configured **stress MtM** — named shock scenarios
//!   (relative/absolute, per-underlying) bumped into the market data and
//!   fully revalued, reported per trade and aggregated per scenario;
//! - [`ladder`]: **risk ladders** — full revaluation on a grid of
//!   relative spot moves (ladder delta/gamma) or parallel vol shifts
//!   (ladder vega/volga) read off adjacent rungs: the non-local risk
//!   view for barrier-heavy books.
//!
//! Conventions: confidence levels are one-sided and live in `(0.5, 1)`,
//! VaR/ES are positive loss amounts, and every simulation is
//! deterministic per seed. The statistical estimators validate their
//! inputs and return
//! [`Result`](crate::core::errors::RustyQLibError) — an empty or
//! non-finite sample, a confidence outside the range, or a degenerate
//! series is an error, never a panic or a silently masked number.

pub mod backtest;
pub mod ladder;
pub mod measures;
pub mod performance;
pub mod portfolio_risk;
pub mod stress;
pub mod volatility;

pub use backtest::{kupiec_pof, KupiecTest, CHI2_1DOF_95};
pub use ladder::{
    spot_ladder, symmetric_moves, vol_ladder, LadderPoint, SpotLadder, VolLadder, VolLadderPoint,
};
pub use measures::{
    cornish_fisher_var, delta_normal_var, historical_expected_shortfall, historical_var,
    historical_var_es, parametric_expected_shortfall, parametric_var, DeltaNormalVar,
};
pub use performance::{max_drawdown, sharpe_ratio, sortino_ratio};
pub use portfolio_risk::{delta_gamma_var, full_revaluation_var, PortfolioRisk, RiskConfig};
pub use stress::{
    stress_mtm, ArbitrageCheck, ArbitragePolicy, BumpMode, RiskFactor, ScenarioResult, Shock,
    StressConfig, StressScenario, TradeStress,
};
pub use volatility::{ewma_volatility, realized_volatility};
