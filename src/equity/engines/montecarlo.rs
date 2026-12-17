//! Monte Carlo pricing engine.
//!
//! - Terminal-value simulation (exact GBM step, 1-D Sobol) for European
//!   payoffs; path-wise simulation with Exact / Euler / Milstein stepping.
//! - **Parallel, streamed path generation**: every path derives its own
//!   deterministic RNG stream from (seed, path index), so paths are
//!   generated in parallel with rayon, results are independent of thread
//!   scheduling, and no draw matrix is materialized.
//! - **Multi-dimensional quasi-Monte Carlo**: with the (default) `Sobol`
//!   sampler, path-wise routes use a low-discrepancy sequence through a
//!   **Brownian bridge**, so the best coordinates carry each path's coarse
//!   structure.
//! - Dupire local vol dynamics, Brownian-bridge barrier correction,
//!   geometric control variate for arithmetic Asians.
//! - American exercise via **two-pass Longstaff-Schwartz** (regression on
//!   one set of paths, valuation on an independent set — removes foresight
//!   bias) with a cubic polynomial basis; under Heston the paths and the
//!   regression basis carry the `(spot, variance)` state, stepping the
//!   Andersen QE scheme.
//! - [`stats`] reports the standard error alongside the price.
//! - Greeks by central-difference bump-and-reprice with common random
//!   numbers (deterministic draws make every reprice use identical paths).
//!
//! Path dynamics come from the stochastic-process layer
//! ([`core::montecarlo::process`](crate::core::montecarlo::process) +
//! [`equity::processes`](crate::equity::processes)): the SDE's
//! drift/diffusion live in the process object (GBM / local vol as a
//! [`BlackScholesProcess`], Heston as the two-factor [`HestonProcess`]),
//! and Euler / Milstein / exact stepping are generic over it. A new model
//! plugs in by implementing the process trait; the per-path stream and
//! stepping structure is factor-agnostic.

use libm::exp;
use rayon::prelude::*;

use crate::core::data_models::EquityOptionData;
use crate::core::errors::RustyQLibError;
use crate::core::fft::Complex;
use crate::core::montecarlo::process::{StochasticProcess, StochasticProcess1D};
use crate::core::montecarlo::{path_normals, pseudo_normals, sobol_normals, PathDraws};
use crate::core::trade::PutOrCall;
use crate::core::utils::{observation_steps, ContractStyle};
use crate::equity::accumulator::AccumulatorPayoff;
use crate::equity::asian::{self, AsianStrikeType, AveragingType};
use crate::equity::autocallable::AutocallablePayoff;
use crate::equity::barrier::{BarrierDirection, KnockType};
use crate::equity::bump::BumpedMarket;
use crate::equity::cliquet::CliquetPayoff;
use crate::equity::heston::HestonParams;
use crate::equity::local_vol::LocalVol;
use crate::equity::processes::{
    BlackScholesProcess, HestonProcess, HestonScheme, SabrProcess, VolDynamics,
};
use crate::equity::rbergomi::{black_on_forward, RBergomiGenerator, RBergomiParams};
use crate::equity::sabr::SabrParams;
use crate::equity::utils::Model;
use crate::equity::vanilla_option::{AsianPayoff, BarrierPayoff, EquityOption, VanillaPayoff};
use crate::equity::variance_swap::VarianceSwapPayoff;

/// Re-exported from the asset-agnostic process layer, where the schemes
/// are defined once against any SDE's drift/diffusion coefficients.
pub use crate::core::montecarlo::process::DiscretizationScheme;

/// Re-exported from the asset-agnostic path layer. The sampler choice
/// reaches only the **GBM / local-vol** routes (terminal and path-wise
/// Black-Scholes simulation): the stochastic-vol routes (Heston, SABR,
/// rough Bergomi) and the Longstaff-Schwartz passes always draw seeded
/// pseudo-random antithetic streams, whatever `mc_sampler` says.
pub use crate::core::montecarlo::paths::Sampler;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MonteCarloConfig {
    pub paths: usize,
    /// 1 = terminal simulation (exact); > 1 = path-wise stepping.
    /// Local vol always steps path-wise (at least [`LOCAL_VOL_MIN_STEPS`]).
    pub time_steps: usize,
    pub scheme: DiscretizationScheme,
    /// Point set for the GBM / local-vol routes only; see [`Sampler`]
    /// for the routes that ignore it.
    pub sampler: Sampler,
    pub seed: u64,
}

pub const LOCAL_VOL_MIN_STEPS: usize = 100;
/// Step floor for full-truncation Euler, whose O(dt) variance-truncation
/// bias needs a fine grid.
pub const HESTON_MIN_STEPS: usize = 250;
/// Step floor under Andersen QE, which is near bias-free on coarse grids
/// (that is its point) — the floor only keeps enough resolution for the
/// vol path itself.
pub const HESTON_QE_MIN_STEPS: usize = 25;
/// Minimum monitoring steps for path-dependent payoffs.
pub const PATH_DEPENDENT_MIN_STEPS: usize = 100;
/// Step floor for rough Bergomi. The exact scheme's variance path
/// carries no discretization bias at any resolution (the joint Gaussian
/// is exact on the grid); the floor resolves the spot's
/// integrated-variance sums. Above
/// [`RBergomiGenerator::EXACT_MAX_STEPS`] the engine switches to the
/// FFT-accelerated hybrid scheme, so fine grids stay affordable.
pub const RBERGOMI_MIN_STEPS: usize = 100;
/// Step floor for SABR: the log-Euler forward step freezes the CEV vol
/// over each step, so the grid must resolve the vol path.
pub const SABR_MIN_STEPS: usize = 100;

impl Default for MonteCarloConfig {
    fn default() -> Self {
        MonteCarloConfig {
            paths: 100_000,
            time_steps: 1,
            scheme: DiscretizationScheme::Exact,
            sampler: Sampler::Sobol,
            seed: 42,
        }
    }
}

impl MonteCarloConfig {
    /// Read the sampling configuration from contract data, reporting bad
    /// `mc_scheme` / `mc_sampler` strings as typed errors naming the field.
    pub fn from_data(data: &EquityOptionData) -> Result<Self, RustyQLibError> {
        let defaults = MonteCarloConfig::default();
        let scheme = match data.mc_scheme.as_deref() {
            Some(s) => s
                .parse::<DiscretizationScheme>()
                .map_err(|e| RustyQLibError::invalid_input("mc_scheme", e))?,
            None => defaults.scheme,
        };
        // approximate schemes need real time-stepping to mean anything
        let default_steps = match scheme {
            DiscretizationScheme::Exact => 1,
            _ => 252,
        };
        let sampler = match data.mc_sampler.as_deref() {
            Some(s) => s
                .parse::<Sampler>()
                .map_err(|e| RustyQLibError::invalid_input("mc_sampler", e))?,
            None => defaults.sampler,
        };
        Ok(MonteCarloConfig {
            paths: data.simulation.unwrap_or(defaults.paths as u64) as usize,
            time_steps: data.mc_time_steps.unwrap_or(default_steps),
            scheme,
            sampler,
            seed: data.mc_seed.unwrap_or(defaults.seed),
        })
    }

    /// Domain checks on the sampling parameters; field names match the
    /// [`EquityOptionBuilder`](crate::equity::builder::EquityOptionBuilder)
    /// setters.
    pub fn validate(&self) -> Result<(), RustyQLibError> {
        if self.paths == 0 {
            return Err(RustyQLibError::invalid_input(
                "paths",
                "Monte Carlo needs at least one path",
            ));
        }
        if self.time_steps == 0 {
            return Err(RustyQLibError::invalid_input(
                "mc_time_steps",
                "Monte Carlo needs at least one time step",
            ));
        }
        Ok(())
    }
}

/// Price with sampling diagnostics.
///
/// `std_err` is the standard error of the mean, computed over
/// **antithetic pair averages** (pair members are negatively correlated
/// by construction, so the naive per-path estimator misstates the
/// error; for independent draws the pair-averaged estimator is equally
/// unbiased). It is `None` when the GBM / local-vol routes run on the
/// low-discrepancy sampler, whose deterministic points admit no
/// sample-variance error estimate; the stochastic-vol routes (Heston,
/// SABR, rough Bergomi) and the LSMC always simulate pseudo-random
/// antithetic streams regardless of `sampler`, so they always report
/// it. For the LSMC it reflects valuation-pass noise only (not
/// regression uncertainty).
#[derive(Debug, Clone, Copy)]
pub struct McStats {
    pub pv: f64,
    pub std_err: Option<f64>,
    pub paths: usize,
    pub steps: usize,
}

/// Deterministic per-chunk accumulator for path values: the mean sums
/// every path; the standard error treats each antithetic pair
/// (2k, 2k+1) as one sample. Chunk boundaries are pair-aligned
/// ([`PATH_CHUNK`] is even), so pairs never straddle chunks.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct PathAccum {
    sum: f64,
    pair_sum: f64,
    pair_sq: f64,
    pairs: usize,
    pending: f64,
    has_pending: bool,
}

impl PathAccum {
    pub(crate) fn push(&mut self, index: usize, value: f64) {
        self.sum += value;
        if index % 2 == 0 {
            self.pending = value;
            self.has_pending = true;
        } else {
            let p = 0.5 * (self.pending + value);
            self.pair_sum += p;
            self.pair_sq += p * p;
            self.pairs += 1;
            self.has_pending = false;
        }
    }

    /// Count a trailing unpaired path (odd path count) as its own sample.
    fn flush(&mut self) {
        if self.has_pending {
            let p = self.pending;
            self.pair_sum += p;
            self.pair_sq += p * p;
            self.pairs += 1;
            self.has_pending = false;
        }
    }

    /// Fold two chunk accumulators in deterministic order.
    pub(crate) fn merge(mut self, mut other: PathAccum) -> PathAccum {
        self.flush();
        other.flush();
        PathAccum {
            sum: self.sum + other.sum,
            pair_sum: self.pair_sum + other.pair_sum,
            pair_sq: self.pair_sq + other.pair_sq,
            pairs: self.pairs + other.pairs,
            pending: 0.0,
            has_pending: false,
        }
    }
}

pub(crate) fn summarize(
    mut acc: PathAccum,
    n: usize,
    steps: usize,
    offset: f64,
    qmc: bool,
) -> McStats {
    acc.flush();
    // the price is the plain mean over every path — identical to the
    // pre-pairing computation to the last bit
    let mean = acc.sum / n as f64;
    let std_err = if qmc || acc.pairs == 0 {
        None
    } else {
        let m = acc.pairs as f64;
        let pair_mean = acc.pair_sum / m;
        let var = (acc.pair_sq / m - pair_mean * pair_mean).max(0.0);
        Some((var / m).sqrt())
    };
    McStats {
        pv: mean + offset,
        std_err,
        paths: n,
        steps,
    }
}

/// Market inputs snapshot; Greeks bump these fields and reprice with the
/// same draws (common random numbers).
#[derive(Debug, Clone, Copy)]
struct MarketParams {
    s0: f64,
    strike: f64,
    r: f64,
    q: f64,
    sigma: f64,
    t: f64,
}

fn market_params(option: &EquityOption, m: &BumpedMarket) -> MarketParams {
    let maturity = option.base.maturity_date;
    // strike-less payoffs (forward-start, autocallable) read the surface
    // at their own anchor, the same one `EquityOption::volatility` uses,
    // so a price and its bumped Greeks cannot land on different points
    let vol_strike = option
        .payoff
        .vol_anchor_strike(m.base_forward(maturity))
        .unwrap_or(option.base.strike_price);
    MarketParams {
        s0: m.spot(),
        strike: option.base.strike_price,
        r: m.risk_free_rate(maturity),
        q: m.carry_yield(),
        sigma: m.volatility(vol_strike, maturity),
        t: m.time_to_maturity(maturity).max(1e-6),
    }
}

/// Cash dividend amounts bucketed per simulation step (None if there are
/// none): path simulation subtracts them at the ex-date step.
fn dividends_per_step(option: &EquityOption, t: f64, steps: usize) -> Option<Vec<f64>> {
    if option.market.cash_dividends.is_empty() {
        return None;
    }
    let dt = t / steps as f64;
    let mut buckets = vec![0.0; steps];
    for (date, amount) in &option.market.cash_dividends {
        let td = crate::equity::conventions::year_fraction(option.market.valuation_date, *date);
        if td > 0.0 && td <= t {
            let idx = (((td / dt).ceil() as usize).max(1) - 1).min(steps - 1);
            buckets[idx] += amount;
        }
    }
    Some(buckets)
}

/// Escrowed-model spot consistent with the bumped market params: rho bumps
/// shift the dividend discounting, delta bumps move the raw spot.
///
/// Cash dividends are discounted at the net carry `r - carry` (here
/// `p.r - p.q`, `p.q` being the total carry), matching the analytic engine
/// and the jump-model forward; see
/// [`EquityOptionBase::pv_cash_dividends`](crate::equity::vanilla_option::EquityOptionBase::pv_cash_dividends).
fn escrowed_spot(option: &EquityOption, p: &MarketParams) -> f64 {
    let dr = p.r - option.risk_free_rate();
    let mut pv = 0.0;
    for (date, amount) in &option.market.cash_dividends {
        let td = crate::equity::conventions::year_fraction(option.market.valuation_date, *date);
        if td > 0.0 && td <= p.t {
            // df(td) e^{-dr td} discounts at the bumped rate p.r;
            // e^{p.q td} moves it to the net carry (p.r - p.q).
            pv += amount * option.market.discount_curve.df(td) * ((p.q - dr) * td).exp();
        }
    }
    p.s0 - pv
}

/// Price under a market view; `None` prices the base market. Bumped
/// views reprice with the same deterministic draws as the base price
/// (common random numbers), so bumped-minus-base differences are free of
/// sampling noise.
pub fn npv(option: &EquityOption, bumped_market: Option<&BumpedMarket>) -> f64 {
    stats(option, bumped_market).pv
}

/// Price with standard error and simulation diagnostics (the batch
/// pricing path reads the standard error from here).
///
/// Input domains (positive spot and vol, unexpired maturity) and
/// engine/payoff support (e.g. no at-hit rebates on this engine) are
/// enforced at construction by the builder / `check_engine_support`,
/// not re-checked here.
pub(crate) fn stats(option: &EquityOption, bumped_market: Option<&BumpedMarket>) -> McStats {
    let base = BumpedMarket::base(&option.market);
    let m = bumped_market.unwrap_or(&base);
    price(option, &market_params(option, m))
}

fn price(option: &EquityOption, p: &MarketParams) -> McStats {
    match option.payoff.exercise_style() {
        ContractStyle::American | ContractStyle::Bermudan(_) => american_npv(option, p),
        _ => european_npv(option, p),
    }
}

// Greeks: central-difference bumps with common random numbers, produced
// by the central sensitivity engine (`crate::equity::greeks`) through
// bumped-market reprices of [`npv`] — every bumped reprice reuses the
// base price's draws.
// Where the payoff is smooth enough, the pathwise estimator below
// replaces the delta/vega bumps.

/// Pathwise delta and vega for the exact terminal-GBM route: differentiate
/// the discounted payoff along each path instead of bumping,
///
/// ```text
/// dV/dS0    = e^{-rT} E[ payoff'(S_T) * S_T / S0 ]
/// dV/dsigma = e^{-rT} E[ payoff'(S_T) * S_T * (sqrt(T) Z - sigma T) ]
/// ```
///
/// (`S0` the escrowed spot, `payoff'` = ±indicator for a vanilla). One
/// simulation instead of four, no finite-difference bias, and the same
/// draws as the price, so the estimates are exactly reproducible.
///
/// Applies to European vanilla payoffs on constant-vol GBM with one-step
/// terminal simulation; returns `None` outside that scope (path-dependent,
/// multi-step, local vol, Heston, American), where the central bump
/// stencils take over. The kink at the strike has measure zero, so the
/// interchange of derivative and expectation is valid for vanillas.
pub(crate) fn pathwise_delta_vega(option: &EquityOption) -> Option<(f64, f64)> {
    let vanilla = option.payoff.as_any().downcast_ref::<VanillaPayoff>()?;
    if !matches!(vanilla.exercise_style, ContractStyle::European) {
        return None;
    }
    if option.model != Model::Gbm {
        return None;
    }
    let cfg = option.mc_cfg();
    if effective_steps(cfg, &option.model) > 1 {
        return None;
    }
    let p = market_params(option, &BumpedMarket::base(&option.market));
    let df = exp(-p.r * p.t);
    let drift = (p.r - p.q - 0.5 * p.sigma * p.sigma) * p.t;
    let sqrt_t = p.t.sqrt();
    let vol_sqrt_t = p.sigma * sqrt_t;
    let s0 = escrowed_spot(option, &p);
    let z = match cfg.sampler {
        Sampler::Sobol => sobol_normals(cfg.paths),
        Sampler::PseudoRandom => pseudo_normals(cfg.paths, cfg.seed),
    };
    let sign = match vanilla.put_or_call {
        PutOrCall::Call => 1.0,
        PutOrCall::Put => -1.0,
    };
    let partials: Vec<(f64, f64)> = z
        .par_chunks(PATH_CHUNK)
        .map(|chunk| {
            let (mut delta_sum, mut vega_sum) = (0.0, 0.0);
            for z in chunk {
                let s_t = s0 * exp(drift + vol_sqrt_t * z);
                let in_the_money = match vanilla.put_or_call {
                    PutOrCall::Call => s_t > p.strike,
                    PutOrCall::Put => s_t < p.strike,
                };
                if in_the_money {
                    delta_sum += sign * s_t / s0;
                    vega_sum += sign * s_t * (sqrt_t * z - p.sigma * p.t);
                }
            }
            (delta_sum, vega_sum)
        })
        .collect();
    let (delta_sum, vega_sum) = partials
        .into_iter()
        .fold((0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
    let n = cfg.paths as f64;
    Some((df * delta_sum / n, df * vega_sum / n))
}

/// First-order adjoint Greeks from **one** simulation.
#[derive(Debug, Clone, Copy)]
pub(crate) struct AadGreeks {
    pub delta: f64,
    /// Sensitivity to a parallel implied-vol shift.
    pub vega: f64,
    pub rho: f64,
}

/// Delta, vega and rho from a backward adjoint sweep per path: the path
/// stepping and the payoff (via [`Payoff::path_payoff_var`]) are recorded
/// on an AAD tape with the market inputs as roots, and one reverse pass
/// per path yields all three sensitivities — the cost does not grow with
/// the number of Greeks. Holding the draws fixed these are the classical
/// pathwise estimators: unbiased for continuous payoffs.
///
/// Theta is deliberately absent: differentiating with the Brownian path
/// held fixed while the time grid moves is not well-defined, so theta
/// stays with the bump stencils.
///
/// Scope: European exercise, a payoff that opts into AAD (vanilla,
/// Asian, lookback, forward-start — the continuous ones), and dynamics
/// with a tape-safe stepping recursion: GBM under any scheme
/// ([`gbm_aad_greeks`]), Heston through the full-truncation recursion
/// ([`heston_aad_greeks`]). Local vol, rough Bergomi and SABR stay with
/// the bump stencils: local vol's surface interpolation is not on the
/// tape, rough Bergomi's whole-path Cholesky draw has no per-step
/// recursion to tape, and SABR has no taped stepping recursion. And
/// discontinuous payoffs
/// (barrier, binary, autocallable) never opt in because the
/// almost-everywhere derivative of their indicator is zero.
pub(crate) fn aad_greeks(option: &EquityOption) -> Option<AadGreeks> {
    if !matches!(option.payoff.exercise_style(), ContractStyle::European) {
        return None;
    }
    match option.model {
        Model::Gbm => gbm_aad_greeks(option),
        Model::Heston(_) => heston_aad_greeks(option),
        // local vol's surface interpolation is off the tape; rBergomi's
        // whole-path Cholesky draw has no per-step recursion to tape;
        // SABR keeps the bump stencils
        Model::LocalVol | Model::RBergomi(_) | Model::Sabr(_) => None,
    }
}

/// GBM adjoint sweep with `(S0, sigma, r)` as tape roots. All three
/// schemes are taped — exact log-normal, Euler, Milstein — so switching
/// the discretization keeps one-simulation Greeks.
fn gbm_aad_greeks(option: &EquityOption) -> Option<AadGreeks> {
    use crate::core::aad::{Tape, Var};
    let cfg = option.mc_cfg();
    let p = market_params(option, &BumpedMarket::base(&option.market));
    let steps = if option.payoff.is_path_dependent() {
        effective_steps(cfg, &option.model).max(PATH_DEPENDENT_MIN_STEPS)
    } else {
        effective_steps(cfg, &option.model).max(1)
    };
    // capability probe before spinning up the parallel loop
    {
        let tape = Tape::new();
        let probe: Vec<Var> = (0..steps.max(2)).map(|_| tape.var(p.s0)).collect();
        option.payoff.path_payoff_var(&probe, p.strike)?;
    }
    let dt = p.t / steps as f64;
    let draws = PathDraws::new(cfg.sampler, cfg.seed, steps, dt);
    let divs = dividends_per_step(option, p.t, steps);
    let chunks = cfg.paths.div_ceil(PATH_CHUNK);
    let partials: Vec<(f64, f64, f64)> = (0..chunks)
        .into_par_iter()
        .map(|chunk| {
            let mut z = vec![0.0; steps];
            let mut w = vec![0.0; steps];
            let mut dw = vec![0.0; steps];
            let tape = Tape::new();
            let mut path_vars: Vec<Var> = Vec::with_capacity(steps);
            let (mut delta_sum, mut vega_sum, mut rho_sum) = (0.0, 0.0, 0.0);
            for i in chunk * PATH_CHUNK..((chunk + 1) * PATH_CHUNK).min(cfg.paths) {
                draws.fill(i, &mut z, &mut w, &mut dw);
                tape.clear();
                path_vars.clear();
                let s0 = tape.var(p.s0);
                let sigma = tape.var(p.sigma);
                let r = tape.var(p.r);
                let mut s = s0;
                for (step_idx, dwi) in dw.iter().enumerate() {
                    s = match cfg.scheme {
                        // exact: s * exp((r - q - sigma^2/2) dt + sigma dW)
                        DiscretizationScheme::Exact => {
                            let exponent =
                                (r - p.q) * dt - sigma * sigma * (0.5 * dt) + sigma * *dwi;
                            s * exponent.exp()
                        }
                        DiscretizationScheme::Euler => {
                            (s * ((r - p.q) * dt + sigma * *dwi + 1.0)).maxf(0.0)
                        }
                        DiscretizationScheme::Milstein => {
                            let correction = sigma * sigma * (0.5 * (dwi * dwi - dt));
                            (s * ((r - p.q) * dt + sigma * *dwi + correction + 1.0)).maxf(0.0)
                        }
                    };
                    if let Some(divs) = &divs {
                        if divs[step_idx] != 0.0 {
                            s = (s - divs[step_idx]).maxf(1e-8);
                        }
                    }
                    path_vars.push(s);
                }
                let payoff = option
                    .payoff
                    .path_payoff_var(&path_vars, p.strike)
                    .expect("the probe above guaranteed AAD support");
                let discounted = payoff * (-(r * p.t)).exp();
                let g = discounted.grad();
                delta_sum += g.wrt(s0);
                vega_sum += g.wrt(sigma);
                rho_sum += g.wrt(r);
            }
            (delta_sum, vega_sum, rho_sum)
        })
        .collect();
    let (delta_sum, vega_sum, rho_sum) = partials
        .into_iter()
        .fold((0.0, 0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2));
    let n = cfg.paths as f64;
    Some(AadGreeks {
        delta: delta_sum / n,
        vega: vega_sum / n,
        rho: rho_sum / n,
    })
}

/// Heston adjoint sweep: the **full-truncation Euler** recursion is
/// recorded on the tape with `(S0, vol-shift, r)` as roots, where the
/// vol-shift root enters through the library's Heston vega convention —
/// `v0 = (sqrt(v0) + shift)^2`, `theta = (sqrt(theta) + shift)^2` — so
/// `d/d shift` at zero is exactly the vega the bump engine estimates.
///
/// Full truncation rather than QE because the tape needs a smooth
/// recursion: QE's branch switch and its mass at zero have no useful
/// pathwise derivative, while the FT step is differentiable wherever
/// `v != 0` (the truncation kink has measure zero away from the origin;
/// the variance floor is nudged to `1e-12` so `sqrt` stays finite).
/// The price itself still comes from the QE engine — both estimate the
/// same Greeks, FT merely needs its fine step floor here.
fn heston_aad_greeks(option: &EquityOption) -> Option<AadGreeks> {
    use crate::core::aad::{Tape, Var};
    let hp = *option.heston_params();
    let cfg = option.mc_cfg();
    let p = market_params(option, &BumpedMarket::base(&option.market));
    let steps = cfg.time_steps.max(HESTON_MIN_STEPS);
    // capability probe before spinning up the parallel loop
    {
        let tape = Tape::new();
        let probe: Vec<Var> = (0..steps.max(2)).map(|_| tape.var(p.s0)).collect();
        option.payoff.path_payoff_var(&probe, p.strike)?;
    }
    let dt = p.t / steps as f64;
    let sqrt_dt = dt.sqrt();
    let rho_perp = (1.0 - hp.rho * hp.rho).sqrt();
    let divs = dividends_per_step(option, p.t, steps);
    let chunks = cfg.paths.div_ceil(PATH_CHUNK);
    let partials: Vec<(f64, f64, f64)> = (0..chunks)
        .into_par_iter()
        .map(|chunk| {
            let mut z = vec![0.0; 2 * steps];
            let tape = Tape::new();
            let mut path_vars: Vec<Var> = Vec::with_capacity(steps);
            let (mut delta_sum, mut vega_sum, mut rho_sum) = (0.0, 0.0, 0.0);
            for i in chunk * PATH_CHUNK..((chunk + 1) * PATH_CHUNK).min(cfg.paths) {
                path_normals(cfg.seed, (i / 2) as u64, &mut z);
                let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
                tape.clear();
                path_vars.clear();
                let s0 = tape.var(p.s0);
                let vol_shift = tape.var(0.0);
                let r = tape.var(p.r);
                let sqrt_v0 = vol_shift + hp.v0.sqrt();
                let sqrt_theta = vol_shift + hp.theta.sqrt();
                let theta_var = sqrt_theta * sqrt_theta;
                let mut s = s0;
                let mut v = sqrt_v0 * sqrt_v0;
                for j in 0..steps {
                    let dw_s = sqrt_dt * sign * z[2 * j];
                    let dw_v = hp.rho * dw_s + rho_perp * sqrt_dt * sign * z[2 * j + 1];
                    // floor nudged off zero so sqrt' stays finite on tape
                    let v_pos = v.maxf(1e-12);
                    let sqrt_v = v_pos.sqrt();
                    s = s * ((r - p.q) * dt - v_pos * (0.5 * dt) + sqrt_v * dw_s).exp();
                    if let Some(divs) = &divs {
                        if divs[j] != 0.0 {
                            s = (s - divs[j]).maxf(1e-8);
                        }
                    }
                    v = v + (theta_var - v_pos) * (hp.kappa * dt) + sqrt_v * (hp.vol_of_vol * dw_v);
                    path_vars.push(s);
                }
                let payoff = option
                    .payoff
                    .path_payoff_var(&path_vars, p.strike)
                    .expect("the probe above guaranteed AAD support");
                let discounted = payoff * (-(r * p.t)).exp();
                let g = discounted.grad();
                delta_sum += g.wrt(s0);
                vega_sum += g.wrt(vol_shift);
                rho_sum += g.wrt(r);
            }
            (delta_sum, vega_sum, rho_sum)
        })
        .collect();
    let (delta_sum, vega_sum, rho_sum) = partials
        .into_iter()
        .fold((0.0, 0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2));
    let n = cfg.paths as f64;
    Some(AadGreeks {
        delta: delta_sum / n,
        vega: vega_sum / n,
        rho: rho_sum / n,
    })
}

// ── Model dynamics as a stochastic process ──────────────────────────────

/// The option's dynamics under the (possibly bumped) market `p`, as a
/// [`BlackScholesProcess`] the generic stepping consumes.
fn bs_process<'a>(option: &'a EquityOption, p: &MarketParams) -> BlackScholesProcess<'a> {
    let vol = match option.model {
        Model::Gbm => VolDynamics::Const(p.sigma),
        Model::LocalVol => {
            // vega bumps enter as a parallel shift of the implied surface
            let shift = p.sigma - option.volatility();
            let carry = option.carry_yield();
            let spot = option.market.spot.value();
            // memoized per option instance: within a Greek batch only the
            // legs that move the surface or the horizon re-sample the grid
            let key = [
                std::sync::Arc::as_ptr(&option.market.vol_surface) as u64,
                std::sync::Arc::as_ptr(&option.market.discount_curve) as u64,
                spot.to_bits(),
                carry.to_bits(),
                shift.to_bits(),
                p.t.to_bits(),
            ];
            let grid = option.lv_grids.get_or_insert_with(key, || {
                LocalVol::new(
                    &option.market.vol_surface,
                    &option.market.discount_curve,
                    // the local vol function is frozen at the calibration
                    // spot; spot bumps (delta/gamma) move the path start,
                    // not the model
                    spot,
                    carry,
                    shift,
                )
                // sampled once; the paths only query t in [0, p.t]
                .to_grid(p.t)
            });
            VolDynamics::LocalGrid(grid.as_ref().clone())
        }
        Model::Heston(_) => unreachable!("Heston paths are generated by the dedicated routes"),
        Model::RBergomi(_) => unreachable!("rBergomi paths are generated by the dedicated routes"),
        Model::Sabr(_) => unreachable!("SABR paths are generated by the dedicated routes"),
    };
    BlackScholesProcess::new(p.r - p.q, vol)
}

fn effective_steps(cfg: &MonteCarloConfig, model: &Model) -> usize {
    match model {
        Model::LocalVol => cfg.time_steps.max(LOCAL_VOL_MIN_STEPS),
        Model::Heston(_) => {
            // Exact selects the QE scheme (see `run_heston_paths`), which
            // tolerates far coarser grids than full-truncation Euler
            let floor = match cfg.scheme {
                DiscretizationScheme::Exact => HESTON_QE_MIN_STEPS,
                _ => HESTON_MIN_STEPS,
            };
            cfg.time_steps.max(floor)
        }
        Model::RBergomi(_) => cfg.time_steps.max(RBERGOMI_MIN_STEPS),
        Model::Sabr(_) => cfg.time_steps.max(SABR_MIN_STEPS),
        Model::Gbm => cfg.time_steps,
    }
}

/// Paths per parallel work unit. Each chunk is summed serially in index
/// order and chunk results are folded in order, so totals are bit-exact
/// reproducible regardless of thread scheduling.
const PATH_CHUNK: usize = 4096;

/// Low-discrepancy points are deterministic, so a sample-variance
/// standard error has no statistical meaning for them. Only the GBM /
/// local-vol routes honour `cfg.sampler`; the stochastic-vol and LSMC
/// routes draw pseudo-random streams unconditionally and pass `false`
/// to [`summarize`] directly.
fn is_qmc(cfg: &MonteCarloConfig) -> bool {
    matches!(cfg.sampler, Sampler::Sobol)
}

/// Parallel map-reduce over paths: `eval(dw, scratch)` values one path from
/// its Brownian increments; returns the pair-aware sums deterministically.
fn run_paths<F>(paths: usize, steps: usize, draws: &PathDraws, eval: F) -> PathAccum
where
    F: Fn(&[f64], &mut Vec<f64>) -> f64 + Sync,
{
    let chunks = paths.div_ceil(PATH_CHUNK);
    let partials: Vec<PathAccum> = (0..chunks)
        .into_par_iter()
        .map(|chunk| {
            let mut z = vec![0.0; steps];
            let mut w = vec![0.0; steps];
            let mut dw = vec![0.0; steps];
            let mut scratch = Vec::new();
            let mut acc = PathAccum::default();
            for i in chunk * PATH_CHUNK..((chunk + 1) * PATH_CHUNK).min(paths) {
                draws.fill(i, &mut z, &mut w, &mut dw);
                acc.push(i, eval(&dw, &mut scratch));
            }
            acc
        })
        .collect();
    partials
        .into_iter()
        .fold(PathAccum::default(), PathAccum::merge)
}

/// One Black-Scholes (GBM / local-vol) path on the step grid: evolve
/// under `scheme`, then take the step's cash dividend off the spot
/// (floored at `1e-8`), in that order — the sequence every
/// Black-Scholes path route shares. `record(j, s)` receives the spot at
/// the end of step `j` (the path routes push it, the LSMC fills a slice,
/// the terminal route ignores it); returns the terminal spot.
fn simulate_bs_path(
    process: &BlackScholesProcess,
    scheme: DiscretizationScheme,
    s0: f64,
    dt: f64,
    dw: &[f64],
    divs: Option<&Vec<f64>>,
    mut record: impl FnMut(usize, f64),
) -> f64 {
    let mut s = s0;
    for (i, d) in dw.iter().enumerate() {
        s = process.evolve(scheme, i as f64 * dt, s, dt, *d);
        if let Some(divs) = divs {
            s = (s - divs[i]).max(1e-8);
        }
        record(i, s);
    }
    s
}

/// One two-factor path on the seeded antithetic pseudo-random streams
/// every stochastic-vol route uses: path `i` reads stream `i / 2` into
/// `z` (`2 * steps` normals) and odd paths negate the draws, so pairs
/// `(2k, 2k + 1)` are antithetic; each step hands the process
/// **independent** increments `sign * sqrt(dt) * z` (the process applies
/// its own correlation). `on_step(j, x, x_next)` runs after step `j`
/// with the pre-step state `x` and the freshly evolved `x_next`, which
/// it may adjust in place (cash dividends) and record; the primitive
/// then commits `x_next` as the next step's state.
#[allow(clippy::too_many_arguments)]
fn simulate_two_factor<P: StochasticProcess>(
    process: &P,
    seed: u64,
    i: usize,
    x0: [f64; 2],
    steps: usize,
    dt: f64,
    z: &mut [f64],
    mut on_step: impl FnMut(usize, &[f64; 2], &mut [f64; 2]),
) {
    path_normals(seed, (i / 2) as u64, z);
    let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
    let sqrt_dt = dt.sqrt();
    let mut x = x0;
    let mut x_next = [0.0; 2];
    for j in 0..steps {
        let dw = [sign * sqrt_dt * z[2 * j], sign * sqrt_dt * z[2 * j + 1]];
        process.evolve(j as f64 * dt, &x, dt, &dw, &mut x_next);
        on_step(j, &x, &mut x_next);
        x = x_next;
    }
}

// ── European ────────────────────────────────────────────────────────────

fn european_npv(option: &EquityOption, p: &MarketParams) -> McStats {
    if option.model.is_heston() {
        return heston_european_npv(option, p);
    }
    if option.model.is_rbergomi() {
        return rbergomi_european_npv(option, p);
    }
    if option.model.is_sabr() {
        return sabr_european_npv(option, p);
    }
    if option.payoff.is_path_dependent() {
        // barriers get the Brownian-bridge crossing correction; Asians get
        // the geometric control variate; anything else path-dependent uses
        // its own path_payoff with discrete monitoring
        return if let Some(barrier) = option
            .payoff
            .as_any()
            .downcast_ref::<BarrierPayoff>()
            .filter(|b| b.barrier2.is_none() && b.rebate == 0.0)
        {
            barrier_npv(option, barrier, p)
        } else if let Some(asian) = option.payoff.as_any().downcast_ref::<AsianPayoff>() {
            asian_npv(option, asian, p)
        } else if let Some(auto) = option.payoff.as_any().downcast_ref::<AutocallablePayoff>() {
            autocall_npv(option, auto, p)
        } else if let Some(accu) = option.payoff.as_any().downcast_ref::<AccumulatorPayoff>() {
            accumulator_npv(option, accu, p)
        } else if let Some(cliq) = option.payoff.as_any().downcast_ref::<CliquetPayoff>() {
            cliquet_npv(option, cliq, p)
        } else if let Some(vs) = option.payoff.as_any().downcast_ref::<VarianceSwapPayoff>() {
            variance_swap_npv(option, vs, p)
        } else {
            generic_path_npv(option, p)
        };
    }
    let cfg = option.mc_cfg();
    let steps = effective_steps(cfg, &option.model);
    let df = exp(-p.r * p.t);
    if steps <= 1 {
        // exact one-step GBM transition (constant vol only)
        let drift = (p.r - p.q - 0.5 * p.sigma * p.sigma) * p.t;
        let vol_sqrt_t = p.sigma * p.t.sqrt();
        let s0 = escrowed_spot(option, p);
        let z = match cfg.sampler {
            Sampler::Sobol => sobol_normals(cfg.paths),
            Sampler::PseudoRandom => pseudo_normals(cfg.paths, cfg.seed),
        };
        let partials: Vec<PathAccum> = z
            .par_chunks(PATH_CHUNK)
            .enumerate()
            .map(|(chunk_idx, chunk)| {
                let mut acc = PathAccum::default();
                for (j, z) in chunk.iter().enumerate() {
                    let v = df
                        * option
                            .payoff
                            .payoff(s0 * exp(drift + vol_sqrt_t * z), p.strike);
                    acc.push(chunk_idx * PATH_CHUNK + j, v);
                }
                acc
            })
            .collect();
        let acc = partials
            .into_iter()
            .fold(PathAccum::default(), PathAccum::merge);
        return summarize(acc, cfg.paths, 1, 0.0, is_qmc(cfg));
    }
    let dt = p.t / steps as f64;
    let process = bs_process(option, p);
    let draws = PathDraws::new(cfg.sampler, cfg.seed, steps, dt);
    let divs = dividends_per_step(option, p.t, steps);
    let acc = run_paths(cfg.paths, steps, &draws, |dw, _| {
        let s = simulate_bs_path(&process, cfg.scheme, p.s0, dt, dw, divs.as_ref(), |_, _| {});
        df * option.payoff.payoff(s, p.strike)
    });
    summarize(acc, cfg.paths, steps, 0.0, is_qmc(cfg))
}

/// Path-dependent pricing through [`Payoff::path_payoff`] on discretely
/// monitored paths.
fn generic_path_npv(option: &EquityOption, p: &MarketParams) -> McStats {
    let cfg = option.mc_cfg();
    let steps = effective_steps(cfg, &option.model).max(PATH_DEPENDENT_MIN_STEPS);
    let dt = p.t / steps as f64;
    let df = exp(-p.r * p.t);
    let process = bs_process(option, p);
    let draws = PathDraws::new(cfg.sampler, cfg.seed, steps, dt);
    let divs = dividends_per_step(option, p.t, steps);
    let acc = run_paths(cfg.paths, steps, &draws, |dw, path| {
        path.clear();
        simulate_bs_path(&process, cfg.scheme, p.s0, dt, dw, divs.as_ref(), |_, s| {
            path.push(s)
        });
        df * option.payoff.path_payoff_from(p.s0, path, p.strike)
    });
    summarize(acc, cfg.paths, steps, 0.0, is_qmc(cfg))
}

/// Asian pricing. Arithmetic fixed-strike Asians under plain GBM use the
/// geometric average as a control variate: the same paths price both
/// averages, the closed-form discrete geometric value corrects the
/// difference, and the variance collapses because the two payoffs are
/// highly correlated. Every other combination (geometric, floating strike,
/// local vol, approximate schemes) prices through the generic path route.
fn asian_npv(option: &EquityOption, asian: &AsianPayoff, p: &MarketParams) -> McStats {
    let cfg = option.mc_cfg();
    let use_control_variate = asian.averaging == AveragingType::Arithmetic
        && asian.strike_type == AsianStrikeType::FixedStrike
        && option.model == Model::Gbm
        && cfg.scheme == DiscretizationScheme::Exact
        && option.market.cash_dividends.is_empty();
    if !use_control_variate {
        return generic_path_npv(option, p);
    }
    let steps = effective_steps(cfg, &option.model).max(PATH_DEPENDENT_MIN_STEPS);
    let dt = p.t / steps as f64;
    let drift_dt = (p.r - p.q - 0.5 * p.sigma * p.sigma) * dt;
    let df = exp(-p.r * p.t);
    let draws = PathDraws::new(cfg.sampler, cfg.seed, steps, dt);
    let acc = run_paths(cfg.paths, steps, &draws, |dw, _| {
        let mut s = p.s0;
        let mut sum_s = 0.0;
        let mut log_sum = 0.0;
        for d in dw {
            s *= exp(drift_dt + p.sigma * d);
            sum_s += s;
            log_sum += s.ln();
        }
        let arithmetic = sum_s / steps as f64;
        let geometric = (log_sum / steps as f64).exp();
        df * (option.payoff.payoff(arithmetic, p.strike)
            - option.payoff.payoff(geometric, p.strike))
    });
    let geo_closed = asian::geometric_asian_price(
        p.s0,
        p.strike,
        p.r,
        p.q,
        p.sigma,
        p.t,
        Some(steps),
        *option.payoff.put_or_call(),
    );
    summarize(acc, cfg.paths, steps, geo_closed, is_qmc(cfg))
}

/// One Brownian-bridge step of a path's barrier survival weight against
/// a single continuously-monitored level `h`: crossing at the node kills
/// the path outright, otherwise the bridge crossing probability
/// `exp(-2ab / (sigma^2 dt))` (`a`, `b` the log-distances of the step's
/// two nodes from the barrier, `sigma` the vol that drove the step)
/// discounts the survival. Shared by the GBM / local-vol route
/// ([`barrier_npv`]) and the stochastic-vol routes ([`bridge_survival`]).
///
/// A path absorbed at the origin (a CEV SABR forward, `s_next == 0`)
/// cannot cross an **up** barrier inside the step, so no bridge factor
/// is applied there — the log-distance would be infinite and, against a
/// non-finite vol, the exponent `NaN`. The vol floor guards the
/// `sigma -> 0` division (the GBM route's vol is already floored well
/// above it upstream, so it is a no-op there).
fn bridge_step(
    survival: &mut f64,
    s_prev: f64,
    s_next: f64,
    sigma: f64,
    h: f64,
    down: bool,
    dt: f64,
) {
    if *survival > 0.0 {
        let crossed = if down { s_next <= h } else { s_next >= h };
        if crossed {
            *survival = 0.0;
        } else if down || s_next > 0.0 {
            // probability the bridge touched the barrier inside the step
            let (a, b) = if down {
                ((s_prev / h).ln(), (s_next / h).ln())
            } else {
                ((h / s_prev).ln(), (h / s_next).ln())
            };
            let sigma = sigma.max(1e-8);
            *survival *= 1.0 - (-2.0 * a * b / (sigma * sigma * dt)).exp();
        }
        // else: absorbed at zero under an up barrier — it stays below
        // the level for good, the survival is untouched
    }
}

/// Barrier pricing with a Brownian-bridge crossing correction: each path
/// carries a survival probability that accounts for the chance of touching
/// the barrier *between* monitoring points, removing the O(sqrt(dt))
/// discrete-monitoring bias and reducing variance (conditional Monte Carlo).
fn barrier_npv(option: &EquityOption, barrier: &BarrierPayoff, p: &MarketParams) -> McStats {
    let cfg = option.mc_cfg();
    let steps = effective_steps(cfg, &option.model).max(PATH_DEPENDENT_MIN_STEPS);
    let dt = p.t / steps as f64;
    let down = barrier.direction == BarrierDirection::Down;
    let out = barrier.knock == KnockType::Out;
    let h = barrier.barrier;
    let knocked_at_start = if down { p.s0 <= h } else { p.s0 >= h };
    if knocked_at_start && out {
        return McStats {
            pv: 0.0,
            std_err: None,
            paths: cfg.paths,
            steps,
        };
    }
    let df = exp(-p.r * p.t);
    let process = bs_process(option, p);
    let draws = PathDraws::new(cfg.sampler, cfg.seed, steps, dt);
    let divs = dividends_per_step(option, p.t, steps);
    let acc = run_paths(cfg.paths, steps, &draws, |dw, _| {
        let mut s = p.s0;
        let mut survival = if knocked_at_start { 0.0 } else { 1.0 };
        for (i, d) in dw.iter().enumerate() {
            // one vol lookup serves both the step and the bridge
            // crossing probability below
            let sigma = process.vol(s, i as f64 * dt);
            let mut s_next = process.step_with_vol(cfg.scheme, i as f64 * dt, s, dt, *d, sigma);
            if let Some(divs) = &divs {
                s_next = (s_next - divs[i]).max(1e-8);
            }
            bridge_step(&mut survival, s, s_next, sigma, h, down, dt);
            s = s_next;
        }
        let vanilla_leg = option.payoff.payoff(s, p.strike);
        let weight = if out { survival } else { 1.0 - survival };
        df * weight * vanilla_leg
    });
    summarize(acc, cfg.paths, steps, 0.0, is_qmc(cfg))
}

/// Observation grid for a scheduled payoff on a path of `steps` steps
/// over life `t`: per-observation path indices and discount factors.
/// Explicit `observation_times` (business-day adjusted call dates as
/// year fractions) map to the nearest grid step through
/// [`observation_steps`] — strictly increasing, and an observation that
/// collapses onto an already-used step is dropped **together with its
/// time**, so `obs_idx[m]` and `dfs[m]` always describe the same fixing
/// (a repeated index would pay a phoenix coupon twice) — and discount at
/// their exact times; without them observations are equally spaced.
fn observation_grid(
    option: &EquityOption,
    n_obs: usize,
    observation_times: Option<&Vec<f64>>,
    t: f64,
    r: f64,
    steps: usize,
) -> (Vec<usize>, Vec<f64>) {
    let dr = r - option.risk_free_rate();
    let n_obs = n_obs.max(1);
    let (obs_idx, obs_times): (Vec<usize>, Vec<f64>) = match observation_times {
        Some(times) => observation_steps(times, t, steps).into_iter().unzip(),
        None => {
            let dt = t / steps as f64;
            let idx: Vec<usize> = (1..=n_obs).map(|m| m * steps / n_obs - 1).collect();
            let times = idx.iter().map(|&i| (i + 1) as f64 * dt).collect();
            (idx, times)
        }
    };
    let dfs = obs_times
        .iter()
        .map(|&tm| option.market.discount_curve.df(tm) * exp(-dr * tm))
        .collect();
    (obs_idx, dfs)
}

/// GBM / local-vol valuation of a payoff with a fixing schedule — the
/// Black-Scholes counterpart of the observation-aligned arms of
/// [`route_sv_paths`]: the step count is rounded up to a multiple of
/// `n_obs` so every observation lands exactly on a simulation step,
/// [`observation_grid`] supplies the per-observation path indices and
/// discount factors, and `eval(path, obs_idx, dfs)` values one path.
fn observation_aligned_npv(
    option: &EquityOption,
    p: &MarketParams,
    n_obs: usize,
    observation_times: Option<&Vec<f64>>,
    eval: impl Fn(&[f64], &[usize], &[f64]) -> f64 + Sync,
) -> McStats {
    let cfg = option.mc_cfg();
    let n_obs = n_obs.max(1);
    let steps = effective_steps(cfg, &option.model)
        .max(PATH_DEPENDENT_MIN_STEPS)
        .div_ceil(n_obs)
        * n_obs;
    let dt = p.t / steps as f64;
    let (obs_idx, dfs) = observation_grid(option, n_obs, observation_times, p.t, p.r, steps);
    let divs = dividends_per_step(option, p.t, steps);
    let process = bs_process(option, p);
    let draws = PathDraws::new(cfg.sampler, cfg.seed, steps, dt);
    let acc = run_paths(cfg.paths, steps, &draws, |dw, path| {
        path.clear();
        simulate_bs_path(&process, cfg.scheme, p.s0, dt, dw, divs.as_ref(), |_, s| {
            path.push(s)
        });
        eval(path, &obs_idx, &dfs)
    });
    summarize(acc, cfg.paths, steps, 0.0, is_qmc(cfg))
}

/// Autocallable valuation: cash flows land on their own call dates, so
/// each path value is the redemption amount times the discount factor of
/// its payment date (curve discount factors, shifted consistently under
/// rho bumps). Steps are aligned so every observation falls exactly on a
/// simulation step. Runs under GBM and local vol.
fn autocall_npv(option: &EquityOption, auto: &AutocallablePayoff, p: &MarketParams) -> McStats {
    observation_aligned_npv(
        option,
        p,
        auto.observations,
        auto.observation_times.as_ref(),
        |path, obs_idx, dfs| auto.path_value(path, obs_idx, dfs),
    )
}

/// Accumulator valuation: daily accruals land on their own observation
/// dates (each discounted on the option's curve), with the knock-out
/// checked **discretely** at each observation — the contractual daily-
/// close convention. Steps are aligned so every observation falls exactly
/// on a simulation step. Runs under GBM and local vol; the Heston route
/// lives in `heston_european_npv`.
fn accumulator_npv(option: &EquityOption, accu: &AccumulatorPayoff, p: &MarketParams) -> McStats {
    observation_aligned_npv(option, p, accu.observations, None, |path, obs_idx, dfs| {
        accu.path_value(path, obs_idx, dfs, p.strike)
    })
}

/// Variance-swap valuation on the GBM / local-vol route:
/// observation-aligned step grid, [`VarianceSwapPayoff::path_value`]
/// per path (the discretely monitored contract). The stochastic-vol
/// models route through [`route_sv_paths`]'s variance-swap arm.
fn variance_swap_npv(option: &EquityOption, vs: &VarianceSwapPayoff, p: &MarketParams) -> McStats {
    observation_aligned_npv(option, p, vs.observations, None, |path, obs_idx, dfs| {
        vs.path_value(path, obs_idx, dfs, p.t)
    })
}

/// Cliquet valuation on the GBM / local-vol route: reset-aligned step
/// grid, [`CliquetPayoff::path_value`] per path. The stochastic-vol
/// models route through [`route_sv_paths`]'s cliquet arm instead.
fn cliquet_npv(option: &EquityOption, cliq: &CliquetPayoff, p: &MarketParams) -> McStats {
    observation_aligned_npv(option, p, cliq.resets, None, |path, obs_idx, dfs| {
        cliq.path_value(path, obs_idx, dfs)
    })
}

// ── Stochastic-vol payoff routing ───────────────────────────────────────

/// One payoff-routing implementation shared by every stochastic-vol
/// path route (Heston, SABR, rough Bergomi): barriers get the
/// Brownian-bridge crossing correction, autocallables and accumulators
/// price on observation-aligned step grids, and everything else routes
/// through `path_payoff` (path-dependent) or the terminal payoff.
///
/// `run(steps, dt, eval)` generates the model's paths on the given grid
/// and folds `eval(spots, vols)` over them — the only model-specific
/// part. What used to be three ~90-line copies of this block (one per
/// model) is now one site; a change to the bridge logic or the
/// observation alignment cannot silently miss a model again.
///
/// Every `run` draws seeded pseudo-random antithetic streams whatever
/// `cfg.sampler` says (see [`Sampler`]), so the standard error is
/// always statistically meaningful here and [`summarize`] is told so
/// directly rather than through [`is_qmc`].
fn route_sv_paths(
    option: &EquityOption,
    p: &MarketParams,
    steps: usize,
    run: impl Fn(usize, f64, &(dyn Fn(&[f64], &[f64]) -> f64 + Sync)) -> PathAccum,
) -> McStats {
    let cfg = option.mc_cfg();
    let dt = p.t / steps as f64;
    let df = exp(-p.r * p.t);

    // the bridge correction covers one continuously-monitored level with
    // no rebate — the same filter as the GBM route; double barriers and
    // rebated barriers fall through to `path_payoff` below, which
    // monitors both levels discretely and pays the rebate at expiry
    if let Some(barrier) = option
        .payoff
        .as_any()
        .downcast_ref::<BarrierPayoff>()
        .filter(|b| b.barrier2.is_none() && b.rebate == 0.0)
    {
        let down = barrier.direction == BarrierDirection::Down;
        let out = barrier.knock == KnockType::Out;
        let h = barrier.barrier;
        let knocked_at_start = if down { p.s0 <= h } else { p.s0 >= h };
        if knocked_at_start && out {
            return McStats {
                pv: 0.0,
                std_err: None,
                paths: cfg.paths,
                steps,
            };
        }
        let eval = |spots: &[f64], vols: &[f64]| {
            let weight = bridge_survival(spots, vols, p.s0, h, down, dt, knocked_at_start, out);
            df * weight * option.payoff.payoff(*spots.last().unwrap(), p.strike)
        };
        let acc = run(steps, dt, &eval);
        return summarize(acc, cfg.paths, steps, 0.0, false);
    }

    if let Some(auto) = option.payoff.as_any().downcast_ref::<AutocallablePayoff>() {
        let n_obs = auto.observations.max(1);
        let steps = steps.div_ceil(n_obs) * n_obs;
        let dt = p.t / steps as f64;
        let (obs_idx, dfs) = observation_grid(
            option,
            n_obs,
            auto.observation_times.as_ref(),
            p.t,
            p.r,
            steps,
        );
        let eval = |spots: &[f64], _: &[f64]| auto.path_value(spots, &obs_idx, &dfs);
        let acc = run(steps, dt, &eval);
        return summarize(acc, cfg.paths, steps, 0.0, false);
    }

    if let Some(accu) = option.payoff.as_any().downcast_ref::<AccumulatorPayoff>() {
        let n_obs = accu.observations.max(1);
        let steps = steps.div_ceil(n_obs) * n_obs;
        let dt = p.t / steps as f64;
        let (obs_idx, dfs) = observation_grid(option, n_obs, None, p.t, p.r, steps);
        let eval = |spots: &[f64], _: &[f64]| accu.path_value(spots, &obs_idx, &dfs, p.strike);
        let acc = run(steps, dt, &eval);
        return summarize(acc, cfg.paths, steps, 0.0, false);
    }

    if let Some(cliq) = option.payoff.as_any().downcast_ref::<CliquetPayoff>() {
        let n_obs = cliq.resets.max(1);
        let steps = steps.div_ceil(n_obs) * n_obs;
        let dt = p.t / steps as f64;
        let (obs_idx, dfs) = observation_grid(option, n_obs, None, p.t, p.r, steps);
        let eval = |spots: &[f64], _: &[f64]| cliq.path_value(spots, &obs_idx, &dfs);
        let acc = run(steps, dt, &eval);
        return summarize(acc, cfg.paths, steps, 0.0, false);
    }

    if let Some(vs) = option.payoff.as_any().downcast_ref::<VarianceSwapPayoff>() {
        let n_obs = vs.observations.max(1);
        let steps = steps.div_ceil(n_obs) * n_obs;
        let dt = p.t / steps as f64;
        let (obs_idx, dfs) = observation_grid(option, n_obs, None, p.t, p.r, steps);
        let eval = |spots: &[f64], _: &[f64]| vs.path_value(spots, &obs_idx, &dfs, p.t);
        let acc = run(steps, dt, &eval);
        return summarize(acc, cfg.paths, steps, 0.0, false);
    }

    let path_dependent = option.payoff.is_path_dependent();
    let eval = |spots: &[f64], _: &[f64]| {
        let v = if path_dependent {
            option.payoff.path_payoff_from(p.s0, spots, p.strike)
        } else {
            option.payoff.payoff(*spots.last().unwrap(), p.strike)
        };
        df * v
    };
    let acc = run(steps, dt, &eval);
    summarize(acc, cfg.paths, steps, 0.0, false)
}

/// Brownian-bridge survival weight of one simulated path against a
/// single continuously-monitored barrier: per step, crossing at the
/// node kills the path outright, otherwise the bridge crossing
/// probability `exp(-2ab / (sigma^2 dt))` discounts the survival
/// ([`bridge_step`], with `vols[i]` the vol that drove step `i`).
/// Returns the knock-out survival weight, or its complement for
/// knock-ins.
#[allow(clippy::too_many_arguments)]
fn bridge_survival(
    spots: &[f64],
    vols: &[f64],
    s0: f64,
    h: f64,
    down: bool,
    dt: f64,
    knocked_at_start: bool,
    out: bool,
) -> f64 {
    let mut survival = if knocked_at_start { 0.0 } else { 1.0 };
    let mut s_prev = s0;
    for (i, &s_next) in spots.iter().enumerate() {
        bridge_step(&mut survival, s_prev, s_next, vols[i], h, down, dt);
        s_prev = s_next;
    }
    if out {
        survival
    } else {
        1.0 - survival
    }
}

// ── Heston stochastic volatility paths ──────────────────────────────────

/// Heston simulation on seeded per-path pseudo-random streams. The
/// default (`Exact`) scheme selects Andersen QE with martingale
/// correction; `mc_scheme: euler`/`milstein` select full-truncation
/// Euler. Vega bumps map to a parallel shift of the instantaneous and
/// long-run vol.
fn heston_european_npv(option: &EquityOption, p: &MarketParams) -> McStats {
    let hp = option
        .heston_params()
        .with_vol_shift(p.sigma - option.volatility());
    let cfg = option.mc_cfg();
    // same monitoring floor as the Black-Scholes path routes — under the
    // QE floor of 25 steps a path-dependent payoff (fixing dates, barrier
    // monitoring) would otherwise land on too coarse a grid
    let steps = if option.payoff.is_path_dependent() {
        effective_steps(cfg, &option.model).max(PATH_DEPENDENT_MIN_STEPS)
    } else {
        effective_steps(cfg, &option.model)
    };
    route_sv_paths(option, p, steps, |steps, dt, eval| {
        run_heston_paths(option, p, &hp, steps, dt, eval)
    })
}

/// Parallel Heston path generation through the two-factor
/// [`HestonProcess`] (Andersen QE-M under the default `Exact` scheme,
/// full-truncation Euler otherwise): `eval(spots, vols)` receives the
/// path's spot levels and the per-step vols (`sqrt(v_t)` entering each
/// step).
fn run_heston_paths<F>(
    option: &EquityOption,
    p: &MarketParams,
    hp: &HestonParams,
    steps: usize,
    dt: f64,
    eval: F,
) -> PathAccum
where
    F: Fn(&[f64], &[f64]) -> f64 + Sync,
{
    let cfg = option.mc_cfg();
    // Exact requests the best transition sampling available => Andersen
    // QE-M; Euler/Milstein keep the plain full-truncation Euler stepping
    let scheme = match cfg.scheme {
        DiscretizationScheme::Exact => HestonScheme::QuadraticExponential,
        _ => HestonScheme::FullTruncation,
    };
    let process = HestonProcess {
        drift_rate: p.r - p.q,
        params: *hp,
        scheme,
    };
    let divs = dividends_per_step(option, p.t, steps);
    let chunks = cfg.paths.div_ceil(PATH_CHUNK);
    let partials: Vec<PathAccum> = (0..chunks)
        .into_par_iter()
        .map(|chunk| {
            let mut z = vec![0.0; 2 * steps];
            let mut spots = vec![0.0; steps];
            let mut vols = vec![0.0; steps];
            let mut acc = PathAccum::default();
            for i in chunk * PATH_CHUNK..((chunk + 1) * PATH_CHUNK).min(cfg.paths) {
                simulate_two_factor(
                    &process,
                    cfg.seed,
                    i,
                    [p.s0, hp.v0],
                    steps,
                    dt,
                    &mut z,
                    |j, x, x_next| {
                        // the vol entering the step, for the barrier bridge
                        vols[j] = x[1].max(0.0).sqrt();
                        if let Some(divs) = &divs {
                            x_next[0] = (x_next[0] - divs[j]).max(1e-8);
                        }
                        spots[j] = x_next[0];
                    },
                );
                acc.push(i, eval(&spots, &vols));
            }
            acc
        })
        .collect();
    partials
        .into_iter()
        .fold(PathAccum::default(), PathAccum::merge)
}

// ── SABR stochastic volatility paths ────────────────────────────────────

/// Forward level at which [`SabrProcess::evolve`] absorbs a CEV
/// (`beta < 1`) path at zero. The bridge vol is evaluated on the
/// forward floored here, so an absorbed path cannot send
/// `alpha F^(beta-1)` to infinity and poison the survival weight.
use crate::equity::processes::CEV_ABSORB as SABR_CEV_ABSORB;

/// SABR valuation: two-factor `(forward, alpha)` simulation of the
/// **forward to the option's expiry** (driftless under its expiry
/// measure — exactly the measure the Hagan smile is written in, so the
/// simulated vanilla converges to the analytic route up to the
/// expansion's own accuracy). Spot levels for path-dependent payoffs
/// come from the deterministic carry, `S_t = F_t e^{-(r-q)(T-t)}`, and
/// cash dividends drop the forward by their own forward value at the
/// ex-date step (equivalent to the escrowed forward). Payoff routing
/// mirrors the Heston route: Brownian-bridge barrier correction,
/// observation-aligned autocallables/accumulators, generic path
/// payoffs. Vega bumps scale `alpha` so the ATM vol shifts in parallel.
fn sabr_european_npv(option: &EquityOption, p: &MarketParams) -> McStats {
    let f0 = p.s0 * ((p.r - p.q) * p.t).exp();
    let sp = option
        .sabr_params()
        .with_vol_shift(p.sigma - option.volatility(), f0);
    let cfg = option.mc_cfg();
    let steps = if option.payoff.is_path_dependent() {
        effective_steps(cfg, &option.model).max(PATH_DEPENDENT_MIN_STEPS)
    } else {
        effective_steps(cfg, &option.model)
    };
    route_sv_paths(option, p, steps, |steps, dt, eval| {
        run_sabr_paths(option, p, &sp, steps, dt, eval)
    })
}

/// Parallel SABR path generation through the two-factor [`SabrProcess`]
/// (log-Euler forward step, exact lognormal `alpha` transition):
/// `eval(spots, vols)` receives the path's **spot** levels (converted
/// from the simulated forward by the deterministic carry) and the
/// lognormal vol entering each step — the same contract as
/// [`run_heston_paths`].
fn run_sabr_paths<F>(
    option: &EquityOption,
    p: &MarketParams,
    sp: &SabrParams,
    steps: usize,
    dt: f64,
    eval: F,
) -> PathAccum
where
    F: Fn(&[f64], &[f64]) -> f64 + Sync,
{
    let cfg = option.mc_cfg();
    let process = SabrProcess { params: *sp };
    let carry = p.r - p.q;
    let divs = dividends_per_step(option, p.t, steps);
    // deterministic-carry factors: spot at each step end from the
    // simulated forward, and the forward value of an ex-date dividend
    let spot_factor: Vec<f64> = (0..steps)
        .map(|j| exp(-carry * (p.t - (j + 1) as f64 * dt)))
        .collect();
    let f0 = p.s0 * exp(carry * p.t);
    let chunks = cfg.paths.div_ceil(PATH_CHUNK);
    let partials: Vec<PathAccum> = (0..chunks)
        .into_par_iter()
        .map(|chunk| {
            let mut z = vec![0.0; 2 * steps];
            let mut spots = vec![0.0; steps];
            let mut vols = vec![0.0; steps];
            let mut acc = PathAccum::default();
            for i in chunk * PATH_CHUNK..((chunk + 1) * PATH_CHUNK).min(cfg.paths) {
                simulate_two_factor(
                    &process,
                    cfg.seed,
                    i,
                    [f0, sp.alpha],
                    steps,
                    dt,
                    &mut z,
                    |j, x, x_next| {
                        // the lognormal vol entering the step, for the
                        // barrier bridge; evaluated on the floored
                        // forward so an absorbed CEV path (`x[0] == 0`
                        // for `beta < 1`) reports a finite vol instead
                        // of `+inf` (which turned the bridge exponent
                        // into NaN)
                        vols[j] = x[1] * x[0].max(SABR_CEV_ABSORB).powf(sp.beta - 1.0);
                        if let Some(divs) = &divs {
                            // a cash dividend at the ex-date drops the
                            // forward by its own forward value
                            x_next[0] = (x_next[0] - divs[j] / spot_factor[j]).max(1e-8);
                        }
                        spots[j] = x_next[0] * spot_factor[j];
                    },
                );
                acc.push(i, eval(&spots, &vols));
            }
            acc
        })
        .collect();
    partials
        .into_iter()
        .fold(PathAccum::default(), PathAccum::merge)
}

// ── Rough Bergomi stochastic volatility paths ───────────────────────────

/// Rough Bergomi valuation. The vol leg is sampled jointly through a
/// [`RBergomiGenerator`]: the **exact scheme** (one Cholesky factor of
/// the joint Gaussian law per pricing — zero variance-path
/// discretization bias) up to
/// [`RBergomiGenerator::EXACT_MAX_STEPS`] steps, the FFT-accelerated
/// **hybrid scheme** (Bennedsen-Lunde-Pakkanen) on finer grids.
///
/// European vanillas without cash dividends price on the **conditional
/// (Romano-Touzi / mixed) estimator**: conditional on the vol path the
/// terminal spot is lognormal, so each path contributes a Black price
/// with the leverage-adjusted forward and the orthogonal `(1 - rho^2)`
/// share of the integrated variance — the spot's own noise is integrated
/// out analytically, collapsing the variance of the estimator. Every
/// other payoff simulates full spot paths ([`run_rbergomi_paths`]) with
/// the same payoff routing as the Heston route (barrier bridge
/// correction, observation-aligned autocallables/accumulators, generic
/// path payoffs). Vega bumps map to a parallel shift of the forward vol
/// `sqrt(xi0)`.
fn rbergomi_european_npv(option: &EquityOption, p: &MarketParams) -> McStats {
    let rp = option
        .rbergomi_params()
        .with_vol_shift(p.sigma - option.volatility());
    let cfg = option.mc_cfg();
    let steps = if option.payoff.is_path_dependent() {
        effective_steps(cfg, &option.model).max(PATH_DEPENDENT_MIN_STEPS)
    } else {
        effective_steps(cfg, &option.model)
    };

    if option
        .payoff
        .as_any()
        .downcast_ref::<VanillaPayoff>()
        .is_some()
        && option.market.cash_dividends.is_empty()
    {
        return rbergomi_vanilla_mixed(option, p, &rp, steps);
    }

    route_sv_paths(option, p, steps, |steps, dt, eval| {
        run_rbergomi_paths(option, p, &rp, steps, dt, eval)
    })
}

/// Conditional (mixed) estimator for European vanillas under rough
/// Bergomi. Per path only the vol leg `(dW^v, VH)` is simulated; the
/// left-point sums
///
/// ```text
/// I = sum sqrt(V_{j-1}) dW^v_j,     Q = sum V_{j-1} dt
/// ```
///
/// give the conditionally lognormal terminal spot: forward
/// `F exp(rho I - rho^2 Q / 2)`, log-variance `(1 - rho^2) Q`, and the
/// path contributes the discounted Black price on those. The
/// discrete-time conditional expectation is exact (the left-point
/// variance is measurable before each increment), so this agrees with
/// the full path simulation at the same grid while integrating out the
/// orthogonal spot noise.
fn rbergomi_vanilla_mixed(
    option: &EquityOption,
    p: &MarketParams,
    rp: &RBergomiParams,
    steps: usize,
) -> McStats {
    let cfg = option.mc_cfg();
    let gen = RBergomiGenerator::for_grid(rp.hurst, steps, p.t)
        .expect("validated rBergomi parameters must yield a vol-leg sampler");
    let dt = p.t / steps as f64;
    let df = exp(-p.r * p.t);
    let forward = p.s0 * exp((p.r - p.q) * p.t);
    let put_or_call = *option.payoff.put_or_call();
    let (rho, orth) = (rp.rho, 1.0 - rp.rho * rp.rho);
    let chunks = cfg.paths.div_ceil(PATH_CHUNK);
    let partials: Vec<PathAccum> = (0..chunks)
        .into_par_iter()
        .map(|chunk| {
            let mut z = vec![0.0; 2 * steps];
            let mut dwv = vec![0.0; steps];
            let mut volterra = vec![0.0; steps];
            let mut scratch: Vec<Complex> = Vec::new();
            let mut acc = PathAccum::default();
            for i in chunk * PATH_CHUNK..((chunk + 1) * PATH_CHUNK).min(cfg.paths) {
                // antithetic pairs share a stream with a negated draw
                path_normals(cfg.seed, (i / 2) as u64, &mut z);
                if !i.is_multiple_of(2) {
                    for zi in z.iter_mut() {
                        *zi = -*zi;
                    }
                }
                gen.correlate(&z, &mut dwv, &mut volterra, &mut scratch);
                let mut v_left = rp.variance(0.0, 0.0);
                let (mut stoch_int, mut int_var) = (0.0, 0.0);
                for j in 0..steps {
                    stoch_int += v_left.sqrt() * dwv[j];
                    int_var += v_left * dt;
                    v_left = rp.variance(gen.times()[j], volterra[j]);
                }
                let f_cond = forward * exp(rho * stoch_int - 0.5 * rho * rho * int_var);
                let value =
                    df * black_on_forward(f_cond, p.strike, (orth * int_var).sqrt(), put_or_call);
                acc.push(i, value);
            }
            acc
        })
        .collect();
    let acc = partials
        .into_iter()
        .fold(PathAccum::default(), PathAccum::merge);
    // pseudo-random antithetic streams regardless of `cfg.sampler`
    summarize(acc, cfg.paths, steps, 0.0, false)
}

/// Parallel rough Bergomi spot-path generation on the exact scheme:
/// `eval(spots, vols)` receives the path's spot levels and the per-step
/// vols (`sqrt(V)` entering each step, for the barrier bridge). Each
/// path spends `2 * steps` normals on the correlated `(dW^v, VH)` draw
/// and `steps` more on the orthogonal spot noise; the log-Euler spot
/// step uses the left-point variance, so the discounted spot is an exact
/// discrete-time martingale.
fn run_rbergomi_paths<F>(
    option: &EquityOption,
    p: &MarketParams,
    rp: &RBergomiParams,
    steps: usize,
    dt: f64,
    eval: F,
) -> PathAccum
where
    F: Fn(&[f64], &[f64]) -> f64 + Sync,
{
    let cfg = option.mc_cfg();
    let gen = RBergomiGenerator::for_grid(rp.hurst, steps, p.t)
        .expect("validated rBergomi parameters must yield a vol-leg sampler");
    let (rho, rho_perp) = (rp.rho, (1.0 - rp.rho * rp.rho).sqrt());
    let sqrt_dt = dt.sqrt();
    let drift_dt = (p.r - p.q) * dt;
    let divs = dividends_per_step(option, p.t, steps);
    let chunks = cfg.paths.div_ceil(PATH_CHUNK);
    let partials: Vec<PathAccum> = (0..chunks)
        .into_par_iter()
        .map(|chunk| {
            let mut z = vec![0.0; 3 * steps];
            let mut dwv = vec![0.0; steps];
            let mut volterra = vec![0.0; steps];
            let mut spots = vec![0.0; steps];
            let mut vols = vec![0.0; steps];
            let mut scratch: Vec<Complex> = Vec::new();
            let mut acc = PathAccum::default();
            for i in chunk * PATH_CHUNK..((chunk + 1) * PATH_CHUNK).min(cfg.paths) {
                // antithetic pairs share a stream with a negated draw
                path_normals(cfg.seed, (i / 2) as u64, &mut z);
                if !i.is_multiple_of(2) {
                    for zi in z.iter_mut() {
                        *zi = -*zi;
                    }
                }
                gen.correlate(&z, &mut dwv, &mut volterra, &mut scratch);
                let mut s = p.s0;
                let mut v_left = rp.variance(0.0, 0.0);
                for j in 0..steps {
                    let vol = v_left.sqrt();
                    vols[j] = vol;
                    let dw = rho * dwv[j] + rho_perp * sqrt_dt * z[2 * steps + j];
                    s *= exp(drift_dt - 0.5 * v_left * dt + vol * dw);
                    if let Some(divs) = &divs {
                        s = (s - divs[j]).max(1e-8);
                    }
                    spots[j] = s;
                    v_left = rp.variance(gen.times()[j], volterra[j]);
                }
                acc.push(i, eval(&spots, &vols));
            }
            acc
        })
        .collect();
    partials
        .into_iter()
        .fold(PathAccum::default(), PathAccum::merge)
}

// ── American: two-pass Longstaff-Schwartz ───────────────────────────────

const LSMC_DEFAULT_STEPS: usize = 50;
const LSMC_BASIS: usize = 4;

/// Basis functions for the continuation-value regression: cubic in the
/// normalized spot. (An "include the payoff" basis is exactly collinear
/// with `[1, x]` for vanilla payoffs on in-the-money paths, so the cubic
/// term is the safe way to add flexibility.)
fn lsmc_basis(x: f64) -> [f64; LSMC_BASIS] {
    [1.0, x, x * x, x * x * x]
}

/// Exercise rights per path index k (spot at time (k+1)dt): every step
/// for American, only mapped steps for Bermudan.
fn exercise_mask(option: &EquityOption, t: f64, steps: usize) -> Vec<bool> {
    match option.payoff.exercise_style() {
        ContractStyle::Bermudan(times) => {
            let mut mask = vec![false; steps.saturating_sub(1)];
            for g in crate::core::utils::times_to_grid_steps(times, t, steps) {
                if g < steps {
                    mask[g - 1] = true;
                }
            }
            mask
        }
        _ => vec![true; steps.saturating_sub(1)],
    }
}

/// Two-pass least-squares Monte Carlo (Longstaff-Schwartz), generic
/// over the path simulator and the regression basis: pass 1 fits the
/// per-date continuation-value regressions on one set of paths; pass 2
/// applies the fitted exercise rule to an independent set, which
/// removes the foresight (in-sample) bias of single-pass LSMC. Always
/// uses pseudo-random per-path streams.
///
/// `simulate(seed, i, scratch, spots, aux)` fills path `i`'s spot
/// levels and an auxiliary state series (the variance path under
/// Heston; ignored by one-dimensional bases). `basis(s / s0, aux_j)`
/// maps the state at one exercise date to the regression features.
/// One scaffold instead of the former two verbatim copies — which is
/// how the dividend bug of 2026-08-19 managed to exist twice.
fn lsmc_two_pass<const K: usize, S: Send>(
    option: &EquityOption,
    p: &MarketParams,
    steps: usize,
    new_scratch: impl Fn() -> S + Sync + Send,
    simulate: impl Fn(u64, usize, &mut S, &mut [f64], &mut [f64]) + Sync,
    basis: impl Fn(f64, f64) -> [f64; K] + Sync,
) -> McStats {
    let cfg = option.mc_cfg();
    let dt = p.t / steps as f64;
    let allowed = exercise_mask(option, p.t, steps);
    let disc = exp(-p.r * dt);
    let seed_regression = cfg.seed ^ 0xA11C_E5ED;
    let seed_valuation = cfg.seed ^ 0xB0B5_1EED;

    // ── pass 1: simulate and fit regressions backwards
    // flat paths x steps buffers: two allocations instead of one Vec
    // pair per path (formerly 2 * paths heap objects with pointer
    // chasing through every regression loop)
    let mut spots_flat = vec![0.0; cfg.paths * steps];
    let mut aux_flat = vec![0.0; cfg.paths * steps];
    spots_flat
        .par_chunks_mut(steps)
        .zip(aux_flat.par_chunks_mut(steps))
        .enumerate()
        .for_each_init(&new_scratch, |scratch, (i, (spots, aux))| {
            simulate(seed_regression, i, scratch, spots, aux);
        });
    let spot_at = |i: usize, j: usize| spots_flat[i * steps + j];
    let aux_at = |i: usize, j: usize| aux_flat[i * steps + j];

    let mut cashflow: Vec<f64> = (0..cfg.paths)
        .map(|i| option.payoff.payoff(spot_at(i, steps - 1), p.strike))
        .collect();
    let mut betas: Vec<Option<[f64; K]>> = vec![None; steps.saturating_sub(1)];
    for step_idx in (0..steps - 1).rev() {
        for cf in cashflow.iter_mut() {
            *cf *= disc;
        }
        if !allowed[step_idx] {
            // no exercise right at this date: continuation only, no
            // regression fitted, so pass 2 cannot exercise here either
            continue;
        }
        let itm: Vec<usize> = (0..cfg.paths)
            .filter(|&i| option.payoff.payoff(spot_at(i, step_idx), p.strike) > 0.0)
            .collect();
        if itm.len() < K {
            continue;
        }
        let rows: Vec<([f64; K], f64)> = itm
            .iter()
            .map(|&i| {
                (
                    basis(spot_at(i, step_idx) / p.s0, aux_at(i, step_idx)),
                    cashflow[i],
                )
            })
            .collect();
        let Some(beta) = least_squares(&rows) else {
            continue;
        };
        for &i in &itm {
            let s = spot_at(i, step_idx);
            let pay = option.payoff.payoff(s, p.strike);
            let continuation = dot(&beta, &basis(s / p.s0, aux_at(i, step_idx)));
            if pay > continuation {
                cashflow[i] = pay;
            }
        }
        betas[step_idx] = Some(beta);
    }
    drop(spots_flat);
    drop(aux_flat);
    drop(cashflow);

    // ── pass 2: apply the fitted exercise rule to independent paths
    let partials: Vec<PathAccum> = (0..cfg.paths.div_ceil(PATH_CHUNK))
        .into_par_iter()
        .map(|chunk| {
            let mut scratch = new_scratch();
            let mut spots = vec![0.0; steps];
            let mut aux = vec![0.0; steps];
            let mut acc = PathAccum::default();
            for i in chunk * PATH_CHUNK..((chunk + 1) * PATH_CHUNK).min(cfg.paths) {
                simulate(seed_valuation, i, &mut scratch, &mut spots, &mut aux);
                let mut value = 0.0;
                let mut exercised = false;
                for k in 0..steps - 1 {
                    let pay = option.payoff.payoff(spots[k], p.strike);
                    if pay > 0.0 {
                        if let Some(beta) = &betas[k] {
                            let continuation = dot(beta, &basis(spots[k] / p.s0, aux[k]));
                            if pay > continuation {
                                value = pay * disc.powi(k as i32 + 1);
                                exercised = true;
                                break;
                            }
                        }
                    }
                }
                if !exercised {
                    value =
                        option.payoff.payoff(spots[steps - 1], p.strike) * disc.powi(steps as i32);
                }
                acc.push(i, value);
            }
            acc
        })
        .collect();
    let acc = partials
        .into_iter()
        .fold(PathAccum::default(), PathAccum::merge);
    // LSMC always simulates on pseudo-random per-path streams
    summarize(acc, cfg.paths, steps, 0.0, false)
}

/// American/Bermudan pricing by [`lsmc_two_pass`] over one-dimensional
/// GBM / local-vol paths with the cubic spot basis ([`lsmc_basis`]).
/// Heston takes its own instantiation ([`heston_american_npv`]): the
/// exercise decision there depends on the variance state, so both the
/// paths and the regression basis are two-dimensional.
fn american_npv(option: &EquityOption, p: &MarketParams) -> McStats {
    let cfg = option.mc_cfg();
    if option.model.is_heston() {
        return heston_american_npv(option, p);
    }
    let steps = if cfg.time_steps > 1 {
        cfg.time_steps
    } else {
        LSMC_DEFAULT_STEPS
    }
    .max(if option.model == Model::LocalVol {
        LOCAL_VOL_MIN_STEPS
    } else {
        1
    });
    let dt = p.t / steps as f64;
    let process = bs_process(option, p);
    let divs = dividends_per_step(option, p.t, steps);
    lsmc_two_pass(
        option,
        p,
        steps,
        || (vec![0.0; steps], vec![0.0; steps], vec![0.0; steps]),
        |seed, i, bufs, spots, _aux| {
            let (z, w, dw) = bufs;
            PathDraws::pseudo(seed, dt).fill(i, z, w, dw);
            simulate_bs_path(&process, cfg.scheme, p.s0, dt, dw, divs.as_ref(), |j, s| {
                spots[j] = s
            });
        },
        |x, _| lsmc_basis(x),
    )
}

// ── American under Heston ───────────────────────────────────────────────

const HESTON_LSMC_BASIS: usize = 6;

/// Regression basis over the two-dimensional Heston state: cubic in the
/// normalized spot plus the variance level and its spot cross term — the
/// continuation value of an American option under stochastic vol depends
/// on how much volatility is left, not just on where the spot is.
fn heston_lsmc_basis(x: f64, v: f64) -> [f64; HESTON_LSMC_BASIS] {
    [1.0, x, x * x, x * x * x, v, x * v]
}

/// Two-pass Longstaff-Schwartz under Heston dynamics
/// ([`lsmc_two_pass`] over the two-factor [`HestonProcess`] — Andersen
/// QE-M under the default `Exact` scheme, full-truncation Euler
/// otherwise — regressing on the `(spot, variance)` state). QE's
/// coarse-grid accuracy is what makes this affordable: the exercise
/// grid (default [`LSMC_DEFAULT_STEPS`]) is all the resolution it
/// needs, where full-truncation Euler must step at
/// [`HESTON_MIN_STEPS`].
fn heston_american_npv(option: &EquityOption, p: &MarketParams) -> McStats {
    let hp = option
        .heston_params()
        .with_vol_shift(p.sigma - option.volatility());
    let cfg = option.mc_cfg();
    let scheme = match cfg.scheme {
        DiscretizationScheme::Exact => HestonScheme::QuadraticExponential,
        _ => HestonScheme::FullTruncation,
    };
    let floor = match scheme {
        HestonScheme::QuadraticExponential => HESTON_QE_MIN_STEPS,
        HestonScheme::FullTruncation => HESTON_MIN_STEPS,
    };
    let steps = if cfg.time_steps > 1 {
        cfg.time_steps
    } else {
        LSMC_DEFAULT_STEPS
    }
    .max(floor);
    let dt = p.t / steps as f64;
    let process = HestonProcess {
        drift_rate: p.r - p.q,
        params: hp,
        scheme,
    };
    let divs = dividends_per_step(option, p.t, steps);
    lsmc_two_pass(
        option,
        p,
        steps,
        || vec![0.0; 2 * steps],
        |seed, i, z: &mut Vec<f64>, spots, vars| {
            simulate_two_factor(
                &process,
                seed,
                i,
                [p.s0, hp.v0],
                steps,
                dt,
                z,
                |j, _, x_next| {
                    if let Some(divs) = &divs {
                        x_next[0] = (x_next[0] - divs[j]).max(1e-8);
                    }
                    spots[j] = x_next[0];
                    vars[j] = x_next[1].max(0.0);
                },
            );
        },
        heston_lsmc_basis,
    )
}

fn dot<const K: usize>(a: &[f64; K], b: &[f64; K]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Least squares via the normal equations with partial-pivot Gaussian
/// elimination; None if (near-)singular. Generic over the basis size so
/// the one-dimensional (spot) and Heston (spot, variance) regressions
/// share it.
// elimination runs over `m[row][col]` subscripts; iterator forms would
// obscure the math
#[allow(clippy::needless_range_loop)]
fn least_squares<const K: usize>(rows: &[([f64; K], f64)]) -> Option<[f64; K]> {
    let mut m = [[0.0; K]; K];
    let mut rhs = [0.0; K];
    for (basis, y) in rows {
        for i in 0..K {
            for j in 0..K {
                m[i][j] += basis[i] * basis[j];
            }
            rhs[i] += basis[i] * y;
        }
    }
    for col in 0..K {
        let pivot =
            (col..K).max_by(|&i, &j| m[i][col].abs().partial_cmp(&m[j][col].abs()).unwrap())?;
        if m[pivot][col].abs() < 1e-10 {
            return None;
        }
        m.swap(col, pivot);
        rhs.swap(col, pivot);
        for row in col + 1..K {
            let f = m[row][col] / m[col][col];
            for c in col..K {
                m[row][c] -= f * m[col][c];
            }
            rhs[row] -= f * rhs[col];
        }
    }
    let mut beta = [0.0; K];
    for row in (0..K).rev() {
        let mut acc = rhs[row];
        for c in row + 1..K {
            acc -= m[row][c] * beta[c];
        }
        beta[row] = acc / m[row][row];
    }
    Some(beta)
}
