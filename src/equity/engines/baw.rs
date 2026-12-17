//! Barone-Adesi & Whaley (1987) quadratic approximation for American options.
//!
//! A fast, closed-form-ish alternative to a tree or PDE for American vanillas:
//! the early-exercise premium is approximated by the dominant term of the
//! quadratic (MacMillan) approximation to the American PDE, so pricing is a
//! European Black-Scholes evaluation plus a short Newton solve for the
//! critical exercise price. Accuracy is a few cents versus a fine binomial
//! tree for typical parameters — use it when speed matters more than the last
//! basis point (e.g. a large book revalued many times), and a tree/FD solve
//! when precision is paramount.
//!
//! Everything is expressed with a continuous cost of carry `b = r - q`, where
//! `q` is the total carry (dividend yield plus borrow). With `b = r - q` the
//! generalized Black-Scholes formula is exactly
//! [`bs_price`](crate::equity::blackscholes::bs_price), so the European leg is
//! shared with the rest of the library.
//!
//! Key properties the implementation preserves:
//! - early exercise is never optimal for a call when `q <= 0` and `r >= q`
//!   (the European is then worth at least `S e^{-qT} - K e^{-rT} >= S - K`;
//!   Merton's no-dividend call when `r >= 0`), nor for a put when `r <= 0`
//!   and `r <= q` (by put-call symmetry), so those equal the European;
//! - the price is bounded below by intrinsic value and by the European price
//!   (the early-exercise premium is non-negative). The approximate boundary
//!   can sit a little inside the region where the European is still worth
//!   more than exercising, so the result is floored at both.
//!
//! The critical price is a Newton solve from the paper's seed. Where the
//! carry outruns the vol (`b T > 2 sigma sqrt(T)` for a put, the mirror for
//! a call) that seed lands on the wrong side of the strike, and a bare
//! Newton iteration can wander off or stop where a short maturity has made
//! the residual merely small; such a solve is not trusted, and the root is
//! bracketed on the boundary's side of the strike and found by Newton
//! steps safeguarded with bisection. A solve the bare iteration gets right
//! is used as it is, to the bit.

use crate::core::solvers::{Root, Solver1d};
use crate::core::trade::PutOrCall;
use crate::core::utils::{norm_cdf, norm_pdf, ContractStyle};
use crate::equity::blackscholes::bs_price;
use crate::equity::bump::BumpedMarket;
use crate::equity::vanilla_option::EquityOption;

/// Relative convergence tolerance (in units of strike) for the critical-price
/// Newton iteration, and its iteration cap.
const CRIT_TOL: f64 = 1e-6;
const CRIT_MAX_ITER: usize = 100;
/// A converged Newton boundary whose next step would still move it by more
/// than this share of the strike sat on a residual too flat for the
/// tolerance to mean anything; it is solved again on a bracket.
const CRIT_STEP: f64 = 1e-3;
/// Precision of the bracketed boundary, relative to the strike.
const BRACKET_TOL: f64 = 1e-10;
/// Points tried on each side when searching for a bracket.
const BRACKET_STEPS: i32 = 60;
/// Once `(n - 1)^2` exceeds the constant term by this factor, the textbook
/// quadratic root that subtracts two nearly equal numbers has lost six
/// digits; the root is then taken from the product of the roots.
const CANCELLATION: f64 = 1e6;

/// What early exercise adds to the European price under the approximation.
#[derive(Debug, Clone, Copy, PartialEq)]
enum EarlyExercise {
    /// Never optimal: the American is the European.
    Never,
    /// Optimal beyond the critical price `s_star`; short of it the premium
    /// is `coefficient * (S / s_star)^exponent`.
    Boundary {
        s_star: f64,
        exponent: f64,
        coefficient: f64,
    },
    /// Optimal somewhere, but the approximation has no boundary to offer
    /// (a corner it was not built for: under negative rates the exercise
    /// region can be a band rather than a half-line): the model-free floor,
    /// the larger of the European and intrinsic.
    NoBoundary,
}

fn intrinsic_value(s: f64, k: f64, put_or_call: PutOrCall) -> f64 {
    match put_or_call {
        PutOrCall::Call => (s - k).max(0.0),
        PutOrCall::Put => (k - s).max(0.0),
    }
}

/// Whether early exercise is never optimal, exactly: a call when `q <= 0`
/// and `r >= q`, a put when `r <= 0` and `r <= q` (see the module docs).
fn never_exercised_early(r: f64, q: f64, put_or_call: PutOrCall) -> bool {
    match put_or_call {
        PutOrCall::Call => q <= 0.0 && r >= q,
        PutOrCall::Put => r <= 0.0 && r <= q,
    }
}

/// The early-exercise structure for `(K, r, q, sigma, T)`; spot-free, so
/// [`SpotKernel`] solves it once for a whole ladder.
fn early_exercise(k: f64, r: f64, q: f64, sigma: f64, t: f64, put_or_call: PutOrCall) -> EarlyExercise {
    if never_exercised_early(r, q, put_or_call) {
        return EarlyExercise::Never;
    }
    match premium_pieces(k, r, r - q, sigma, t, put_or_call) {
        Some((s_star, exponent, coefficient)) => EarlyExercise::Boundary {
            s_star,
            exponent,
            coefficient,
        },
        None => EarlyExercise::NoBoundary,
    }
}

/// The American value at `s` from the European one and the early-exercise
/// structure, floored at the European and at intrinsic. Shared by
/// [`price`] and [`SpotKernel::value`], so the two agree to the bit.
fn assemble(s: f64, k: f64, put_or_call: PutOrCall, euro: f64, early: EarlyExercise) -> f64 {
    let intrinsic = intrinsic_value(s, k, put_or_call);
    let american = match early {
        EarlyExercise::Never => return euro,
        EarlyExercise::NoBoundary => intrinsic,
        EarlyExercise::Boundary {
            s_star,
            exponent,
            coefficient,
        } => {
            let exercised = match put_or_call {
                PutOrCall::Call => s >= s_star,
                PutOrCall::Put => s <= s_star,
            };
            if exercised {
                intrinsic
            } else {
                euro + coefficient * (s / s_star).powf(exponent)
            }
        }
    };
    american.max(euro).max(intrinsic)
}

/// American vanilla price via the Barone-Adesi-Whaley approximation.
///
/// `q` is the total continuous carry, so the cost of carry is `b = r - q`.
/// Degenerate inputs (`t <= 0` or `sigma <= 0`) return intrinsic value.
pub fn price(s: f64, k: f64, r: f64, q: f64, sigma: f64, t: f64, put_or_call: PutOrCall) -> f64 {
    if t <= 0.0 || sigma <= 0.0 {
        return intrinsic_value(s, k, put_or_call);
    }
    let euro = bs_price(s, k, r, q, sigma, t, put_or_call);
    assemble(s, k, put_or_call, euro, early_exercise(k, r, q, sigma, t, put_or_call))
}

/// The spot-independent pieces of the early-exercise premium — the critical
/// price `S*`, the quadratic exponent and the premium coefficient — from
/// `(K, r, b, sigma, T)`; None when no boundary is found. Shared by
/// [`price`] and [`SpotKernel::new`].
fn premium_pieces(
    k: f64,
    r: f64,
    b: f64,
    sigma: f64,
    t: f64,
    put_or_call: PutOrCall,
) -> Option<(f64, f64, f64)> {
    let pieces = match put_or_call {
        PutOrCall::Call => {
            let s_star = critical_call(k, r, b, sigma, t)?;
            let q2 = quadratic_root(r, b, sigma, t, true);
            let d1 = d1_of(s_star, k, b, sigma, t);
            let a2 = (s_star / q2) * (1.0 - ((b - r) * t).exp() * norm_cdf(d1));
            (s_star, q2, a2)
        }
        PutOrCall::Put => {
            let s_star = critical_put(k, r, b, sigma, t)?;
            let q1 = quadratic_root(r, b, sigma, t, false);
            let d1 = d1_of(s_star, k, b, sigma, t);
            let a1 = -(s_star / q1) * (1.0 - ((b - r) * t).exp() * norm_cdf(-d1));
            (s_star, q1, a1)
        }
    };
    (pieces.0.is_finite() && pieces.1.is_finite() && pieces.2.is_finite()).then_some(pieces)
}

/// Early-exercise premium: the BAW American price minus the European price.
/// Non-negative by construction.
pub fn early_exercise_premium(
    s: f64,
    k: f64,
    r: f64,
    q: f64,
    sigma: f64,
    t: f64,
    put_or_call: PutOrCall,
) -> f64 {
    price(s, k, r, q, sigma, t, put_or_call) - bs_price(s, k, r, q, sigma, t, put_or_call)
}

fn d1_of(s: f64, k: f64, b: f64, sigma: f64, t: f64) -> f64 {
    ((s / k).ln() + (b + 0.5 * sigma * sigma) * t) / (sigma * t.sqrt())
}

/// The `q1` (put, `+` root false) or `q2` (call, `+` root true) exponent of
/// the quadratic approximation, using the finite-maturity `K` factor.
fn quadratic_root(r: f64, b: f64, sigma: f64, t: f64, call: bool) -> f64 {
    let n = 2.0 * b / (sigma * sigma);
    // 1 - e^{-rt} via exp_m1 for stability near r = 0; at r = 0 the
    // 0/0 form has the finite limit 2 / (sigma^2 t).
    let kf = if (r * t).abs() < 1e-12 {
        2.0 / (sigma * sigma * t)
    } else {
        2.0 * r / (sigma * sigma * -(-r * t).exp_m1())
    };
    root_of(n, kf, call)
}

/// The positive (`call`) or negative root of `x^2 + (n - 1) x - c = 0`
/// for `c > 0`. The textbook `(-(n - 1) ± sqrt((n - 1)^2 + 4c)) / 2`
/// subtracts two nearly equal numbers for the root on the side opposite
/// `n - 1`; once `(n - 1)^2` dwarfs `c` (a tiny vol against the carry) that
/// root is taken from the product of the roots, `-c`, instead.
fn root_of(n: f64, c: f64, positive: bool) -> f64 {
    let disc = ((n - 1.0).powi(2) + 4.0 * c).sqrt();
    let cancels = if positive { n - 1.0 > 0.0 } else { n - 1.0 < 0.0 };
    if cancels && (n - 1.0).powi(2) > CANCELLATION * c {
        let other = if positive { (-(n - 1.0) - disc) / 2.0 } else { (-(n - 1.0) + disc) / 2.0 };
        return -c / other;
    }
    if positive {
        (-(n - 1.0) + disc) / 2.0
    } else {
        (-(n - 1.0) - disc) / 2.0
    }
}

/// Whether a bare Newton boundary can be used as it is: converged, finite,
/// on the boundary's side of the strike, and not sitting on a residual too
/// flat for the tolerance (its next step would still move it by over
/// [`CRIT_STEP`] of the strike).
fn trusted(root: &Root, residual: impl Fn(f64) -> f64, slope: impl Fn(f64) -> f64, k: f64, on_side: bool) -> bool {
    root.converged && root.x.is_finite() && on_side && (residual(root.x) / slope(root.x)).abs() <= CRIT_STEP * k
}

/// The root of `f`, which rises through zero on `[lo, hi]`
/// (`f(lo) <= 0 <= f(hi)`): Newton steps while they land inside the
/// bracket, bisection otherwise, to [`BRACKET_TOL`] of the strike.
///
/// The same safeguarded-Newton scheme as
/// [`newton_safeguarded`](crate::core::solvers::newton_safeguarded::newton_safeguarded),
/// kept separate on purpose. That solver stops on the residual
/// (`|f| <= tol`), which on the flat value-matching residuals this module
/// guards against (see [`trusted`]) can stop far from the boundary; this
/// one stops on the step and bracket width, scaled to the strike, and
/// gives up (`None`) on a non-finite residual.
fn bracketed_root(f: impl Fn(f64) -> f64, df: impl Fn(f64) -> f64, mut lo: f64, mut hi: f64, k: f64) -> Option<f64> {
    let tol = BRACKET_TOL * k;
    let mut x = 0.5 * (lo + hi);
    for _ in 0..200 {
        let fx = f(x);
        if !fx.is_finite() {
            return None;
        }
        if fx > 0.0 {
            hi = x;
        } else {
            lo = x;
        }
        let d = df(x);
        let newton = x - fx / d;
        let next = if d > 0.0 && newton > lo && newton < hi { newton } else { 0.5 * (lo + hi) };
        if (next - x).abs() <= tol || hi - lo <= tol {
            return Some(next);
        }
        x = next;
    }
    Some(x)
}

/// The first of `candidates` where `f` is at or under zero (`below`) or at
/// or over it; the search for the far end of a bracket.
fn first_where(f: impl Fn(f64) -> f64, candidates: impl Iterator<Item = f64>, below: bool) -> Option<f64> {
    candidates.filter(|x| x.is_finite() && *x > 0.0).find(|&x| {
        let fx = f(x);
        if below {
            fx <= 0.0
        } else {
            fx >= 0.0
        }
    })
}

/// Critical (early-exercise boundary) spot for an American call, solved by
/// Newton-Raphson on the value-matching residual `(S* - K) - RHS(S*)`; the
/// Barone-Adesi-Whaley update `(K + RHS - b_i S) / (1 - b_i)` is exactly the
/// Newton step for this residual with slope `1 - b_i`. A solve that cannot
/// be trusted is redone on a bracket above the strike, where the residual
/// rises from negative (at `K` the call is worth more alive than `S - K`);
/// None when no bracket is found.
fn critical_call(k: f64, r: f64, b: f64, sigma: f64, t: f64) -> Option<f64> {
    let n = 2.0 * b / (sigma * sigma);
    let m = 2.0 * r / (sigma * sigma);
    let q2u = (-(n - 1.0) + ((n - 1.0).powi(2) + 4.0 * m).sqrt()) / 2.0;
    let su = k / (1.0 - 1.0 / q2u); // perpetual (infinite-maturity) boundary
    let h2 = -(b * t + 2.0 * sigma * t.sqrt()) * k / (su - k);
    let seed = k + (su - k) * (1.0 - h2.exp());

    let q2 = quadratic_root(r, b, sigma, t, true);
    let sqt = sigma * t.sqrt();
    let rhs = |si: f64| {
        let d1 = d1_of(si, k, b, sigma, t);
        bs_price(si, k, r, r - b, sigma, t, PutOrCall::Call)
            + (1.0 - ((b - r) * t).exp() * norm_cdf(d1)) * si / q2
    };
    // slope b_i of RHS from the Barone-Adesi-Whaley paper
    let bi = |si: f64| {
        let d1 = d1_of(si, k, b, sigma, t);
        ((b - r) * t).exp() * norm_cdf(d1) * (1.0 - 1.0 / q2)
            + (1.0 - ((b - r) * t).exp() * norm_pdf(d1) / sqt) / q2
    };
    let residual = |si: f64| (si - k) - rhs(si);
    let slope = |si: f64| 1.0 - bi(si);
    let root = Solver1d::new(CRIT_TOL * k, CRIT_MAX_ITER).newton_raphson(residual, slope, seed);
    if trusted(&root, residual, slope, k, root.x > k) {
        return Some(root.x);
    }
    let at_strike = residual(k);
    if at_strike.is_nan() || at_strike >= 0.0 {
        return None;
    }
    // the far end: the perpetual boundary when it is usable, else
    // doublings of the strike, then points closing in on it (under negative
    // rates the exercise region can be a band above the strike)
    let perpetual = (m > 0.0).then(|| k / (1.0 - 1.0 / root_of(n, m, true))).filter(|su| *su > k);
    let candidates = perpetual
        .into_iter()
        .chain((1..=BRACKET_STEPS).map(|i| k * 2f64.powi(i)))
        .chain((1..=BRACKET_STEPS).map(|i| k * (1.0 + 2f64.powi(-i))));
    let hi = first_where(residual, candidates, false)?;
    bracketed_root(residual, slope, k, hi, k)
}

/// Critical (early-exercise boundary) spot for an American put; Newton on
/// the residual `(K - S*) - RHS(S*)` with slope `-(1 + b_i)`. A solve that
/// cannot be trusted is redone on a bracket under the strike; None when no
/// bracket is found.
fn critical_put(k: f64, r: f64, b: f64, sigma: f64, t: f64) -> Option<f64> {
    let n = 2.0 * b / (sigma * sigma);
    let m = 2.0 * r / (sigma * sigma);
    let q1u = (-(n - 1.0) - ((n - 1.0).powi(2) + 4.0 * m).sqrt()) / 2.0;
    let su = k / (1.0 - 1.0 / q1u);
    let h1 = (b * t - 2.0 * sigma * t.sqrt()) * k / (k - su);
    let seed = su + (k - su) * h1.exp();

    let q1 = quadratic_root(r, b, sigma, t, false);
    let sqt = sigma * t.sqrt();
    let rhs = |si: f64| {
        let d1 = d1_of(si, k, b, sigma, t);
        bs_price(si, k, r, r - b, sigma, t, PutOrCall::Put)
            - (1.0 - ((b - r) * t).exp() * norm_cdf(-d1)) * si / q1
    };
    let bi = |si: f64| {
        let d1 = d1_of(si, k, b, sigma, t);
        -((b - r) * t).exp() * norm_cdf(-d1) * (1.0 - 1.0 / q1)
            - (1.0 + ((b - r) * t).exp() * norm_pdf(-d1) / sqt) / q1
    };
    let residual = |si: f64| (k - si) - rhs(si);
    let slope = |si: f64| -1.0 - bi(si);
    let root = Solver1d::new(CRIT_TOL * k, CRIT_MAX_ITER).newton_raphson(residual, slope, seed);
    if trusted(&root, residual, slope, k, root.x > 0.0 && root.x < k) {
        return Some(root.x);
    }
    // on a bracket the residual is taken rising: (S - K) + RHS(S), positive
    // at K (alive, the put is worth more than nothing there)
    let rising = |si: f64| -residual(si);
    let rising_slope = |si: f64| -slope(si);
    let at_strike = rising(k);
    if at_strike.is_nan() || at_strike <= 0.0 {
        return None;
    }
    // the near end: the perpetual boundary when it is usable, else halvings
    // of the strike, then points closing in on it (under negative rates the
    // exercise region can be a band short of the strike)
    let perpetual = (m > 0.0).then(|| k / (1.0 - 1.0 / root_of(n, m, false))).filter(|su| *su > 0.0 && *su < k);
    let candidates = perpetual
        .into_iter()
        .chain((1..=BRACKET_STEPS).map(|i| k * 2f64.powi(-i)))
        .chain((1..=BRACKET_STEPS).map(|i| k * (1.0 - 2f64.powi(-i))));
    let lo = first_where(rising, candidates, true)?;
    bracketed_root(rising, rising_slope, lo, k, k)
}

// ── EquityOption integration ────────────────────────────────────────────
// The market reads and exercise-style dispatch are shared with the BS2002
// engine through [`american_analytic_npv`](super::american_analytic_npv).

/// Price under a market view; `None` prices the base market (identical
/// to a zero-bump view, bit for bit). Bumped views serve the central
/// sensitivity engine's stencils and PnL attribution.
pub fn npv(option: &EquityOption, bumped_market: Option<&BumpedMarket>) -> f64 {
    super::american_analytic_npv(option, bumped_market, price, "BAW")
}

/// Critical early-exercise spot for this option (the BAW boundary `S*`):
/// `+inf` for a call and `0` for a put when early exercise is never
/// optimal, NaN where the approximation finds no boundary.
pub fn critical_spot(option: &EquityOption) -> f64 {
    let (k, r, q, sigma, t) = (
        option.base.strike_price,
        option.risk_free_rate(),
        option.carry_yield(),
        option.volatility(),
        option.time_to_maturity(),
    );
    let put_or_call = *option.payoff.put_or_call();
    match early_exercise(k, r, q, sigma, t, put_or_call) {
        EarlyExercise::Never => match put_or_call {
            PutOrCall::Call => f64::INFINITY,
            PutOrCall::Put => 0.0,
        },
        EarlyExercise::Boundary { s_star, .. } => s_star,
        EarlyExercise::NoBoundary => f64::NAN,
    }
}

// Greeks: central-difference bumps on the fast closed form, produced by
// the central sensitivity engine (`crate::equity::greeks`) through
// bumped-market reprices of [`npv`]. The American price is smooth below
// the exercise boundary, so central differences are well-behaved.

/// The spot-independent pieces of one BAW evaluation: the critical price
/// `S*`, the quadratic exponent and the premium coefficient depend on
/// `(K, r, b, sigma, T)` but **not on spot**, so the delta/gamma spot
/// ladder of the central sensitivity engine solves the boundary once and
/// reprices the ladder through [`value`](Self::value). Produces exactly
/// the same numbers as [`price`] evaluation by evaluation.
pub(crate) struct SpotKernel {
    k: f64,
    r: f64,
    q: f64,
    sigma: f64,
    t: f64,
    pc: PutOrCall,
    american: bool,
    /// The early-exercise structure; `Never` for the pure-European cases.
    early: EarlyExercise,
}

impl SpotKernel {
    /// Solve the boundary for this option under (vol, rate, maturity)
    /// shifts; `d_maturity` extends the maturity (the greeks engine's
    /// maturity-shift stencil convention).
    pub(crate) fn new(option: &EquityOption, d_vol: f64, d_rate: f64, d_maturity: f64) -> Self {
        let k = option.base.strike_price;
        let r = option.risk_free_rate() + d_rate;
        let q = option.carry_yield();
        let sigma = (option.volatility() + d_vol).max(crate::equity::conventions::MIN_BUMPED_VOL);
        let t = (option.time_to_maturity() + d_maturity).max(1e-8);
        let pc = *option.payoff.put_or_call();
        let american = matches!(option.payoff.exercise_style(), ContractStyle::American);
        let early = if !american || sigma <= 0.0 {
            EarlyExercise::Never
        } else {
            early_exercise(k, r, q, sigma, t, pc)
        };
        SpotKernel {
            k,
            r,
            q,
            sigma,
            t,
            pc,
            american,
            early,
        }
    }

    /// Value at `s` (the escrowed spot, shift already applied) — the
    /// assembly step of [`price`] with the boundary work factored out.
    pub(crate) fn value(&self, s: f64) -> f64 {
        // mirror `price`: degenerate American inputs return intrinsic
        // before the European leg; European style always prices through
        // bs_price (as `npv` does)
        if self.american && self.sigma <= 0.0 {
            return intrinsic_value(s, self.k, self.pc);
        }
        let euro = bs_price(s, self.k, self.r, self.q, self.sigma, self.t, self.pc);
        if !self.american {
            return euro;
        }
        assemble(s, self.k, self.pc, euro, self.early)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn golden_values_match_reference() {
        // American put S=100 K=100 T=1 r=5% q=0 (b=5%) sigma=20%
        let p = price(100.0, 100.0, 0.05, 0.0, 0.20, 1.0, PutOrCall::Put);
        assert!((p - 6.09762).abs() < 1e-4, "put {p}");
        // American call S=100 K=100 T=0.5 r=10% q=10% (b=0) sigma=25%
        let c = price(100.0, 100.0, 0.10, 0.10, 0.25, 0.5, PutOrCall::Call);
        assert!((c - 6.80134).abs() < 1e-4, "call {c}");
    }

    #[test]
    fn non_dividend_call_equals_european() {
        // q = 0 => b = r, an American call is never exercised early
        for s in [80.0, 100.0, 120.0] {
            let a = price(s, 100.0, 0.05, 0.0, 0.30, 1.0, PutOrCall::Call);
            let e = bs_price(s, 100.0, 0.05, 0.0, 0.30, 1.0, PutOrCall::Call);
            assert!((a - e).abs() < 1e-10, "s={s} amer {a} euro {e}");
        }
    }

    #[test]
    fn premium_is_non_negative_and_bounded_by_intrinsic() {
        for &pc in &[PutOrCall::Call, PutOrCall::Put] {
            for s in [70.0, 85.0, 100.0, 115.0, 130.0] {
                let a = price(s, 100.0, 0.08, 0.04, 0.25, 0.75, pc);
                let e = bs_price(s, 100.0, 0.08, 0.04, 0.25, 0.75, pc);
                let intrinsic = match pc {
                    PutOrCall::Call => (s - 100.0).max(0.0),
                    PutOrCall::Put => (100.0 - s).max(0.0),
                };
                assert!(a >= e - 1e-9, "american {a} below european {e}");
                assert!(
                    a >= intrinsic - 1e-9,
                    "american {a} below intrinsic {intrinsic}"
                );
            }
        }
    }

    #[test]
    fn deep_in_the_money_put_is_intrinsic() {
        // far below the exercise boundary: exercise now, value = K - S
        let p = price(60.0, 100.0, 0.10, 0.0, 0.20, 0.5, PutOrCall::Put);
        assert!((p - 40.0).abs() < 1e-6, "{p}");
    }

    // simple reference binomial tree for cross-checking the approximation
    #[allow(clippy::too_many_arguments)] // standard option notation, test-only
    fn crr(pc: PutOrCall, s: f64, k: f64, r: f64, b: f64, v: f64, t: f64, steps: usize) -> f64 {
        let dt = t / steps as f64;
        let u = (v * dt.sqrt()).exp();
        let d = 1.0 / u;
        let p = ((b * dt).exp() - d) / (u - d);
        let disc = (-r * dt).exp();
        let intrinsic = |sp: f64| match pc {
            PutOrCall::Call => (sp - k).max(0.0),
            PutOrCall::Put => (k - sp).max(0.0),
        };
        let mut v_nodes: Vec<f64> = (0..=steps)
            .map(|j| intrinsic(s * u.powi(j as i32) * d.powi((steps - j) as i32)))
            .collect();
        for i in (0..steps).rev() {
            for j in 0..=i {
                let cont = disc * (p * v_nodes[j + 1] + (1.0 - p) * v_nodes[j]);
                let sp = s * u.powi(j as i32) * d.powi((i - j) as i32);
                v_nodes[j] = cont.max(intrinsic(sp));
            }
        }
        v_nodes[0]
    }

    #[test]
    fn engine_prices_and_greeks_match_binomial() {
        use crate::core::traits::Instrument;
        use crate::equity::builder::EquityOptionBuilder;
        use crate::equity::utils::Engine;
        use chrono::NaiveDate;

        let build = |engine: Engine| {
            EquityOptionBuilder::new()
                .symbol("ACME")
                .spot(100.0)
                .strike(100.0)
                .flat_vol(0.25)
                .flat_rate(0.08)
                .dividend_yield(0.04)
                .valuation_date(NaiveDate::from_ymd_opt(2026, 1, 1).unwrap())
                .maturity_date(NaiveDate::from_ymd_opt(2026, 7, 2).unwrap())
                .american()
                .vanilla(PutOrCall::Put)
                .engine(engine)
                .build()
                .expect("option must build")
        };
        let euro = EquityOptionBuilder::new()
            .symbol("ACME")
            .spot(100.0)
            .strike(100.0)
            .flat_vol(0.25)
            .flat_rate(0.08)
            .dividend_yield(0.04)
            .valuation_date(NaiveDate::from_ymd_opt(2026, 1, 1).unwrap())
            .maturity_date(NaiveDate::from_ymd_opt(2026, 7, 2).unwrap())
            .vanilla(PutOrCall::Put)
            .engine(Engine::BlackScholes)
            .build()
            .expect("option must build");

        let baw_opt = build(Engine::BaroneAdesiWhaley);
        let tree = build(Engine::Binomial);
        let fd = build(Engine::FiniteDifference);

        // the approximation lands within a couple of cents of the tree
        assert!(
            (baw_opt.npv() - tree.npv()).abs() < 0.05,
            "baw {} vs tree {}",
            baw_opt.npv(),
            tree.npv()
        );
        // and it carries a genuine early-exercise premium over European
        assert!(
            baw_opt.npv() > euro.npv(),
            "baw {} not above euro {}",
            baw_opt.npv(),
            euro.npv()
        );
        // BAW reports true American Greeks; check delta/gamma against the FD
        // grid (which also solves the American problem), not the tree (whose
        // Greeks fall back to the European closed form)
        assert!(baw_opt.delta() < 0.0 && baw_opt.delta() > -1.0);
        assert!(baw_opt.gamma() > 0.0);
        assert!(baw_opt.vega() > 0.0);
        assert!(
            (baw_opt.delta() - fd.delta()).abs() < 0.01,
            "baw delta {} vs fd {}",
            baw_opt.delta(),
            fd.delta()
        );
        assert!(
            (baw_opt.gamma() - fd.gamma()).abs() < 0.01,
            "baw gamma {} vs fd {}",
            baw_opt.gamma(),
            fd.gamma()
        );
    }

    #[test]
    fn tracks_binomial_within_a_few_cents() {
        // (pc, s, k, r, q, v, t): b = r - q
        let cases = [
            (PutOrCall::Put, 100.0, 100.0, 0.05, 0.0, 0.20, 1.0),
            (PutOrCall::Put, 100.0, 100.0, 0.10, 0.0, 0.25, 0.5),
            (PutOrCall::Call, 110.0, 100.0, 0.10, 0.10, 0.25, 0.5),
            (PutOrCall::Put, 95.0, 100.0, 0.08, 0.03, 0.30, 0.25),
            (PutOrCall::Call, 100.0, 100.0, 0.06, 0.09, 0.20, 1.0),
        ];
        for (pc, s, k, r, q, v, t) in cases {
            let baw = price(s, k, r, q, v, t, pc);
            let tree = crr(pc, s, k, r, r - q, v, t, 3000);
            assert!(
                (baw - tree).abs() < 0.05,
                "{pc:?} s={s}: baw {baw} vs tree {tree}"
            );
        }
    }

    /// The best of exercising at any time on the deterministic path: the
    /// exact American value at zero vol.
    fn zero_vol_value(s: f64, k: f64, r: f64, q: f64, t: f64, pc: PutOrCall) -> f64 {
        (0..=20_000)
            .map(|i| {
                let tau = t * i as f64 / 20_000.0;
                (-r * tau).exp() * intrinsic_value(s * ((r - q) * tau).exp(), k, pc)
            })
            .fold(0.0, f64::max)
    }

    #[test]
    fn a_seed_past_the_strike_no_longer_comes_back_nan() {
        // b T > 2 sigma sqrt(T) put the textbook seed past the strike: a
        // deep put at 0.2 % vol came back NaN, and a five-year one at 1 %
        // priced at the European 61.87, under its intrinsic 80
        assert_eq!(price(100.0, 115.0, 0.04, 0.0, 0.002, 43.0 / 365.0, PutOrCall::Put), 15.0);
        assert_eq!(price(20.0, 100.0, 0.04, 0.0, 0.01, 5.0, PutOrCall::Put), 80.0);
        // the mirror for a call: strongly negative carry over a long life
        // left the boundary negative and the price at 0
        let c = price(100.0, 100.0, 0.1, 0.3, 0.4, 30.0, PutOrCall::Call);
        let e = bs_price(100.0, 100.0, 0.1, 0.3, 0.4, 30.0, PutOrCall::Call);
        assert!(c.is_finite() && c > e && e > 0.0, "{c} vs european {e}");
    }

    #[test]
    fn puts_are_european_when_rates_do_not_pay_for_early_exercise() {
        // r <= 0 and r <= q: these all came back NaN
        for (r, q) in [(0.0, 0.0), (0.0, 0.02), (-0.005, 0.0), (-0.01, 0.01), (-0.03, -0.03)] {
            for s in [50.0, 90.0, 100.0, 110.0] {
                let a = price(s, 100.0, r, q, 0.25, 1.0, PutOrCall::Put);
                let e = bs_price(s, 100.0, r, q, 0.25, 1.0, PutOrCall::Put);
                assert_eq!(a, e, "r={r} q={q} s={s}");
            }
        }
    }

    #[test]
    fn negative_rates_let_early_exercise_pay() {
        // r < q <= 0: paying the strike later costs more than paying it now,
        // so a deep call is exercised (it used to price at the European,
        // 43.34, under its intrinsic 50); the put mirror used to be NaN
        let cases = [
            (PutOrCall::Call, 150.0, -0.03, 0.0, 0.2, 10.0, 1.0),
            (PutOrCall::Call, 120.0, -0.01, 0.0, 0.25, 5.0, 0.3),
            (PutOrCall::Put, 80.0, -0.005, -0.03, 0.2, 2.0, 0.3),
            (PutOrCall::Put, 90.0, 0.0, -0.02, 0.15, 3.0, 0.3),
        ];
        for (pc, s, r, q, v, t, within) in cases {
            let a = price(s, 100.0, r, q, v, t, pc);
            let e = bs_price(s, 100.0, r, q, v, t, pc);
            let tree = crr(pc, s, 100.0, r, r - q, v, t, 4000);
            assert!(a > e && a >= intrinsic_value(s, 100.0, pc), "{pc:?} s={s}: {a} vs european {e}");
            assert!((a - tree).abs() < within, "{pc:?} s={s}: baw {a} vs tree {tree}");
        }
    }

    #[test]
    fn a_tiny_vol_tends_to_the_zero_vol_exercise_value() {
        // the cases that came back NaN, or wrong once the quadratic root
        // lost its digits to cancellation
        let cases = [
            (PutOrCall::Put, 100.0, 115.0, 0.04, 0.0, 43.0 / 365.0),
            (PutOrCall::Put, 95.0, 100.0, 0.04, 0.0, 1.0),
            // q > r: the boundary sits at r K / q = 2, so S = 20 stays alive
            (PutOrCall::Put, 20.0, 100.0, 0.0001, 0.005, 0.25),
            (PutOrCall::Put, 90.0, 100.0, 0.05, 0.02, 0.5),
            (PutOrCall::Put, 98.0, 100.0, 0.05, 0.08, 1.0),
            (PutOrCall::Call, 150.0, 100.0, 0.02, 0.06, 1.0),
            (PutOrCall::Call, 105.0, 100.0, 0.01, 0.04, 0.5),
            (PutOrCall::Call, 120.0, 100.0, -0.03, 0.0, 2.0),
            (PutOrCall::Put, 80.0, 100.0, -0.005, -0.03, 1.0),
        ];
        for (pc, s, k, r, q, t) in cases {
            let a = price(s, k, r, q, 1e-6, t, pc);
            let x = zero_vol_value(s, k, r, q, t, pc);
            assert!((a - x).abs() < 1e-4, "{pc:?} s={s} r={r} q={q}: baw {a} vs zero vol {x}");
        }
    }

    #[test]
    fn no_regime_gives_nan_or_breaks_the_bounds() {
        // negative and zero rates, negative carry, vols from 1e-8 to 300 %,
        // an hour to thirty years: about a fifth of this came back NaN
        let k = 100.0;
        for pc in [PutOrCall::Call, PutOrCall::Put] {
            for m in [0.2, 0.8, 0.95, 1.0, 1.05, 1.2, 5.0] {
                for r in [-0.03, -0.005, 0.0, 0.01, 0.1] {
                    for q in [-0.03, 0.0, 0.005, 0.05, 0.3] {
                        for v in [1e-8, 1e-4, 0.002, 0.01, 0.05, 0.2, 0.8, 3.0] {
                            for t in [1e-4, 1.0 / 365.0, 0.1, 1.0, 5.0, 30.0] {
                                let s = k * m;
                                let a = price(s, k, r, q, v, t, pc);
                                let floor = bs_price(s, k, r, q, v, t, pc).max(intrinsic_value(s, k, pc));
                                let ceiling = match pc {
                                    PutOrCall::Call => s.max(s * (-q * t).exp()),
                                    PutOrCall::Put => k.max(k * (-r * t).exp()),
                                };
                                let at = format!("{pc:?} s={s} r={r} q={q} vol={v} t={t}");
                                assert!(a.is_finite(), "{at}: {a}");
                                assert!(a >= floor - 1e-9 * k, "{at}: {a} under {floor}");
                                assert!(a <= ceiling + 1e-9 * k, "{at}: {a} over {ceiling}");
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn the_spot_kernel_matches_price_in_every_regime() {
        use crate::equity::builder::EquityOptionBuilder;
        use crate::equity::utils::Engine;
        use chrono::NaiveDate;
        let cases = [
            (PutOrCall::Put, 0.04, 0.0, 0.002),
            (PutOrCall::Put, -0.01, 0.01, 0.25),
            (PutOrCall::Put, 0.0, -0.02, 0.15),
            (PutOrCall::Put, 0.0001, 0.005, 0.0001),
            (PutOrCall::Call, -0.03, 0.0, 0.2),
            (PutOrCall::Call, 0.1, 0.3, 0.4),
            (PutOrCall::Call, 0.05, 0.0, 0.3),
        ];
        for (pc, r, q, v) in cases {
            let option = EquityOptionBuilder::new()
                .symbol("ACME")
                .spot(100.0)
                .strike(100.0)
                .flat_vol(v)
                .flat_rate(r)
                .dividend_yield(q)
                .valuation_date(NaiveDate::from_ymd_opt(2026, 1, 5).unwrap())
                .maturity_date(NaiveDate::from_ymd_opt(2031, 1, 5).unwrap())
                .american()
                .vanilla(pc)
                .engine(Engine::BaroneAdesiWhaley)
                .build()
                .expect("option must build");
            let kernel = SpotKernel::new(&option, 0.0, 0.0, 0.0);
            for s in [20.0, 80.0, 99.0, 100.0, 101.0, 120.0, 500.0] {
                let direct = price(s, kernel.k, kernel.r, kernel.q, kernel.sigma, kernel.t, kernel.pc);
                assert_eq!(kernel.value(s).to_bits(), direct.to_bits(), "{pc:?} r={r} q={q} vol={v} s={s}");
            }
        }
    }

    #[test]
    fn the_critical_spot_marks_where_exercise_never_pays() {
        use crate::equity::builder::EquityOptionBuilder;
        use crate::equity::utils::Engine;
        use chrono::NaiveDate;
        let build = |pc: PutOrCall, r: f64, q: f64| {
            EquityOptionBuilder::new()
                .symbol("ACME")
                .spot(100.0)
                .strike(100.0)
                .flat_vol(0.25)
                .flat_rate(r)
                .dividend_yield(q)
                .valuation_date(NaiveDate::from_ymd_opt(2026, 1, 5).unwrap())
                .maturity_date(NaiveDate::from_ymd_opt(2027, 1, 5).unwrap())
                .american()
                .vanilla(pc)
                .engine(Engine::BaroneAdesiWhaley)
                .build()
                .expect("option must build")
        };
        assert_eq!(critical_spot(&build(PutOrCall::Call, 0.05, 0.0)), f64::INFINITY);
        assert_eq!(critical_spot(&build(PutOrCall::Put, -0.01, 0.0)), 0.0);
        let put = critical_spot(&build(PutOrCall::Put, 0.05, 0.0));
        let call = critical_spot(&build(PutOrCall::Call, 0.02, 0.06));
        assert!(put > 0.0 && put < 100.0, "{put}");
        assert!(call > 100.0 && call.is_finite(), "{call}");
    }
}
