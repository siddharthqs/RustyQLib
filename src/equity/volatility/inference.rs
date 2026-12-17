//! Shared estimation plumbing for the likelihood-based models: finite-
//! difference Hessians, small dense inverses, and the two standard
//! covariance estimators of a maximum-likelihood fit — the inverse
//! Hessian and the quasi-maximum-likelihood **sandwich** (Bollerslev &
//! Wooldridge 1992), which stays valid when the innovation law is
//! misspecified (e.g. a Gaussian likelihood on fat-tailed returns).

use crate::core::optimization::numerics::solve_dense;

/// A small dense matrix, row major.
pub(crate) type Matrix = Vec<Vec<f64>>;

/// Central-difference Hessian of `f` at `x`, with per-coordinate steps
/// `h_i = rel * max(|x_i|, floor)`.
pub(crate) fn numeric_hessian(
    f: &dyn Fn(&[f64]) -> f64,
    x: &[f64],
    rel: f64,
    floor: f64,
) -> Vec<Vec<f64>> {
    let k = x.len();
    let step: Vec<f64> = x.iter().map(|xi| rel * xi.abs().max(floor)).collect();
    let mut h = vec![vec![0.0; k]; k];
    let f0 = f(x);
    let mut xp = x.to_vec();
    for i in 0..k {
        // diagonal: (f(x + h e_i) - 2 f(x) + f(x - h e_i)) / h^2
        xp[i] = x[i] + step[i];
        let up = f(&xp);
        xp[i] = x[i] - step[i];
        let dn = f(&xp);
        xp[i] = x[i];
        h[i][i] = (up - 2.0 * f0 + dn) / (step[i] * step[i]);
        for j in 0..i {
            // off-diagonal: four-point formula
            xp[i] = x[i] + step[i];
            xp[j] = x[j] + step[j];
            let pp = f(&xp);
            xp[j] = x[j] - step[j];
            let pm = f(&xp);
            xp[i] = x[i] - step[i];
            let mm = f(&xp);
            xp[j] = x[j] + step[j];
            let mp = f(&xp);
            xp[i] = x[i];
            xp[j] = x[j];
            let v = (pp - pm - mp + mm) / (4.0 * step[i] * step[j]);
            h[i][j] = v;
            h[j][i] = v;
        }
    }
    h
}

/// Inverse of a small dense matrix by column-wise solves; `None` when
/// singular or non-finite.
pub(crate) fn invert(a: &[Vec<f64>]) -> Option<Vec<Vec<f64>>> {
    let k = a.len();
    if a.iter()
        .any(|row| row.len() != k || row.iter().any(|v| !v.is_finite()))
    {
        return None;
    }
    let mut inv = vec![vec![0.0; k]; k];
    for col in 0..k {
        let mut m: Vec<Vec<f64>> = a.to_vec();
        let mut e = vec![0.0; k];
        e[col] = 1.0;
        let x = solve_dense(&mut m, &mut e)?;
        if x.iter().any(|v| !v.is_finite()) {
            return None;
        }
        for (row, v) in x.into_iter().enumerate() {
            inv[row][col] = v;
        }
    }
    Some(inv)
}

/// `a * b` for small dense matrices.
pub(crate) fn matmul(a: &[Vec<f64>], b: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = a.len();
    let m = b.first().map_or(0, Vec::len);
    let inner = b.len();
    let mut out = vec![vec![0.0; m]; n];
    for i in 0..n {
        for (k, bk) in b.iter().enumerate().take(inner) {
            let aik = a[i][k];
            if aik == 0.0 {
                continue;
            }
            for j in 0..m {
                out[i][j] += aik * bk[j];
            }
        }
    }
    out
}

/// `J C J^T`: the covariance of a linear reparameterization.
pub(crate) fn sandwich_transform(j: &[Vec<f64>], c: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let jc = matmul(j, c);
    let jt: Vec<Vec<f64>> = (0..j[0].len())
        .map(|col| j.iter().map(|row| row[col]).collect())
        .collect();
    matmul(&jc, &jt)
}

/// Standard errors from a covariance matrix: `sqrt` of the diagonal,
/// `None` where it is negative or non-finite.
pub(crate) fn std_errors_from(cov: &[Vec<f64>]) -> Vec<Option<f64>> {
    cov.iter()
        .enumerate()
        .map(|(i, row)| {
            let v = row[i];
            if v.is_finite() && v >= 0.0 {
                Some(v.sqrt())
            } else {
                None
            }
        })
        .collect()
}

/// The two ML covariance estimators at the optimum `x` of a
/// log-likelihood: `log_lik(x)` is the total log-likelihood and
/// `terms(x)` its per-observation contributions.
///
/// Returns `(hessian_based, robust)`: `(-H)^-1` and the sandwich
/// `(-H)^-1 OPG (-H)^-1` with `OPG = sum_t s_t s_t^T` from
/// central-difference scores. Either is `None` when the Hessian is not
/// invertible (a boundary optimum, say).
pub(crate) fn ml_covariances(
    log_lik: &dyn Fn(&[f64]) -> f64,
    terms: &dyn Fn(&[f64]) -> Vec<f64>,
    x: &[f64],
) -> (Option<Matrix>, Option<Matrix>) {
    let k = x.len();
    if k == 0 {
        return (Some(vec![]), Some(vec![]));
    }
    let h = numeric_hessian(log_lik, x, 1e-4, 0.05);
    let neg_h: Vec<Vec<f64>> = h
        .iter()
        .map(|row| row.iter().map(|v| -v).collect())
        .collect();
    let Some(inv) = invert(&neg_h) else {
        return (None, None);
    };
    // the Hessian-based covariance must be positive on the diagonal to
    // mean anything; a saddle or ridge gives up
    if inv.iter().enumerate().any(|(i, row)| !(row[i] > 0.0)) {
        return (None, None);
    }
    // scores by central differences of the per-observation terms
    let base = terms(x);
    let n = base.len();
    let mut scores = vec![vec![0.0; k]; n];
    let mut xp = x.to_vec();
    for i in 0..k {
        let step = 1e-5 * x[i].abs().max(0.05);
        xp[i] = x[i] + step;
        let up = terms(&xp);
        xp[i] = x[i] - step;
        let dn = terms(&xp);
        xp[i] = x[i];
        for t in 0..n {
            scores[t][i] = (up[t] - dn[t]) / (2.0 * step);
        }
    }
    let mut opg = vec![vec![0.0; k]; k];
    for s in &scores {
        for i in 0..k {
            for j in 0..k {
                opg[i][j] += s[i] * s[j];
            }
        }
    }
    let robust = matmul(&matmul(&inv, &opg), &inv);
    (Some(inv), Some(robust))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hessian_and_inverse_on_a_quadratic() {
        // f = 1/2 x' A x with A = [[4, 1], [1, 3]]: Hessian is A
        let f = |x: &[f64]| 0.5 * (4.0 * x[0] * x[0] + 2.0 * x[0] * x[1] + 3.0 * x[1] * x[1]);
        let h = numeric_hessian(&f, &[0.3, -0.7], 1e-4, 0.05);
        assert!((h[0][0] - 4.0).abs() < 1e-5 && (h[1][1] - 3.0).abs() < 1e-5);
        assert!((h[0][1] - 1.0).abs() < 1e-5 && (h[1][0] - 1.0).abs() < 1e-5);
        let inv = invert(&h).unwrap();
        // A^-1 = [[3, -1], [-1, 4]] / 11
        assert!((inv[0][0] - 3.0 / 11.0).abs() < 1e-5);
        assert!((inv[0][1] + 1.0 / 11.0).abs() < 1e-5);
        assert!((inv[1][1] - 4.0 / 11.0).abs() < 1e-5);
        assert!(
            invert(&[vec![1.0, 2.0], vec![2.0, 4.0]]).is_none(),
            "singular"
        );
        assert!(invert(&[vec![1.0, f64::NAN], vec![0.0, 1.0]]).is_none());
        let prod = matmul(&h, &inv);
        assert!((prod[0][0] - 1.0).abs() < 1e-4 && prod[0][1].abs() < 1e-4);
        // J C J^T with J = diag(2, 3) scales the covariance entrywise
        let j = vec![vec![2.0, 0.0], vec![0.0, 3.0]];
        let c = vec![vec![1.0, 0.5], vec![0.5, 2.0]];
        let t = sandwich_transform(&j, &c);
        assert!((t[0][0] - 4.0).abs() < 1e-12 && (t[0][1] - 3.0).abs() < 1e-12);
        assert!((t[1][1] - 18.0).abs() < 1e-12);
        let se = std_errors_from(&t);
        assert_eq!(se, vec![Some(2.0), Some(18.0_f64.sqrt())]);
        assert_eq!(std_errors_from(&[vec![-1.0]]), vec![None]);
    }

    #[test]
    fn ml_covariances_match_the_gaussian_mean_textbook_case() {
        // iid N(mu, 1) sample: the ML variance of mu-hat is 1/n exactly,
        // and the sandwich agrees with the Hessian form when the model is
        // correctly specified
        let data: Vec<f64> = (0..400).map(|i| ((i as f64) * 0.37).sin() * 1.1).collect();
        let n = data.len() as f64;
        let mean = data.iter().sum::<f64>() / n;
        let terms = |x: &[f64]| -> Vec<f64> {
            data.iter()
                .map(|d| -0.5 * (d - x[0]).powi(2) - 0.5 * (2.0 * std::f64::consts::PI).ln())
                .collect()
        };
        let ll = |x: &[f64]| terms(x).iter().sum::<f64>();
        let (hess, robust) = ml_covariances(&ll, &terms, &[mean]);
        let hess = hess.unwrap();
        let robust = robust.unwrap();
        assert!((hess[0][0] - 1.0 / n).abs() < 1e-6, "{}", hess[0][0]);
        // sandwich: (1/n)^2 * sum (d - mean)^2 = sample variance / n
        let var = data.iter().map(|d| (d - mean).powi(2)).sum::<f64>() / n;
        assert!(
            (robust[0][0] - var / n).abs() < 1e-6,
            "{} vs {}",
            robust[0][0],
            var / n
        );
        // a maximum of a concave function in the wrong direction (a minimum)
        // yields no covariance
        let convex = |x: &[f64]| x[0] * x[0];
        let convex_terms = |x: &[f64]| vec![x[0] * x[0]];
        assert!(ml_covariances(&convex, &convex_terms, &[0.0]).0.is_none());
    }
}
