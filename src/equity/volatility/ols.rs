//! Ordinary least squares on a small design matrix, by the normal
//! equations: the regression engine behind HAR-RV, the Mincer-Zarnowitz
//! forecast regression and the ARCH-LM test.

use crate::core::errors::RustyQLibError;

use super::inference::invert;

/// An OLS fit `y = X b + e`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Ols {
    /// Coefficients in column order of the design matrix.
    pub coef: Vec<f64>,
    /// `(X'X)^-1`.
    pub xtx_inv: Vec<Vec<f64>>,
    pub fitted: Vec<f64>,
    pub residuals: Vec<f64>,
    /// Residual variance with `n - k` degrees of freedom.
    pub sigma2: f64,
    /// Centered `R^2` (zero when the dependent variable is constant).
    pub r_squared: f64,
    pub n: usize,
    pub k: usize,
}

impl Ols {
    /// Classical (homoskedastic) coefficient covariance `sigma2 (X'X)^-1`.
    pub fn covariance(&self) -> Vec<Vec<f64>> {
        self.xtx_inv
            .iter()
            .map(|row| row.iter().map(|v| v * self.sigma2).collect())
            .collect()
    }

    /// Classical standard errors.
    pub fn std_errors(&self) -> Vec<f64> {
        (0..self.k)
            .map(|i| (self.sigma2 * self.xtx_inv[i][i]).max(0.0).sqrt())
            .collect()
    }
}

/// Fit `y` on the rows of `x` (each row one observation's regressors,
/// intercept included by the caller). Errors on a mismatch, too few
/// observations (`n <= k`) or collinear regressors.
pub(crate) fn ols(x: &[Vec<f64>], y: &[f64]) -> Result<Ols, RustyQLibError> {
    let n = y.len();
    let k = x.first().map_or(0, Vec::len);
    if x.len() != n || k == 0 {
        return Err(RustyQLibError::invalid_input(
            "regression",
            format!(
                "design has {} rows of {k} columns for {n} observations",
                x.len()
            ),
        ));
    }
    if n <= k {
        return Err(RustyQLibError::invalid_input(
            "regression",
            format!("need more observations ({n}) than regressors ({k})"),
        ));
    }
    if let Some((i, row)) = x.iter().enumerate().find(|(_, row)| row.len() != k) {
        return Err(RustyQLibError::invalid_input(
            "regression",
            format!("row {i} has {} columns, expected {k}", row.len()),
        ));
    }
    if x.iter().flatten().chain(y.iter()).any(|v| !v.is_finite()) {
        return Err(RustyQLibError::invalid_input(
            "regression",
            "design or response contains a non-finite value",
        ));
    }
    let mut xtx = vec![vec![0.0; k]; k];
    let mut xty = vec![0.0; k];
    for (row, yi) in x.iter().zip(y) {
        for i in 0..k {
            xty[i] += row[i] * yi;
            for j in 0..k {
                xtx[i][j] += row[i] * row[j];
            }
        }
    }
    let xtx_inv = invert(&xtx).ok_or_else(|| {
        RustyQLibError::NumericalError("regressors are collinear (singular X'X)".to_string())
    })?;
    let coef: Vec<f64> = (0..k)
        .map(|i| (0..k).map(|j| xtx_inv[i][j] * xty[j]).sum())
        .collect();
    let fitted: Vec<f64> = x
        .iter()
        .map(|row| row.iter().zip(&coef).map(|(a, b)| a * b).sum())
        .collect();
    let residuals: Vec<f64> = y.iter().zip(&fitted).map(|(a, b)| a - b).collect();
    let ssr: f64 = residuals.iter().map(|e| e * e).sum();
    let mean = y.iter().sum::<f64>() / n as f64;
    let sst: f64 = y.iter().map(|v| (v - mean) * (v - mean)).sum();
    let r_squared = if sst > 0.0 {
        (1.0 - ssr / sst).max(0.0)
    } else {
        0.0
    };
    Ok(Ols {
        coef,
        xtx_inv,
        fitted,
        residuals,
        sigma2: ssr / (n - k) as f64,
        r_squared,
        n,
        k,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recovers_an_exact_linear_relation_and_textbook_standard_errors() {
        // y = 2 + 3 x exactly
        let x: Vec<Vec<f64>> = (0..6).map(|i| vec![1.0, i as f64]).collect();
        let y: Vec<f64> = (0..6).map(|i| 2.0 + 3.0 * i as f64).collect();
        let fit = ols(&x, &y).unwrap();
        assert!((fit.coef[0] - 2.0).abs() < 1e-12 && (fit.coef[1] - 3.0).abs() < 1e-12);
        assert!(fit.sigma2 < 1e-24 && (fit.r_squared - 1.0).abs() < 1e-12);
        // noisy case: hand-computed slope standard error sqrt(s2 / Sxx)
        let y2 = [1.0, 2.5, 2.0, 4.5, 4.0, 6.5];
        let fit = ols(&x, &y2).unwrap();
        let xbar = 2.5;
        let sxx: f64 = (0..6).map(|i| (i as f64 - xbar).powi(2)).sum();
        let se = fit.std_errors();
        assert!((se[1] - (fit.sigma2 / sxx).sqrt()).abs() < 1e-12);
        assert!((fit.covariance()[1][1] - fit.sigma2 / sxx).abs() < 1e-12);
        assert_eq!(fit.n, 6);
        assert_eq!(fit.k, 2);
        assert!((fit.r_squared - 0.863).abs() < 0.01, "{}", fit.r_squared);
        let resid_sum: f64 = fit.residuals.iter().sum();
        assert!(
            resid_sum.abs() < 1e-12,
            "residuals sum to zero with an intercept"
        );
    }

    #[test]
    fn rejects_bad_designs() {
        let x: Vec<Vec<f64>> = (0..4).map(|i| vec![1.0, i as f64]).collect();
        assert!(ols(&x, &[1.0, 2.0]).is_err(), "row mismatch");
        assert!(ols(&x[..2], &[1.0, 2.0]).is_err(), "n <= k");
        let collinear: Vec<Vec<f64>> = (0..5)
            .map(|i| vec![1.0, i as f64, 2.0 * i as f64])
            .collect();
        assert!(ols(&collinear, &[1.0, 2.0, 3.0, 4.0, 5.0]).is_err());
        let ragged = vec![vec![1.0, 2.0], vec![1.0], vec![1.0, 3.0]];
        assert!(ols(&ragged, &[1.0, 2.0, 3.0]).is_err());
        assert!(ols(&x, &[1.0, f64::NAN, 2.0, 3.0]).is_err());
        assert!(ols(&[], &[]).is_err());
        // a constant response has zero R^2 rather than NaN
        let fit = ols(&x, &[3.0; 4]).unwrap();
        assert_eq!(fit.r_squared, 0.0);
    }
}
