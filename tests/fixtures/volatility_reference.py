"""Generate a fixed synthetic return series and reference GARCH-family fits
with the `arch` package, to serve as an independent oracle for the Rust
unit tests. Writes the series as a CSV fixture and prints the reference
numbers (percent-return scale, as arch fits them)."""
import sys
import json
import numpy as np
from arch.univariate import ConstantMean, GARCH, EGARCH, Normal, StudentsT, GeneralizedError

out_csv = sys.argv[1]

rng = np.random.default_rng(20261009)
n = 1500
omega, alpha, beta, nu = 2.0e-6, 0.08, 0.90, 5.0
mu = 0.0003
sigma2 = omega / (1 - alpha - beta)
r = np.empty(n)
for t in range(n):
    z = rng.standard_t(nu) * np.sqrt((nu - 2) / nu)
    eps = np.sqrt(sigma2) * z
    r[t] = mu + eps
    sigma2 = omega + alpha * eps * eps + beta * sigma2

with open(out_csv, "w") as f:
    f.write("# synthetic daily log returns (decimal): GARCH(1,1) with standardized t(5)\n")
    f.write("# innovations, omega=2e-6 alpha=0.08 beta=0.90 mu=3e-4, numpy seed 20261009\n")
    for x in r:
        f.write(repr(float(x)) + "\n")

pct = 100.0 * r  # arch's preferred scale

def fit(vol, dist, label):
    am = ConstantMean(pct)
    am.volatility = vol
    am.distribution = dist
    res = am.fit(disp="off", options={"maxiter": 2000, "ftol": 1e-12})
    resid = pct - res.params["mu"]
    back = am.volatility.backcast(resid)
    print(f"--- {label} ---")
    print("params:", json.dumps({k: float(v) for k, v in res.params.items()}))
    print("loglik:", repr(float(res.loglikelihood)))
    print("backcast:", repr(float(back)))
    print("sigma2[0..3]:", [repr(float(x)) for x in res.conditional_volatility[:3] ** 2])
    print("sigma2[-1]:", repr(float(res.conditional_volatility[-1] ** 2)))
    if isinstance(vol, EGARCH):
        fc = res.forecast(horizon=1, reindex=False)
        print("var forecast h=1:", repr(float(fc.variance.values[-1][0])))
        fs = res.forecast(horizon=5, method="simulation", simulations=50000, reindex=False)
        print("sim var forecast h=1..5:", [repr(float(x)) for x in fs.variance.values[-1]])
    else:
        fc = res.forecast(horizon=5, reindex=False)
        print("var forecast h=1..5:", [repr(float(x)) for x in fc.variance.values[-1]])
    return res

fit(GARCH(p=1, o=0, q=1), Normal(), "garch11_normal")
fit(GARCH(p=1, o=0, q=1), StudentsT(), "garch11_t")
fit(GARCH(p=1, o=0, q=1), GeneralizedError(), "garch11_ged")
fit(GARCH(p=1, o=1, q=1), Normal(), "gjr111_normal")
fit(GARCH(p=1, o=1, q=1), StudentsT(), "gjr111_t")
fit(EGARCH(p=1, o=1, q=1), Normal(), "egarch111_normal")
fit(EGARCH(p=1, o=1, q=1), StudentsT(), "egarch111_t")
fit(GARCH(p=2, o=0, q=1), Normal(), "garch21_normal")
fit(GARCH(p=1, o=0, q=0), Normal(), "arch1_normal")

# sample moments of the series for the simple checks
print("--- sample ---")
print("n:", n, "mean:", repr(float(r.mean())), "var(ddof=1):", repr(float(r.var(ddof=1))))
