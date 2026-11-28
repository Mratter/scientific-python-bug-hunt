import sys

import numpy as np
import scipy
from scipy import stats
from scipy.integrate import tanhsinh

print("python", sys.version.split()[0], "scipy", scipy.__version__, "numpy", np.__version__)

mu = 1e4
A = stats.abs(stats.Normal(mu=mu))                        # |X|, X ~ N(1e4, 1): essentially X itself
O = stats.order_statistic(stats.Normal(mu=mu), r=2, n=3)  # median of three N(1e4, 1) draws
results = {
    "abs(Normal(mu=1e4)).mean()": (float(A.mean()), mu),
    "abs(Normal(mu=1e4)).variance()": (float(A.variance()), 1.0),
    "order_statistic(Normal(mu=1e4), r=2, n=3).mean()": (float(O.mean()), mu),
    "order_statistic(Normal(mu=1e4), r=2, n=3).variance()": (
        float(O.variance()), float(stats.order_statistic(stats.Normal(), r=2, n=3).variance())),
}
for k, (got, exp) in results.items():
    print(f"{k:55} = {got:.6g}   expected {exp:.6g}")
print("median of abs(Normal(mu=1e4)) (from the cdf, correct):", float(A.median()))

# The integrator reports failure; the infrastructure ignores it.
r = tanhsinh(lambda x: x * np.exp(-(x - mu) ** 2 / 2) / np.sqrt(2 * np.pi), -np.inf, np.inf)
print("tanhsinh over (-inf, inf) of x*pdf: integral", r.integral, "success", r.success, "status", r.status)

bad = [k for k, (got, exp) in results.items() if not np.isclose(got, exp, rtol=1e-6)]
assert not bad, f"moments computed by quadrature are wrong: {bad}"
