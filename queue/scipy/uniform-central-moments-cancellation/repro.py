import sys

import numpy as np
import scipy
from scipy import stats

print("python", sys.version.split()[0], "scipy", scipy.__version__, "numpy", np.__version__)

# Uniform on [1e5, 1e5 + 1]: a symmetric distribution of width 1.
# Exact values: 3rd central moment 0, 4th central moment 1/80, skewness 0, kurtosis 9/5.
X = stats.Uniform(a=1e5, b=1e5 + 1)
got = dict(m3=X.moment(3, kind="central"), m4=X.moment(4, kind="central"),
           skewness=X.skewness(), kurtosis=X.kurtosis())
exact = dict(m3=0.0, m4=1 / 80, skewness=0.0, kurtosis=1.8)
for k in got:
    print(f"{k:9} new Uniform: {float(got[k]):.6g}   exact: {exact[k]:.6g}")

# The same distribution built by shifting Uniform(0, 1), and the old scipy.stats.uniform, are right.
Y = stats.Uniform(a=0, b=1) + 1e5
print("Uniform(0, 1) + 1e5: skewness", float(Y.skewness()), "kurtosis", float(Y.kurtosis()))
print("stats.uniform(loc=1e5): skewness, excess kurtosis", stats.uniform(loc=1e5).stats("sk"))

bad = [k for k in got if not np.isclose(got[k], exact[k], rtol=1e-6, atol=1e-9)]
assert not bad, f"wrong central moments from stats.Uniform: {bad}"
