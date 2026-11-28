import sys

import numpy as np
import scipy
from scipy import stats

print("python", sys.version.split()[0], "scipy", scipy.__version__, "numpy", np.__version__)

# Normal truncated to [1, 2]. Its mode is the left endpoint 1, where the density is positive.
X = stats.truncate(stats.Normal(), lb=1, ub=2)
print("support:", X.support(), "mode:", X.mode())
print("pdf at 1 and 2:", X.pdf(1.0), X.pdf(2.0), "logpdf at 1:", X.logpdf(1.0))
print("old truncnorm(1, 2).pdf at 1 and 2:", stats.truncnorm(1, 2).pdf([1.0, 2.0]))
print("Uniform(0, 1).pdf at 0 and 1:", stats.Uniform(a=0, b=1).pdf([0.0, 1.0]),
      "truncate(Uniform(0, 2), 0.5, 1.5).pdf at 0.5:", stats.truncate(stats.Uniform(a=0, b=2), 0.5, 1.5).pdf(0.5))

assert X.pdf(X.mode()) > 0, "pdf is zero at the distribution's own mode"
