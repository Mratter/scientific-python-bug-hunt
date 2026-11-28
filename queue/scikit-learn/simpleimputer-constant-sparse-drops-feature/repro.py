import sys
import warnings

import numpy as np
import scipy
import sklearn
from scipy import sparse
from sklearn.impute import SimpleImputer

warnings.simplefilter("ignore", DeprecationWarning)  # spmatrix deprecation notices on scipy main

print("python", sys.version.split()[0], "sklearn", sklearn.__version__, "scipy", scipy.__version__,
      "numpy", np.__version__)

# Column 0 has no missing values at all (only zeros). Column 1 has one NaN and one 0.
# Neither column "consists exclusively of missing values", so neither should be dropped.
X = np.array([[0.0, np.nan],
              [0.0, 0.0],
              [0.0, 5.0]])
dense = SimpleImputer(strategy="constant", fill_value=-1).fit(X)
print("dense  statistics_:", dense.statistics_, "transform:", dense.transform(X).tolist())

failures = []
for fmt in ("csr_array", "csc_array", "csr_matrix"):
    Xs = getattr(sparse, fmt)(X)
    imp = SimpleImputer(strategy="constant", fill_value=-1).fit(Xs)
    out = imp.transform(Xs).toarray()
    print(f"{fmt:10} statistics_:", imp.statistics_, "transform:", out.tolist())
    if out.shape != X.shape or not np.array_equal(out, dense.transform(X)):
        failures.append(fmt)

assert not failures, f"sparse input drops features that have no missing values: {failures}"
