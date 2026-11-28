import sys

import numpy as np
import sklearn
from scipy import sparse
from sklearn.ensemble import IsolationForest
from sklearn.tree import ExtraTreeRegressor

print("python", sys.version.split()[0], "sklearn", sklearn.__version__, "numpy", np.__version__)

rng = np.random.RandomState(1)
X = np.round(rng.uniform(-3, 3, (14, 4)), 2)
X[np.abs(X) < 1.2] = 0
X[:, 2] = 0
X[[3, 7], 2] = np.nan  # the only stored entries of column 2 are NaN

dense = IsolationForest(random_state=0).fit(X).decision_function(X)
sp = IsolationForest(random_state=0).fit(sparse.csc_array(X)).decision_function(sparse.csr_array(X))
print("dense :", np.round(dense[:6], 4))
print("sparse:", np.round(sp[:6], 4))

# The trees IsolationForest is built from refuse NaN in sparse input:
try:
    ExtraTreeRegressor(random_state=0).fit(sparse.csc_array(X), np.arange(14.0))
    print("ExtraTreeRegressor accepted sparse NaN")
except ValueError as exc:
    print("ExtraTreeRegressor on sparse NaN:", str(exc).splitlines()[0])

# Without NaN, dense and sparse agree exactly.
X0 = np.nan_to_num(X)
same = np.allclose(IsolationForest(random_state=0).fit(X0).decision_function(X0),
                   IsolationForest(random_state=0).fit(sparse.csc_array(X0)).decision_function(sparse.csr_array(X0)))
print("dense == sparse without NaN:", same)

assert np.allclose(dense, sp), "IsolationForest silently gives different scores for sparse input with NaN"
