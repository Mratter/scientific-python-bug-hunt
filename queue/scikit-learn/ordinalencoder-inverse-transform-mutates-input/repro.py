import sys

import numpy as np
import sklearn
from sklearn.preprocessing import OrdinalEncoder

print("python", sys.version.split()[0], "sklearn", sklearn.__version__, "numpy", np.__version__)

X = np.array([["a"], ["b"], [np.nan]], dtype=object)
failures = []
for encoded_missing_value in (np.nan, -1):
    enc = OrdinalEncoder(encoded_missing_value=encoded_missing_value).fit(X)
    X_trans = enc.transform(X)
    before = X_trans.copy()
    X_back = enc.inverse_transform(X_trans)
    print(f"encoded_missing_value={encoded_missing_value}: transform -> {before.ravel().tolist()}, "
          f"after inverse_transform the same array holds {X_trans.ravel().tolist()}; "
          f"inverse -> {X_back.ravel().tolist()}")
    if not np.array_equal(X_trans, before, equal_nan=True):
        failures.append(encoded_missing_value)

assert not failures, f"inverse_transform modified its input for encoded_missing_value in {failures}"
