import sys

import numpy as np
import sklearn
from sklearn.metrics import hinge_loss

print("python", sys.version.split()[0], "sklearn", sklearn.__version__, "numpy", np.__version__)

# Binary hinge loss: mean(max(0, 1 - y * f)) with y in {-1, +1}.
# For y_true = [+1, +1] and decisions f = [-1, 2] the losses are [2, 0], mean 1.0.
pred = np.array([-1.0, 2.0])
cases = [
    ("y_true=[1, 1], labels=[-1, 1]", hinge_loss([1, 1], pred, labels=[-1, 1]), 1.0),
    ("y_true=[1, 1], labels=None   ", hinge_loss([1, 1], pred), 1.0),
    ("y_true=[-1, -1], labels=[-1, 1]", hinge_loss([-1, -1], pred, labels=[-1, 1]), 1.5),
    # Same data with both classes present, rows weighted so that only the +1 rows count.
    ("y_true=[1, 1, -1] weights [1, 1, 0]",
     hinge_loss([1, 1, -1], np.r_[pred, 0.0], sample_weight=[1, 1, 0]), 1.0),
]
for name, got, expected in cases:
    print(f"{name}: hinge_loss = {got}, expected {expected}")

wrong = [name.strip() for name, got, expected in cases if not np.isclose(got, expected)]
assert not wrong, f"wrong hinge loss for: {wrong}"
