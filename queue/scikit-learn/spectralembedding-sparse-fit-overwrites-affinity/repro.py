import sys
import warnings

import numpy as np
import sklearn
from scipy import sparse
from sklearn.base import clone
from sklearn.manifold import SpectralEmbedding

print("python", sys.version.split()[0], "sklearn", sklearn.__version__, "numpy", np.__version__)
warnings.simplefilter("ignore", UserWarning)  # the documented "falling back to rbf affinity" warning

X = np.random.RandomState(0).normal(size=(20, 3))
reference = SpectralEmbedding(random_state=0).fit_transform(X)

se = SpectralEmbedding(random_state=0)
print("affinity before fit:          ", se.get_params()["affinity"])
se.fit(sparse.csr_array(X))
print("affinity after a sparse fit:  ", se.get_params()["affinity"])
refit = se.fit_transform(X)
print("dense refit equals a fresh dense fit:", np.allclose(refit, reference))
print("clone() of it now has affinity:", clone(se).get_params()["affinity"])

assert se.get_params()["affinity"] == "nearest_neighbors", "fit on sparse input changed the affinity parameter"
