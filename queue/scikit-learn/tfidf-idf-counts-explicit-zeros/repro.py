import sys

import numpy as np
import scipy
import sklearn
from scipy import sparse
from sklearn.feature_extraction.text import TfidfTransformer

print("python", sys.version.split()[0], "sklearn", sklearn.__version__, "scipy", scipy.__version__,
      "numpy", np.__version__)

# Three documents, two terms. Term counts:
X = np.array([[1.0, 0.0],
              [0.0, 1.0],
              [1.0, 1.0]])
# The same matrix as CSR with the two zeros stored explicitly (as left behind by,
# for example, arithmetic on a sparse matrix without eliminate_zeros()).
X_stored_zeros = sparse.csr_array((np.array([1.0, 0.0, 0.0, 1.0, 1.0, 1.0]),
                                   (np.array([0, 0, 1, 1, 2, 2]), np.array([0, 1, 0, 1, 0, 1]))),
                                  shape=(3, 2))
assert np.array_equal(X_stored_zeros.toarray(), X)

idf_dense = TfidfTransformer().fit(X).idf_
idf_csr = TfidfTransformer().fit(sparse.csr_array(X)).idf_
idf_stored = TfidfTransformer().fit(X_stored_zeros).idf_
idf_stored_csc = TfidfTransformer().fit(X_stored_zeros.tocsc()).idf_
print("idf_ dense:                    ", idf_dense)
print("idf_ CSR:                      ", idf_csr)
print("idf_ CSR with stored zeros:    ", idf_stored)
print("idf_ CSC with stored zeros:    ", idf_stored_csc)
# Each term occurs in 2 of 3 documents: idf = ln((1 + 3) / (1 + 2)) + 1 = 1.2877.
print("expected (each term in 2 of 3 documents):", np.log(4 / 3) + 1)

assert np.allclose(idf_stored, idf_dense) and np.allclose(idf_stored_csc, idf_dense), \
    "explicitly stored zeros are counted as term occurrences"
