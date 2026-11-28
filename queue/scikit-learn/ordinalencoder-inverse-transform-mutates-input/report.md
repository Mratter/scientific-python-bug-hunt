Notes for the owner (not issue text)

scikit-learn asks people not to paste AI-generated text into issues, PRs or comments.
Write the issue in your own words from these facts.

WHAT HAPPENS

OrdinalEncoder.inverse_transform(X) writes into the caller's array. For every feature
that had missing values at fit time, it replaces the encoded missing value in X (NaN by
default, or the encoded_missing_value the user chose) with the integer index of the
missing category, in place:

    enc = OrdinalEncoder().fit([["a"], ["b"], [nan]])
    Z = enc.transform(...)          # [[0.], [1.], [nan]]
    enc.inverse_transform(Z)        # returns ['a', 'b', nan], fine
    Z                               # now [[0.], [1.], [2.]]

A second inverse_transform(Z) then decodes the third row as the category with index 2,
and any later use of Z (feeding it to a model, comparing it, saving it) sees a code that
the encoder never produced. With encoded_missing_value=-1 the -1 also becomes 2.

WHAT SHOULD HAPPEN

inverse_transform should not modify its input; nothing in the docstring says it does,
and scikit-learn transformers do not mutate the arrays they are given.

CAUSE

In OrdinalEncoder.inverse_transform, `labels = X[:, i]` is a view of X (check_array does
not copy an array that is already float), and
`labels[X_i_mask] = self._missing_indices[i]` assigns through it.

EVIDENCE

- repro.py fails on 1.9.1 and on the 1.10.dev0 nightly (versions.json);
  sklearn/preprocessing/_encoders.py in the nightly is identical to main at 8fb0da7.
- 13 searches (dedup.json). No report of the mutation. While searching, a different bug
  in the same function turned up as already reported: issue #35155 (inverse_transform
  swaps infrequent and missing categories; PR #35158 closed unmerged). That one was
  found by this campaign too and recorded as a duplicate. Mention #35155 in the issue;
  the line this patch changes is next to that bug's code.

PATCH

fix.patch replaces the in-place assignment with np.where (one line) and adds an
assertion to the existing test_ordinal_encoder_passthrough_missing_values_float that
X_trans is unchanged after inverse_transform. Without the patch that test fails for
both parametrisations; with it, test_encoders.py passes (235 passed, 32 skipped) and the
encoder common tests pass (97 passed). Pandas is not installed here, so the pandas
parametrisations were skipped (patch-tests.txt).

CONFIDENCE

High that it is real and unreported. Impact is moderate: silent corruption of the user's
own array, only for encoders fitted on data with missing values.
