import sys

import numpy as np

print("python", sys.version.split()[0], "numpy", np.__version__)

# Each docstring says the function "Calls str.<name> element-wise".
# These case mappings make the string longer, so a fixed-width result must widen.
cases = [("upper", "ß"), ("swapcase", "ß"), ("capitalize", "ß"), ("title", "ß"),
         ("upper", "ﬁ"), ("lower", "İ")]
failures = []
for name, s in cases:
    got = getattr(np.strings, name)(np.array([s]))
    expected = getattr(s, name)()
    print(f"np.strings.{name}({ascii(s)}) -> {ascii(got.tolist())} dtype={got.dtype}; str.{name} -> {ascii(expected)}")
    if got.tolist() != [expected]:
        failures.append(name)

# translate has the same output-width problem when the table maps one character to several.
table = {ord("a"): "SS"}
got = np.strings.translate(np.array(["a"]), table)
print(f"np.strings.translate('a', {{97: 'SS'}}) -> {ascii(got.tolist())} dtype={got.dtype}; str.translate -> 'SS'")
if got.tolist() != ["a".translate(table)]:
    failures.append("translate")

# StringDType and a wider fixed-width input give the right answer, so only the output width is wrong.
print("StringDType:", ascii(np.strings.upper(np.array(["ß"], dtype=np.dtypes.StringDType())).tolist()))
print("U5 input:   ", ascii(np.strings.upper(np.array(["ß"], dtype="U5")).tolist()))

assert not failures, f"truncated results from: {failures}"
