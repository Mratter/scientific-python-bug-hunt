"""PyTorch CPU against NumPy, layout metamorphics, and torch.onnx export against ONNX Runtime.

Only exactly-defined results are compared bit for bit (integers, orderings, selections). Floating
results use a tolerance and are only flagged far outside it. Export mismatches carry a third
opinion from onnx.reference.ReferenceEvaluator so the exporter and the runtime can be told apart.
"""
import io
import warnings

from hypothesis import assume, given, note, strategies as st
from hypothesis.extra import numpy as hnp
import numpy as np
import torch

from harness import Skip, settings, same

warnings.filterwarnings("ignore")
torch.set_num_threads(1)

INT_DTYPES = [np.int8, np.int16, np.int32, np.int64, np.uint8]
small_shapes = hnp.array_shapes(min_dims=1, max_dims=3, min_side=0, max_side=5)


def ints(dtype=None):
    dt = st.sampled_from(INT_DTYPES) if dtype is None else st.just(dtype)
    return dt.flatmap(lambda d: hnp.arrays(d, small_shapes, elements=st.integers(
        max(np.iinfo(d).min, -50), min(np.iinfo(d).max, 50))))


def floats(min_side=0, special=True, dims=(1, 3)):
    el = st.floats(-100, 100, width=32) if not special else st.one_of(
        st.floats(-100, 100, width=32), st.sampled_from([np.nan, np.inf, -np.inf, 0.0, -0.0]))
    return hnp.arrays(np.float32, hnp.array_shapes(min_dims=dims[0], max_dims=dims[1], min_side=min_side, max_side=5),
                      elements=el)


# ------------------------------------------------------------------ eager CPU against NumPy

@settings(300)
@given(ints(), st.data())
def integer_division_modes(a, data):
    b = data.draw(hnp.arrays(a.dtype, a.shape, elements=st.integers(1, 7) if a.dtype == np.uint8 else
                             st.integers(-7, 7).filter(bool)))
    ta, tb = torch.from_numpy(a), torch.from_numpy(b)
    same(torch.div(ta, tb, rounding_mode="floor").numpy(), np.floor_divide(a, b), what="div floor")
    same(torch.floor_divide(ta, tb).numpy(), np.floor_divide(a, b), what="floor_divide")
    same(torch.remainder(ta, tb).numpy(), np.mod(a, b), what="remainder")
    same(torch.fmod(ta, tb).numpy(), np.fmod(a, b), what="fmod")
    trunc = (np.sign(a.astype(np.int64)) * np.sign(b.astype(np.int64)) *
             (np.abs(a.astype(np.int64)) // np.abs(b.astype(np.int64)))).astype(a.dtype)
    same(torch.div(ta, tb, rounding_mode="trunc").numpy(), trunc, what="div trunc")


@settings(300)
@given(floats(), st.data())
def float_division_modes(a, data):
    b = data.draw(hnp.arrays(np.float32, a.shape, elements=st.one_of(st.floats(-10, 10, width=32),
                                                                      st.sampled_from([0.0, -0.0, np.inf]))))
    ta, tb = torch.from_numpy(a), torch.from_numpy(b)
    with np.errstate(all="ignore"):
        # Overflowing |a/b| with finite operands: PyTorch issue #193753 (duplicate).
        assume(not (np.isfinite(a) & np.isfinite(b) & (b != 0) & ~np.isfinite(a / b)).any())
        same(torch.remainder(ta, tb).numpy(), np.mod(a, b), what="remainder")
        same(torch.fmod(ta, tb).numpy(), np.fmod(a, b), what="fmod")
        same(torch.div(ta, tb, rounding_mode="floor").numpy(), np.floor_divide(a, b), what="div floor")


@settings(300)
@given(st.one_of(floats(), ints()), st.booleans(), st.data())
def stable_sort_matches_numpy(a, descending, data):
    dim = data.draw(st.integers(0, a.ndim - 1))
    t = torch.from_numpy(a)
    vals, idx = torch.sort(t, dim=dim, stable=True, descending=descending)
    if not descending:
        ref = np.argsort(a, axis=dim, kind="stable")
    else:
        # Stable descending: reverse, stable ascending of negated order keys, map back.
        ref = np.flip(a.shape[dim] - 1 - np.argsort(np.flip(a, dim), axis=dim, kind="stable"), dim)
        if a.dtype.kind == "f":
            assume(not np.isnan(a).any())  # NaN placement in descending order is not NumPy-comparable
    same(idx.numpy(), ref, what="sort indices")
    same(vals.numpy(), np.take_along_axis(a, ref, dim), what="sort values")
    same(torch.argsort(t, dim=dim, stable=True, descending=descending).numpy(), ref, what="argsort")


@settings(300)
@given(st.one_of(ints(), floats(special=False)))
def unique_matches_numpy(a):
    t = torch.from_numpy(a)
    u, inv, cnt = torch.unique(t, sorted=True, return_inverse=True, return_counts=True)
    ru, rinv, rcnt = np.unique(a, return_inverse=True, return_counts=True)
    same(u.numpy(), ru, what="unique values")
    same(inv.numpy().reshape(-1), rinv.reshape(-1), check_dtype=False, what="unique inverse")
    same(cnt.numpy(), rcnt, check_dtype=False, what="unique counts")
    assert inv.shape == t.shape, f"inverse shape {tuple(inv.shape)} != input shape {tuple(t.shape)}"
    if a.size:
        cu, ccnt = torch.unique_consecutive(t.reshape(-1), return_counts=True)
        flat = a.reshape(-1)
        keep = np.r_[True, flat[1:] != flat[:-1]]
        same(cu.numpy(), flat[keep], what="unique_consecutive")
        same(ccnt.numpy(), np.diff(np.r_[np.flatnonzero(keep), flat.size]), check_dtype=False,
             what="unique_consecutive counts")


@settings(300)
@given(hnp.arrays(np.float32, st.integers(0, 8), elements=st.one_of(st.floats(-10, 10, width=32),
                                                                     st.just(np.nan))),
       hnp.arrays(np.float32, st.integers(0, 6), elements=st.one_of(st.floats(-12, 12, width=32),
                                                                     st.sampled_from([np.nan, np.inf, -np.inf]))),
       st.sampled_from(["left", "right"]))
def searchsorted_matches_numpy(seq, values, side):
    seq = np.sort(seq[~np.isnan(seq)])  # NaN inside the sequence: PyTorch issue #158738 (duplicate)
    out = torch.searchsorted(torch.from_numpy(seq), torch.from_numpy(values), side=side)
    same(out.numpy(), np.searchsorted(seq, values, side=side), check_dtype=False, what="searchsorted")
    b = torch.bucketize(torch.from_numpy(values), torch.from_numpy(seq), right=(side == "right"))
    same(b.numpy(), np.searchsorted(seq, values, side=side), check_dtype=False, what="bucketize")


@settings(300)
@given(hnp.arrays(np.int64, st.integers(0, 10), elements=st.integers(0, 6)), st.integers(0, 9), st.booleans(), st.data())
def bincount_matches_numpy(x, minlength, weighted, data):
    w = data.draw(hnp.arrays(np.float64, x.shape, elements=st.floats(-5, 5))) if weighted else None
    out = torch.bincount(torch.from_numpy(x), None if w is None else torch.from_numpy(w), minlength=minlength)
    same(out.numpy(), np.bincount(x, w, minlength=minlength), check_dtype=False, what="bincount")


@settings(300)
@given(hnp.arrays(np.float64, hnp.array_shapes(min_dims=1, max_dims=2, min_side=1, max_side=6),
                  elements=st.floats(-100, 100)),
       st.lists(st.floats(0, 1), min_size=1, max_size=4), st.sampled_from(["linear", "lower", "higher", "nearest", "midpoint"]),
       st.data())
def quantile_matches_numpy(a, qs, method, data):
    dim = data.draw(st.integers(0, a.ndim - 1))
    q = np.array(qs)
    out = torch.quantile(torch.from_numpy(a), torch.from_numpy(q), dim=dim, interpolation=method).numpy()
    ref = np.quantile(a, q, axis=dim, method=method)
    if method in ("lower", "higher", "nearest"):
        same(out, ref, what=f"quantile {method}")
    else:
        same(out, ref, exact=False, rtol=1e-12, atol=1e-12, what=f"quantile {method}")


@settings(300)
@given(st.one_of(ints(np.int64), floats()), st.data())
def cumulative_ops_match_numpy(a, data):
    assume(a.ndim >= 1)
    dim = data.draw(st.integers(0, a.ndim - 1))
    t = torch.from_numpy(a)
    if a.dtype.kind == "i":
        same(torch.cumsum(t, dim).numpy(), np.cumsum(a, dim), what="cumsum")
        same(torch.cummax(t, dim).values.numpy(), np.maximum.accumulate(a, dim), what="cummax")
        same(torch.cummin(t, dim).values.numpy(), np.minimum.accumulate(a, dim), what="cummin")
    else:
        same(torch.cummax(t, dim).values.numpy(), np.maximum.accumulate(a, dim), what="cummax values")
        same(torch.cummin(t, dim).values.numpy(), np.minimum.accumulate(a, dim), what="cummin values")
        # The index must point at an element equal to the running value (NaN at a NaN).
        v, i = torch.cummax(t, dim)
        picked = np.take_along_axis(a, i.numpy(), dim)
        same(picked, v.numpy(), what="cummax indices point at the value")


@settings(300)
@given(floats(min_side=1), st.data())
def argmax_argmin_match_numpy(a, data):
    dim = data.draw(st.integers(0, a.ndim - 1))
    t = torch.from_numpy(a)
    same(torch.argmax(t, dim).numpy(), np.argmax(a, dim), check_dtype=False, what="argmax")
    same(torch.argmin(t, dim).numpy(), np.argmin(a, dim), check_dtype=False, what="argmin")
    same(torch.amax(t, dim).numpy(), np.max(a, dim), what="amax")
    same(torch.max(t, dim).values.numpy(), np.max(a, dim), what="max")
    picked = np.take_along_axis(a, torch.max(t, dim).indices.numpy()[(slice(None),) * dim + (None,)], dim).squeeze(dim)
    same(picked, np.max(a, dim), what="max indices point at the value")


@settings(300)
@given(floats(min_side=1), st.data())
def topk_kthvalue_consistent_with_sort(a, data):
    assume(not np.isnan(a).any())
    dim = data.draw(st.integers(0, a.ndim - 1))
    n = a.shape[dim]
    k = data.draw(st.integers(1, n))
    t = torch.from_numpy(a)
    largest = data.draw(st.booleans())
    v, i = torch.topk(t, k, dim, largest=largest, sorted=True)
    ref = np.sort(a, dim)
    ref = np.flip(ref, dim) if largest else ref
    same(v.numpy(), np.take(ref, range(k), dim), what="topk values")
    same(np.take_along_axis(a, i.numpy(), dim), v.numpy(), what="topk indices point at values")
    kv = torch.kthvalue(t, k, dim).values.numpy()
    same(kv, np.take(np.sort(a, dim), k - 1, dim), what="kthvalue")


# ------------------------------------------------------------------ layout metamorphics

UNARY = {
    "cumsum": lambda t: torch.cumsum(t, -1), "cumprod": lambda t: torch.cumprod(t, -1),
    "logcumsumexp": lambda t: torch.logcumsumexp(t, -1), "sort": lambda t: torch.sort(t, dim=-1, stable=True).values,
    "argsort": lambda t: torch.argsort(t, dim=-1, stable=True), "softmax": lambda t: torch.softmax(t, -1),
    "log_softmax": lambda t: torch.log_softmax(t, -1), "sum": lambda t: t.sum(-1), "amax": lambda t: t.amax(-1),
    "argmax": lambda t: t.argmax(-1), "flip": lambda t: t.flip(-1), "roll": lambda t: t.roll(1, -1),
    "cummax": lambda t: torch.cummax(t, -1).values, "diff": lambda t: torch.diff(t, dim=-1),
    "clamp": lambda t: t.clamp(-1, 1), "where": lambda t: torch.where(t > 0, t, -t), "abs": torch.abs,
    "sign": torch.sign, "round": lambda t: torch.round(t, decimals=1), "nan_to_num": torch.nan_to_num,
    "tril": torch.tril, "triu": lambda t: torch.triu(t, 1), "logsumexp": lambda t: torch.logsumexp(t, -1),
    "norm": lambda t: torch.linalg.vector_norm(t, dim=-1), "var": lambda t: t.var(-1, correction=0),
    "median": lambda t: t.median(-1).values, "nanmedian": lambda t: t.nanmedian(-1).values,
    "mode": lambda t: torch.mode(t, -1).values, "topk": lambda t: torch.topk(t, 1, -1).values,
    "cdist": lambda t: torch.cdist(t, t), "matmul": lambda t: t @ t.transpose(-1, -2),
    "unique_dim": lambda t: torch.unique(t, dim=-1), "msort": torch.msort, "renorm": lambda t: t.renorm(2, 0, 1.0),
    "pdist": lambda t: torch.nn.functional.pdist(t.reshape(-1, t.shape[-1])),
}


@settings(400)
@given(st.sampled_from(sorted(UNARY)), hnp.arrays(np.float32, hnp.array_shapes(min_dims=2, max_dims=3, min_side=1, max_side=5),
                                                   elements=st.floats(-4, 4, width=32)),
       st.sampled_from(["transpose", "slice", "expand", "negative_view", "channels_last"]))
def layout_does_not_change_results(op, a, layout):
    """op(view) must equal op(view.contiguous()) bit for bit: same values, different strides."""
    t = torch.from_numpy(a)
    if layout == "transpose":
        v = t.transpose(-1, -2)
    elif layout == "slice":
        assume(a.shape[-1] > 1)
        v = t[..., ::2]
    elif layout == "expand":
        v = t[..., :1].expand(*t.shape[:-1], 3)
    elif layout == "negative_view":
        v = t.flip(-1)  # torch has no negative strides; flip copies, so use a permuted view instead
        v = t.permute(*range(t.ndim - 1, -1, -1))
    else:
        assume(t.ndim == 3)
        v = t.unsqueeze(0).contiguous(memory_format=torch.channels_last)[0] if False else \
            t.unsqueeze(0).to(memory_format=torch.channels_last)[0]
    fn = UNARY[op]
    try:
        expected = fn(v.contiguous())
    except RuntimeError:
        assume(False)
    actual = fn(v)
    note(f"strides {v.stride()} shape {tuple(v.shape)}")
    if op in ("cdist", "matmul", "norm", "var", "softmax", "log_softmax", "logsumexp", "logcumsumexp", "pdist", "renorm",
              "sum", "cumsum", "cumprod"):
        # Accumulation order may legitimately differ with layout: compare with float32 tolerance.
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5, equal_nan=True)
    else:
        assert torch.equal(actual, expected) or torch.allclose(actual.double(), expected.double(), rtol=0, atol=0,
                                                               equal_nan=True), f"{op}: {actual} != {expected}"


# ------------------------------------------------------------------ export to ONNX against ONNX Runtime

EXPORT_OPS = {
    "remainder": (lambda x, y: torch.remainder(x, y), "binary"),
    "fmod": (lambda x, y: torch.fmod(x, y), "binary"),
    "floor_divide": (lambda x, y: torch.floor_divide(x, y), "binary"),
    "div_trunc": (lambda x, y: torch.div(x, y, rounding_mode="trunc"), "binary"),
    "div_floor": (lambda x, y: torch.div(x, y, rounding_mode="floor"), "binary"),
    "maximum": (lambda x, y: torch.maximum(x, y), "binary"),
    "minimum": (lambda x, y: torch.minimum(x, y), "binary"),
    "fmax": (lambda x, y: torch.fmax(x, y), "binary"),
    "atan2": (lambda x, y: torch.atan2(x, y), "binary"),
    "copysign": (lambda x, y: torch.copysign(x, y), "binary"),
    "pow": (lambda x, y: torch.pow(x.abs(), y), "binary"),
    "round": (lambda x: torch.round(x), "unary"),
    "round_dec": (lambda x: torch.round(x, decimals=1), "unary"),
    "trunc": (lambda x: torch.trunc(x), "unary"),
    "sign": (lambda x: torch.sign(x), "unary"),
    "frac": (lambda x: torch.frac(x), "unary"),
    "argmax": (lambda x: torch.argmax(x, -1), "unary"),
    "argmin_keep": (lambda x: torch.argmin(x, 0, keepdim=True), "unary"),
    "amax": (lambda x: torch.amax(x, -1), "unary"),
    "max_dim": (lambda x: torch.max(x, -1).values, "unary"),
    "max_idx": (lambda x: torch.max(x, -1).indices, "unary"),
    "logsumexp": (lambda x: torch.logsumexp(x, -1), "unary"),
    "softmax": (lambda x: torch.softmax(x, -1), "unary"),
    "log_softmax": (lambda x: torch.log_softmax(x, -1), "unary"),
    "cumsum": (lambda x: torch.cumsum(x, -1), "unary"),
    "cumprod": (lambda x: torch.cumprod(x, -1), "unary"),
    "logcumsumexp": (lambda x: torch.logcumsumexp(x, -1), "unary"),
    "cummax": (lambda x: torch.cummax(x, -1).values, "unary"),
    "sort": (lambda x: torch.sort(x, dim=-1, stable=True).values, "unary"),
    "argsort": (lambda x: torch.argsort(x, dim=-1, stable=True), "unary"),
    "topk": (lambda x: torch.topk(x, 1, -1).values, "unary"),
    "topk_idx": (lambda x: torch.topk(x, 1, -1).indices, "unary"),
    "clamp": (lambda x: torch.clamp(x, -1.5, 2.0), "unary"),
    "clamp_inverted": (lambda x: torch.clamp(x, 2.0, -1.5), "unary"),
    "hardtanh": (lambda x: torch.nn.functional.hardtanh(x), "unary"),
    "relu6": (lambda x: torch.nn.functional.relu6(x), "unary"),
    "nan_to_num": (lambda x: torch.nan_to_num(x), "unary"),
    "isinf": (lambda x: torch.isinf(x), "unary"),
    "isnan": (lambda x: torch.isnan(x), "unary"),
    "var": (lambda x: torch.var(x, -1), "unary"),
    "std0": (lambda x: torch.std(x, -1, correction=0), "unary"),
    "mean": (lambda x: torch.mean(x, -1), "unary"),
    "norm": (lambda x: torch.linalg.vector_norm(x, dim=-1), "unary"),
    "norm_inf": (lambda x: torch.linalg.vector_norm(x, ord=float("inf"), dim=-1), "unary"),
    "norm_1": (lambda x: torch.linalg.vector_norm(x, ord=1, dim=-1), "unary"),
    "tril": (lambda x: torch.tril(x), "unary"),
    "triu_1": (lambda x: torch.triu(x, 1), "unary"),
    "flip": (lambda x: torch.flip(x, [-1]), "unary"),
    "roll": (lambda x: torch.roll(x, 1, -1), "unary"),
    "diff": (lambda x: torch.diff(x, dim=-1), "unary"),
    "erf": (lambda x: torch.erf(x), "unary"),
    "gelu_tanh": (lambda x: torch.nn.functional.gelu(x, approximate="tanh"), "unary"),
    "gelu": (lambda x: torch.nn.functional.gelu(x), "unary"),
    "silu": (lambda x: torch.nn.functional.silu(x), "unary"),
    "mish": (lambda x: torch.nn.functional.mish(x), "unary"),
    "softplus": (lambda x: torch.nn.functional.softplus(x, beta=2, threshold=5), "unary"),
    "logsigmoid": (lambda x: torch.nn.functional.logsigmoid(x), "unary"),
    "celu": (lambda x: torch.nn.functional.celu(x, 0.5), "unary"),
    "elu": (lambda x: torch.nn.functional.elu(x, 0.7), "unary"),
    "selu": (lambda x: torch.nn.functional.selu(x), "unary"),
    "hardswish": (lambda x: torch.nn.functional.hardswish(x), "unary"),
    "hardsigmoid": (lambda x: torch.nn.functional.hardsigmoid(x), "unary"),
    "softsign": (lambda x: torch.nn.functional.softsign(x), "unary"),
    "tanhshrink": (lambda x: torch.nn.functional.tanhshrink(x), "unary"),
    "softshrink": (lambda x: torch.nn.functional.softshrink(x, 0.5), "unary"),
    "hardshrink": (lambda x: torch.nn.functional.hardshrink(x, 0.5), "unary"),
    "threshold": (lambda x: torch.nn.functional.threshold(x, 0.5, -2.0), "unary"),
    "leaky_relu": (lambda x: torch.nn.functional.leaky_relu(x, 0.1), "unary"),
    "rrelu_eval": (lambda x: torch.nn.functional.rrelu(x, training=False), "unary"),
    "prelu": (lambda x: torch.nn.functional.prelu(x, torch.tensor([0.25])), "unary"),
    "normalize": (lambda x: torch.nn.functional.normalize(x, dim=-1), "unary"),
    "layer_norm": (lambda x: torch.nn.functional.layer_norm(x, x.shape[-1:]), "unary"),
    "rms_norm": (lambda x: torch.nn.functional.rms_norm(x, x.shape[-1:]), "unary"),
    "cosine_sim": (lambda x: torch.nn.functional.cosine_similarity(x, x.flip(-1), dim=-1), "unary"),
    "pairwise": (lambda x: torch.nn.functional.pairwise_distance(x, x.flip(-1)), "unary"),
    "logit": (lambda x: torch.logit(torch.sigmoid(x), eps=1e-3), "unary"),
    "xlogy": (lambda x: torch.xlogy(x, x.abs()), "unary"),
    "heaviside": (lambda x: torch.heaviside(x, torch.tensor(0.5)), "unary"),
    "signbit": (lambda x: torch.signbit(x), "unary"),
    "pad_reflect": (lambda x: torch.nn.functional.pad(x, (1, 1), mode="reflect"), "unary"),
    "pad_replicate": (lambda x: torch.nn.functional.pad(x, (2, 1), mode="replicate"), "unary"),
    "pad_circular": (lambda x: torch.nn.functional.pad(x, (1, 2), mode="circular"), "unary"),
    "interp_nearest": (lambda x: torch.nn.functional.interpolate(x[None], scale_factor=1.7, mode="nearest")[0], "unary"),
    "interp_nearest_exact": (lambda x: torch.nn.functional.interpolate(x[None], scale_factor=1.7, mode="nearest-exact")[0], "unary"),
    "interp_linear": (lambda x: torch.nn.functional.interpolate(x[None], size=7, mode="linear")[0], "unary"),
    "interp_linear_ac": (lambda x: torch.nn.functional.interpolate(x[None], size=7, mode="linear", align_corners=True)[0], "unary"),
    "avg_pool_ceil": (lambda x: torch.nn.functional.avg_pool1d(x[None], 2, 2, ceil_mode=True)[0], "unary"),
    "avg_pool_pad": (lambda x: torch.nn.functional.avg_pool1d(x[None], 3, 2, padding=1, count_include_pad=False)[0], "unary"),
    "max_pool_ceil": (lambda x: torch.nn.functional.max_pool1d(x[None], 2, 2, ceil_mode=True)[0], "unary"),
    "max_pool_dil": (lambda x: torch.nn.functional.max_pool1d(x[None], 2, 1, dilation=2)[0], "unary"),
    "lp_pool": (lambda x: torch.nn.functional.lp_pool1d(x[None].abs(), 2, 2)[0], "unary"),
    "adaptive_avg": (lambda x: torch.nn.functional.adaptive_avg_pool1d(x[None], 3)[0], "unary"),
    "adaptive_max": (lambda x: torch.nn.functional.adaptive_max_pool1d(x[None], 3)[0], "unary"),
    "one_hot_argmax": (lambda x: torch.nn.functional.one_hot(x.argmax(-1), x.shape[-1]), "unary"),
    "masked_fill": (lambda x: x.masked_fill(x > 0, -1.0), "unary"),
    "where_scalar": (lambda x: torch.where(x > 0, x, 0.5), "unary"),
    "index_neg": (lambda x: x[..., -1], "unary"),
    "slice_step": (lambda x: x[..., ::2], "unary"),
    "gather": (lambda x: torch.gather(x, -1, x.argsort(-1)), "unary"),
    "bucketize": (lambda x: torch.bucketize(x, torch.tensor([-1.0, 0.0, 1.0])), "unary"),
    "bucketize_r": (lambda x: torch.bucketize(x, torch.tensor([-1.0, 0.0, 1.0]), right=True), "unary"),
    "einsum": (lambda x: torch.einsum("ij,kj->ik", x, x), "unary2d"),
    "cdist": (lambda x: torch.cdist(x, x), "unary2d"),
    "trace": (lambda x: torch.trace(x), "unary2d"),
    "diagonal": (lambda x: torch.diagonal(x, 1), "unary2d"),
    "kthvalue": (lambda x: torch.kthvalue(x, 1, -1).values, "unary"),
    "median": (lambda x: torch.median(x, -1).values, "unary"),
    "nanmean": (lambda x: torch.nanmean(x, -1), "unary"),
    "nansum": (lambda x: torch.nansum(x, -1), "unary"),
    "prod": (lambda x: torch.prod(x, -1), "unary"),
    "all": (lambda x: torch.all(x > 0, -1), "unary"),
    "count_nonzero": (lambda x: torch.count_nonzero(x, -1), "unary"),
    "int_cast": (lambda x: x.to(torch.int32), "unary"),
    "bool_cast": (lambda x: x.bool(), "unary"),
    "rsqrt": (lambda x: torch.rsqrt(x.abs()), "unary"),
    "reciprocal": (lambda x: torch.reciprocal(x), "unary"),
    "expm1": (lambda x: torch.expm1(x), "unary"),
    "log1p": (lambda x: torch.log1p(x.abs()), "unary"),
    "exp2": (lambda x: torch.exp2(x), "unary"),
    "log2": (lambda x: torch.log2(x.abs()), "unary"),
    "sinc": (lambda x: torch.sinc(x), "unary"),
    "deg2rad": (lambda x: torch.deg2rad(x), "unary"),
    "addcmul": (lambda x: torch.addcmul(x, x, x, value=0.5), "unary"),
    "lerp": (lambda x: torch.lerp(x, x.flip(-1), 0.3), "unary"),
    "hypot": (lambda x: torch.hypot(x, x.flip(-1)), "unary"),
    "logaddexp": (lambda x: torch.logaddexp(x, x.flip(-1)), "unary"),
    "clamp_tensor": (lambda x: torch.clamp(x, min=x.flip(-1)), "unary"),
    "std_mean": (lambda x: torch.std_mean(x, -1)[0], "unary"),
    "aminmax": (lambda x: torch.aminmax(x, dim=-1).min, "unary"),
    "renorm": (lambda x: torch.renorm(x, 2, 0, 1.0), "unary"),
    "glu": (lambda x: torch.nn.functional.glu(x.repeat(1, 2), -1), "unary"),
    "pixel_shuffle": (lambda x: torch.nn.functional.pixel_shuffle(x.repeat(4, 1)[None, :, None], 2)[0], "unary"),
}

INT_EXPORT_OPS = {
    "remainder": lambda x, y: torch.remainder(x, y), "fmod": lambda x, y: torch.fmod(x, y),
    "floor_divide": lambda x, y: torch.floor_divide(x, y),
    "div_trunc": lambda x, y: torch.div(x, y, rounding_mode="trunc"),
    "div_floor": lambda x, y: torch.div(x, y, rounding_mode="floor"),
    "true_div": lambda x, y: x / y, "maximum": torch.maximum, "bitwise_and": torch.bitwise_and,
    "bitwise_xor": torch.bitwise_xor, "shift_left": lambda x, y: x << y.abs().clamp(max=4),
    "shift_right": lambda x, y: x >> y.abs().clamp(max=4), "mul": torch.mul, "sub": torch.sub,
    "pow_int": lambda x, y: torch.pow(x, y.abs().clamp(max=3)), "abs": lambda x, y: torch.abs(x),
    "neg": lambda x, y: -x, "sign": lambda x, y: torch.sign(x), "cumsum": lambda x, y: torch.cumsum(x, -1),
    "sum": lambda x, y: x.sum(-1), "mean_float": lambda x, y: x.float().mean(-1),
    "argmax": lambda x, y: x.argmax(-1), "clamp": lambda x, y: x.clamp(-3, 3), "gcd": torch.gcd,
}


class Fn(torch.nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, *xs):
        return self.fn(*xs)


def export_and_run(fn, inputs):
    import onnx
    import onnxruntime as ort
    from onnx.reference import ReferenceEvaluator

    args = tuple(torch.from_numpy(x) for x in inputs)
    with torch.no_grad():
        try:
            expected = fn(*args)
        except RuntimeError as exc:  # eager rejects the input (for example a pool larger than it): not exportable
            note(f"eager rejected input: {exc}")
            assume(False)
    try:
        program = torch.onnx.export(Fn(fn), args, dynamo=True, verbose=False, report=False)
    except Exception as exc:  # unsupported ops are not correctness findings
        raise Skip(f"export unsupported: {type(exc).__name__}: {str(exc).splitlines()[0][:150]}") from None
    proto = program.model_proto
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(proto.SerializeToString(), opts, providers=["CPUExecutionProvider"])
    feeds = {i.name: x for i, x in zip(sess.get_inputs(), inputs)}
    actual = sess.run(None, feeds)[0]
    try:
        reference = ReferenceEvaluator(proto).run(None, feeds)[0]
    except Exception as exc:
        reference = f"reference evaluator failed: {type(exc).__name__}"
    return expected.numpy(), actual, reference, proto


def compare_export(name, expected, actual, reference, tol):
    note(f"eager={expected!r}\nonnxruntime={actual!r}\nonnx.reference={reference!r}")
    assert actual.shape == expected.shape, f"{name}: ORT shape {actual.shape} != eager {expected.shape}"
    if expected.dtype.kind in "biu" or not tol:
        assert np.array_equal(actual.astype(expected.dtype), expected, equal_nan=expected.dtype.kind == "f"), \
            f"{name}: ORT values differ from eager"
    else:
        np.testing.assert_allclose(actual, expected, rtol=tol, atol=tol, equal_nan=True, err_msg=f"{name}: ORT vs eager")
    assert actual.dtype == expected.dtype, f"{name}: ORT dtype {actual.dtype} != eager {expected.dtype}"


EXACT = {"remainder", "fmod", "floor_divide", "div_trunc", "div_floor", "maximum", "minimum", "fmax", "round", "trunc",
         "sign", "argmax", "argmin_keep", "amax", "max_dim", "max_idx", "sort", "argsort", "topk", "topk_idx", "clamp",
         "clamp_inverted", "hardtanh", "relu6", "nan_to_num", "isinf", "isnan", "tril", "triu_1", "flip", "roll",
         "pad_reflect", "pad_replicate", "pad_circular", "interp_nearest", "interp_nearest_exact", "max_pool_ceil",
         "max_pool_dil", "adaptive_max", "one_hot_argmax", "masked_fill", "where_scalar", "index_neg", "slice_step",
         "gather", "bucketize", "bucketize_r", "diagonal", "kthvalue", "median", "all", "count_nonzero", "int_cast",
         "bool_cast", "cummax", "copysign", "heaviside", "signbit", "threshold", "hardshrink", "softshrink", "aminmax",
         "clamp_tensor", "pixel_shuffle", "norm_inf", "frac"}


def export_float_ops_match_eager(name, data):
    fn, kind = EXPORT_OPS[name]
    special = data.draw(st.booleans())
    el = st.one_of(st.floats(-4, 4, width=32), st.sampled_from([0.0, -0.0, 0.5, -0.5, 1.5, -2.5, np.nan, np.inf, -np.inf])) \
        if special else st.floats(-4, 4, width=32)
    shape = data.draw(hnp.array_shapes(min_dims=2, max_dims=2, min_side=2, max_side=4))
    if kind == "unary2d":
        shape = (shape[0], shape[0])
    x = data.draw(hnp.arrays(np.float32, shape, elements=el))
    inputs = [x] if kind != "binary" else [x, data.draw(hnp.arrays(np.float32, shape, elements=el))]
    if name in ("argmax", "argmin_keep", "max_idx", "topk_idx", "argsort", "sort", "median", "kthvalue", "one_hot_argmax",
                "gather", "cummax", "topk", "aminmax"):
        # Index results with ties or NaN are defined by PyTorch but not by ONNX; keep inputs distinct and finite.
        assume(np.isfinite(x).all() and len(np.unique(x)) == x.size)
    expected, actual, reference, _ = export_and_run(fn, inputs)
    if not np.isfinite(expected).all() if expected.dtype.kind == "f" else False:
        note("non-finite expected values")
    compare_export(name, expected, actual, reference, None if name in EXACT else 2e-4)


def export_int_ops_match_eager(name, dtype, data):
    shape = data.draw(hnp.array_shapes(min_dims=2, max_dims=2, min_side=1, max_side=4))
    x = data.draw(hnp.arrays(dtype, shape, elements=st.integers(-20, 20)))
    y = data.draw(hnp.arrays(dtype, shape, elements=st.integers(-6, 6).filter(bool)))
    expected, actual, reference, _ = export_and_run(INT_EXPORT_OPS[name], [x, y])
    compare_export(name, expected, actual, reference, 2e-6 if name in ("true_div", "mean_float") else None)


def properties():
    for f in (integer_division_modes, float_division_modes, stable_sort_matches_numpy, unique_matches_numpy,
              searchsorted_matches_numpy, bincount_matches_numpy, quantile_matches_numpy, cumulative_ops_match_numpy,
              argmax_argmin_match_numpy, topk_kthvalue_consistent_with_sort, layout_does_not_change_results):
        yield f.__name__, f
    # One property per exported op, so each op gets its own examples and its own failure report.
    for name in sorted(EXPORT_OPS):
        yield f"export_float:{name}", settings(8, shrink=False)(given(st.just(name), st.data())(export_float_ops_match_eager))
    for name in sorted(INT_EXPORT_OPS):
        yield f"export_int:{name}", settings(8, shrink=False)(given(st.just(name), st.sampled_from([np.int32, np.int64]),
                                                       st.data())(export_int_ops_match_eager))
