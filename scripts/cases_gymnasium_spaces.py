"""Gymnasium space properties over randomly composed spaces (Hypothesis, shrinking specs).

Known upstream duplicates are excluded from generation so they do not mask new failures:
uint64 MultiDiscrete flatten (Gymnasium #1738), empty stacked Sequence (PR #1693) and\nint64 Box high at the dtype maximum (PR #1758).
"""
import copy
import pickle

from hypothesis import assume, given, note, strategies as st
import numpy as np
from gymnasium import spaces as s
from gymnasium.vector import utils as vu

from harness import settings

INTS = ["int8", "int16", "int32", "int64", "uint8", "uint16", "uint32"]
FLOATS = ["float16", "float32", "float64"]


def scalar_bounds(dtype):
    if dtype in FLOATS:
        b = st.sampled_from([-np.inf, -10.0, -1.5, 0.0, 1.0, 3.25, np.inf])
    else:
        info = np.iinfo(dtype)
        b = st.sampled_from(sorted({int(info.min), -5, 0, 1, 7, int(info.max)}))
        # high == int64 max is Gymnasium PR #1758 / documented limit #331: excluded.
        b = b.filter(lambda v: info.min <= v <= info.max and not (dtype == "int64" and v == info.max))
    return st.tuples(b, b).map(sorted).filter(lambda lh: lh[0] < lh[1] or lh[0] == lh[1] != np.inf)


shapes = st.lists(st.integers(1, 3), min_size=0, max_size=2).map(tuple)


@st.composite
def box(draw):
    dtype = draw(st.sampled_from(FLOATS + INTS))
    low, high = draw(scalar_bounds(dtype))
    return ("box", dtype, low, high, draw(shapes))


leaf = st.one_of(
    box(),
    st.tuples(st.just("discrete"), st.integers(1, 5), st.integers(-3, 3), st.sampled_from(INTS)),
    st.integers(1, 3).flatmap(lambda k: st.tuples(
        st.just("multidiscrete"), st.tuples(*[st.integers(1, 4)] * k).map(list),
        st.tuples(*[st.integers(-2, 2)] * k).map(list), st.sampled_from(INTS))),
    st.tuples(st.just("multibinary"), st.one_of(st.integers(1, 4), st.lists(st.integers(1, 3), min_size=1, max_size=2).map(tuple))),
    st.tuples(st.just("text"), st.integers(0, 2), st.integers(2, 5)),
)


def compound(children):
    return st.one_of(
        st.tuples(st.just("tuple"), st.lists(children, min_size=1, max_size=3)),
        st.tuples(st.just("dict"), st.lists(children, min_size=1, max_size=3)),
        st.tuples(st.just("sequence"), children, st.just(False)),
        st.tuples(st.just("oneof"), st.lists(children, min_size=1, max_size=3)),
    )


specs = st.recursive(leaf, compound, max_leaves=4)
graph_specs = st.tuples(st.just("graph"), st.one_of(box(), leaf.filter(lambda x: x[0] == "discrete")),
                        st.one_of(st.none(), box(), leaf.filter(lambda x: x[0] == "discrete")))


def build(spec):
    kind = spec[0]
    if kind == "box":
        _, dtype, low, high, shape = spec
        return s.Box(low, high, shape, dtype=dtype)
    if kind == "discrete":
        _, n, start, dtype = spec
        return s.Discrete(n, start=start, dtype=dtype)
    if kind == "multidiscrete":
        _, nvec, start, dtype = spec
        return s.MultiDiscrete(nvec, start=start, dtype=dtype)
    if kind == "multibinary":
        return s.MultiBinary(spec[1])
    if kind == "text":
        return s.Text(min_length=spec[1], max_length=spec[2])
    if kind == "tuple":
        return s.Tuple([build(c) for c in spec[1]])
    if kind == "dict":
        return s.Dict({f"k{i}": build(c) for i, c in enumerate(spec[1])})
    if kind == "sequence":
        return s.Sequence(build(spec[1]), stack=spec[2])
    if kind == "oneof":
        return s.OneOf([build(c) for c in spec[1]])
    if kind == "graph":
        return s.Graph(build(spec[1]), None if spec[2] is None else build(spec[2]))
    raise ValueError(kind)


def make(spec, seed=0):
    """Build a space; specs the constructor rejects are invalid inputs, not findings."""
    try:
        space = build(spec)
    except (ValueError, TypeError, AssertionError, OverflowError) as exc:
        note(f"constructor rejected: {exc!r}")
        assume(False)
    space.seed(seed)
    return space


def eq(a, b, path="x"):
    """Exact equality of two samples, structural; arrays compare values and dtypes."""
    if isinstance(b, s.GraphInstance):
        for f in ("nodes", "edges", "edge_links"):
            eq(getattr(a, f), getattr(b, f), f"{path}.{f}")
    elif isinstance(b, dict):
        assert isinstance(a, dict) and list(a) == list(b), f"{path}: keys {list(a)} != {list(b)}"
        for k in b:
            eq(a[k], b[k], f"{path}[{k!r}]")
    elif isinstance(b, (tuple, list)):
        assert isinstance(a, (tuple, list)) and len(a) == len(b), f"{path}: {a!r} != {b!r}"
        for i, (x, y) in enumerate(zip(a, b)):
            eq(x, y, f"{path}[{i}]")
    elif b is None or isinstance(b, str):
        assert a == b, f"{path}: {a!r} != {b!r}"
    else:
        a_, b_ = np.asarray(a), np.asarray(b)
        assert a_.shape == b_.shape and np.array_equal(a_, b_, equal_nan=a_.dtype.kind == "f"), \
            f"{path}: {a!r} != {b!r}"


def fixed(elements, k):
    """Fixed-length list (Hypothesis 6.135 trips an internal assertion on min_size == max_size)."""
    return st.tuples(*[elements] * int(k)).map(list)


ALL = st.one_of(specs, graph_specs)

# Failures already reported upstream, matched by exception type and message fragment.
KNOWN = [
    (TypeError, "tuple indices must be integers", "Text with float siblings, PR #1821"),
    (IndexError, "list index out of range", "OneOf over Tuple/Dict jsonable, issue #1750"),
]


def oneof_over_composite(spec):
    if spec[0] == "oneof" and any(c[0] in ("tuple", "dict") for c in spec[1]):
        return True
    children = spec[1] if spec[0] in ("tuple", "dict", "oneof") else [spec[1]] if spec[0] == "sequence" else []
    return any(oneof_over_composite(c) for c in children)


def known(fn):
    """Skip inputs that hit a known upstream duplicate so they do not mask new failures."""
    import functools

    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except tuple(k[0] for k in KNOWN) as exc:
            for kind, text, why in KNOWN:
                if isinstance(exc, kind) and text in str(exc):
                    note(f"known duplicate: {why}")
                    assume(False)
            raise
    return wrapped


@settings(300)
@given(ALL, st.integers(0, 2**16))
@known
def sample_is_member(spec, seed):
    space = make(spec, seed)
    x = space.sample()
    note(f"sample={x!r}")
    assert space.contains(x), f"{space} does not contain its own sample {x!r}"


@settings(300)
@given(ALL, st.integers(0, 2**16))
@known
def flatten_roundtrip(spec, seed):
    space = make(spec, seed)
    x = space.sample()
    note(f"space={space} sample={x!r}")
    try:
        flat = s.flatten(space, x)
    except ValueError as exc:
        # OneOf over a Sequence/Graph subspace: documented as not flattenable (harness error once).
        assume(not ("cannot be flattened" in str(exc) and not space.is_np_flattenable))
        raise
    note(f"flat={flat!r}")
    if space.is_np_flattenable:
        fs = s.flatten_space(space)
        assert fs.contains(flat), f"flatten_space {fs} does not contain flatten(x)={flat!r}"
        assert np.asarray(flat).shape == (s.flatdim(space),), f"flatdim {s.flatdim(space)} != {np.shape(flat)}"
    back = s.unflatten(space, flat)
    eq(back, x)
    assert space.contains(back)


@settings(300)
@given(ALL, st.integers(0, 2**16), st.integers(1, 3))
@known
def jsonable_roundtrip(spec, seed, n):
    assume(not oneof_over_composite(spec))  # issue #1750
    space = make(spec, seed)
    xs = [space.sample() for _ in range(n)]
    back = space.from_jsonable(space.to_jsonable(xs))
    assert len(back) == n
    for a, b in zip(back, xs):
        eq(a, b)
        assert space.contains(a)


@settings(200)
@given(ALL, st.integers(0, 2**16))
@known
def seeding_and_copy_determinism(spec, seed):
    a, b = make(spec, seed), make(spec, seed)
    eq(a.sample(), b.sample())
    c = copy.deepcopy(a)
    eq(a.sample(), c.sample())
    d = pickle.loads(pickle.dumps(a))
    assert d == a, f"pickle round trip changed the space: {d} != {a}"
    eq(a.sample(), d.sample())


@settings(200)
@given(ALL, st.integers(0, 2**16), st.integers(1, 3))
@known
def batch_concatenate_iterate(spec, seed, n):
    space = make(spec, seed)
    xs = [space.sample() for _ in range(n)]
    batched = vu.batch_space(space, n)
    out = vu.create_empty_array(space, n)
    out = vu.concatenate(space, xs, out)
    note(f"batched={batched} out={out!r}")
    assert batched.contains(out), f"batch_space {batched} does not contain the concatenated samples"
    back = list(vu.iterate(batched, out))
    assert len(back) == n
    for a, b in zip(back, xs):
        eq(a, b)
    batched.seed(seed)
    y = batched.sample()
    assert batched.contains(y)
    for item in vu.iterate(batched, y):
        assert space.contains(item), f"iterate(batch_space) item {item!r} not in {space}"


@settings(300)
@given(st.one_of(box(), leaf.filter(lambda x: x[0] in ("discrete", "multidiscrete"))), st.data())
def bounds_are_members(spec, data):
    """The documented closed bounds are members; values just outside are not."""
    space = make(spec)
    if spec[0] == "box":
        low, high = space.low, space.high
        for v in (low, high):
            if np.all(np.isfinite(v)):
                assert space.contains(v.astype(space.dtype)), f"{space} excludes its bound {v!r}"
        if space.dtype.kind == "f" and np.all(np.isfinite(high)) and space.shape:
            outside = np.nextafter(high, np.inf).astype(space.dtype)
            if np.all(outside > high):
                assert not space.contains(outside), f"{space} contains {outside!r} above high"
    elif spec[0] == "discrete":
        assert space.contains(space.dtype.type(space.start)) if hasattr(space, "dtype") else True
        assert space.contains(space.start + space.n - 1)
        assert not space.contains(space.start + space.n)
        assert not space.contains(space.start - 1)
    else:
        top = (space.start + space.nvec - 1).astype(space.dtype)
        assert space.contains(top), f"{space} excludes {top!r}"


@settings(300)
@given(leaf.filter(lambda x: x[0] in ("discrete", "multidiscrete", "multibinary")), st.data())
def masked_sample_respects_mask(spec, data):
    space = make(spec, data.draw(st.integers(0, 999)))
    if spec[0] == "discrete":
        mask = np.array(data.draw(fixed(st.booleans(), space.n)), np.int8)
        x = space.sample(mask=mask)
        if mask.any():
            assert mask[int(x) - space.start] == 1, f"sampled {x} outside mask {mask}"
        else:
            assert x == space.start, "empty mask must return start (documented)"
        assert space.contains(x)
    elif spec[0] == "multibinary":
        mask = np.array(data.draw(fixed(st.sampled_from([0, 1, 2]), np.prod(space.n))), np.int8).reshape(space.shape)
        x = space.sample(mask=mask)
        assert np.all(np.where(mask == 2, True, x == mask)), f"{x} vs mask {mask}"
        assert space.contains(x)
    else:
        masks = tuple(np.array(data.draw(fixed(st.booleans(), k)), np.int8)
                      for k in space.nvec.reshape(-1))
        x = space.sample(mask=masks)
        for xi, m, st_ in zip(x.reshape(-1), masks, space.start.reshape(-1)):
            if m.any():
                assert m[int(xi) - int(st_)] == 1, f"{x} outside masks {masks}"
            else:
                assert xi == st_
        assert space.contains(x)


@settings(200)
@given(st.tuples(st.just("sequence"), leaf.filter(lambda x: x[0] != "text"), st.just(True)),
       st.integers(1, 4), st.integers(0, 999))
def stacked_sequence_roundtrip(spec, length, seed):
    """Non-empty stacked sequences: sample, contains, flatten, batch (empty case is PR #1693)."""
    space = make(spec, seed)
    x = space.sample(mask=(length, None))
    assert space.contains(x), f"{space} does not contain {x!r}"
    eq(s.unflatten(space, s.flatten(space, x)), x)
    eq(space.from_jsonable(space.to_jsonable([x]))[0], x)


def properties():
    for f in (sample_is_member, flatten_roundtrip, jsonable_roundtrip, seeding_and_copy_determinism,
              batch_concatenate_iterate, bounds_are_members, masked_sample_respects_mask,
              stacked_sequence_roundtrip):
        yield f.__name__, f
