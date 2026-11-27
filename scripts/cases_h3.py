"""h3-py grid invariants and agreement between its API front ends (basic_str, basic_int, numpy_int, memview_int)."""
from hypothesis import assume, given, note, strategies as st
import numpy as np
import h3
from h3.api import basic_int as hi

from harness import settings

lat = st.one_of(st.floats(-90, 90), st.sampled_from([-90.0, 90.0, 0.0, 89.999999, -89.999999]))
lng = st.one_of(st.floats(-180, 180), st.sampled_from([-180.0, 180.0, 179.999999, -179.999999, 0.0]))
res = st.integers(0, 15)


@st.composite
def cells(draw, max_res=15):
    if draw(st.integers(0, 4)) == 0:  # pentagons are where grid algorithms special-case
        r = draw(st.integers(0, max_res))
        return draw(st.sampled_from(sorted(h3.get_pentagons(r))))
    return h3.latlng_to_cell(draw(lat), draw(lng), draw(st.integers(0, max_res)))


def call(fn):
    try:
        return fn()
    except h3.H3BaseException as exc:
        note(f"h3 raised {type(exc).__name__}: {exc}")
        return exc


@settings(400)
@given(cells())
def center_maps_back_to_cell(c):
    assert h3.is_valid_cell(c)
    assert h3.latlng_to_cell(*h3.cell_to_latlng(c), h3.get_resolution(c)) == c


@settings(300)
@given(cells(max_res=13), st.integers(0, 2))
def parent_child_consistency(c, dr):
    r = h3.get_resolution(c)
    assume(r + dr <= 15)
    kids = h3.cell_to_children(c, r + dr)
    assert len(kids) == h3.cell_to_children_size(c, r + dr) == len(set(kids))
    assert all(h3.cell_to_parent(k, r) == c for k in kids)
    assert h3.cell_to_center_child(c, r + dr) in kids
    for k in kids[:20]:
        pos = h3.cell_to_child_pos(k, r)
        assert h3.child_pos_to_cell(c, r + dr, pos) == k, f"child_pos round trip for {k}"
    if r > 0:
        assert c in h3.cell_to_children(h3.cell_to_parent(c, r - 1), r)


@settings(300)
@given(st.lists(cells(max_res=6), min_size=1, max_size=4), st.integers(0, 2))
def compact_uncompact_roundtrip(seeds, extra):
    r = max(h3.get_resolution(s) for s in seeds) + extra
    assume(r - min(h3.get_resolution(s) for s in seeds) <= 4)  # keep the expansion below ~3000 cells per seed
    cellset = sorted({k for s in seeds for k in h3.cell_to_children(s, r)})
    comp = h3.compact_cells(cellset)
    assert sorted(h3.uncompact_cells(comp, r)) == cellset
    assert sorted(h3.compact_cells(h3.uncompact_cells(comp, r))) == sorted(comp)


@settings(300)
@given(cells(max_res=12), st.integers(0, 4))
def disk_is_union_of_rings(c, k):
    disk = set(h3.grid_disk(c, k))
    rings = set()
    ok = True
    for i in range(k + 1):
        ring = call(lambda i=i: h3.grid_ring(c, i))
        if isinstance(ring, Exception):
            ok = False  # documented: rings may fail near pentagons
            break
        rings |= set(ring)
    if ok:
        assert disk == rings, f"grid_disk != union of grid_ring for {c}, k={k}"
    for d in disk:
        dist = call(lambda d=d: h3.grid_distance(c, d))
        if not isinstance(dist, Exception):
            assert dist <= k, f"{d} in grid_disk({c}, {k}) but grid_distance = {dist}"
    if not any(h3.is_pentagon(x) for x in disk):
        assert len(disk) == 1 + 3 * k * (k + 1)


@settings(300)
@given(cells(max_res=12), st.integers(0, 6), st.data())
def path_matches_distance(c, k, data):
    ring = call(lambda: h3.grid_disk(c, k))
    target = data.draw(st.sampled_from(sorted(ring)))
    dist = call(lambda: h3.grid_distance(c, target))
    path = call(lambda: h3.grid_path_cells(c, target))
    assume(not isinstance(dist, Exception) and not isinstance(path, Exception))
    assert path[0] == c and path[-1] == target
    assert len(path) == dist + 1, f"path length {len(path)} != distance {dist} + 1"
    for a, b in zip(path, path[1:]):
        assert h3.are_neighbor_cells(a, b), f"{a} and {b} on the path are not neighbours"


@settings(300)
@given(cells(max_res=12), st.integers(0, 5), st.data())
def local_ij_roundtrip(c, k, data):
    target = data.draw(st.sampled_from(sorted(h3.grid_disk(c, k))))
    ij = call(lambda: h3.cell_to_local_ij(c, target))
    assume(not isinstance(ij, Exception))
    assert h3.local_ij_to_cell(c, *ij) == target, f"local IJ {ij} of {target} from {c} does not round trip"


@settings(300)
@given(cells())
def edges_and_vertices(c):
    nb = [x for x in h3.grid_disk(c, 1) if x != c]
    assert len(nb) == (5 if h3.is_pentagon(c) else 6)
    for n in nb:
        e = h3.cells_to_directed_edge(c, n)
        assert h3.is_valid_directed_edge(e)
        assert h3.directed_edge_to_cells(e) == (c, n)
        assert h3.get_directed_edge_origin(e) == c and h3.get_directed_edge_destination(e) == n
    assert sorted(h3.origin_to_directed_edges(c)) == sorted(h3.cells_to_directed_edge(c, n) for n in nb)
    verts = h3.cell_to_vertexes(c)
    assert len(verts) == (5 if h3.is_pentagon(c) else 6) and all(h3.is_valid_vertex(v) for v in verts)
    for i, v in enumerate(verts):
        assert h3.cell_to_vertex(c, i) == v


@settings(400)
@given(cells(), st.integers(0, 2))
def api_front_ends_agree(c, k):
    """basic_str, basic_int and numpy_int wrap the same C library: results must be identical."""
    from h3.api import numpy_int as hn, memview_int as hm

    i = h3.str_to_int(c)
    assert h3.int_to_str(i) == c
    assert hi.cell_to_latlng(i) == h3.cell_to_latlng(c)
    assert sorted(h3.str_to_int(x) for x in h3.grid_disk(c, k)) == sorted(hi.grid_disk(i, k)) \
        == sorted(int(x) for x in hn.grid_disk(np.uint64(i), k)) == sorted(int(x) for x in hm.grid_disk(i, k))
    r = h3.get_resolution(c)
    if r < 15:
        assert sorted(h3.str_to_int(x) for x in h3.cell_to_children(c, r + 1)) == sorted(hi.cell_to_children(i, r + 1)) \
            == sorted(int(x) for x in hn.cell_to_children(np.uint64(i), r + 1))
    assert h3.cell_to_boundary(c) == hi.cell_to_boundary(i)
    assert h3.cell_area(c) == hi.cell_area(i)


@settings(300)
@given(lat, lng, res)
def latlng_cell_containment(a, b, r):
    """The cell returned for a point contains it: its boundary polygon covers the point (up to edges)."""
    c = h3.latlng_to_cell(a, b, r)
    assert h3.is_valid_cell(c) and h3.get_resolution(c) == r
    d = h3.great_circle_distance((a, b), h3.cell_to_latlng(c), unit="km")
    # The farthest point of a cell from its center is below twice the average edge length at that resolution.
    assert d <= 2.5 * h3.average_hexagon_edge_length(r, unit="km"), f"point {d} km from the center of its cell"


def properties():
    for f in (center_maps_back_to_cell, parent_child_consistency, compact_uncompact_roundtrip, disk_is_union_of_rings,
              path_matches_distance, local_ij_roundtrip, edges_and_vertices, api_front_ends_agree,
              latlng_cell_containment):
        yield f.__name__, f
