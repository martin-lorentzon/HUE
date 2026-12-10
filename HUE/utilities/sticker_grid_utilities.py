# Copyright (C) 2026 Clonephaze
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Sticker grid: flatten a face selection, align it to the view and extract grid lines.

The grid lives on the host mesh as two hidden attributes:

* ``.hue_grid_uv``   (CORNER, FLOAT2) — ``(u, v)`` in world units on the surface.
* ``.hue_grid_face`` (FACE, BOOLEAN)  — which faces belong to the grid area.

The grid is a UV map (FLOAT2) so modifiers carry it over like any UV: Bevel, for one, scrambles
other corner attributes on the faces it adds. It shows up in the UV Maps list, but never as the
active or render map. Older files stored it as ``FLOAT_VECTOR`` ``(u, v, 0)``; that is still read
(Recreate converts it).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
import time

import bmesh
import bpy
from mathutils import Vector
import numpy as np

GRID_UV_ATTR = ".hue_grid_uv"
GRID_UV_TYPE = "FLOAT2"  # older files: "FLOAT_VECTOR"
GRID_FACE_ATTR = ".hue_grid_face"
_TMP_UV_NAME = "HUE_GridSolveTmp"

UNWRAP_METHOD_ITEMS = [
    ("CONFORMAL", "Conformal", "Keeps cells square (LSCM). Fast and predictable"),
    ("ANGLE_BASED", "Angle Based", "Better on strongly curved areas, slightly slower"),
    ("MINIMUM_STRETCH", "Minimum Stretch", "Least distortion of cell sizes, slowest"),
]

DEFAULT_VIEW_RIGHT = (1.0, 0.0, 0.0)  # Front view
DEFAULT_VIEW_UP = (0.0, 0.0, 1.0)

_FAILED_UV_AREA = 1e-12


@dataclass
class GridSolveResult:
    face_count: int
    island_count: int
    flipped_faces: int
    failed_islands: int
    closed_loops: int
    solve_ms: float
    edge_aligned: bool = False  # True when an align edge was requested and found on the grid


# ——————————————————————————————————————————————————————————————————————
# MARK: MESH ARRAYS
# ——————————————————————————————————————————————————————————————————————


@dataclass
class _Topology:
    co: np.ndarray          # (V, 3) local positions
    loop_vert: np.ndarray   # (L,)
    loop_edge: np.ndarray   # (L,)
    loop_face: np.ndarray   # (L,)
    loop_next: np.ndarray   # (L,) next loop in the same face
    loop_start: np.ndarray  # (F,)
    loop_total: np.ndarray  # (F,)
    face_normal: np.ndarray  # (F, 3) local


def _topology_from_arrays(co, loop_vert, loop_edge, loop_start, loop_total, face_normal) -> _Topology:
    n_loops = len(loop_vert)
    loop_face = np.repeat(np.arange(len(loop_start), dtype=np.int64), loop_total)
    loop_next = np.arange(1, n_loops + 1, dtype=np.int64)
    if len(loop_start):
        last = loop_start + loop_total - 1
        loop_next[last] = loop_start
    return _Topology(co, loop_vert, loop_edge, loop_face, loop_next, loop_start, loop_total, face_normal)


def _read_mesh_topology(mesh: bpy.types.Mesh) -> _Topology:
    """Read topology arrays from an Object Mode mesh."""
    nv, nl, nf = len(mesh.vertices), len(mesh.loops), len(mesh.polygons)
    co = np.empty(nv * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", co)
    loop_vert = np.empty(nl, dtype=np.int64)
    mesh.loops.foreach_get("vertex_index", loop_vert)
    loop_edge = np.empty(nl, dtype=np.int64)
    mesh.loops.foreach_get("edge_index", loop_edge)
    loop_start = np.empty(nf, dtype=np.int64)
    mesh.polygons.foreach_get("loop_start", loop_start)
    loop_total = np.empty(nf, dtype=np.int64)
    mesh.polygons.foreach_get("loop_total", loop_total)
    normals = np.empty(nf * 3, dtype=np.float64)
    mesh.polygons.foreach_get("normal", normals)
    return _topology_from_arrays(
        co.reshape(-1, 3), loop_vert, loop_edge, loop_start, loop_total, normals.reshape(-1, 3)
    )


def read_grid_face_mask(mesh: bpy.types.Mesh) -> np.ndarray:
    """Return the stored grid-area face mask (all False when there is no grid)."""
    mask = np.zeros(len(mesh.polygons), dtype=bool)
    attr = mesh.attributes.get(GRID_FACE_ATTR)
    if attr is not None and len(mask):
        attr.data.foreach_get("value", mask)
    return mask


def read_grid_uv(mesh: bpy.types.Mesh) -> np.ndarray | None:
    """Return the stored ``(L, 2)`` grid coordinates, or None when there is no grid."""
    attr = mesh.attributes.get(GRID_UV_ATTR)
    if attr is None:
        return None
    width = 2 if attr.data_type == "FLOAT2" else 3
    flat = np.empty(len(mesh.loops) * width, dtype=np.float64)
    attr.data.foreach_get("vector", flat)
    return flat.reshape(-1, width)[:, :2]


def remove_grid_attributes(mesh: bpy.types.Mesh) -> None:
    for name in (GRID_UV_ATTR, GRID_FACE_ATTR):
        attr = mesh.attributes.get(name)
        if attr is not None:
            mesh.attributes.remove(attr)


# ——————————————————————————————————————————————————————————————————————
# MARK: ISLANDS & ALIGNMENT
# ——————————————————————————————————————————————————————————————————————


def _face_islands(topo: _Topology, face_mask: np.ndarray, seam: np.ndarray) -> np.ndarray:
    """Label grid faces by unwrap island: faces joined by a non-seam edge shared by exactly two grid faces.

    Returns an ``(F,)`` array of island labels (-1 for faces outside the grid).
    """
    n_faces = len(face_mask)
    grid_loops = np.nonzero(face_mask[topo.loop_face])[0]
    edges = topo.loop_edge[grid_loops]
    faces = topo.loop_face[grid_loops]
    order = np.argsort(edges, kind="stable")
    edges, faces = edges[order], faces[order]

    counts = np.bincount(edges, minlength=len(seam)) if len(edges) else np.zeros(len(seam), np.int64)
    same = edges[:-1] == edges[1:]
    pair_ok = same & (counts[edges[:-1]] == 2) & ~seam[edges[:-1]]
    a = faces[:-1][pair_ok]
    b = faces[1:][pair_ok]

    labels = np.arange(n_faces, dtype=np.int64)
    if len(a):
        while True:
            m = np.minimum(labels[a], labels[b])
            new = labels.copy()
            np.minimum.at(new, a, m)
            np.minimum.at(new, b, m)
            new = new[new]  # pointer jumping
            if np.array_equal(new, labels):
                break
            labels = new

    out = np.full(n_faces, -1, dtype=np.int64)
    _, compact = np.unique(labels[face_mask], return_inverse=True)
    out[face_mask] = compact
    return out


def _face_sums(values: np.ndarray, loop_face: np.ndarray, n_faces: int) -> np.ndarray:
    """Sum per-loop rows into per-face rows."""
    if values.ndim == 1:
        return np.bincount(loop_face, weights=values, minlength=n_faces)
    return np.stack(
        [np.bincount(loop_face, weights=values[:, c], minlength=n_faces) for c in range(values.shape[1])],
        axis=1,
    )


def _signed_uv_areas(uv: np.ndarray, topo: _Topology, n_faces: int) -> np.ndarray:
    x, y = uv[:, 0], uv[:, 1]
    nxt = topo.loop_next
    return 0.5 * _face_sums(x * y[nxt] - x[nxt] * y, topo.loop_face, n_faces)


def _align_grid_uv(
    topo: _Topology,
    face_mask: np.ndarray,
    island: np.ndarray,
    raw_uv: np.ndarray,
    matrix_world,
    view_right: Vector,
    view_up: Vector,
    seam: np.ndarray | None = None,
) -> tuple[np.ndarray, int, int, int]:
    """Rotate/scale each unwrapped island so +U = view right, +V = view up, in world units.

    Returns ``(uv (L, 2), flipped_faces, failed_islands, closed_loops)``; uv is centered on the
    area-weighted center of the selection.
    """
    n_faces = len(face_mask)
    mw = np.array(matrix_world, dtype=np.float64)
    pw = topo.co @ mw[:3, :3].T + mw[:3, 3]

    lv, lf, nxt = topo.loop_vert, topo.loop_face, topo.loop_next
    first = topo.loop_start[lf]
    p0 = pw[lv[first]]
    cross = np.cross(pw[lv] - p0, pw[lv[nxt]] - p0)
    face_cross = _face_sums(cross, lf, n_faces)
    area_world = 0.5 * np.linalg.norm(face_cross, axis=1)
    normal_world = face_cross / np.maximum(2.0 * area_world, 1e-30)[:, None]

    right = np.array(view_right, dtype=np.float64)
    up = np.array(view_up, dtype=np.float64)
    toward_viewer = np.cross(right, up)
    facing = np.clip(normal_world @ toward_viewer, 0.05, 1.0)
    face_weight = area_world * facing

    screen = np.stack([pw @ right, pw @ up], axis=1)  # per-vertex view-plane coordinates
    raw_area = _signed_uv_areas(raw_uv, topo, n_faces)

    uv = np.zeros((len(lv), 2), dtype=np.float64)
    failed = 0
    for isl in range(int(island.max()) + 1 if face_mask.any() else 0):
        isl_faces = island == isl
        loops = np.nonzero(isl_faces[lf])[0]
        s = screen[lv[loops]]
        w = face_weight[lf[loops]] / topo.loop_total[lf[loops]]
        w_sum = max(float(w.sum()), 1e-30)
        sc = (s * w[:, None]).sum(axis=0) / w_sum

        uv_area = float(np.abs(raw_area[isl_faces]).sum())
        if uv_area < _FAILED_UV_AREA:
            # Unwrap could not solve this island: fall back to a plain view projection.
            failed += 1
            uv[loops] = s
            continue

        q = raw_uv[loops]
        qc = (q * w[:, None]).sum(axis=0) / w_sum
        h = ((q - qc) * w[:, None]).T @ (s - sc)
        u_svd, _sig, vt = np.linalg.svd(h)
        rot = u_svd @ vt  # orthogonal Procrustes; reflections allowed so the grid matches the view
        scale = math.sqrt(float(area_world[isl_faces].sum()) / uv_area)
        uv[loops] = (q - qc) @ rot * scale + sc

    # Center on the area-weighted center of the whole selection.
    face_centroid = _face_sums(uv, lf, n_faces) / np.maximum(topo.loop_total, 1)[:, None]
    wa = area_world * face_mask
    if wa.sum() > 0:
        center = (face_centroid * wa[:, None]).sum(axis=0) / wa.sum()
        uv -= center

    # Flipped faces: minority orientation within each island.
    final_area = _signed_uv_areas(uv, topo, n_faces)
    flipped = 0
    for isl in range(int(island.max()) + 1 if face_mask.any() else 0):
        a = final_area[island == isl]
        a = a[np.abs(a) > 1e-14]
        if len(a):
            flipped += int(min((a > 0).sum(), (a < 0).sum()))

    closed = _count_closed_loops(topo, face_mask, island, raw_uv, np.abs(final_area), area_world, seam)
    return uv, flipped, failed, closed


def _count_closed_loops(
    topo: _Topology,
    face_mask: np.ndarray,
    island: np.ndarray,
    raw_uv: np.ndarray,
    uv_area: np.ndarray,
    area_world: np.ndarray,
    seam: np.ndarray | None,
) -> int:
    """Count islands that are closed loops (e.g. a ring around a cylinder) flattened into a distorted annulus.

    A closed loop without a seam is not a disk (Euler characteristic <= 0 after cutting at seams).
    Conformal unwrap flattens it into a ring without folds, so it is only flagged when cell
    areas also vary a lot. A flat washer or a patch with a hole stays unflagged.
    """
    if not face_mask.any():
        return 0
    lf = topo.loop_face
    grid_loops = np.nonzero(face_mask[lf])[0]
    loop_island = island[lf[grid_loops]]
    g_vert = topo.loop_vert[grid_loops]
    g_edge = topo.loop_edge[grid_loops]
    seam_edges = set(np.nonzero(seam)[0].tolist()) if seam is not None else set()

    closed = 0
    for isl in range(int(island.max()) + 1):
        in_isl = loop_island == isl
        f = int((island == isl).sum())
        edges = np.unique(g_edge[in_isl])
        if seam_edges and any(int(e) in seam_edges for e in edges):
            # Seams inside the island split vertices: count cut-vertices by unwrapped position.
            loops = grid_loops[in_isl]
            q = np.round(raw_uv[loops] * 1e5).astype(np.int64)
            keys = np.stack([topo.loop_vert[loops], q[:, 0], q[:, 1]], axis=1)
            _, cut = np.unique(keys, axis=0, return_inverse=True)
            cut = cut.ravel()
            to_cut = dict(zip(loops.tolist(), cut.tolist()))
            nxt = [to_cut[int(n)] for n in topo.loop_next[loops]]
            pairs = {(min(a, b), max(a, b)) for a, b in zip(cut.tolist(), nxt)}
            v, e = int(cut.max()) + 1, len(pairs)
        else:
            v, e = len(np.unique(g_vert[in_isl])), len(edges)
        if v - e + f > 0:
            continue  # disk-like
        faces = island == isl
        ratio = uv_area[faces] / np.maximum(area_world[faces], 1e-30)
        lo, hi = np.percentile(ratio, [10, 90])
        if lo <= 0 or hi / lo > 2.0:
            closed += 1
    return closed


# ——————————————————————————————————————————————————————————————————————
# MARK: SOLVE
# ——————————————————————————————————————————————————————————————————————


def _set_mesh_selection(mesh: bpy.types.Mesh, topo: _Topology, face_mask: np.ndarray) -> None:
    vsel = np.zeros(len(mesh.vertices), dtype=bool)
    vsel[topo.loop_vert[face_mask[topo.loop_face]]] = True
    ev = np.empty(len(mesh.edges) * 2, dtype=np.int64)
    mesh.edges.foreach_get("vertices", ev)
    ev = ev.reshape(-1, 2)
    mesh.vertices.foreach_set("select", vsel)
    mesh.edges.foreach_set("select", vsel[ev[:, 0]] & vsel[ev[:, 1]])
    mesh.polygons.foreach_set("select", face_mask)


def _get_selection(mesh: bpy.types.Mesh) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    out = []
    for coll in (mesh.vertices, mesh.edges, mesh.polygons):
        arr = np.zeros(len(coll), dtype=bool)
        coll.foreach_get("select", arr)
        out.append(arr)
    return tuple(out)


def _restore_selection(mesh: bpy.types.Mesh, sel) -> None:
    for coll, arr in zip((mesh.vertices, mesh.edges, mesh.polygons), sel):
        coll.foreach_set("select", arr)


def solve_sticker_grid(
    obj: bpy.types.Object,
    face_mask: Sequence[bool] | np.ndarray | None = None,
    *,
    view_right: Sequence[float] = DEFAULT_VIEW_RIGHT,
    view_up: Sequence[float] = DEFAULT_VIEW_UP,
    method: str = "CONFORMAL",
    rotation: float = 0.0,
    flip_u: bool = False,
    flip_v: bool = False,
    align_edge: Sequence[int] | None = None,
    edge_axis: str = "U",
) -> GridSolveResult:
    """Flatten *face_mask* faces of *obj*, align the grid to the view and store it on the mesh.

    *face_mask* defaults to the stored grid area. The view vectors are in world space.
    *align_edge* (a pair of vertex indices on the grid area) turns the grid so that edge runs
    along *edge_axis* (``"U"`` or ``"V"``); the view still decides which way is positive.
    *rotation* and the flips are applied after that.
    Restores the object's mode, the active object, object/mesh selection and the active UV map.
    """
    if obj.type != "MESH":
        raise TypeError("Sticker grids need a mesh object.")
    t_start = time.perf_counter()

    ctx = bpy.context
    view_layer = ctx.view_layer
    prev_active = view_layer.objects.active
    prev_mode = ctx.mode
    prev_selected = [o for o in view_layer.objects if o.select_get()]

    if prev_mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")

    mesh = obj.data
    if face_mask is None:
        mask = read_grid_face_mask(mesh)
    else:
        mask = np.asarray(face_mask, dtype=bool).copy()
        if len(mask) != len(mesh.polygons):
            raise ValueError("face_mask length does not match the mesh's face count.")
    hidden = np.zeros(len(mesh.polygons), dtype=bool)
    mesh.polygons.foreach_get("hide", hidden)
    mask &= ~hidden

    try:
        if not mask.any():
            raise ValueError("No faces to build a grid on. Select faces in Edit Mode first.")

        # Only *obj* may be in Edit Mode during the unwrap, or other objects' UVs get unwrapped too.
        for o in prev_selected:
            o.select_set(False)
        obj.select_set(True)
        view_layer.objects.active = obj

        topo = _read_mesh_topology(mesh)
        saved_sel = _get_selection(mesh)
        prev_uv_index = mesh.uv_layers.active_index
        _set_mesh_selection(mesh, topo, mask)
        tmp = mesh.uv_layers.new(name=_TMP_UV_NAME, do_init=False)
        mesh.uv_layers.active = tmp

        try:
            bpy.ops.object.mode_set(mode="EDIT")
            bpy.ops.uv.unwrap(method=method, margin=0.0)
            bpy.ops.object.mode_set(mode="OBJECT")
            raw = np.empty(len(mesh.loops) * 2, dtype=np.float64)
            mesh.uv_layers[_TMP_UV_NAME].data.foreach_get("uv", raw)
            raw_uv = raw.reshape(-1, 2)
        finally:
            if obj.mode == "EDIT":
                bpy.ops.object.mode_set(mode="OBJECT")
            tmp_layer = mesh.uv_layers.get(_TMP_UV_NAME)
            if tmp_layer is not None:
                mesh.uv_layers.remove(tmp_layer)
            if 0 <= prev_uv_index < len(mesh.uv_layers):
                mesh.uv_layers.active_index = prev_uv_index
            _restore_selection(mesh, saved_sel)

        seam = np.zeros(len(mesh.edges), dtype=bool)
        mesh.edges.foreach_get("use_seam", seam)
        island = _face_islands(topo, mask, seam)
        uv, flipped, failed, closed = _align_grid_uv(
            topo, mask, island, raw_uv, obj.matrix_world, Vector(view_right), Vector(view_up), seam
        )

        edge_aligned = False
        if align_edge is not None:
            edge_angle = _edge_alignment_angle(topo, mask, uv, align_edge, edge_axis)
            if edge_angle is not None:
                uv = _rotate(uv, edge_angle)
                edge_aligned = True

        if flip_u:
            uv[:, 0] *= -1.0
        if flip_v:
            uv[:, 1] *= -1.0
        if rotation:
            uv = _rotate(uv, rotation)

        uv[~mask[topo.loop_face]] = 0.0
        _write_grid(mesh, uv, mask)
        n_islands = int(island.max()) + 1
    finally:
        _restore_mode_and_selection(prev_mode, prev_active, prev_selected, obj)

    return GridSolveResult(
        face_count=int(mask.sum()),
        island_count=n_islands,
        flipped_faces=flipped,
        failed_islands=failed,
        closed_loops=closed,
        solve_ms=(time.perf_counter() - t_start) * 1000.0,
        edge_aligned=edge_aligned,
    )


def _rotate(uv: np.ndarray, angle: float) -> np.ndarray:
    """Rotate grid coordinates counter-clockwise by *angle* around the origin."""
    c, s = math.cos(angle), math.sin(angle)
    return uv @ np.array([[c, s], [-s, c]])


def _edge_alignment_angle(
    topo: _Topology, mask: np.ndarray, uv: np.ndarray, edge_verts: Sequence[int], axis: str
) -> float | None:
    """Rotation that lays the grid edge *edge_verts* along +U (or +V). None if the edge isn't on the grid.

    Of the edge's two directions, the one already closer to the target axis is used, so the grid
    turns by at most 90° and keeps following the view.
    """
    a, b = (int(v) for v in edge_verts)
    grid_loops = np.nonzero(mask[topo.loop_face])[0]
    lv = topo.loop_vert[grid_loops]
    lv_next = topo.loop_vert[topo.loop_next[grid_loops]]
    hit = np.nonzero(((lv == a) & (lv_next == b)) | ((lv == b) & (lv_next == a)))[0]
    if len(hit) == 0:
        return None
    loop = grid_loops[hit[0]]
    d = uv[topo.loop_next[loop]] - uv[loop]
    if lv[hit[0]] == b:
        d = -d
    if float(np.hypot(*d)) < 1e-12:
        return None
    target = np.array([1.0, 0.0]) if axis == "U" else np.array([0.0, 1.0])
    if float(d @ target) < 0.0:
        d = -d
    return math.atan2(target[1], target[0]) - math.atan2(d[1], d[0])


def _write_grid(mesh: bpy.types.Mesh, uv: np.ndarray, mask: np.ndarray) -> None:
    remove_grid_attributes(mesh)
    # A new UV map can become the active / render one (always on a mesh without UVs): keep the user's.
    uvs = mesh.uv_layers
    active = uvs.active.name if uvs.active else None
    render = next((u.name for u in uvs if u.active_render), None)
    uv_attr = mesh.attributes.new(GRID_UV_ATTR, GRID_UV_TYPE, "CORNER")
    uv_attr.data.foreach_set("vector", np.asarray(uv, dtype=np.float32).ravel())
    if active is not None:
        uvs.active = uvs[active]
    if render is not None:
        uvs[render].active_render = True
    face_attr = mesh.attributes.new(GRID_FACE_ATTR, "BOOLEAN", "FACE")
    face_attr.data.foreach_set("value", mask)
    mesh.update()


_MODE_TO_SET = {
    "EDIT_MESH": "EDIT",
    "SCULPT": "SCULPT",
    "PAINT_VERTEX": "VERTEX_PAINT",
    "PAINT_WEIGHT": "WEIGHT_PAINT",
    "PAINT_TEXTURE": "TEXTURE_PAINT",
}


def _restore_mode_and_selection(prev_mode, prev_active, prev_selected, obj) -> None:
    view_layer = bpy.context.view_layer
    for o in view_layer.objects:
        o.select_set(o in prev_selected)
    view_layer.objects.active = prev_active if prev_active is not None else obj
    target = _MODE_TO_SET.get(prev_mode)
    if target is not None and view_layer.objects.active is not None:
        bpy.ops.object.mode_set(mode=target)


# ——————————————————————————————————————————————————————————————————————
# MARK: GRID LINES (OVERLAY GEOMETRY)
# ——————————————————————————————————————————————————————————————————————


@dataclass
class GridLines:
    """Line-segment vertex arrays (pairs, local space) for the overlay."""

    minor: np.ndarray
    axis_u: np.ndarray  # the v = 0 line (runs along U)
    axis_v: np.ndarray  # the u = 0 line (runs along V)
    boundary: np.ndarray
    step: int  # every n-th cell line is shown


@dataclass
class GridSurface:
    """Everything needed to extract grid lines, from Object or Edit Mode data."""

    topo: _Topology
    uv: np.ndarray        # (L, 2)
    face_mask: np.ndarray  # (F,)


def read_grid_surface(obj: bpy.types.Object) -> GridSurface | None:
    """Read grid data from *obj* (uses the edit-mesh in Edit Mode). None when there is no grid."""
    mesh = obj.data
    if obj.mode == "EDIT":
        return _read_grid_surface_bmesh(mesh)
    uv = read_grid_uv(mesh)
    if uv is None:
        return None
    return GridSurface(_read_mesh_topology(mesh), uv, read_grid_face_mask(mesh))


def _read_grid_surface_bmesh(mesh: bpy.types.Mesh) -> GridSurface | None:
    bm = bmesh.from_edit_mesh(mesh)
    uv_layer = bm.loops.layers.uv.get(GRID_UV_ATTR)
    legacy = uv_layer is None
    if legacy:
        uv_layer = bm.loops.layers.float_vector.get(GRID_UV_ATTR)
    if uv_layer is None:
        return None
    face_layer = bm.faces.layers.bool.get(GRID_FACE_ATTR) if hasattr(bm.faces.layers, "bool") else None
    bm.verts.index_update()
    bm.edges.index_update()

    co = np.array([v.co for v in bm.verts], dtype=np.float64).reshape(-1, 3)
    loop_vert, loop_edge, uv, loop_total, normals, mask = [], [], [], [], [], []
    for f in bm.faces:
        loop_total.append(len(f.loops))
        normals.append(f.normal)
        mask.append(bool(f[face_layer]) if face_layer is not None else True)
        for loop in f.loops:
            loop_vert.append(loop.vert.index)
            loop_edge.append(loop.edge.index)
            val = loop[uv_layer] if legacy else loop[uv_layer].uv
            uv.append((val[0], val[1]))

    loop_total_arr = np.asarray(loop_total, dtype=np.int64)
    loop_start = np.concatenate([[0], np.cumsum(loop_total_arr)[:-1]]).astype(np.int64) if loop_total else np.zeros(0, np.int64)
    topo = _topology_from_arrays(
        co,
        np.asarray(loop_vert, dtype=np.int64),
        np.asarray(loop_edge, dtype=np.int64),
        loop_start,
        loop_total_arr,
        np.asarray(normals, dtype=np.float64).reshape(-1, 3),
    )
    return GridSurface(topo, np.asarray(uv, dtype=np.float64).reshape(-1, 2), np.asarray(mask, dtype=bool))


def build_grid_lines(surface: GridSurface, cell_size: float, *, max_lines: int = 300) -> GridLines:
    """Extract iso-lines ``u = k * cell`` / ``v = k * cell`` across the grid area (fan triangulation)."""
    topo, uv, mask = surface.topo, surface.uv, surface.face_mask
    empty = np.zeros((0, 3), dtype=np.float32)
    grid_faces = np.nonzero(mask)[0]
    if len(grid_faces) == 0 or cell_size <= 0:
        return GridLines(empty, empty, empty, empty, 1)

    # Lift lines slightly off the surface to avoid z-fighting.
    grid_loops = np.nonzero(mask[topo.loop_face])[0]
    pts = topo.co[topo.loop_vert[grid_loops]]
    diag = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0))) if len(pts) else 1.0
    lift = max(1e-5, 0.002 * diag)

    # Fan triangles: (start, start + k, start + k + 1)
    totals = topo.loop_total[grid_faces]
    n_tri = np.maximum(totals - 2, 0)
    tri_face = np.repeat(grid_faces, n_tri)
    k = np.arange(int(n_tri.sum())) - np.repeat(np.cumsum(n_tri) - n_tri, n_tri) + 1
    start = topo.loop_start[tri_face]
    tri = np.stack([start, start + k, start + k + 1], axis=1)

    lifted = topo.co[topo.loop_vert] + topo.face_normal[topo.loop_face] * lift  # per-loop positions
    tri_pos = lifted[tri]  # (T, 3, 3)
    tri_uv = uv[tri]       # (T, 3, 2)

    span = uv[grid_loops].max(axis=0) - uv[grid_loops].min(axis=0)
    step = max(1, int(math.ceil(float(span.max()) / cell_size / max_lines)))
    cell = cell_size * step

    minor, axis_lines = [], []
    for axis in (0, 1):
        segs, is_axis, _tris = contour_segments(tri_pos, tri_uv[:, :, axis], cell)
        minor.append(segs[~is_axis])
        axis_lines.append(segs[is_axis])

    boundary = _boundary_segments(topo, mask, lifted)
    flat = lambda s: s.reshape(-1, 3).astype(np.float32)  # noqa: E731
    return GridLines(
        minor=flat(np.concatenate(minor)),
        axis_u=flat(axis_lines[1]),  # v = 0
        axis_v=flat(axis_lines[0]),  # u = 0
        boundary=flat(boundary),
        step=step,
    )


_TRI_EDGES = ((0, 1), (1, 2), (2, 0))


def contour_segments(tri_pos: np.ndarray, f: np.ndarray, cell: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Segments where scalar *f* (T, 3) crosses multiples of *cell*.

    Returns ``((N, 2, 3) end points interpolated from tri_pos, is_zero_level, triangle index)``."""
    k_lo = np.floor(f.min(axis=1) / cell).astype(np.int64) + 1
    k_hi = np.floor(f.max(axis=1) / cell).astype(np.int64)
    count = np.maximum(k_hi - k_lo + 1, 0)
    total = int(count.sum())
    if total == 0:
        return np.zeros((0, 2, 3)), np.zeros(0, dtype=bool), np.zeros(0, dtype=np.int64)

    t_idx = np.repeat(np.arange(len(f)), count)
    k = k_lo[t_idx] + (np.arange(total) - np.repeat(np.cumsum(count) - count, count))
    level = k * cell
    fv = f[t_idx]
    pv = tri_pos[t_idx]
    below = fv < level[:, None]

    crossed = np.empty((total, 3), dtype=bool)
    points = np.empty((total, 3, 3))
    for e, (i, j) in enumerate(_TRI_EDGES):
        crossed[:, e] = below[:, i] != below[:, j]
        denom = fv[:, j] - fv[:, i]
        t = np.where(np.abs(denom) > 1e-30, (level - fv[:, i]) / np.where(denom == 0, 1, denom), 0.0)
        points[:, e] = pv[:, i] + t[:, None] * (pv[:, j] - pv[:, i])

    pick = np.argsort(~crossed, axis=1, kind="stable")[:, :2]
    rows = np.arange(total)[:, None]
    segs = points[rows, pick]  # (N, 2, 3)
    valid = crossed.sum(axis=1) == 2
    return segs[valid], (k == 0)[valid], t_idx[valid]


def _boundary_segments(topo: _Topology, mask: np.ndarray, lifted: np.ndarray) -> np.ndarray:
    grid_loops = np.nonzero(mask[topo.loop_face])[0]
    if len(grid_loops) == 0:
        return np.zeros((0, 2, 3))
    counts = np.bincount(topo.loop_edge[grid_loops])
    border = grid_loops[counts[topo.loop_edge[grid_loops]] == 1]
    return np.stack([lifted[border], lifted[topo.loop_next[border]]], axis=1)
