# Copyright (C) 2026 Clonephaze
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Sticker objects and the grid <-> surface mapping used by the pen tool.

Sticker shapes are plain mesh geometry on a separate object parented to the host: points are
vertices, lines are edges, closed loops are faces. Vertices are host-local 3D positions on the
surface; the modifiers from :mod:`sticker_nodes` keep them (and the filled shapes) on it.
"""

from __future__ import annotations

import math
from functools import cached_property

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import barycentric_transform

from . import sticker_nodes
from .sticker_grid_utilities import GridLines, contour_segments, read_grid_surface

STICKER_SUFFIX = ".Stickers"
_ON_TRIANGLE_EPS = 1e-6


# ——————————————————————————————————————————————————————————————————————
# MARK: GRID MAPPING
# ——————————————————————————————————————————————————————————————————————


class GridMapper:
    """Maps between the host's local surface and grid ``(u, v)`` coordinates.

    Built from the host's grid attributes. Outside Edit Mode it reads the evaluated host, like the
    sticker modifiers do: that is the surface and the shading (e.g. a Bevel modifier's hardened
    normals) the user sees. Everything that is drawn on the grid (grid lines, pen points, lines,
    fills) goes through :meth:`surface_points`, so it all lines up.
    """

    def __init__(self, host: bpy.types.Object, depsgraph: bpy.types.Depsgraph | None = None):
        surface = None
        if host.mode != "EDIT":
            evaluated = host.evaluated_get(depsgraph or bpy.context.evaluated_depsgraph_get())
            surface = read_grid_surface(evaluated)
            if surface is not None and surface.face_mask.any():
                host = evaluated
            else:
                surface = None
        if surface is None:
            surface = read_grid_surface(host)  # Edit Mode, or modifiers that drop the grid
        if surface is None or not surface.face_mask.any():
            raise ValueError("The object has no sticker grid.")
        topo = surface.topo

        tri_loops = _triangulate(host, topo)
        tri_face = topo.loop_face[tri_loops[:, 0]]

        self.co = topo.co
        self.tri_verts = topo.loop_vert[tri_loops]
        self.tri_is_grid = surface.face_mask[tri_face]

        grid_tris = tri_loops[self.tri_is_grid]
        self.grid_tri_uv = surface.uv[grid_tris]                 # (G, 3, 2)
        self.grid_tri_verts = topo.loop_vert[grid_tris]          # (G, 3)
        self.grid_tri_co = self.co[self.grid_tri_verts]          # (G, 3, 3)
        self.grid_tri_n = _corner_normals(host, topo)[grid_tris]  # (G, 3, 3)
        self._grid_tri_index = np.flatnonzero(self.tri_is_grid)  # grid tri -> all-tri index
        self._tri_to_grid = {int(t): i for i, t in enumerate(self._grid_tri_index)}
        self.matrix_world = host.matrix_world.copy()

        lo, hi = surface.uv[surface.face_mask[topo.loop_face]].min(0), surface.uv[surface.face_mask[topo.loop_face]].max(0)
        self.uv_bounds = (tuple(lo), tuple(hi))
        # find_nearest runs in single precision: points on a shared edge of thin triangles can come
        # back a few µm off, which an absolute 1e-6 read as cracks in the grid. Scale with the grid.
        self._on_triangle_eps = max(_ON_TRIANGLE_EPS, 1e-5 * float(np.max(hi - lo)))

    # Search trees are built on first use: drawing grid lines needs none of them.
    @cached_property
    def surface_bvh(self) -> BVHTree:
        """Every host face, so non-grid faces still block the view."""
        return BVHTree.FromPolygons(self.co.tolist(), self.tri_verts.tolist(), all_triangles=True)

    @cached_property
    def uv_bvh(self) -> BVHTree:
        """The grid triangles in ``(u, v, 0)`` space."""
        uv3 = np.concatenate([self.grid_tri_uv, np.zeros((*self.grid_tri_uv.shape[:2], 1))], axis=2)
        return BVHTree.FromPolygons(
            uv3.reshape(-1, 3).tolist(), np.arange(len(uv3) * 3).reshape(-1, 3).tolist(), all_triangles=True
        )

    @cached_property
    def grid_bvh(self) -> BVHTree:
        """The grid triangles in local space."""
        return BVHTree.FromPolygons(
            self.grid_tri_co.reshape(-1, 3).tolist(),
            np.arange(len(self.grid_tri_co) * 3).reshape(-1, 3).tolist(),
            all_triangles=True,
        )

    def ray_cast(self, origin: Vector, direction: Vector) -> tuple[float, float] | None:
        """Grid ``(u, v)`` where a local-space ray first hits the host; None off the grid area."""
        loc, _normal, index, _dist = self.surface_bvh.ray_cast(origin, direction)
        if loc is None:
            return None
        g = self._tri_to_grid.get(index)
        if g is None:
            return None
        a, b, c = (Vector(p) for p in self.grid_tri_co[g])
        ua, ub, uc = (Vector((*p, 0.0)) for p in self.grid_tri_uv[g])
        uv = barycentric_transform(loc, a, b, c, ua, ub, uc)
        return uv.x, uv.y

    def nearest(self, point: Vector) -> tuple[tuple[float, float], Vector, Vector] | None:
        """``((u, v), position, normal)`` of the grid-area point nearest to local *point*.

        Position and normal are on the smoothed surface (see :meth:`surface_points`)."""
        loc, _n, index, _dist = self.grid_bvh.find_nearest(point)
        if loc is None:
            return None
        a, b, c = (Vector(q) for q in self.grid_tri_co[index])
        ua, ub, uc = (Vector((*q, 0.0)) for q in self.grid_tri_uv[index])
        uv = barycentric_transform(loc, a, b, c, ua, ub, uc)
        weights = barycentric_transform(loc, a, b, c, *_UNIT_TRIANGLE)
        pos, normal = self.surface_points([index], [weights])
        return (uv.x, uv.y), Vector(pos[0]), Vector(normal[0])

    def nearest_uvs(self, points) -> tuple[np.ndarray, np.ndarray]:
        """Grid ``(u, v)`` of the grid-area points nearest to local *points* ``(N, 3)``, all at
        once: ``(N, 2)`` uvs and an ``(N,)`` mask of the ones found."""
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        locs = np.zeros((len(points), 3))
        tris = np.zeros(len(points), dtype=np.int64)
        ok = np.zeros(len(points), dtype=bool)
        find = self.grid_bvh.find_nearest
        for k, p in enumerate(points.tolist()):
            loc, _n, index, _dist = find(p)
            if loc is not None:
                locs[k], tris[k], ok[k] = loc, index, True
        weights, valid = _barycentric(self.grid_tri_co[tris], locs)
        ok &= valid
        return np.einsum("ni,nij->nj", weights, self.grid_tri_uv[tris]), ok

    def world_lift(self, normal: Vector, distance: float) -> Vector:
        """Local vector along *normal* that is *distance* long in world space."""
        length = (self.matrix_world.to_3x3() @ normal).length
        return normal * (distance / max(length, 1e-12))

    def world_lifts(self, normals: np.ndarray, distance: float) -> np.ndarray:
        """:meth:`world_lift` for ``(N, 3)`` normals."""
        world = normals @ np.array(self.matrix_world.to_3x3()).T
        return normals * (distance / np.maximum(np.linalg.norm(world, axis=1), 1e-12))[:, None]

    def to_surface(self, u: float, v: float, *, smooth: bool = True) -> tuple[Vector, Vector] | None:
        """Local ``(position, normal)`` on the host for grid ``(u, v)``; None outside the grid area.

        *smooth*: on the surface the host's shading shows (as the Shape modifier lays stickers),
        else on its flat faces with the face normal."""
        pos, normal, ok = self.to_surface_many([(u, v)], smooth=smooth)
        if not ok[0]:
            return None
        return Vector(pos[0]), Vector(normal[0])

    def to_surface_many(self, uvs, *, smooth: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """:meth:`to_surface` for ``(N, 2)`` grid *uvs*, all at once: ``(N, 3)`` positions and
        normals, and an ``(N,)`` mask of the ones inside the grid area (the rest are garbage)."""
        uvs = np.asarray(uvs, dtype=np.float64).reshape(-1, 2)
        tris = np.zeros(len(uvs), dtype=np.int64)
        ok = np.zeros(len(uvs), dtype=bool)
        find, eps = self.uv_bvh.find_nearest, self._on_triangle_eps
        for k, (u, v) in enumerate(uvs.tolist()):
            loc, _n, index, dist = find((u, v, 0.0))
            if loc is not None and dist <= eps:
                tris[k], ok[k] = index, True
        # Barycentric weights in grid space (the BVH only says which triangle).
        weights, valid = _barycentric(self.grid_tri_uv[tris], uvs)
        ok &= valid
        pos, normal = self.surface_points(tris, weights, smooth=smooth)
        return pos, normal, ok

    def surface_points(self, tris, weights, *, smooth: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """``(N, 3)`` local positions and normals for barycentric *weights* ``(N, 3)`` in grid
        triangles *tris* ``(N,)``: on the smooth surface (Phong), or the flat faces."""
        tris = np.asarray(tris, dtype=np.int64)
        weights = np.asarray(weights, dtype=np.float64).reshape(-1, 3)
        corners = self.grid_tri_co[tris]
        flat = np.einsum("ni,nij->nj", weights, corners)
        if smooth:
            return smooth_surface_points(flat, weights, corners, self.grid_tri_n[tris])
        return flat, _tri_normals(corners)


_UNIT_TRIANGLE = (Vector((1.0, 0.0, 0.0)), Vector((0.0, 1.0, 0.0)), Vector((0.0, 0.0, 1.0)))


def _barycentric(corners: np.ndarray, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(N, 3)`` barycentric weights of *points* ``(N, D)`` in triangles *corners* ``(N, 3, D)``
    (2D or 3D; a 3D point is projected onto its triangle's plane), and an ``(N,)`` mask of the
    non-degenerate triangles."""
    e0, e1, e2 = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0], points - corners[:, 0]
    d00, d01, d11 = (e0 * e0).sum(1), (e0 * e1).sum(1), (e1 * e1).sum(1)
    d20, d21 = (e2 * e0).sum(1), (e2 * e1).sum(1)
    den = d00 * d11 - d01 * d01
    ok = np.abs(den) > 1e-30
    den = np.where(ok, den, 1.0)
    wb, wc = (d11 * d20 - d01 * d21) / den, (d00 * d21 - d01 * d20) / den
    return np.stack([1.0 - wb - wc, wb, wc], axis=1), ok


def smooth_surface_points(flat, weights, corners, normals) -> tuple[np.ndarray, np.ndarray]:
    """``(position, normal)`` arrays of Phong tessellation (Boubekeur & Alexa 2008).

    Per point: *flat* ``(N, 3)`` on a triangle with barycentric *weights* ``(N, 3)``, *corners*
    ``(N, 3, 3)`` its positions and *normals* ``(N, 3, 3)`` its corner normals. The smooth normal
    is the interpolated corner normal; the point moves along it by the Phong height, never below
    the flat face (so concave areas don't sink a sticker into the host). Flat-shaded faces and
    sharp edges have corner normals equal to the face normal, so they get no height and stay
    crisp. The Geometry Nodes trees compute the same (``sticker_nodes._smooth_surface``).
    """
    flat = np.asarray(flat, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    corners = np.asarray(corners, dtype=np.float64)
    normals = np.asarray(normals, dtype=np.float64)
    smooth = np.einsum("ni,nij->nj", weights, normals)
    along = np.einsum("nij,nij->ni", flat[:, None, :] - corners, normals)  # (p − vᵢ)·nᵢ
    displacement = -np.einsum("ni,nij->nj", weights * along, normals)
    length = np.linalg.norm(smooth, axis=1)
    degenerate = length == 0.0
    smooth = np.where(degenerate[:, None], _tri_normals(corners), smooth / np.where(degenerate, 1.0, length)[:, None])
    height = np.maximum(0.0, sticker_nodes.SMOOTH_SHAPE * np.einsum("nj,nj->n", displacement, smooth))
    height[degenerate] = 0.0
    return flat + smooth * height[:, None], smooth


def smooth_surface_point(flat: Vector, weights, corners, normals) -> tuple[Vector, Vector]:
    """:func:`smooth_surface_points` for one point, with ``mathutils`` vectors."""
    pos, normal = smooth_surface_points([flat], [weights], [corners], [normals])
    return Vector(pos[0]), Vector(normal[0])


def _tri_normals(corners: np.ndarray) -> np.ndarray:
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    length = np.linalg.norm(normal, axis=1)
    return normal / np.where(length > 0.0, length, 1.0)[:, None]


# ——————————————————————————————————————————————————————————————————————
# MARK: OVERLAY
# ——————————————————————————————————————————————————————————————————————

# Grid lines, pen points, lines and fills are all drawn this many sticker offsets above the
# surface: one height, so nothing shifts against the grid when the view is tilted, and above the
# sticker shapes themselves (one offset up), so the overlay isn't hidden by them.
OVERLAY_LIFT_FACTOR = 2.0


def overlay_lift(offset: float) -> float:
    return OVERLAY_LIFT_FACTOR * offset


def sticker_offset(sticker: bpy.types.Object | None) -> float:
    """World-space offset of a sticker object's shapes (the default without one)."""
    mod = sticker.modifiers.get(sticker_nodes.CAGE_MODIFIER_NAME) if sticker is not None else None
    if mod is not None and mod.node_group is not None:
        try:
            return float(sticker_nodes.get_modifier_input(mod, "Offset"))
        except (KeyError, AttributeError):
            pass
    return sticker_nodes.DEFAULT_OFFSET


def grid_overlay_lines(mapper: GridMapper, cell_size: float, lift: float, *, max_lines: int = 300) -> GridLines:
    """Grid lines on the same surface and at the same height (*lift*, world units) as the pen.

    Iso-lines ``u = k * cell`` / ``v = k * cell`` and the grid area's border, sampled densely
    enough to follow the smooth surface."""
    tri_uv = mapper.grid_tri_uv
    empty = np.zeros((0, 3), dtype=np.float32)
    if len(tri_uv) == 0 or cell_size <= 0:
        return GridLines(empty, empty, empty, empty, 1)

    lo, hi = np.array(mapper.uv_bounds[0]), np.array(mapper.uv_bounds[1])
    step = max(1, int(math.ceil(float((hi - lo).max()) / cell_size / max_lines)))
    cell = cell_size * step
    sample = cell_size * SAMPLES_PER_CELL

    # Contour in barycentric space: segment end points come out as weights in their triangle.
    unit = np.broadcast_to(np.eye(3), (len(tri_uv), 3, 3))
    minor, axis_lines = [], []
    for axis in (0, 1):
        segs, is_axis, tris = contour_segments(unit, tri_uv[:, :, axis], cell)
        pairs, owner = _segments_on_surface(mapper, tris, segs, sample, lift)
        minor.append(pairs[~is_axis[owner]])
        axis_lines.append(pairs[is_axis[owner]])

    # Border: triangle edges that no other grid triangle shares.
    verts = mapper.grid_tri_verts
    edges = np.stack([verts[:, [0, 1]], verts[:, [1, 2]], verts[:, [2, 0]]], axis=1)  # (G, 3, 2)
    keys = np.sort(edges, axis=2).reshape(-1, 2)
    _uniq, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    border = np.flatnonzero(counts[inverse.ravel()] == 1)
    tris, which = border // 3, border % 3
    eye = np.eye(3)
    ends = np.stack([eye[which], eye[(which + 1) % 3]], axis=1)  # (B, 2, 3) weights
    boundary, _owner = _segments_on_surface(mapper, tris, ends, sample, lift)

    flat32 = lambda a: a.reshape(-1, 3).astype(np.float32)  # noqa: E731
    return GridLines(
        minor=flat32(np.concatenate(minor)),
        axis_u=flat32(axis_lines[1]),  # v = 0
        axis_v=flat32(axis_lines[0]),  # u = 0
        boundary=flat32(boundary),
        step=step,
    )


# Pen lines and grid lines follow the surface in steps of a quarter cell.
SAMPLES_PER_CELL = 0.25
_MAX_PIECES = 64


def _segments_on_surface(mapper: GridMapper, tris, ends, sample: float, lift: float) -> tuple[np.ndarray, np.ndarray]:
    """LINES vertex pairs ``(M, 2, 3)`` for straight grid-space segments, and the segment each
    pair belongs to ``(M,)``. Segments are barycentric *ends* ``(S, 2, 3)`` in grid triangles
    *tris* ``(S,)``, cut into pieces about *sample* long."""
    tris = np.asarray(tris, dtype=np.int64)
    if len(tris) == 0:
        return np.zeros((0, 2, 3)), np.zeros(0, dtype=np.int64)
    uv = np.einsum("sei,sij->sej", ends, mapper.grid_tri_uv[tris])  # (S, 2, 2)
    length = np.linalg.norm(uv[:, 1] - uv[:, 0], axis=1)
    pieces = np.clip(np.ceil(length / max(sample, 1e-9)), 1, _MAX_PIECES).astype(np.int64)
    # Points 0..pieces of every segment, flattened.
    owner = np.repeat(np.arange(len(tris)), pieces + 1)
    first = np.repeat(np.cumsum(pieces + 1) - (pieces + 1), pieces + 1)
    t = (np.arange(len(owner)) - first) / pieces[owner]
    weights = ends[owner, 0] + t[:, None] * (ends[owner, 1] - ends[owner, 0])
    pos, normal = mapper.surface_points(tris[owner], weights)
    pos = pos + mapper.world_lifts(normal, lift)
    # Pair each point with the next one of the same segment.
    keep = np.flatnonzero(owner[:-1] == owner[1:])
    return np.stack([pos[keep], pos[keep + 1]], axis=1), owner[keep]


def _triangulate(host: bpy.types.Object, topo) -> np.ndarray:
    """``(T, 3)`` loop indices of the host's triangles.

    Blender's own triangulation where possible: the modifiers sample the surface through it, and
    on quads the smoothing depends on which diagonal splits them. Edit Mode data: fan triangles."""
    mesh = host.data
    if host.mode != "EDIT" and len(mesh.loops) == len(topo.loop_vert):
        mesh.calc_loop_triangles()
        loops = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int64)
        mesh.loop_triangles.foreach_get("loops", loops)
        return loops.reshape(-1, 3)
    starts = np.repeat(topo.loop_start, np.maximum(topo.loop_total - 2, 0))
    offsets = np.concatenate([np.arange(1, n - 1) for n in topo.loop_total]) if len(starts) else np.zeros(0, np.int64)
    return np.stack([starts, starts + offsets, starts + offsets + 1], axis=1).astype(np.int64)


def _corner_normals(host: bpy.types.Object, topo) -> np.ndarray:
    """Per-loop normals as the host is shaded (sharp edges / flat faces included).

    Edit Mode data has no corner normals: fall back to face normals there (no smoothing)."""
    mesh = host.data
    if host.mode != "EDIT" and len(mesh.loops) == len(topo.loop_vert):
        normals = np.empty(len(mesh.loops) * 3, dtype=np.float64)
        mesh.corner_normals.foreach_get("vector", normals)
        return normals.reshape(-1, 3)
    return topo.face_normal[topo.loop_face]


# ——————————————————————————————————————————————————————————————————————
# MARK: SNAPPING
# ——————————————————————————————————————————————————————————————————————


def snap_to_grid(uv: tuple[float, float], cell: float) -> tuple[float, float]:
    return (round(uv[0] / cell) * cell, round(uv[1] / cell) * cell)


def constrain_angle(origin: tuple[float, float], uv: tuple[float, float], step_deg: float = 45.0) -> tuple[float, float]:
    """Project *uv* onto the nearest ray from *origin* at a multiple of *step_deg*."""
    dx, dy = uv[0] - origin[0], uv[1] - origin[1]
    if dx == 0.0 and dy == 0.0:
        return uv
    step = math.radians(step_deg)
    angle = round(math.atan2(dy, dx) / step) * step
    d = Vector((math.cos(angle), math.sin(angle)))
    t = dx * d.x + dy * d.y
    return (origin[0] + d.x * t, origin[1] + d.y * t)


def snap_on_ray(origin, direction_uv, cell: float) -> tuple[float, float]:
    """Grid-snap a point that must stay on a constrained ray: snap the distance, not the coordinates."""
    dx, dy = direction_uv[0] - origin[0], direction_uv[1] - origin[1]
    length = math.hypot(dx, dy)
    if length == 0.0:
        return direction_uv
    # Diagonals land on grid corners every cell * sqrt(2).
    unit = cell * (math.sqrt(2.0) if abs(abs(dx) - abs(dy)) < 1e-9 * max(length, 1.0) else 1.0)
    snapped = round(length / unit) * unit
    return (origin[0] + dx / length * snapped, origin[1] + dy / length * snapped)


# ——————————————————————————————————————————————————————————————————————
# MARK: STICKER OBJECTS
# ——————————————————————————————————————————————————————————————————————


def sticker_host(obj: bpy.types.Object | None) -> bpy.types.Object | None:
    """The host of a sticker object (read from its cage modifier), else None."""
    if obj is None or obj.type != "MESH":
        return None
    mod = obj.modifiers.get(sticker_nodes.CAGE_MODIFIER_NAME)
    if mod is None or mod.type != "NODES" or mod.node_group is None:
        return None
    try:
        return sticker_nodes.get_modifier_input(mod, "Host")
    except (KeyError, AttributeError):
        return None


def find_sticker_object(host: bpy.types.Object) -> bpy.types.Object | None:
    for child in host.children:
        if sticker_host(child) == host:
            return child
    return None


def resolve_pen_target(obj: bpy.types.Object | None) -> tuple[bpy.types.Object | None, bpy.types.Object | None]:
    """``(host, sticker)`` for the active object: a host with a grid, or a sticker object."""
    if obj is None or obj.type != "MESH":
        return None, None
    host = sticker_host(obj)
    if host is not None:
        return (host, obj) if host.hue_sticker_grid.has_grid else (None, None)
    if obj.hue_sticker_grid.has_grid:
        return obj, find_sticker_object(obj)
    return None, None


def setup_sticker_modifiers(sticker: bpy.types.Object, host: bpy.types.Object) -> None:
    cage_tree, shape_tree = sticker_nodes.ensure_sticker_trees()
    for name, tree in (
        (sticker_nodes.CAGE_MODIFIER_NAME, cage_tree),
        (sticker_nodes.SHAPE_MODIFIER_NAME, shape_tree),
    ):
        mod = sticker.modifiers.get(name) or sticker.modifiers.new(name, "NODES")
        mod.node_group = tree
        sticker_nodes.set_modifier_input(mod, "Host", host)
        mod.show_in_editmode = True
        # Only the cage keeps the topology, so only it can carry the Edit Mode cage.
        mod.show_on_cage = name == sticker_nodes.CAGE_MODIFIER_NAME


def create_sticker_object(host: bpy.types.Object) -> bpy.types.Object:
    sticker_nodes.ensure_sticker_trees()  # first, so a failed build leaves no half-made object
    mesh = bpy.data.meshes.new(host.name + STICKER_SUFFIX)
    attr = mesh.attributes.new(sticker_nodes.CORNER_RADIUS_ATTR, "FLOAT", "POINT")
    mesh.attributes.active = attr  # so Mesh ▸ Set Attribute edits corner rounding straight away
    sticker = bpy.data.objects.new(mesh.name, mesh)
    for collection in host.users_collection:
        collection.objects.link(sticker)
    sticker.parent = host
    sticker.matrix_parent_inverse = Matrix.Identity(4)
    sticker.matrix_basis = Matrix.Identity(4)
    setup_sticker_modifiers(sticker, host)
    return sticker


# ——————————————————————————————————————————————————————————————————————
# MARK: CORNER RADIUS OF SELECTED POINTS
# ——————————————————————————————————————————————————————————————————————


def selected_corner_radius(obj: bpy.types.Object) -> tuple[int, float]:
    """``(selected vertex count, their mean corner radius)`` of a sticker object."""
    name = sticker_nodes.CORNER_RADIUS_ATTR
    mesh = obj.data
    if obj.mode == "EDIT":
        bm = bmesh.from_edit_mesh(mesh)
        layer = bm.verts.layers.float.get(name)
        values = [v[layer] if layer is not None else 0.0 for v in bm.verts if v.select and not v.hide]
        return len(values), (sum(values) / len(values) if values else 0.0)
    n = len(mesh.vertices)
    sel = np.zeros(n, dtype=bool)
    mesh.vertices.foreach_get("select", sel)
    if not sel.any():
        return 0, 0.0
    attr = mesh.attributes.get(name)
    if attr is None:
        return int(sel.sum()), 0.0
    values = np.zeros(n, dtype=np.float32)
    attr.data.foreach_get("value", values)
    return int(sel.sum()), float(values[sel].mean())


def set_selected_corner_radius(obj: bpy.types.Object, radius: float) -> int:
    """Set ``hue_corner_radius`` on the selected vertices; returns how many were set."""
    name = sticker_nodes.CORNER_RADIUS_ATTR
    mesh = obj.data
    if obj.mode == "EDIT":
        bm = bmesh.from_edit_mesh(mesh)
        layer = bm.verts.layers.float.get(name) or bm.verts.layers.float.new(name)
        count = 0
        for v in bm.verts:
            if v.select and not v.hide:
                v[layer] = radius
                count += 1
        bmesh.update_edit_mesh(mesh, loop_triangles=False, destructive=False)
        return count
    n = len(mesh.vertices)
    sel = np.zeros(n, dtype=bool)
    mesh.vertices.foreach_get("select", sel)
    attr = mesh.attributes.get(name) or mesh.attributes.new(name, "FLOAT", "POINT")
    values = np.zeros(n, dtype=np.float32)
    attr.data.foreach_get("value", values)
    values[sel] = radius
    attr.data.foreach_set("value", values)
    mesh.update()
    return int(sel.sum())


# ——————————————————————————————————————————————————————————————————————
# MARK: WRITING SHAPES
# ——————————————————————————————————————————————————————————————————————


def add_path(
    bm: bmesh.types.BMesh,
    points: list,
    *,
    closed: bool,
    outward: Vector | None = None,
) -> list[bmesh.types.BMVert]:
    """Add a pen path to *bm*: vertices, an edge chain, and a face when *closed*.

    Each point is a position (new vertex) or an existing ``BMVert`` (reused, so shapes connect).
    A face is wound so its normal agrees with *outward* (the host surface normal), when given.
    Returns the path's vertices. Nothing is left selected: a finished shape isn't being edited.
    """
    # Keep the corner-rounding attribute on every sticker mesh, however it was written.
    radius_name = sticker_nodes.CORNER_RADIUS_ATTR
    if bm.verts.layers.float.get(radius_name) is None:
        bm.verts.layers.float.new(radius_name)

    for elem in (*bm.verts, *bm.edges, *bm.faces):
        elem.select = False

    verts: list[bmesh.types.BMVert] = []
    for point in points:
        vert = point if isinstance(point, bmesh.types.BMVert) else bm.verts.new(point)
        if verts and verts[-1] is vert:
            continue  # double click on the same spot
        verts.append(vert)
    if closed and len(verts) > 1 and verts[0] is verts[-1]:
        verts.pop()

    pairs = list(zip(verts, verts[1:]))
    if closed and len(verts) >= 3:
        pairs.append((verts[-1], verts[0]))
    for a, b in pairs:
        bm.edges.get((a, b)) or bm.edges.new((a, b))

    if closed and len(verts) >= 3 and len(set(verts)) == len(verts):
        face = bm.faces.get(verts) or bm.faces.new(verts)
        face.normal_update()
        if outward is not None and face.normal.dot(outward) < 0.0:
            face.normal_flip()
    return verts


# ——————————————————————————————————————————————————————————————————————
# MARK: EDITING POINTS
# ——————————————————————————————————————————————————————————————————————


def dissolve_points(bm: bmesh.types.BMesh, verts) -> None:
    """Remove points but keep their shapes: neighbours join up, faces lose a corner.

    A line's end point (or a lone point) has nothing to join, so it is just removed."""
    verts = [v for v in verts if v.is_valid]
    ends = [v for v in verts if not v.link_faces and len(v.link_edges) <= 1]
    inner = [v for v in verts if v not in ends]
    if inner:
        bmesh.ops.dissolve_verts(bm, verts=inner)
    delete_points(bm, ends)


def delete_points(bm: bmesh.types.BMesh, verts) -> None:
    """Remove points with their edges and faces: a shape opens up into a line, nothing is joined."""
    verts = [v for v in verts if v.is_valid]
    if verts:
        bmesh.ops.delete(bm, geom=verts, context="VERTS")


def snap_length(length: float, cell: float) -> float:
    """*length* rounded to whole cells (corner radii, so rounded corners meet the grid lines)."""
    return round(length / cell) * cell if cell > 0.0 else length
