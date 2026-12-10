# Copyright (C) 2026 Clonephaze
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Sticker Pen: grid <-> surface mapping, snapping, path writing, and sticker objects on the surface."""

import math
import unittest

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

import HUE
from HUE.utilities import sticker_nodes
from HUE.utilities.sticker_grid_utilities import GRID_UV_ATTR, solve_sticker_grid
from HUE.utilities.sticker_pen_utilities import (
    GridMapper,
    add_path,
    constrain_angle,
    create_sticker_object,
    delete_points,
    dissolve_points,
    find_sticker_object,
    grid_overlay_lines,
    resolve_pen_target,
    selected_corner_radius,
    smooth_surface_point,
    snap_length,
    snap_on_ray,
    snap_to_grid,
)

FRONT = dict(view_right=(1.0, 0.0, 0.0), view_up=(0.0, 0.0, 1.0))


class _PenCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not hasattr(bpy.types.Object, "hue_sticker_grid"):
            HUE.register()

    def setUp(self):
        if bpy.context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        for o in list(bpy.data.objects):
            bpy.data.objects.remove(o, do_unlink=True)

    def _sphere_host(self):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=1.0)
        host = bpy.context.active_object
        centers = np.array([p.center for p in host.data.polygons])
        solve_sticker_grid(host, centers[:, 1] < -0.3, **FRONT)
        host.hue_sticker_grid.has_grid = True
        return host


class TestGridMapper(_PenCase):
    def test_round_trip(self):
        mapper = GridMapper(self._sphere_host())
        for uv in [(0.0, 0.0), (0.2, 0.1), (-0.5, 0.3), (0.7, -0.6)]:
            pos, normal = mapper.to_surface(*uv)
            self.assertAlmostEqual(pos.length, 1.0, delta=0.02)  # on the faceted sphere
            back = mapper.ray_cast(pos + normal * 0.5, -normal)
            self.assertIsNotNone(back)
            self.assertAlmostEqual(back[0], uv[0], places=4)
            self.assertAlmostEqual(back[1], uv[1], places=4)

    def test_off_grid(self):
        mapper = GridMapper(self._sphere_host())
        self.assertIsNone(mapper.to_surface(50.0, 50.0))
        # A ray hitting the back half (not part of the grid) gives no grid point.
        self.assertIsNone(mapper.ray_cast(Vector((0.0, 3.0, 0.0)), Vector((0.0, -1.0, 0.0))))

    def test_batched_lookups_match_single(self):
        # The pen samples its lines in batches; they must land where single lookups put points.
        mapper = GridMapper(self._sphere_host())
        uvs = [(0.0, 0.0), (0.2, 0.1), (50.0, 50.0), (-0.5, 0.3), (0.7, -0.6)]
        for smooth in (True, False):
            pos, normal, ok = mapper.to_surface_many(uvs, smooth=smooth)
            self.assertEqual(ok.tolist(), [True, True, False, True, True])
            for uv, p, n, good in zip(uvs, pos, normal, ok):
                if good:
                    single = mapper.to_surface(*uv, smooth=smooth)
                    np.testing.assert_allclose(p, single[0], atol=1e-9)
                    np.testing.assert_allclose(n, single[1], atol=1e-9)
        points = [mapper.to_surface(*uv)[0] * 1.01 for uv in uvs if uv != (50.0, 50.0)]
        found, ok = mapper.nearest_uvs(points)
        self.assertTrue(ok.all())
        for p, uv in zip(points, found):
            np.testing.assert_allclose(uv, mapper.nearest(p)[0], atol=1e-5)

    def test_no_grid(self):
        bpy.ops.mesh.primitive_cube_add()
        with self.assertRaises(ValueError):
            GridMapper(bpy.context.active_object)


class TestSmoothSurface(_PenCase):
    """Stickers follow the host's smooth shading (Phong tessellation), not its flat faces."""

    def _coarse_sphere(self, smooth=True):
        # Few big faces, like a low-poly game asset: facets are where the pen lines used to kink.
        bpy.ops.mesh.primitive_uv_sphere_add(segments=8, ring_count=6, radius=1.0)
        host = bpy.context.active_object
        if smooth:
            host.data.shade_smooth()
        centers = np.array([p.center for p in host.data.polygons])
        solve_sticker_grid(host, centers[:, 1] < -0.3, **FRONT)
        host.hue_sticker_grid.has_grid = True
        return host

    _UVS = [(0.0, 0.0), (0.15, 0.1), (-0.25, 0.2), (0.3, -0.25), (-0.1, -0.35)]

    def test_follows_shading_not_facets(self):
        mapper = GridMapper(self._coarse_sphere())
        flat_err, smooth_err = [], []
        for uv in self._UVS:
            flat, face_normal = mapper.to_surface(*uv, smooth=False)
            pos, normal = mapper.to_surface(*uv)
            self.assertGreaterEqual((pos - flat).dot(face_normal), -1e-9)  # never below the face
            flat_err.append(abs(flat.length - 1.0))
            smooth_err.append(abs(pos.length - 1.0))
            self.assertGreater(normal.dot(pos.normalized()), 0.99)  # smooth normal ≈ sphere normal
        self.assertLess(max(smooth_err), 0.5 * max(flat_err), (flat_err, smooth_err))

    def test_flat_shading_stays_flat(self):
        mapper = GridMapper(self._coarse_sphere(smooth=False))
        for uv in self._UVS:
            flat, face_normal = mapper.to_surface(*uv, smooth=False)
            pos, normal = mapper.to_surface(*uv)
            self.assertLess((pos - flat).length, 1e-6)
            self.assertGreater(normal.dot(face_normal), 0.9999)

    def test_concave_never_sinks(self):
        # Corner normals tilted towards each other (a bowl): Phong would dip below the face.
        corners = [Vector((0, 0, 0)), Vector((1, 0, 0)), Vector((0, 1, 0))]
        centre = Vector((1 / 3, 1 / 3, 0.0))
        normals = [(Vector((0, 0, 1)) + (centre - c) * 0.5).normalized() for c in corners]
        flat = Vector((0.3, 0.3, 0.0))
        pos, _normal = smooth_surface_point(flat, (0.4, 0.3, 0.3), corners, normals)
        self.assertAlmostEqual((pos - flat).length, 0.0)
        # The same tilt outwards (a dome) lifts it.
        normals = [(Vector((0, 0, 1)) - (centre - c) * 0.5).normalized() for c in corners]
        pos, _normal = smooth_surface_point(flat, (0.4, 0.3, 0.3), corners, normals)
        self.assertGreater(pos.z, 0.01)

    def test_modifiers_match_pen(self):
        # The pen preview (Python) and the cage modifier (Geometry Nodes) lay points identically.
        host = self._coarse_sphere()
        mapper = GridMapper(host)
        sticker = create_sticker_object(host)
        for mod in sticker.modifiers:
            sticker_nodes.set_modifier_input(mod, "Offset", 0.0)
        bm = bmesh.new()
        flats = [mapper.to_surface(*uv, smooth=False)[0] for uv in self._UVS]
        add_path(bm, flats, closed=False)
        bm.to_mesh(sticker.data)
        bm.free()
        sticker.modifiers[sticker_nodes.SHAPE_MODIFIER_NAME].show_viewport = False  # keep the topology
        dg = bpy.context.evaluated_depsgraph_get()
        evaluated = [v.co.copy() for v in sticker.evaluated_get(dg).data.vertices]
        for flat, got in zip(flats, evaluated):
            _uv, expected, _n = mapper.nearest(flat)
            self.assertLess((got - expected).length, 1e-4, (got, expected))
        # Really lifted off the facets (zero height only at the host's vertices).
        self.assertGreater(max((got - flat).length for flat, got in zip(flats, evaluated)), 0.01)

    def test_shape_follows_shading(self):
        host = self._coarse_sphere()
        mapper = GridMapper(host)
        sticker = create_sticker_object(host)
        for mod in sticker.modifiers:
            sticker_nodes.set_modifier_input(mod, "Offset", 0.0)
        bm = bmesh.new()
        hits = [mapper.to_surface(*uv, smooth=False) for uv in [(-0.3, -0.3), (0.3, -0.3), (0.3, 0.3), (-0.3, 0.3)]]
        add_path(bm, [h[0] for h in hits], closed=True, outward=sum((h[1] for h in hits), Vector()))
        bm.to_mesh(sticker.data)
        bm.free()
        dg = bpy.context.evaluated_depsgraph_get()
        r = np.array([v.co.length for v in sticker.evaluated_get(dg).data.vertices])
        # Flat facets of this sphere dip to ~0.87 mid-face; the smooth surface stays much closer to 1.
        self.assertGreater(r.min(), 0.93, (r.min(), r.max()))
        self.assertLess(r.max(), 1.03)


class TestModifiedHost(_PenCase):
    """The pen and the sticker modifiers see the host after its modifiers (e.g. a Bevel)."""

    def _beveled_cube(self):
        bpy.ops.mesh.primitive_cube_add()
        host = bpy.context.active_object
        centers = np.array([p.center for p in host.data.polygons])
        solve_sticker_grid(host, centers[:, 2] > 0.5, view_right=(1.0, 0.0, 0.0), view_up=(0.0, 1.0, 0.0))
        host.hue_sticker_grid.has_grid = True
        bevel = host.modifiers.new("Bevel", "BEVEL")
        bevel.width = 0.1
        bevel.harden_normals = True
        return host

    def _uv_stretch(self, mapper):
        """Grid-area / surface-area ratio per grid triangle: 1 where the grid is intact."""
        uv, co = mapper.grid_tri_uv, mapper.grid_tri_co
        uv_area = 0.5 * ((uv[:, 1, 0] - uv[:, 0, 0]) * (uv[:, 2, 1] - uv[:, 0, 1])
                         - (uv[:, 2, 0] - uv[:, 0, 0]) * (uv[:, 1, 1] - uv[:, 0, 1]))
        area = 0.5 * np.linalg.norm(np.cross(co[:, 1] - co[:, 0], co[:, 2] - co[:, 0]), axis=1)
        return uv_area / area

    def test_bevel_keeps_the_grid(self):
        mapper = GridMapper(self._beveled_cube())
        self.assertGreater(len(mapper.grid_tri_uv), 2)  # the evaluated (beveled) faces
        ratio = self._uv_stretch(mapper)
        self.assertTrue(np.all((ratio > 0.5) & (ratio < 2.0)), ratio)

    def test_reads_older_grids(self):
        # Files from before the grid became a UV map stored it as FLOAT_VECTOR (u, v, 0).
        host = self._beveled_cube()
        host.modifiers.clear()
        mesh = host.data
        old = mesh.attributes[GRID_UV_ATTR]
        uv = np.empty(len(mesh.loops) * 2)
        old.data.foreach_get("vector", uv)
        mesh.attributes.remove(old)
        legacy = mesh.attributes.new(GRID_UV_ATTR, "FLOAT_VECTOR", "CORNER")
        uv3 = np.zeros((len(mesh.loops), 3))
        uv3[:, :2] = uv.reshape(-1, 2)
        legacy.data.foreach_set("vector", uv3.ravel())
        mapper = GridMapper(host)
        self.assertIsNotNone(mapper.to_surface(0.0, 0.0))
        self.assertTrue(np.allclose(self._uv_stretch(mapper), 1.0, atol=1e-4))


class TestEditingPoints(unittest.TestCase):
    def setUp(self):
        self.bm = bmesh.new()

    def tearDown(self):
        self.bm.free()

    def _counts(self):
        return len(self.bm.verts), len(self.bm.edges), len(self.bm.faces)

    def _square(self):
        return add_path(self.bm, [Vector(p) for p in [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]], closed=True)

    def test_new_shapes_start_unselected(self):
        self._square()
        self.assertFalse(any(e.select for e in (*self.bm.verts, *self.bm.edges, *self.bm.faces)))

    def test_dissolve_keeps_the_shape(self):
        square = self._square()
        dissolve_points(self.bm, [square[1]])
        self.assertEqual(self._counts(), (3, 3, 1))  # a triangle

    def test_dissolve_joins_a_line(self):
        line = add_path(self.bm, [Vector((i, 0, 0)) for i in range(3)], closed=False)
        dissolve_points(self.bm, [line[1]])
        self.assertEqual(self._counts(), (2, 1, 0))

    def test_dissolve_line_end_removes_it(self):
        line = add_path(self.bm, [Vector((i, 0, 0)) for i in range(3)], closed=False)
        dissolve_points(self.bm, [line[0]])
        self.assertEqual(self._counts(), (2, 1, 0))
        dissolve_points(self.bm, list(self.bm.verts))
        self.assertEqual(self._counts(), (0, 0, 0))

    def test_delete_opens_the_shape(self):
        square = self._square()
        delete_points(self.bm, [square[1]])
        self.assertEqual(self._counts(), (3, 2, 0))  # an open line, nothing joined

    def test_snap_length(self):
        self.assertAlmostEqual(snap_length(0.26, 0.1), 0.3)
        self.assertAlmostEqual(snap_length(0.04, 0.1), 0.0)


class TestOverlayAlignment(_PenCase):
    """Grid lines are drawn on the same surface, at the same height, as the pen's points and lines."""

    def test_grid_points_lie_on_grid_lines(self):
        host = TestSmoothSurface._coarse_sphere(self)
        mapper = GridMapper(host)
        cell, lift = 0.1, 0.008
        lines = grid_overlay_lines(mapper, cell, lift)
        minor = lines.minor.reshape(-1, 2, 3).astype(np.float64)

        def distance_to_lines(p, segs):
            a, b = segs[:, 0], segs[:, 1]
            ab = b - a
            t = np.clip(((p - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-30), 0.0, 1.0)
            return float(np.linalg.norm(a + ab * t[:, None] - p, axis=1).min())

        checked = 0
        for u, v in [(0.1, 0.1), (-0.2, 0.1), (0.3, -0.2), (-0.1, -0.3), (0.2, 0.2)]:
            hit = mapper.to_surface(u, v)
            if hit is None:
                continue
            point = np.array(hit[0] + mapper.world_lift(hit[1], lift))
            self.assertLess(distance_to_lines(point, minor), 2e-4, (u, v))
            checked += 1
        self.assertGreaterEqual(checked, 4)
        self.assertGreater(len(lines.boundary), 0)
        self.assertGreater(len(lines.axis_u), 0)
        self.assertGreater(len(lines.axis_v), 0)


class TestSnapping(unittest.TestCase):
    def test_grid(self):
        u, v = snap_to_grid((0.26, -0.14), 0.1)
        self.assertAlmostEqual(u, 0.3)
        self.assertAlmostEqual(v, -0.1)

    def test_constrain_45(self):
        x, y = constrain_angle((0.0, 0.0), (1.0, 0.9))
        self.assertAlmostEqual(x, y)
        self.assertEqual(constrain_angle((0.0, 0.0), (1.0, 0.1)), (1.0, 0.0))

    def test_snap_on_diagonal(self):
        x, y = snap_on_ray((0.0, 0.0), constrain_angle((0.0, 0.0), (0.33, 0.31)), 0.1)
        self.assertAlmostEqual(x, 0.3)
        self.assertAlmostEqual(y, 0.3)


class TestAddPath(unittest.TestCase):
    def setUp(self):
        self.bm = bmesh.new()

    def tearDown(self):
        self.bm.free()

    def _counts(self):
        return len(self.bm.verts), len(self.bm.edges), len(self.bm.faces)

    def test_point_line_shape(self):
        add_path(self.bm, [Vector((5.0, 5.0, 0.0))], closed=False)
        self.assertEqual(self._counts(), (1, 0, 0))
        add_path(self.bm, [Vector((0, 0, 0)), Vector((1, 0, 0)), Vector((1, 1, 0))], closed=False)
        self.assertEqual(self._counts(), (4, 2, 0))
        add_path(self.bm, [Vector((2, 0, 0)), Vector((3, 0, 0)), Vector((3, 1, 0))], closed=True)
        self.assertEqual(self._counts(), (7, 5, 1))
        self.assertIsNotNone(self.bm.verts.layers.float.get(sticker_nodes.CORNER_RADIUS_ATTR))

    def test_reuses_existing_verts(self):
        square = add_path(self.bm, [Vector(p) for p in [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]], closed=True)
        add_path(self.bm, [square[2], Vector((2.0, 1.0, 0.0))], closed=False)
        self.assertEqual(self._counts(), (5, 5, 1))
        # A finished shape starts unselected.
        self.assertEqual(sum(v.select for v in self.bm.verts), 0)

    def test_winding_follows_outward(self):
        cw = [Vector(p) for p in [(0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)]]
        add_path(self.bm, cw, closed=True, outward=Vector((0, 0, 1)))
        add_path(self.bm, [p + Vector((3, 0, 0)) for p in cw], closed=True, outward=Vector((0, 0, -1)))
        self.bm.normal_update()
        faces = self.bm.faces[:]
        self.assertGreater(faces[0].normal.z, 0.5)
        self.assertLess(faces[1].normal.z, -0.5)


class TestStickerObject(_PenCase):
    def _sticker_square(self, host, radius=(0.1, 0.1, 0.0, 0.1)):
        mapper = GridMapper(host)
        sticker = create_sticker_object(host)
        bm = bmesh.new()
        hits = [mapper.to_surface(*uv) for uv in [(-0.3, -0.3), (0.3, -0.3), (0.3, 0.3), (-0.3, 0.3)]]
        outward = sum((h[1] for h in hits), Vector())
        add_path(bm, [h[0] for h in hits], closed=True, outward=outward)
        bm.to_mesh(sticker.data)
        bm.free()
        sticker.data.attributes[sticker_nodes.CORNER_RADIUS_ATTR].data.foreach_set("value", radius)
        sticker.data.update()
        return sticker

    def _evaluated(self, obj):
        dg = bpy.context.evaluated_depsgraph_get()
        ev = obj.evaluated_get(dg).data
        mw = np.array(obj.matrix_world)
        co = np.array([v.co for v in ev.vertices]) @ mw[:3, :3].T + mw[:3, 3]
        normals = np.array([p.normal for p in ev.polygons])
        centers = np.array([p.center for p in ev.polygons])
        return ev, co, normals, centers

    def test_wraps_onto_surface(self):
        host = self._sphere_host()
        sticker = self._sticker_square(host)
        self.assertIs(find_sticker_object(host), sticker)
        self.assertEqual(resolve_pen_target(sticker), (host, sticker))
        self.assertEqual(resolve_pen_target(host), (host, sticker))

        ev, co, normals, centers = self._evaluated(sticker)
        r = np.linalg.norm(co, axis=1)
        self.assertTrue(np.all(np.abs(r - 1.0) < 0.02), (r.min(), r.max()))
        self.assertTrue(np.all(co[:, 1] < -0.7))  # on the grid side of the sphere
        self.assertTrue(np.all((normals * centers).sum(1) > 0.0))  # facing out

        # Three rounded corners add bevel vertices before subdivision: more than a plain quad gives.
        plain = 4 * 4 ** sticker_nodes.get_modifier_input(sticker.modifiers[1], "Surface Detail")
        self.assertGreater(len(ev.polygons), plain)

    def test_moved_vertex_returns_to_surface(self):
        host = self._sphere_host()
        sticker = self._sticker_square(host, radius=(0.0, 0.0, 0.0, 0.0))
        sticker.data.vertices[0].co += Vector((0.0, -0.4, 0.1))  # dragged off the surface
        sticker.data.update()
        _ev, co, normals, centers = self._evaluated(sticker)
        r = np.linalg.norm(co, axis=1)
        self.assertTrue(np.all(np.abs(r - 1.0) < 0.02), (r.min(), r.max()))
        self.assertTrue(np.all((normals * centers).sum(1) > 0.0))

    def test_offset_is_world_space(self):
        # Like an imported LDraw part: big mesh, scaled down to world size (world radius still 1).
        host = self._sphere_host()
        host.data.transform(Matrix.Scale(100.0, 4))
        host.scale = (0.01, 0.01, 0.01)
        bpy.context.view_layer.update()
        solve_sticker_grid(host, None, **FRONT)  # re-solve: grid uv is in world units
        sticker = self._sticker_square(host, radius=(0.0, 0.0, 0.0, 0.0))
        sticker.hue_sticker_grid.surface_offset = 0.0
        # The cage alone: same vertices in the same order. (The Shape modifier re-reads the lifted
        # cage, so its triangles can differ between offsets; both lift with the same node group.)
        sticker.modifiers[sticker_nodes.SHAPE_MODIFIER_NAME].show_viewport = False
        _ev, flat, _n, _c = self._evaluated(sticker)
        sticker.hue_sticker_grid.surface_offset = 0.002
        self.assertAlmostEqual(sticker.hue_sticker_grid.surface_offset, 0.002, places=6)
        _ev, lifted, _n, _c = self._evaluated(sticker)
        lift = np.linalg.norm(lifted - flat, axis=1)
        self.assertTrue(np.allclose(lift, 0.002, atol=2e-4), (lift.min(), lift.max()))

    def test_corner_radius_of_selection(self):
        host = self._sphere_host()
        sticker = self._sticker_square(host, radius=(0.0, 0.0, 0.0, 0.0))
        mesh = sticker.data
        for i, v in enumerate(mesh.vertices):
            v.select = i in (1, 2)
        self.assertEqual(selected_corner_radius(sticker), (2, 0.0))
        sticker.hue_sticker_grid.corner_radius = 0.05
        values = [d.value for d in mesh.attributes[sticker_nodes.CORNER_RADIUS_ATTR].data]
        self.assertEqual([round(x, 6) for x in values], [0.0, 0.05, 0.05, 0.0])
        self.assertAlmostEqual(sticker.hue_sticker_grid.corner_radius, 0.05, places=6)

    def test_trees_rebuild_when_stale(self):
        _cage, shape = sticker_nodes.ensure_sticker_trees()
        shape[sticker_nodes._VERSION_KEY] = -1
        _cage2, shape2 = sticker_nodes.ensure_sticker_trees()
        self.assertEqual(shape2.name, sticker_nodes.SHAPE_TREE_NAME)
        self.assertEqual(shape2[sticker_nodes._VERSION_KEY], sticker_nodes.TREE_VERSION)


if __name__ == "__main__":
    unittest.main()
