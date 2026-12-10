# Copyright (C) 2026 Clonephaze
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Sticker grid: solve (unwrap → view-align → world scale), state restoration, lines, and speed."""

import math
import statistics
import time
import unittest

import bmesh
import bpy
import numpy as np

import HUE
from HUE.utilities.sticker_grid_utilities import (
    GRID_FACE_ATTR,
    GRID_UV_ATTR,
    build_grid_lines,
    read_grid_surface,
    read_grid_uv,
    solve_sticker_grid,
)

FRONT = dict(view_right=(1.0, 0.0, 0.0), view_up=(0.0, 0.0, 1.0))


def _loop_positions(obj):
    me = obj.data
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    lv = np.empty(len(me.loops), dtype=np.int64)
    me.loops.foreach_get("vertex_index", lv)
    mw = np.array(obj.matrix_world)
    pw = co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]
    return pw[lv]




class _GridCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not hasattr(bpy.types.Object, "hue_sticker_grid"):
            HUE.register()

    def setUp(self):
        if bpy.context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        for o in list(bpy.data.objects):
            bpy.data.objects.remove(o, do_unlink=True)

    def _grid_mesh(self, name, verts, faces):
        me = bpy.data.meshes.new(name)
        me.from_pydata(verts, [], faces)
        me.update()
        obj = bpy.data.objects.new(name, me)
        bpy.context.collection.objects.link(obj)
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        return obj

    def _plane_xz(self, nx=8, nz=6, w=4.0, h=3.0, offset=(1.0, 0.0, 2.0)):
        verts = [(offset[0] + i * w / nx, offset[1], offset[2] + j * h / nz) for j in range(nz + 1) for i in range(nx + 1)]
        faces = [(j * (nx + 1) + i, j * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i)
                 for j in range(nz) for i in range(nx)]
        return self._grid_mesh("PlaneXZ", verts, faces)

    def _cylinder(self, seg=32, rings=8, radius=1.0, height=2.0, arc=math.pi, closed=False):
        n_cols = seg if closed else seg + 1
        verts = []
        for j in range(rings + 1):
            for i in range(n_cols):
                a = -arc / 2 + arc * i / seg
                # facing -Y (towards a front-view camera)
                verts.append((radius * math.sin(a), -radius * math.cos(a), height * j / rings))
        faces = []
        for j in range(rings):
            for i in range(seg):
                i2 = (i + 1) % n_cols
                faces.append((j * n_cols + i, j * n_cols + i2, (j + 1) * n_cols + i2, (j + 1) * n_cols + i))
        return self._grid_mesh("Cylinder", verts, faces)

    def _all_faces(self, obj):
        return np.ones(len(obj.data.polygons), dtype=bool)


class TestGridSolve(_GridCase):
    def test_flat_plane_front_view_matches_world_axes(self):
        obj = self._plane_xz()
        res = solve_sticker_grid(obj, self._all_faces(obj), **FRONT)
        self.assertEqual((res.island_count, res.flipped_faces, res.failed_islands), (1, 0, 0))
        uv = read_grid_uv(obj.data)
        pw = _loop_positions(obj)
        # Center of the plane is the origin; u = +x, v = +z, in world units.
        np.testing.assert_allclose(uv[:, 0], pw[:, 0] - 3.0, atol=1e-4)
        np.testing.assert_allclose(uv[:, 1], pw[:, 2] - 3.5, atol=1e-4)

    def test_curved_half_cylinder_has_even_world_sized_cells(self):
        obj = self._cylinder(seg=32, rings=8, radius=1.0, height=2.0)
        res = solve_sticker_grid(obj, self._all_faces(obj), **FRONT)
        self.assertEqual((res.flipped_faces, res.failed_islands), (0, 0))
        uv = read_grid_uv(obj.data)
        pw = _loop_positions(obj)
        # Unrolled half cylinder: u spans the arc length (pi * r), v spans the height.
        self.assertAlmostEqual(float(np.ptp(uv[:, 0])), math.pi, delta=0.02)
        self.assertAlmostEqual(float(np.ptp(uv[:, 1])), 2.0, delta=0.02)
        # U increases left -> right on screen, V bottom -> top.
        self.assertGreater(np.corrcoef(uv[:, 0], pw[:, 0])[0, 1], 0.95)
        self.assertGreater(np.corrcoef(uv[:, 1], pw[:, 2])[0, 1], 0.99)

    def test_closed_loop_without_seam_warns_and_with_seam_solves(self):
        obj = self._cylinder(seg=24, rings=4, arc=2 * math.pi, closed=True)
        res = solve_sticker_grid(obj, self._all_faces(obj), **FRONT)
        self.assertTrue(res.closed_loops > 0 or res.flipped_faces > 0 or res.failed_islands > 0, res)

        # Seam along the back (a = ±pi is the column i = 12; edges between ring verts in that column)
        me = obj.data
        back = {j * 24 + 12 for j in range(5)}
        for e in me.edges:
            if set(e.vertices) <= back:
                e.use_seam = True
        res = solve_sticker_grid(obj, None, **FRONT)
        self.assertEqual((res.island_count, res.flipped_faces, res.failed_islands, res.closed_loops), (1, 0, 0, 0))
        self.assertAlmostEqual(float(np.ptp(read_grid_uv(me)[:, 0])), 2 * math.pi, delta=0.1)

class TestEdgeAlignment(_GridCase):
    def _sheared_plane(self):
        # Columns lean 30° from vertical: edge (0 -> nx+1) runs at 60° from +X in the XZ plane.
        nx, nz, shear = 4, 3, math.tan(math.radians(30))
        verts = [(i + j * shear, 0.0, float(j)) for j in range(nz + 1) for i in range(nx + 1)]
        faces = [(j * (nx + 1) + i, j * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i)
                 for j in range(nz) for i in range(nx)]
        return self._grid_mesh("Sheared", verts, faces), (0, nx + 1), (0, 1)

    def _edge_dir(self, obj, a, b):
        me = obj.data
        uv = read_grid_uv(me)
        lv = np.empty(len(me.loops), dtype=np.int64)
        me.loops.foreach_get("vertex_index", lv)
        return uv[np.nonzero(lv == b)[0][0]] - uv[np.nonzero(lv == a)[0][0]]

    def test_slanted_edge_along_u_and_v(self):
        obj, slanted, horizontal = self._sheared_plane()
        res = solve_sticker_grid(obj, self._all_faces(obj), **FRONT, align_edge=slanted, edge_axis="U")
        self.assertTrue(res.edge_aligned)
        d = self._edge_dir(obj, *slanted)
        self.assertAlmostEqual(float(d[1]), 0.0, places=4)
        self.assertAlmostEqual(abs(float(d[0])), 1 / math.cos(math.radians(30)), places=3)
        # Turned by at most 90° from the view: the bottom edge (view +X) still has a positive U part.
        self.assertGreater(float(self._edge_dir(obj, *horizontal)[0]), 0.0)

        solve_sticker_grid(obj, None, **FRONT, align_edge=slanted, edge_axis="V")
        d = self._edge_dir(obj, *slanted)
        self.assertAlmostEqual(float(d[0]), 0.0, places=4)
        self.assertGreater(float(d[1]), 0.0)  # edge points up the screen, so +V

        # Extra rotation is applied on top of the edge alignment.
        solve_sticker_grid(obj, None, **FRONT, align_edge=slanted, edge_axis="U", rotation=math.pi / 2)
        d = self._edge_dir(obj, *slanted)
        self.assertAlmostEqual(float(d[0]), 0.0, places=4)

class TestStatePreserved(_GridCase):
    def test_uvs_selection_mode_and_other_objects_untouched(self):
        other = self._cylinder()
        other.data.uv_layers.new(name="OtherUV")
        other_uv = np.empty(len(other.data.loops) * 2)
        other.data.uv_layers[0].data.foreach_get("uv", other_uv)

        obj = self._plane_xz()
        me = obj.data
        me.uv_layers.new(name="A")
        me.uv_layers.new(name="B")
        me.uv_layers.active_index = 0
        before_uv = np.empty(len(me.loops) * 2)
        me.uv_layers["A"].data.foreach_get("uv", before_uv)

        other.select_set(True)
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.mode_set(mode="EDIT")
        bm = bmesh.from_edit_mesh(me)
        for f in bm.faces:
            f.select_set(False)
        for f in bm.faces:
            if f.index in (0, 5, 20, 47):
                f.select_set(True)
        bmesh.update_edit_mesh(me)
        bpy.ops.object.mode_set(mode="OBJECT")
        sel = np.zeros(len(me.polygons), dtype=bool)
        me.polygons.foreach_get("select", sel)
        self.assertEqual(int(sel.sum()), 4)
        bpy.ops.object.mode_set(mode="EDIT")

        solve_sticker_grid(obj, self._all_faces(obj), **FRONT)

        self.assertEqual(obj.mode, "EDIT")
        self.assertEqual(bpy.context.view_layer.objects.active, obj)
        self.assertTrue(other.select_get())
        bpy.ops.object.mode_set(mode="OBJECT")

        # The grid is a UV map (so modifiers carry it), after the user's and never the active one.
        self.assertEqual([u.name for u in me.uv_layers], ["A", "B", GRID_UV_ATTR])
        self.assertEqual(me.uv_layers.active_index, 0)
        self.assertFalse(me.uv_layers[GRID_UV_ATTR].active_render)
        after_uv = np.empty(len(me.loops) * 2)
        me.uv_layers["A"].data.foreach_get("uv", after_uv)
        np.testing.assert_array_equal(before_uv, after_uv)
        after_sel = np.zeros(len(me.polygons), dtype=bool)
        me.polygons.foreach_get("select", after_sel)
        np.testing.assert_array_equal(sel, after_sel)

        other_after = np.empty(len(other.data.loops) * 2)
        other.data.uv_layers[0].data.foreach_get("uv", other_after)
        np.testing.assert_array_equal(other_uv, other_after)

    def test_operator_in_edit_mode_with_explicit_view(self):
        obj = self._plane_xz()
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        result = bpy.ops.hue.create_sticker_grid(
            "EXEC_DEFAULT", use_selection=True, view_right=(1, 0, 0), view_up=(0, 0, 1)
        )
        self.assertEqual(result, {"FINISHED"})
        self.assertEqual(obj.mode, "EDIT")
        props = obj.hue_sticker_grid
        self.assertTrue(props.has_grid)
        self.assertEqual(props.face_count, 48)

        self.assertEqual(bpy.ops.hue.clear_sticker_grid(), {"FINISHED"})
        bpy.ops.object.mode_set(mode="OBJECT")
        self.assertIsNone(obj.data.attributes.get(GRID_UV_ATTR))
        self.assertIsNone(obj.data.attributes.get(GRID_FACE_ATTR))
        self.assertFalse(props.has_grid)


class TestGridLines(_GridCase):
    def test_lines_axes_and_boundary_on_plane(self):
        obj = self._plane_xz(nx=8, nz=6, w=4.0, h=3.0)
        solve_sticker_grid(obj, self._all_faces(obj), **FRONT)
        lines = build_grid_lines(read_grid_surface(obj), cell_size=0.5)
        self.assertEqual(lines.step, 1)
        # u in [-2, 2], v in [-1.5, 1.5] -> axis lines exist; boundary length = perimeter (14).
        seg = lambda a: a.reshape(-1, 2, 3)  # noqa: E731
        length = lambda a: float(np.linalg.norm(seg(a)[:, 1] - seg(a)[:, 0], axis=1).sum())  # noqa: E731
        self.assertAlmostEqual(length(lines.boundary), 14.0, places=3)
        self.assertAlmostEqual(length(lines.axis_v), 3.0, places=3)  # u = 0 line spans the height
        self.assertAlmostEqual(length(lines.axis_u), 4.0, places=3)
        # Interior lines: u = ±0.5 … ±1.5 (6 lines x 3 m), v = ±0.5, ±1.0 (4 lines x 4 m); edges at ±2/±1.5
        # coincide with mesh edges and may or may not be emitted, so check a lower bound.
        self.assertGreaterEqual(length(lines.minor), 6 * 3.0 + 4 * 4.0 - 1e-3)

class TestPerformance(_GridCase):
    """Spec targets: solve < 100 ms and overlay rebuild < 50 ms for a ~5k-face selection."""

    def test_5k_face_patch(self):
        obj = self._cylinder(seg=100, rings=50, radius=1.0, height=3.0, arc=math.radians(200))
        mask = self._all_faces(obj)
        self.assertEqual(len(mask), 5000)

        solve_ms = []
        for _ in range(3):
            res = solve_sticker_grid(obj, mask, **FRONT)
            solve_ms.append(res.solve_ms)
        self.assertEqual((res.flipped_faces, res.failed_islands), (0, 0))

        line_ms = []
        for _ in range(3):
            t = time.perf_counter()
            build_grid_lines(read_grid_surface(obj), cell_size=0.05)
            line_ms.append((time.perf_counter() - t) * 1000)

        print(f"\n  5k faces: solve {statistics.median(solve_ms):.1f} ms, lines {statistics.median(line_ms):.1f} ms")
        self.assertLess(statistics.median(solve_ms), 100.0)
        self.assertLess(statistics.median(line_ms), 50.0)
