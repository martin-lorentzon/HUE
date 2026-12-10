# Copyright (C) 2026 Clonephaze
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Sticker grid operators and the persistent viewport overlay."""

from __future__ import annotations

import bmesh
import bpy
from bpy.app.handlers import persistent
import gpu
from gpu_extras.batch import batch_for_shader
from mathutils import Vector
import numpy as np

from ..utilities.color_utilities import ensure_object_mode
from ..utilities.palette_utilities import _srgb_to_linear
from ..utilities.sticker_grid_utilities import (
    DEFAULT_VIEW_RIGHT,
    DEFAULT_VIEW_UP,
    GRID_FACE_ATTR,
    UNWRAP_METHOD_ITEMS,
    read_grid_face_mask,
    remove_grid_attributes,
    solve_sticker_grid,
)
from ..utilities.sticker_pen_utilities import (
    GridMapper,
    find_sticker_object,
    grid_overlay_lines,
    overlay_lift,
    sticker_offset,
)
from .base_operators import BaseOperator


def _has_grid(obj) -> bool:
    return obj is not None and obj.type == "MESH" and obj.hue_sticker_grid.has_grid


def _view_vectors(context) -> tuple[tuple, tuple] | None:
    """World-space (right, up) of the 3D viewport the operator was called from."""
    space = context.space_data
    rv3d = getattr(space, "region_3d", None) if space is not None and space.type == "VIEW_3D" else None
    if rv3d is None:
        rv3d = context.region_data
    if rv3d is None or not hasattr(rv3d, "view_rotation"):
        return None
    rot = rv3d.view_rotation
    right = rot @ Vector((1.0, 0.0, 0.0))
    up = rot @ Vector((0.0, 1.0, 0.0))
    return tuple(right), tuple(up)


# ——————————————————————————————————————————————————————————————————————
# MARK: OPERATORS
# ——————————————————————————————————————————————————————————————————————


ALIGN_ITEMS = [
    ("VIEW", "View", "U follows the view's right direction, V its up direction"),
    ("EDGE", "Active Edge", "The active edge (Edge select mode) sets the grid direction"),
]
EDGE_AXIS_ITEMS = [
    ("U", "U", "The active edge runs along U"),
    ("V", "V", "The active edge runs along V"),
]


def _active_edge_verts(obj) -> tuple[int, int] | None:
    """Vertex indices of the active edge in Edit Mode (None when the active element isn't an edge)."""
    if obj.mode != "EDIT":
        return None
    bm = bmesh.from_edit_mesh(obj.data)
    active = bm.select_history.active
    if not isinstance(active, bmesh.types.BMEdge):
        return None
    bm.verts.index_update()
    return active.verts[0].index, active.verts[1].index


class HUE_OT_create_sticker_grid(BaseOperator):
    """Build a sticker grid on the selected faces. U/V follow the view's right/up, or the active edge in Edge select mode"""

    bl_idname = "hue.create_sticker_grid"
    bl_label = "Create Sticker Grid"
    bl_options = {"REGISTER", "UNDO"}

    use_selection: bpy.props.BoolProperty(
        name="Use Selected Faces",
        description="Build on the selected faces (off: rebuild the existing grid area)",
        default=True,
        options={"SKIP_SAVE"},
    )
    method: bpy.props.EnumProperty(name="Unwrap Method", items=UNWRAP_METHOD_ITEMS, default="CONFORMAL")
    rotation: bpy.props.FloatProperty(name="Rotation", subtype="ANGLE", default=0.0)
    flip_u: bpy.props.BoolProperty(name="Flip U", default=False)
    flip_v: bpy.props.BoolProperty(name="Flip V", default=False)
    align: bpy.props.EnumProperty(name="Align", items=ALIGN_ITEMS, default="VIEW")
    edge_axis: bpy.props.EnumProperty(name="Edge Axis", items=EDGE_AXIS_ITEMS, default="U")
    align_edge: bpy.props.IntVectorProperty(size=2, default=(-1, -1), options={"HIDDEN", "SKIP_SAVE"})
    view_right: bpy.props.FloatVectorProperty(size=3, default=(0.0, 0.0, 0.0), options={"HIDDEN", "SKIP_SAVE"})
    view_up: bpy.props.FloatVectorProperty(size=3, default=(0.0, 0.0, 0.0), options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == "MESH" and context.mode in {"OBJECT", "EDIT_MESH"}

    def invoke(self, context, event):
        vecs = _view_vectors(context)
        if vecs is not None:
            self.view_right, self.view_up = vecs
        obj = context.active_object
        props = obj.hue_sticker_grid
        if props.has_grid and not self.use_selection:
            self.method, self.rotation = props.method, props.rotation
            self.flip_u, self.flip_v = props.flip_u, props.flip_v
            self.align, self.edge_axis = props.align, props.edge_axis
            self.align_edge = tuple(props.align_edge)

        # An active edge (clicked in Edge select mode) takes over the grid direction.
        edge = _active_edge_verts(obj)
        if edge is not None:
            self.align_edge = edge
            self.align = "EDGE"
            self.rotation = 0.0
        elif self.use_selection:
            self.align = "VIEW"
        return self.execute(context)

    def draw(self, _context):
        layout = self.layout
        layout.use_property_split = True
        layout.prop(self, "method")
        has_edge = min(self.align_edge) >= 0
        row = layout.row()
        row.enabled = has_edge
        row.prop(self, "align", expand=True)
        if self.align == "EDGE" and has_edge:
            layout.prop(self, "edge_axis", expand=True)
        layout.prop(self, "rotation")
        row = layout.row(heading="Flip", align=True)
        row.prop(self, "flip_u", text="U", toggle=True)
        row.prop(self, "flip_v", text="V", toggle=True)

    def execute(self, context):
        obj = context.active_object
        if self.use_selection:
            if obj.mode == "EDIT":
                obj.update_from_editmode()
            face_mask = np.zeros(len(obj.data.polygons), dtype=bool)
            obj.data.polygons.foreach_get("select", face_mask)
        else:
            face_mask = read_grid_face_mask(obj.data)
        if not face_mask.any():
            msg = "Select faces in Edit Mode first." if self.use_selection else "This object has no grid area yet."
            self.report({"WARNING"}, msg)
            return {"CANCELLED"}

        right, up = tuple(self.view_right), tuple(self.view_up)
        if not any(right) or not any(up):
            right, up = DEFAULT_VIEW_RIGHT, DEFAULT_VIEW_UP

        use_edge = self.align == "EDGE" and min(self.align_edge) >= 0
        try:
            result = solve_sticker_grid(
                obj,
                face_mask,
                view_right=right,
                view_up=up,
                method=self.method,
                rotation=self.rotation,
                flip_u=self.flip_u,
                flip_v=self.flip_v,
                align_edge=tuple(self.align_edge) if use_edge else None,
                edge_axis=self.edge_axis,
            )
        except ValueError as exc:
            self.report({"WARNING"}, str(exc))
            return {"CANCELLED"}

        props = obj.hue_sticker_grid
        props.has_grid = True
        props.method, props.rotation = self.method, self.rotation
        props.flip_u, props.flip_v = self.flip_u, self.flip_v
        props.align = "EDGE" if result.edge_aligned else "VIEW"
        props.edge_axis = self.edge_axis
        props.align_edge = tuple(self.align_edge) if result.edge_aligned else (-1, -1)
        props.face_count = result.face_count
        props.island_count = result.island_count
        props.flipped_faces = result.flipped_faces
        props.failed_islands = result.failed_islands
        props.closed_loops = result.closed_loops
        props.solve_ms = result.solve_ms
        invalidate_overlay(obj)

        if result.failed_islands:
            self.report(
                {"WARNING"},
                f"Could not flatten {result.failed_islands} part(s); used a flat view projection there. "
                "Mark seams to help the unwrap.",
            )
        elif result.closed_loops:
            self.report(
                {"WARNING"},
                "The selection wraps all the way around, so the grid is badly stretched. "
                "Mark a seam where the grid may be cut.",
            )
        elif result.flipped_faces:
            self.report(
                {"WARNING"},
                f"Grid folds over itself on {result.flipped_faces} face(s). "
                "Closed loops (e.g. around a cylinder) need a marked seam.",
            )
        elif use_edge and not result.edge_aligned:
            self.report({"WARNING"}, "The active edge isn't on the grid area; aligned to the view instead.")
        else:
            self.report({"INFO"}, f"Grid on {result.face_count} faces ({result.solve_ms:.0f} ms).")
        return {"FINISHED"}


class HUE_OT_clear_sticker_grid(BaseOperator):
    """Remove the sticker grid from the active object"""

    bl_idname = "hue.clear_sticker_grid"
    bl_label = "Clear Sticker Grid"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return _has_grid(context.active_object)

    def execute(self, context):
        obj = context.active_object
        with ensure_object_mode(obj):
            remove_grid_attributes(obj.data)
            obj.data.update()
        obj.hue_sticker_grid.has_grid = False
        invalidate_overlay(obj)
        return {"FINISHED"}


class HUE_OT_select_sticker_grid_faces(BaseOperator):
    """Select the faces that make up the sticker grid area"""

    bl_idname = "hue.select_sticker_grid_faces"
    bl_label = "Select Grid Area"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "EDIT_MESH" and _has_grid(context.active_object)

    def execute(self, context):
        mesh = context.active_object.data
        bm = bmesh.from_edit_mesh(mesh)
        layer = bm.faces.layers.bool.get(GRID_FACE_ATTR)
        if layer is None:
            return {"CANCELLED"}
        for f in bm.faces:
            f.select_set(bool(f[layer]) and not f.hide)
        bm.select_flush_mode()
        bmesh.update_edit_mesh(mesh, loop_triangles=False, destructive=False)
        return {"FINISHED"}


# ——————————————————————————————————————————————————————————————————————
# MARK: OVERLAY
# ——————————————————————————————————————————————————————————————————————

_DRAW_IS_LINEAR = bpy.app.version >= (5, 0, 0)


def _draw_color(rgb, alpha):
    if _DRAW_IS_LINEAR:
        rgb = tuple(_srgb_to_linear(c) for c in rgb)
    return (*rgb, alpha)


_COLOR_MINOR = _draw_color((0.85, 0.85, 0.85), 0.35)
_COLOR_AXIS_U = _draw_color((1.0, 0.25, 0.3), 0.95)   # v = 0 line, runs along U
_COLOR_AXIS_V = _draw_color((0.45, 0.9, 0.2), 0.95)   # u = 0 line, runs along V
_COLOR_BOUNDARY = _draw_color((1.0, 0.75, 0.2), 0.9)

_handle = None
_cache: dict[int, tuple[tuple, list]] = {}
_geometry_version: dict[int, int] = {}


def invalidate_overlay(obj=None) -> None:
    if obj is None:
        _cache.clear()
    else:
        _cache.pop(obj.session_uid, None)
    for window in bpy.context.window_manager.windows if bpy.context.window_manager else ():
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


def _get_entry(obj):
    """Cached ``(key, batches, lines)`` for *obj*, rebuilt on geometry / cell-size / mode changes."""
    props = obj.hue_sticker_grid
    uid = obj.session_uid
    # Same surface and height as the pen draws on (see sticker_pen_utilities.grid_overlay_lines).
    lift = overlay_lift(sticker_offset(find_sticker_object(obj)))
    key = (obj.data.as_pointer(), obj.mode, round(props.cell_size, 9), round(lift, 9), _geometry_version.get(uid, 0))
    cached = _cache.get(uid)
    if cached is not None and cached[0] == key:
        return cached
    try:
        mapper = GridMapper(obj, bpy.context.view_layer.depsgraph)
    except ValueError:
        _cache[uid] = (key, [], None)
        return _cache[uid]
    lines = grid_overlay_lines(mapper, props.cell_size, lift)
    batches = []
    shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
    for arr, color, width in (
        (lines.minor, _COLOR_MINOR, 1.0),
        (lines.boundary, _COLOR_BOUNDARY, 2.0),
        (lines.axis_u, _COLOR_AXIS_U, 2.0),
        (lines.axis_v, _COLOR_AXIS_V, 2.0),
    ):
        if len(arr):
            batches.append((batch_for_shader(shader, "LINES", {"pos": arr}), color, width))
    _cache[uid] = (key, batches, lines)
    return _cache[uid]


def _draw_overlay():
    context = bpy.context
    space = context.space_data
    if space is None or space.type != "VIEW_3D" or not space.overlay.show_overlays:
        return
    objects = [
        o for o in context.visible_objects
        if o.type == "MESH" and getattr(o, "hue_sticker_grid", None) is not None
        and o.hue_sticker_grid.has_grid and o.hue_sticker_grid.show_grid
    ]
    if not objects:
        return

    shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
    shader.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
    gpu.state.blend_set("ALPHA")
    gpu.state.depth_test_set("LESS_EQUAL")
    gpu.state.depth_mask_set(False)
    try:
        for obj in objects:
            try:
                entry = _get_entry(obj)
            except Exception:  # never break viewport drawing
                continue
            if not entry or not entry[1]:
                continue
            with gpu.matrix.push_pop():
                gpu.matrix.multiply_matrix(obj.matrix_world)
                for batch, color, width in entry[1]:
                    shader.uniform_float("lineWidth", width)
                    shader.uniform_float("color", color)
                    batch.draw(shader)
    finally:
        gpu.state.depth_mask_set(True)
        gpu.state.depth_test_set("NONE")
        gpu.state.blend_set("NONE")


@persistent
def _on_depsgraph_update(_scene, depsgraph):
    for update in depsgraph.updates:
        ident = update.id
        if isinstance(ident, bpy.types.Object) and update.is_updated_geometry:
            uid = ident.original.session_uid
            _geometry_version[uid] = _geometry_version.get(uid, 0) + 1


@persistent
def _on_reset(*_args):
    _cache.clear()
    _geometry_version.clear()


def register_overlay():
    global _handle
    if _handle is None:
        _handle = bpy.types.SpaceView3D.draw_handler_add(_draw_overlay, (), "WINDOW", "POST_VIEW")
    if _on_depsgraph_update not in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.append(_on_depsgraph_update)
    for handlers in (bpy.app.handlers.load_post, bpy.app.handlers.undo_post, bpy.app.handlers.redo_post):
        if _on_reset not in handlers:
            handlers.append(_on_reset)


def unregister_overlay():
    global _handle
    if _handle is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_handle, "WINDOW")
        _handle = None
    if _on_depsgraph_update in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.remove(_on_depsgraph_update)
    for handlers in (bpy.app.handlers.load_post, bpy.app.handlers.undo_post, bpy.app.handlers.redo_post):
        if _on_reset in handlers:
            handlers.remove(_on_reset)
    _cache.clear()
    _geometry_version.clear()
