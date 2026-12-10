# Copyright (C) 2026 Clonephaze
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Sticker Pen: click on the sticker grid to place points, lines and filled shapes.

The result is ordinary mesh geometry on the host's sticker object (see ``sticker_pen_utilities``):
edit it afterwards with Blender's own tools. Clicking an existing point selects it, so its corner
radius can be set in the Sticker Grid panel while the pen is running.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import bmesh
import bpy
import gpu
import numpy as np
from bpy_extras import view3d_utils
from gpu_extras.batch import batch_for_shader
from mathutils import Vector

from ..utilities import sticker_nodes
from ..utilities.sticker_pen_utilities import (
    SAMPLES_PER_CELL,
    GridMapper,
    add_path,
    constrain_angle,
    create_sticker_object,
    delete_points,
    dissolve_points,
    overlay_lift,
    resolve_pen_target,
    snap_length,
    snap_on_ray,
    snap_to_grid,
    sticker_offset,
)
from .base_operators import BaseOperator

_SNAP_PIXELS = 12.0

_NAVIGATION_EVENTS = {
    "MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE", "WHEELINMOUSE", "WHEELOUTMOUSE",
    "TRACKPADPAN", "TRACKPADZOOM", "MOUSEROTATE", "MOUSESMARTZOOM",
    "NDOF_MOTION", "NDOF_BUTTON_MENU", "NDOF_BUTTON_FIT",
    "NUMPAD_0", "NUMPAD_1", "NUMPAD_2", "NUMPAD_3", "NUMPAD_4", "NUMPAD_5", "NUMPAD_6",
    "NUMPAD_7", "NUMPAD_8", "NUMPAD_9", "NUMPAD_PERIOD", "NUMPAD_SLASH", "NUMPAD_MINUS", "NUMPAD_PLUS",
    "HOME",
}
_MODIFIER_KEYS = {"LEFT_CTRL", "RIGHT_CTRL", "LEFT_SHIFT", "RIGHT_SHIFT", "OSKEY"}

def _color(rgb, alpha=1.0):
    # The 3D view's Python draw handlers take display (sRGB) colours: measured, a linearised
    # Vertex Select (#FF7A00) came out red (#FF3500). Theme colours are sRGB already.
    return (*rgb, alpha)


# Everything the pen draws is a white overlay; only selection takes a colour, read live from the
# theme (3D Viewport ▸ Vertex Select) so the pen matches Edit Mode and custom themes.
_WHITE = _color((1.0, 1.0, 1.0))
_RUBBER = _color((1.0, 1.0, 1.0), 0.6)
_CURSOR = _color((1.0, 1.0, 1.0), 0.7)
_FILL = _color((1.0, 1.0, 1.0), 0.25)
_BADGE_BG = _color((0.11, 0.11, 0.11), 0.95)
_FILL_MAX_STEPS = 24
_NO_LINES = np.zeros((0, 3), dtype=np.float32)  # LINES vertex pairs: none


def _theme():
    """``(selected point colour, point radius in px)`` from the user's theme and UI scale."""
    prefs = bpy.context.preferences
    view = prefs.themes[0].view_3d
    radius = max(1.5, view.vertex_size * prefs.system.pixel_size)
    return _color(tuple(view.vertex_select)), radius


_CIRCLE_SEGMENTS = 16
_UNIT_CIRCLE = [(math.cos(2 * math.pi * i / _CIRCLE_SEGMENTS), math.sin(2 * math.pi * i / _CIRCLE_SEGMENTS))
                for i in range(_CIRCLE_SEGMENTS)]


@dataclass
class _Point:
    """A path point: grid coordinates, plus the sticker vertex it reuses (if any)."""

    uv: tuple[float, float]
    vert: int | None = None


@dataclass
class _Existing:
    index: int
    uv: tuple[float, float]
    local: Vector  # where it is drawn: on the surface, at the overlay height
    select: bool


@dataclass
class _Hover:
    """What the next click would hit."""

    point: _Point
    closes: bool = False     # the first point of the path: fill the shape
    finishes: bool = False   # the last point of the path again: end the open line
    existing: _Existing | None = None


@dataclass
class _Press:
    """Mouse pressed on an existing point: a click or the start of a drag, decided on move/release."""

    existing: _Existing
    mouse: tuple[float, float]


@dataclass
class _Drag:
    """Points being moved (or, with Alt held, given a corner radius)."""

    indices: list[int]
    start_uv: dict[int, tuple[float, float]]
    start_radius: dict[int, float]
    anchor: tuple[float, float]       # grid position of the point under the mouse at the start
    mouse_start: tuple[float, float]  # grid position of the mouse at the start
    grab: bool                        # started with G: a click confirms (else releasing the drag)
    radius: float | None = None       # set while Alt adjusts the corner radius


class HUE_OT_sticker_pen(BaseOperator):
    """Draw on the sticker grid: click to place points, click again to make lines, click the first point to fill the shape. Click existing points to select them"""

    bl_idname = "hue.sticker_pen"
    bl_label = "Sticker Pen"
    bl_options = {"REGISTER", "UNDO", "BLOCKING"}

    @classmethod
    def poll(cls, context):
        if context.area is None or context.area.type != "VIEW_3D":
            return False
        host, _sticker = resolve_pen_target(context.active_object)
        return host is not None

    # ——————————————————————————————————————————————————————————————
    # MARK: Lifecycle
    # ——————————————————————————————————————————————————————————————

    def invoke(self, context, event):
        self._area = context.area
        self._region = next((r for r in context.area.regions if r.type == "WINDOW"), None)
        if self._region is None:
            return {"CANCELLED"}
        self._rv3d = self._region.data

        host, sticker = resolve_pen_target(context.active_object)
        if host.mode == "EDIT":
            bpy.ops.object.mode_set(mode="OBJECT")
        try:
            self._mapper = GridMapper(host)
        except ValueError as exc:
            self.report({"WARNING"}, str(exc))
            return {"CANCELLED"}

        self._host = host
        self._sticker = sticker
        self._cell = host.hue_sticker_grid.cell_size
        self._path: list[_Point] = []
        self._hover: _Hover | None = None
        self._mouse_pos = None
        self._fill_cache: tuple[tuple, np.ndarray] | None = None
        self._memo_token = None  # see _refresh_existing
        self._vert_memo: dict = {}
        self._edge_memo: dict = {}
        self._changed = False
        self._snapping = True
        self._press: _Press | None = None
        self._drag: _Drag | None = None
        # Blender's selection outline would draw the shapes orange/yellow; the pen draws them white.
        self._outline_hidden = None
        if sticker is not None and sticker.select_get():
            sticker.select_set(False)
            self._outline_hidden = sticker
        self._refresh_existing()

        self._handles = [
            bpy.types.SpaceView3D.draw_handler_add(self._draw_lines, (), "WINDOW", "POST_VIEW"),
            bpy.types.SpaceView3D.draw_handler_add(self._draw_points, (), "WINDOW", "POST_PIXEL"),
        ]
        context.window_manager.modal_handler_add(self)
        context.window.cursor_modal_set("CROSSHAIR")
        self._update_hover(event)
        self._update_status(context)
        return {"RUNNING_MODAL"}

    def _finish(self, context):
        for handle in getattr(self, "_handles", ()):
            bpy.types.SpaceView3D.draw_handler_remove(handle, "WINDOW")
        self._handles = []
        hidden = getattr(self, "_outline_hidden", None)
        if hidden is not None:
            try:
                hidden.select_set(True)
            except (ReferenceError, RuntimeError):
                pass  # deleted meanwhile
            self._outline_hidden = None
        context.window.cursor_modal_restore()
        context.workspace.status_text_set(None)
        self._area.header_text_set(None)
        self._area.tag_redraw()

    def cancel(self, context):
        self._finish(context)

    def _done(self, context):
        self._finish(context)
        return {"FINISHED"} if self._changed else {"CANCELLED"}

    # ——————————————————————————————————————————————————————————————
    # MARK: Events
    # ——————————————————————————————————————————————————————————————

    def _over_viewport(self, event) -> bool:
        """True when the mouse is over the 3D view itself, not its sidebar, header or toolbar."""
        x, y = event.mouse_x, event.mouse_y
        for region in self._area.regions:
            inside = region.x <= x < region.x + region.width and region.y <= y < region.y + region.height
            if inside and region.type != "WINDOW" and region.width > 1 and region.height > 1:
                return False
        r = self._region
        return r.x <= x < r.x + r.width and r.y <= y < r.y + r.height

    def modal(self, context, event):
        try:
            return self._modal(context, event)
        except Exception:
            # Blender drops a modal operator that raises without calling cancel(): clean up here, or
            # the overlay, header text and cursor stay behind.
            self._finish(context)
            raise

    def _modal(self, context, event):
        if event.type in _NAVIGATION_EVENTS:
            return {"PASS_THROUGH"}
        if self._drag is not None:
            return self._modal_drag(context, event)

        over = self._over_viewport(event)
        if event.type in {"MOUSEMOVE", "INBETWEEN_MOUSEMOVE"} or event.type in _MODIFIER_KEYS:
            if self._press is not None and over and self._dragged_far(event):
                self._start_drag(context, event, self._press.existing, grab=False, start_mouse=self._press.mouse)
                return {"RUNNING_MODAL"}
            self._update_hover(event if over else None)
            # Let the sidebar (Sticker Grid panel) react while the pen runs.
            return {"RUNNING_MODAL"} if over else {"PASS_THROUGH"}

        if event.type == "LEFTMOUSE" and event.value == "RELEASE" and self._press is not None:
            self._release(context, event)
            self._update_status(context)
            return {"RUNNING_MODAL"}

        if event.type in {"LEFTMOUSE", "RIGHTMOUSE"} and not over:
            return {"PASS_THROUGH"}

        if event.type == "LEFTMOUSE" and event.value in {"PRESS", "DOUBLE_CLICK"}:
            self._update_hover(event)
            self._click(context, event)
        elif event.value != "PRESS":
            return {"RUNNING_MODAL"}
        elif event.type in {"RET", "NUMPAD_ENTER"}:
            self._commit(context, closed=False)
            return self._done(context)
        elif event.type == "SPACE":
            self._commit(context, closed=False)
        elif event.type == "G" and not self._path:
            # Like Blender: G moves the selection; with nothing selected, the point under the mouse.
            hovered = self._hover.existing if self._hover is not None else None
            targets = [e for e in self._existing if e.select] or ([hovered] if hovered else [])
            if targets:
                anchor = hovered if hovered in targets else targets[0]
                self._start_drag(context, event, anchor, grab=True, indices=[e.index for e in targets])
            else:
                self.report({"INFO"}, "Select or point at points to move them.")
        elif event.type in {"BACK_SPACE", "DEL", "X"} or (event.type == "Z" and event.ctrl):
            if self._path:
                self._path.pop()  # while drawing: undo the last point
            elif event.type in {"DEL", "X"}:
                self._edit_points(context, dissolve_points, "dissolve")
            elif event.type == "BACK_SPACE":
                self._edit_points(context, delete_points, "delete")
            self._update_hover(event)
        elif event.type in {"ESC", "RIGHTMOUSE"}:
            if len(self._path) >= 2:
                self._commit(context, closed=False)
            return self._done(context)
        else:
            return {"RUNNING_MODAL"}

        self._update_status(context)
        self._area.tag_redraw()
        return {"RUNNING_MODAL"}

    def _click(self, context, event):
        hover = self._hover
        if hover is None:
            if event.value == "PRESS":
                self.report({"WARNING"}, "Click on the sticker grid area.")
            return

        # Not drawing: pressing a point waits to see whether it is a click (select; Shift / Ctrl:
        # toggle; Alt: draw from it) or a drag (move; Alt: corner radius). Double click draws from it.
        if not self._path and hover.existing is not None:
            if event.value == "DOUBLE_CLICK":
                self._press = None
                self._path.append(hover.point)
            else:
                self._press = _Press(hover.existing, self._mouse(event))
            return
        if event.value == "DOUBLE_CLICK" and not hover.finishes:
            return  # the PRESS of this double click already placed the point

        if hover.closes:
            self._commit(context, closed=True)
        elif hover.finishes:
            self._commit(context, closed=False)
        else:
            self._path.append(hover.point)
        self._update_hover(event)

    def _release(self, context, event):
        """Mouse released on the point it was pressed on, without dragging: a click."""
        existing = self._press.existing
        self._press = None
        if event.alt:
            self._path.append(_Point(existing.uv, existing.index))
        else:
            self._select(context, existing, extend=event.shift or event.ctrl)
        self._update_hover(event)

    def _dragged_far(self, event) -> bool:
        threshold = bpy.context.preferences.inputs.drag_threshold_mouse
        return math.dist(self._mouse(event), self._press.mouse) >= threshold

    def _targets(self) -> list[_Existing]:
        """The points a key acts on: the one under the mouse, else the selected ones."""
        if self._hover is not None and self._hover.existing is not None:
            return [self._hover.existing]
        return [e for e in self._existing if e.select]

    # ——————————————————————————————————————————————————————————————
    # MARK: Moving points & corner radius
    # ——————————————————————————————————————————————————————————————

    def _start_drag(self, context, event, anchor: _Existing, *, grab: bool, indices: list[int] | None = None,
                    start_mouse: tuple[float, float] | None = None):
        """Move points with the mouse (drag, or G). Held Alt sets their corner radius instead.

        *start_mouse*: where the drag began (the press, not where it passed the drag threshold)."""
        self._press = None
        if indices is None:
            # Dragging a selected point moves the selection; an unselected one moves alone.
            if anchor.select:
                indices = [e.index for e in self._existing if e.select]
            else:
                self._select(context, anchor, extend=False)
                indices = [anchor.index]
        by_index = {e.index: e for e in self._existing}
        radius = self._read_radii(indices)
        mouse_uv = self._uv_at(start_mouse or self._mouse(event))
        self._drag = _Drag(
            indices=indices,
            start_uv={i: by_index[i].uv for i in indices if i in by_index},
            start_radius=radius,
            anchor=anchor.uv,
            mouse_start=mouse_uv if mouse_uv is not None else anchor.uv,
            grab=grab,
        )
        self._hover = None
        self._update_drag(event)

    def _modal_drag(self, context, event):
        drag = self._drag
        # Only real moves: in-between events are older positions, and handling each one would let
        # a heavy update fall behind the mouse.
        if event.type == "MOUSEMOVE" or event.type in _MODIFIER_KEYS:
            self._update_drag(event)
        elif event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS":
            self._write_points(dict(drag.start_uv), drag.start_radius)
            self._end_drag(context, event)
        elif (
            (event.type == "LEFTMOUSE" and event.value == ("PRESS" if drag.grab else "RELEASE"))
            or (event.type in {"RET", "NUMPAD_ENTER", "SPACE"} and event.value == "PRESS")
        ):
            self._changed = True
            self._end_drag(context, event)
        return {"RUNNING_MODAL"}

    def _end_drag(self, context, event):
        self._drag = None
        self._update_hover(event)
        self._update_status(context)
        for area in context.screen.areas:
            area.tag_redraw()  # the panel's Corner Radius

    def _mouse_uv(self, event) -> tuple[float, float] | None:
        return self._uv_at(self._mouse(event))

    def _uv_at(self, mouse) -> tuple[float, float] | None:
        """Grid ``(u, v)`` under region position *mouse*; None off the grid."""
        region, rv3d = self._region, self._rv3d
        origin = view3d_utils.region_2d_to_origin_3d(region, rv3d, mouse)
        direction = view3d_utils.region_2d_to_vector_3d(region, rv3d, mouse)
        inv = self._host.matrix_world.inverted()
        return self._mapper.ray_cast(inv @ origin, (inv.to_3x3() @ direction).normalized())

    def _update_drag(self, event):
        drag = self._drag
        self._mouse_pos = self._mouse(event)
        snapping = not event.ctrl
        mouse_uv = self._mouse_uv(event)
        if mouse_uv is None:
            return  # off the grid: keep the last valid state
        if event.alt:
            # Corner radius: points stay where they started; the distance to the mouse is the radius.
            radius = math.dist(mouse_uv, drag.anchor)
            if snapping:
                radius = snap_length(radius, self._cell)
            drag.radius = radius
            self._write_points(dict(drag.start_uv), {i: radius for i in drag.indices})
        else:
            drag.radius = None
            target = (
                drag.anchor[0] + mouse_uv[0] - drag.mouse_start[0],
                drag.anchor[1] + mouse_uv[1] - drag.mouse_start[1],
            )
            if snapping:
                target = snap_to_grid(target, self._cell)
            du, dv = target[0] - drag.anchor[0], target[1] - drag.anchor[1]
            moved = {i: (uv[0] + du, uv[1] + dv) for i, uv in drag.start_uv.items()}
            if not self._mapper.to_surface_many(list(moved.values()))[2].all():
                return  # a point would leave the grid area
            self._write_points(moved, drag.start_radius)
        self._update_status(None)
        self._area.tag_redraw()

    def _read_radii(self, indices) -> dict[int, float]:
        name = sticker_nodes.CORNER_RADIUS_ATTR
        sticker = self._sticker
        if sticker.mode == "EDIT":
            bm = bmesh.from_edit_mesh(sticker.data)
            bm.verts.ensure_lookup_table()
            layer = bm.verts.layers.float.get(name)
            return {i: (bm.verts[i][layer] if layer is not None else 0.0) for i in indices}
        attr = sticker.data.attributes.get(name)
        return {i: (attr.data[i].value if attr is not None else 0.0) for i in indices}

    def _write_points(self, uvs: dict[int, tuple[float, float]], radii: dict[int, float] | None):
        """Put sticker points at grid *uvs* (stored on the flat surface) and set their corner *radii*."""
        name = sticker_nodes.CORNER_RADIUS_ATTR
        sticker = self._sticker
        pos, _normal, ok = self._mapper.to_surface_many(list(uvs.values()), smooth=False)
        positions = {i: Vector(p) for i, p, good in zip(uvs, pos.tolist(), ok) if good}
        if sticker.mode == "EDIT":
            bm = bmesh.from_edit_mesh(sticker.data)
            bm.verts.ensure_lookup_table()
            layer = bm.verts.layers.float.get(name) or bm.verts.layers.float.new(name)
            for i, co in positions.items():
                bm.verts[i].co = co
            for i, r in (radii or {}).items():
                bm.verts[i][layer] = r
            bmesh.update_edit_mesh(sticker.data, loop_triangles=False, destructive=False)
        else:
            mesh = sticker.data
            for i, co in positions.items():
                mesh.vertices[i].co = co
            if radii:
                attr = mesh.attributes.get(name) or mesh.attributes.new(name, "FLOAT", "POINT")
                for i, r in radii.items():
                    attr.data[i].value = r
            mesh.update()
        self._refresh_existing()

    def _edit_points(self, context, edit, verb: str):
        """Dissolve or delete the targeted points (see :meth:`_targets`)."""
        targets = self._targets()
        if not targets:
            self.report({"INFO"}, f"Select or point at points to {verb} them.")
            return
        sticker = self._sticker
        mesh = sticker.data
        if sticker.mode == "EDIT":
            bm = bmesh.from_edit_mesh(mesh)
        else:
            bm = bmesh.new()
            bm.from_mesh(mesh)
        bm.verts.ensure_lookup_table()
        edit(bm, [bm.verts[e.index] for e in targets if e.index < len(bm.verts)])
        if sticker.mode == "EDIT":
            bmesh.update_edit_mesh(mesh)
        else:
            bm.to_mesh(mesh)
            bm.free()
            mesh.update()
        self._changed = True
        self._hover = None
        self._refresh_existing()
        for area in context.screen.areas:
            area.tag_redraw()

    # ——————————————————————————————————————————————————————————————
    # MARK: Existing points & selection
    # ——————————————————————————————————————————————————————————————

    def _offset(self) -> float:
        return sticker_offset(self._sticker)

    def _refresh_existing(self):
        """The sticker's vertices, where the cage shows them, for snapping and selecting.

        Runs on every mouse move of a drag, so vertices and edges that didn't move reuse what the
        last refresh computed: the cost follows what moves, not the sticker's size."""
        self._existing: list[_Existing] = []
        self._edge_lines = _NO_LINES
        sticker = self._sticker
        if sticker is None:
            return
        if sticker.mode == "EDIT":
            bm = bmesh.from_edit_mesh(sticker.data)
            bm.verts.index_update()
            verts = [(v.index, tuple(v.co), v.select) for v in bm.verts if not v.hide]
            edges = [(e.verts[0].index, e.verts[1].index) for e in bm.edges if not e.hide]
        else:
            mesh = sticker.data
            verts = [(v.index, tuple(v.co), v.select) for v in mesh.vertices if not v.hide]
            edges = [tuple(e.vertices) for e in mesh.edges if not e.hide]

        token = (self._cell, overlay_lift(self._offset()))
        if self._memo_token != token:
            self._memo_token, self._vert_memo, self._edge_memo = token, {}, {}

        # Vertices, keyed by position: (grid uv, overlay position) or None off the grid.
        vert_memo = {co: self._vert_memo[co] for _i, co, _s in verts if co in self._vert_memo}
        missing = [co for co in dict.fromkeys(co for _i, co, _s in verts) if co not in vert_memo]
        if missing:
            uvs, found = self._mapper.nearest_uvs(missing)
            local, on_grid = self._surface_points(uvs)
            for co, uv, ok, p in zip(missing, uvs.tolist(), found & on_grid, local.tolist()):
                vert_memo[co] = (tuple(uv), Vector(p)) if ok else None
        self._vert_memo = vert_memo
        for index, co, select in verts:
            entry = vert_memo[co]
            if entry is not None:
                self._existing.append(_Existing(index, entry[0], entry[1], select))

        # The shapes' edges as white lines along the surface (straight in grid space, like the
        # Shape modifier), keyed by their ends' grid positions.
        uv_of = {e.index: e.uv for e in self._existing}
        segments = [(uv_of[a], uv_of[b]) for a, b in edges if a in uv_of and b in uv_of]
        edge_memo = {s: self._edge_memo[s] for s in segments if s in self._edge_memo}
        missing = [s for s in dict.fromkeys(segments) if s not in edge_memo]
        edge_memo.update(zip(missing, self._segment_lines(missing)))
        self._edge_memo = edge_memo
        if edge_memo:
            self._edge_lines = np.concatenate(list(edge_memo.values()))

    def _select(self, context, existing: _Existing, *, extend: bool):
        sticker = self._sticker
        if sticker.mode == "EDIT":
            bm = bmesh.from_edit_mesh(sticker.data)
            bm.verts.ensure_lookup_table()
            target = bm.verts[existing.index]
            state = not target.select if extend else True
            if not extend:
                for v in bm.verts:
                    v.select_set(False)
            target.select_set(state)
            bm.select_flush_mode()
            bmesh.update_edit_mesh(sticker.data, loop_triangles=False, destructive=False)
        else:
            mesh = sticker.data
            target = mesh.vertices[existing.index]
            state = not target.select if extend else True
            if not extend:
                for elem in (*mesh.vertices, *mesh.edges, *mesh.polygons):
                    elem.select = False
            target.select = state
            mesh.update_tag()
        self._changed = True
        # Blender's selection outline would draw the shapes orange/yellow; the pen draws them white.
        self._outline_hidden = None
        if sticker is not None and sticker.select_get():
            sticker.select_set(False)
            self._outline_hidden = sticker
        self._refresh_existing()
        for area in context.screen.areas:
            area.tag_redraw()  # the panel's Corner Radius follows the selection

    # ——————————————————————————————————————————————————————————————
    # MARK: Hover & snapping
    # ——————————————————————————————————————————————————————————————

    def _mouse(self, event) -> tuple[float, float]:
        return (event.mouse_x - self._region.x, event.mouse_y - self._region.y)

    def _screen(self, local: Vector) -> Vector | None:
        world = self._host.matrix_world @ local
        return view3d_utils.location_3d_to_region_2d(self._region, self._rv3d, world)

    def _surface_point(self, uv) -> Vector | None:
        hit = self._mapper.to_surface(*uv)
        if hit is None:
            return None
        pos, normal = hit
        # The overlay height the grid lines use too (above the sticker fill), so everything lines up.
        return pos + self._mapper.world_lift(normal, overlay_lift(self._offset()))

    def _surface_points(self, uvs) -> tuple[np.ndarray, np.ndarray]:
        """:meth:`_surface_point` for ``(N, 2)`` *uvs* at once: ``(N, 3)`` positions and an
        ``(N,)`` mask of the ones on the grid area."""
        pos, normal, ok = self._mapper.to_surface_many(uvs)
        return pos + self._mapper.world_lifts(normal, overlay_lift(self._offset())), ok

    def _nearest(self, mouse, candidates, local_of):
        best, best_d = None, _SNAP_PIXELS
        for item in candidates:
            local = local_of(item)
            p = self._screen(local) if local is not None else None
            if p is None:
                continue
            d = math.dist(p, mouse)
            if d < best_d:
                best, best_d = item, d
        return best

    def _update_hover(self, event):
        self._area.tag_redraw()
        if event is None:
            self._hover = None
            self._mouse_pos = None
            return
        mouse = self._mouse(event)
        self._mouse_pos = mouse
        path = self._path
        drawing = bool(path)
        # While drawing Ctrl turns all snapping off; when not drawing points stay clickable for selecting.
        snapping = not event.ctrl
        self._snapping = snapping

        if path and snapping:
            # Path points first: the first closes the shape, the last ends an open line.
            hit = self._nearest(mouse, list(enumerate(path)), lambda item: self._surface_point(item[1].uv))
            if hit is not None:
                i, point = hit
                self._hover = _Hover(point, closes=i == 0 and len(path) >= 3, finishes=i == len(path) - 1)
                return
        if snapping or not drawing:
            hit = self._nearest(mouse, self._existing, lambda e: e.local)
            if hit is not None:
                self._hover = _Hover(_Point(hit.uv, hit.index), existing=hit)
                return

        region, rv3d = self._region, self._rv3d
        origin = view3d_utils.region_2d_to_origin_3d(region, rv3d, mouse)
        direction = view3d_utils.region_2d_to_vector_3d(region, rv3d, mouse)
        inv = self._host.matrix_world.inverted()
        uv = self._mapper.ray_cast(inv @ origin, (inv.to_3x3() @ direction).normalized())
        if uv is not None:
            if event.shift and path:
                uv = constrain_angle(path[-1].uv, uv)
                if snapping:
                    uv = snap_on_ray(path[-1].uv, uv, self._cell)
            elif snapping:
                uv = snap_to_grid(uv, self._cell)
            if self._mapper.to_surface(*uv) is None:
                uv = None  # snapped off the grid area
        self._hover = _Hover(_Point(uv)) if uv is not None else None

    # ——————————————————————————————————————————————————————————————
    # MARK: Writing geometry
    # ——————————————————————————————————————————————————————————————

    def _commit(self, context, *, closed: bool):
        if not self._path:
            return
        if self._sticker is None:
            self._sticker = create_sticker_object(self._host)

        sticker = self._sticker
        mesh = sticker.data
        edit = sticker.mode == "EDIT"
        if edit:
            bm = bmesh.from_edit_mesh(mesh)
        else:
            bm = bmesh.new()
            bm.from_mesh(mesh)
        bm.verts.ensure_lookup_table()

        points, outward = [], Vector()
        for point in self._path:
            hit = self._mapper.to_surface(*point.uv, smooth=False)  # stored flat; the modifiers smooth
            if hit is not None:
                outward += hit[1]
            if point.vert is not None and point.vert < len(bm.verts):
                points.append(bm.verts[point.vert])
            elif hit is not None:
                points.append(hit[0])
        add_path(bm, points, closed=closed, outward=outward)

        if edit:
            bmesh.update_edit_mesh(mesh)
        else:
            bm.to_mesh(mesh)
            bm.free()
            mesh.update()

        self._path = []
        self._changed = True
        # Blender's selection outline would draw the shapes orange/yellow; the pen draws them white.
        self._outline_hidden = None
        if sticker is not None and sticker.select_get():
            sticker.select_set(False)
            self._outline_hidden = sticker
        self._refresh_existing()
        for area in context.screen.areas:
            area.tag_redraw()

    # ——————————————————————————————————————————————————————————————
    # MARK: Drawing & status
    # ——————————————————————————————————————————————————————————————

    def _update_status(self, context):
        drag = self._drag
        if drag is not None and drag.radius is not None:
            text = f"Corner radius: {drag.radius:.4f} — release Alt: move instead · Ctrl: no snapping · Esc/right-click: cancel"
        elif drag is not None:
            confirm = "Click" if drag.grab else "Release"
            text = f"Moving {len(drag.indices)} point(s) — {confirm}: confirm · Alt: corner radius · Ctrl: no snapping · Esc/right-click: cancel"
        elif not self._path:
            text = (
                "Click: place point · Click point: select (Shift/Ctrl: toggle) · Drag point / G: move "
                "(Alt: corner radius) · X/Delete: dissolve · Backspace: delete · Double-click / Alt+click point: draw from it"
            )
        elif len(self._path) >= 3:
            text = "Click: add point · Click first point: fill shape · Click last point / Space: end line · Backspace: undo point"
        else:
            text = "Click: add point · Click last point / Space: end line · Backspace: undo point"
        self._area.header_text_set(f"Sticker Pen — {text} · Ctrl: no snapping · Shift: 45° · Enter/Esc: done")

    def _polyline(self, uvs) -> np.ndarray:
        """LINES vertex pairs that follow the surface through *uvs* (gaps where it leaves the grid)."""
        lines = self._segment_lines(list(zip(uvs, uvs[1:])))
        return np.concatenate(lines) if lines else _NO_LINES

    def _segment_lines(self, segments) -> list[np.ndarray]:
        """Per grid-space segment ``(a, b)``: ``(2M, 3)`` float32 LINES vertex pairs following the
        surface, sampled all at once (a gap wherever it leaves the grid area)."""
        if not segments:
            return []
        step = max(self._cell * SAMPLES_PER_CELL, 1e-6)  # the grid lines' step too
        counts = [max(1, min(256, math.ceil(math.dist(a, b) / step))) for a, b in segments]
        uvs = np.concatenate([np.linspace(a, b, n + 1) for (a, b), n in zip(segments, counts)])
        pos, ok = self._surface_points(uvs)
        pos = pos.astype(np.float32)
        lines, start = [], 0
        for n in counts:
            p, good = pos[start:start + n + 1], ok[start:start + n + 1]
            start += n + 1
            keep = good[:-1] & good[1:]
            lines.append(np.stack([p[:-1][keep], p[1:][keep]], axis=1).reshape(-1, 3))
        return lines

    def _fill_triangles(self, uvs) -> np.ndarray:
        """Triangles (lifted, local) covering the closed path *uvs*, dense enough to follow the surface."""
        key = tuple(uvs)
        if self._fill_cache is not None and self._fill_cache[0] == key:
            return self._fill_cache[1]
        from mathutils.geometry import tessellate_polygon

        flat = [Vector((u, v, 0.0)) for u, v in uvs]
        points, corners = [], []
        step = self._cell * 0.5
        for ia, ib, ic in tessellate_polygon([flat]):
            a, b, c = flat[ia], flat[ib], flat[ic]
            longest = max((b - a).length, (c - b).length, (a - c).length)
            n = max(1, min(_FILL_MAX_STEPS, math.ceil(longest / max(step, 1e-6))))
            # Barycentric grid: n² small triangles per big one.
            index = {}
            for i in range(n + 1):
                for j in range(n + 1 - i):
                    p = a + (b - a) * (i / n) + (c - a) * (j / n)
                    index[i, j] = len(points)
                    points.append((p.x, p.y))
            for i in range(n):
                for j in range(n - i):
                    for tri in (((i, j), (i + 1, j), (i, j + 1)), ((i + 1, j), (i + 1, j + 1), (i, j + 1))):
                        corners.append([index[k] for k in tri])
        tris = _NO_LINES
        if corners:
            pos, ok = self._surface_points(points)
            corners = np.asarray(corners)
            tris = pos[corners[ok[corners].all(axis=1)]].reshape(-1, 3).astype(np.float32)
        self._fill_cache = (key, tris)
        return tris

    def _draw_lines(self):
        try:
            self._draw_lines_impl()
        except ReferenceError:
            pass  # operator already gone

    def _draw_lines_impl(self):
        if bpy.context.area != self._area:
            return
        uvs = [p.uv for p in self._path]
        hover = self._hover
        lines = [(self._edge_lines, 1.5, _WHITE)]
        fill = _NO_LINES
        if hover is not None and hover.closes:
            fill = self._fill_triangles(uvs)
            lines.append((self._polyline(uvs + [uvs[0]]), 2.0, _WHITE))
        else:
            if len(uvs) >= 2:
                lines.append((self._polyline(uvs), 2.0, _WHITE))
            if uvs and hover is not None and not hover.finishes:
                lines.append((self._polyline([uvs[-1], hover.point.uv]), 1.2, _RUBBER))
        if not len(fill) and not any(len(pairs) for pairs, _w, _c in lines):
            return

        gpu.state.blend_set("ALPHA")
        gpu.state.depth_test_set("LESS_EQUAL")
        gpu.state.depth_mask_set(False)
        with gpu.matrix.push_pop():
            gpu.matrix.multiply_matrix(self._host.matrix_world)
            if len(fill):
                shader = gpu.shader.from_builtin("UNIFORM_COLOR")
                shader.uniform_float("color", _FILL)
                batch_for_shader(shader, "TRIS", {"pos": fill}).draw(shader)
            shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
            shader.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
            for pairs, width, color in lines:
                if len(pairs):
                    shader.uniform_float("lineWidth", width)
                    shader.uniform_float("color", color)
                    batch_for_shader(shader, "LINES", {"pos": pairs}).draw(shader)
        gpu.state.depth_mask_set(True)
        gpu.state.depth_test_set("NONE")
        gpu.state.blend_set("NONE")

    def _draw_points(self):
        try:
            self._draw_points_impl()
        except ReferenceError:
            pass

    def _draw_points_impl(self):
        if bpy.context.area != self._area:
            return
        selected_color, radius = _theme()
        circles: list[tuple[Vector, float, tuple]] = []  # (screen position, radius px, color)

        for e in self._existing:
            p = self._screen(e.local)
            if p is not None:
                circles.append((p, radius, selected_color if e.select else _WHITE))
        for point in self._path:
            local = self._surface_point(point.uv)
            p = self._screen(local) if local is not None else None
            if p is not None:
                circles.append((p, radius, _WHITE))
        hover = self._hover
        if hover is not None and hover.existing is None and not (hover.closes or hover.finishes):
            local = self._surface_point(hover.point.uv)  # where a click would place the new point
            p = self._screen(local) if local is not None else None
            if p is not None:
                circles.append((p, radius, _CURSOR))

        gpu.state.blend_set("ALPHA")
        shader = gpu.shader.from_builtin("UNIFORM_COLOR")
        by_color: dict[tuple, list] = {}
        for p, r, color in circles:
            by_color.setdefault(color, []).extend(_disc(p.x, p.y, r))
        for color, tris in by_color.items():
            shader.uniform_float("color", color)
            batch_for_shader(shader, "TRIS", {"pos": tris}).draw(shader)
        self._draw_badge(hover)
        gpu.state.blend_set("NONE")

    def _draw_badge(self, hover):
        """Figma-style hint by the cursor: ○ closes and fills, + connects the path, arrow selects."""
        if hover is None or self._mouse_pos is None:
            return
        if hover.closes:
            kind = "close"
        elif self._path and hover.point.vert is not None:
            kind = "connect"
        elif not self._path and hover.existing is not None:
            kind = "select"
        else:
            return
        scale = bpy.context.preferences.system.pixel_size
        x = self._mouse_pos[0] + 14 * scale
        y = self._mouse_pos[1] - 14 * scale
        shader = gpu.shader.from_builtin("UNIFORM_COLOR")
        shader.uniform_float("color", _BADGE_BG)
        batch_for_shader(shader, "TRIS", {"pos": _disc(x, y, 7 * scale)}).draw(shader)

        line = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
        line.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
        line.uniform_float("lineWidth", 1.5 * scale)
        line.uniform_float("color", _WHITE)
        r = 3.5 * scale
        if kind == "select":
            # Pointer arrow (tip up-left), like Blender's select icon.
            k = scale
            arrow = [(x - 3 * k, y + 4.5 * k), (x - 3 * k, y - 2.5 * k), (x + 2.5 * k, y + 1 * k)]
            shader.uniform_float("color", _WHITE)
            batch_for_shader(shader, "TRIS", {"pos": arrow}).draw(shader)
            pairs = [(x - 0.5 * k, y - 0.5 * k), (x + 2 * k, y - 4.5 * k)]
        elif kind == "close":
            ring = [(x + r * c, y + r * s) for c, s in _UNIT_CIRCLE]
            pairs = [q for a, b in zip(ring, ring[1:] + ring[:1]) for q in (a, b)]
        else:
            pairs = [(x - r, y), (x + r, y), (x, y - r), (x, y + r)]
        batch_for_shader(line, "LINES", {"pos": pairs}).draw(line)


def _disc(x: float, y: float, r: float) -> list[tuple[float, float]]:
    ring = [(x + r * c, y + r * s) for c, s in _UNIT_CIRCLE]
    return [q for a, b in zip(ring, ring[1:] + ring[:1]) for q in ((x, y), a, b)]
