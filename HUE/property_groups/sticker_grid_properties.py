# Copyright (C) 2026 Clonephaze
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Per-object sticker grid settings (``Object.hue_sticker_grid``)."""

import bpy

from ..utilities.sticker_grid_utilities import UNWRAP_METHOD_ITEMS


def _redraw_viewports(_self, context):
    wm = context.window_manager if context else bpy.context.window_manager
    for window in wm.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


def _get_corner_radius(self):
    from ..utilities.sticker_pen_utilities import selected_corner_radius

    obj = self.id_data
    return selected_corner_radius(obj)[1] if obj.type == "MESH" else 0.0


def _set_corner_radius(self, value):
    from ..utilities.sticker_pen_utilities import set_selected_corner_radius

    obj = self.id_data
    if obj.type == "MESH":
        set_selected_corner_radius(obj, value)
        obj.update_tag()


def _sticker_modifiers(obj):
    from ..utilities import sticker_nodes

    names = (sticker_nodes.CAGE_MODIFIER_NAME, sticker_nodes.SHAPE_MODIFIER_NAME)
    return [m for m in (obj.modifiers.get(n) for n in names) if m is not None and m.node_group is not None]


def _get_offset(self):
    from ..utilities import sticker_nodes

    for mod in _sticker_modifiers(self.id_data):
        try:
            return sticker_nodes.get_modifier_input(mod, "Offset")
        except (KeyError, AttributeError):
            continue
    return sticker_nodes.DEFAULT_OFFSET


def _set_offset(self, value):
    from ..utilities import sticker_nodes

    obj = self.id_data
    for mod in _sticker_modifiers(obj):
        try:
            sticker_nodes.set_modifier_input(mod, "Offset", value)
        except (KeyError, AttributeError):
            continue
    obj.update_tag()


class StickerGridProperties(bpy.types.PropertyGroup):
    has_grid: bpy.props.BoolProperty(name="Has Grid", default=False)

    show_grid: bpy.props.BoolProperty(
        name="Show Grid",
        description="Draw the sticker grid in the viewport",
        default=True,
        update=_redraw_viewports,
    )
    cell_size: bpy.props.FloatProperty(
        name="Cell Size",
        description="Grid spacing in world units on the surface. Display/snapping only; never re-solves the grid",
        default=0.1,
        min=1e-4,
        soft_min=0.001,
        soft_max=10.0,
        subtype="DISTANCE",
        unit="LENGTH",
        precision=3,
        update=_redraw_viewports,
    )

    # Sticker objects: rounding of the selected points (stored per vertex in ``hue_corner_radius``).
    corner_radius: bpy.props.FloatProperty(
        name="Corner Radius",
        description="Round the selected sticker points' corners by this distance (world units, 0 = sharp)",
        min=0.0,
        soft_max=1.0,
        step=1,
        precision=3,
        subtype="DISTANCE",
        unit="LENGTH",
        get=_get_corner_radius,
        set=_set_corner_radius,
    )

    surface_offset: bpy.props.FloatProperty(
        name="Offset",
        description="Lift sticker shapes off the surface by this distance (world units) to avoid z-fighting",
        min=0.0,
        soft_max=0.1,
        step=0.1,
        precision=4,
        subtype="DISTANCE",
        unit="LENGTH",
        get=_get_offset,
        set=_set_offset,
    )

    # Last solve settings, reused by "Recreate from View".
    method: bpy.props.EnumProperty(name="Unwrap Method", items=UNWRAP_METHOD_ITEMS, default="CONFORMAL")
    rotation: bpy.props.FloatProperty(name="Rotation", subtype="ANGLE", default=0.0)
    flip_u: bpy.props.BoolProperty(name="Flip U", default=False)
    flip_v: bpy.props.BoolProperty(name="Flip V", default=False)
    align: bpy.props.EnumProperty(
        name="Align",
        items=[("VIEW", "View", ""), ("EDGE", "Active Edge", "")],
        default="VIEW",
    )
    edge_axis: bpy.props.EnumProperty(name="Edge Axis", items=[("U", "U", ""), ("V", "V", "")], default="U")
    align_edge: bpy.props.IntVectorProperty(name="Align Edge", size=2, default=(-1, -1))

    # Diagnostics from the last solve.
    face_count: bpy.props.IntProperty(name="Faces", default=0)
    island_count: bpy.props.IntProperty(name="Islands", default=0)
    flipped_faces: bpy.props.IntProperty(name="Flipped Faces", default=0)
    failed_islands: bpy.props.IntProperty(name="Failed Islands", default=0)
    closed_loops: bpy.props.IntProperty(name="Closed Loops", default=0)
    solve_ms: bpy.props.FloatProperty(name="Solve Time (ms)", default=0.0)
