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
