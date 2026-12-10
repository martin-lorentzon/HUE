# Copyright (C) 2026 Clonephaze
#
# SPDX-License-Identifier: GPL-3.0-or-later

from bpy.types import Panel

from ...utilities import sticker_nodes
from ...utilities.sticker_pen_utilities import resolve_pen_target, selected_corner_radius, sticker_host
from ..base_panel_info import BasePanelInfo


class HUE_PT_sticker_grid_tool_panel(BasePanelInfo, Panel):
    bl_label = "Sticker Grid"
    bl_idname = "HUE_PT_sticker_grid_tool_panel"
    bl_parent_id = "HUE_PT_tools_panel"
    bl_options = {"DEFAULT_CLOSED"}
    bl_order = 6

    def draw(self, context):
        layout = self.layout
        obj = context.active_object
        if obj is None or obj.type != "MESH":
            layout.label(text="Select a mesh object.", icon="INFO")
            return

        if sticker_host(obj) is not None:
            self._draw_sticker(context, obj)
            return

        props = obj.hue_sticker_grid
        in_edit = context.mode == "EDIT_MESH"

        col = layout.column(align=True)
        if in_edit:
            row = col.row(align=True)
            row.scale_y = 1.3
            op = row.operator("hue.create_sticker_grid", text="Create Grid from Selection", icon="MESH_GRID")
            op.use_selection = True
        else:
            col.label(text="Select faces in Edit Mode to create a grid.", icon="INFO")
        col.label(text="U/V follow the view's right/up.", icon="VIEW_CAMERA")
        col.label(text="Or: make an edge active (Edge select) to align to it.", icon="EDGESEL")

        if not props.has_grid:
            return

        layout.separator()
        row = layout.row(align=True)
        row.prop(props, "show_grid", text="", icon="HIDE_OFF" if props.show_grid else "HIDE_ON")
        row.prop(props, "cell_size")

        col = layout.column(align=True)
        recreate_text = "Recreate (Edge-Aligned)" if props.align == "EDGE" else "Recreate from View"
        op = col.operator("hue.create_sticker_grid", text=recreate_text, icon="FILE_REFRESH")
        op.use_selection = False
        if in_edit:
            col.operator("hue.select_sticker_grid_faces", icon="RESTRICT_SELECT_OFF")
        col.operator("hue.clear_sticker_grid", icon="TRASH")

        self._draw_pen(context, layout)

        info = layout.column(align=True)
        info.scale_y = 0.8
        info.label(text=f"{props.face_count} faces · {props.island_count} island(s) · {props.solve_ms:.0f} ms")
        if props.failed_islands:
            info.label(text=f"{props.failed_islands} part(s) failed to flatten", icon="ERROR")
        elif props.closed_loops:
            info.label(text="Wraps around: mark a seam", icon="ERROR")
        elif props.flipped_faces:
            info.label(text=f"Folds on {props.flipped_faces} face(s): mark a seam", icon="ERROR")

    @staticmethod
    def _draw_pen(context, layout):
        host, sticker = resolve_pen_target(context.active_object)
        if host is None:
            return
        layout.separator()
        row = layout.row(align=True)
        row.scale_y = 1.3
        row.operator("hue.sticker_pen", text="Sticker Pen", icon="GREASEPENCIL")
        if sticker is None:
            return

        props = sticker.hue_sticker_grid
        col = layout.column(align=True)
        col.use_property_split = True
        col.use_property_decorate = False
        count = selected_corner_radius(sticker)[0]
        row = col.row(align=True)
        row.enabled = count > 0
        row.prop(props, "corner_radius", text=f"Corner Radius ({count})" if count else "Corner Radius")
        col.prop(props, "surface_offset")

        shape = sticker.modifiers.get(sticker_nodes.SHAPE_MODIFIER_NAME)
        if shape is not None and shape.node_group is not None:
            inputs = shape.properties.inputs
            for name in ("Corner Segments", "Surface Detail"):
                ident = sticker_nodes.input_identifier(shape.node_group, name)
                if ident is not None:
                    col.prop(getattr(inputs, ident), "value", text=name)

        info = layout.column(align=True)
        info.scale_y = 0.8
        if not count:
            info.label(text="Click points with the pen (or select them) to round corners.", icon="INFO")
        info.label(text=f"Shapes: {sticker.name} (edit like any mesh)", icon="OBJECT_DATA")

    def _draw_sticker(self, context, obj):
        layout = self.layout
        host = sticker_host(obj)
        layout.label(text=f"Sticker on {host.name}", icon="MESH_GRID")
        self._draw_pen(context, layout)
