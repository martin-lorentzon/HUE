# Copyright (C) 2026 Clonephaze
#
# SPDX-License-Identifier: GPL-3.0-or-later

from bpy.types import Panel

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

        info = layout.column(align=True)
        info.scale_y = 0.8
        info.label(text=f"{props.face_count} faces · {props.island_count} island(s) · {props.solve_ms:.0f} ms")
        if props.failed_islands:
            info.label(text=f"{props.failed_islands} part(s) failed to flatten", icon="ERROR")
        elif props.closed_loops:
            info.label(text="Wraps around: mark a seam", icon="ERROR")
        elif props.flipped_faces:
            info.label(text=f"Folds on {props.flipped_faces} face(s): mark a seam", icon="ERROR")
