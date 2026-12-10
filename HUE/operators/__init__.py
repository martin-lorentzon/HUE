# Copyright (C) 2024 Kai Fardreamer <tojynick@protonmail.com>
# Copyright (C) 2026 Clonephaze
#
# SPDX-License-Identifier: GPL-3.0-or-later

import bpy

from . import (
    add_color_by_position,
    add_random_color,
    attribute_transfer,
    color_adjustments,
    color_by_selection,
    display_vertex_colors,
    open_documentation,
    palette_io,
    pick_color,
    reset_vertex_colors,
    simple_fill,
    smooth_vertex_colors,
    sticker_grid,
    sticker_pen,
    symmetrize_vertex_colors,
)

classes = [
    display_vertex_colors.HUE_OT_display_vertex_colors,
    display_vertex_colors.HUE_OT_enable_rgb_display,

    add_random_color.HUE_OT_add_random_color,
    add_random_color.HUE_OT_add_random_color_by_object,
    open_documentation.HUE_OT_open_documentation,
    open_documentation.HUE_OT_open_bug_report,
    open_documentation.HUE_OT_open_review,
    reset_vertex_colors.HUE_OT_reset_color,

    add_color_by_position.HUE_OT_add_color_by_position,
    add_color_by_position.HUE_OT_reset_color_by_position_gradient,

    simple_fill.HUE_OT_simple_fill,
    simple_fill.HUE_OT_add_preset_color,
    simple_fill.HUE_OT_remove_preset_color,
    simple_fill.HUE_OT_new_palette,
    simple_fill.HUE_OT_rename_palette,
    simple_fill.HUE_OT_delete_palette,
    simple_fill.HUE_OT_use_preset_color,

    pick_color.HUE_OT_pick_color,

    palette_io.HUE_OT_import_palette,
    palette_io.HUE_OT_export_palette,
    palette_io.HUE_OT_sort_palette,
    palette_io.HUE_OT_merge_close_colors,
    palette_io.HUE_OT_restore_merged_colors,
    palette_io.HUE_MT_sort_palette_fill,
    palette_io.HUE_MT_sort_palette_random,

    smooth_vertex_colors.HUE_OT_smooth_vertex_colors,

    color_by_selection.HUE_OT_color_by_selection,

    color_adjustments.HUE_OT_color_adjustments,

    attribute_transfer.HUE_OT_attribute_transfer,

    symmetrize_vertex_colors.HUE_OT_symmetrize_vertex_colors,

    sticker_grid.HUE_OT_create_sticker_grid,
    sticker_grid.HUE_OT_clear_sticker_grid,
    sticker_grid.HUE_OT_select_sticker_grid_faces,

    sticker_pen.HUE_OT_sticker_pen,
]


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    sticker_grid.register_overlay()


def unregister():
    pick_color.cancel_running()
    sticker_grid.unregister_overlay()
    for cls in classes:
        bpy.utils.unregister_class(cls)
