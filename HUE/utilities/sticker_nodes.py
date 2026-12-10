# Copyright (C) 2026 Clonephaze
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Geometry Nodes trees for sticker objects, built with nodebpy (the Python is the source of truth).

Sticker vertices are ordinary 3D positions (host-local) on the host surface, so they edit like any
mesh. Two modifiers keep the shapes on the surface:

* **Cage** (``HUE Sticker Cage``) moves each vertex to the nearest point of the grid area, lifted by
  *Offset*. Same topology, so Edit Mode shows the vertices there (``show_on_cage``); a vertex dragged
  off the surface snaps back onto it.
* **Shape** (``HUE Sticker Shape``) flattens the mesh into grid ``(u, v)`` space (world units), rounds
  corners by the per-vertex ``hue_corner_radius`` attribute (native Mesh Bevel node), subdivides so
  long edges and big fills follow the curvature, then lays everything back onto the surface.

*Offset* and corner radii are in world units, whatever the host's scale.
"""

from __future__ import annotations

import bpy

from .sticker_grid_utilities import GRID_FACE_ATTR, GRID_UV_ATTR

CAGE_TREE_NAME = "HUE Sticker Cage"
SHAPE_TREE_NAME = "HUE Sticker Shape"
CAGE_MODIFIER_NAME = "HUE Sticker Cage"
SHAPE_MODIFIER_NAME = "HUE Sticker Shape"

CORNER_RADIUS_ATTR = "hue_corner_radius"
DEFAULT_OFFSET = 0.004  # world units
# Phong tessellation shape factor (Boubekeur & Alexa's 3/4): how far stickers follow the host's
# smooth shading instead of its flat faces. Shared with ``sticker_pen_utilities.smooth_surface_point``.
SMOOTH_SHAPE = 0.75

# Bump when a tree changes, so files made with an older HUE get their trees rebuilt.
TREE_VERSION = 5
_VERSION_KEY = "hue_tree_version"


def _nodebpy_geometry():
    """``nodebpy.geometry``. Installed as an extension, Blender installs the bundled wheel; loaded as a
    legacy add-on (e.g. from a Script Directory during development) the manifest's wheels are ignored,
    so fall back to importing straight from the .whl (pure Python, zip-importable)."""
    try:
        from nodebpy import geometry
    except ModuleNotFoundError:
        import sys
        from pathlib import Path

        wheels = sorted((Path(__file__).resolve().parent.parent / "wheels").glob("nodebpy-*.whl"))
        if not wheels:
            raise
        sys.path.append(str(wheels[-1]))
        from nodebpy import geometry
    return geometry


def _grid_area(g, host_object):
    """``(geometry, normal)``: the host's grid faces in the sticker object's space, and its corner
    normals captured on the whole host (deleting the other faces would bend those along the edge)."""
    host = g.ObjectInfo(host_object, transform_space="RELATIVE")
    captured = g.CaptureAttribute.corner(host.o.geometry)
    normal = captured.items.vector(g.Normal().o.normal, "Normal")
    is_grid = g.NamedAttribute.boolean(GRID_FACE_ATTR)
    grid = g.DeleteGeometry(captured.o.geometry, ~is_grid.o.attribute, domain="FACE")
    return grid, normal.output


def _lift(g, normal, offset):
    """Local vector along *normal* that is *offset* long in world space (hosts are often scaled)."""
    world = g.ObjectInfo(g.SelfObject(), transform_space="ORIGINAL").o.transform
    unit = normal.normalize()
    world_length = unit.transform_direction(world).length()
    return unit * (offset / world_length.max(1e-12))


def _smooth_surface(g, sample, n):
    """``(position, normal)`` on the host's smooth shaded surface at a sample point.

    *sample(field)* samples a face-corner field at the point, interpolated (Sample UV / Nearest
    Surface); *n* is the host's corner normal field. Phong tessellation, kept linear in the corners so it can be interpolated:
    ``Σ wᵢ((p − vᵢ)·nᵢ)nᵢ = Σₖ pₖ·S(nₖn) − S((v·n)n)``. Same maths as
    ``sticker_pen_utilities.smooth_surface_point``: lifted along the interpolated corner normal,
    never below the flat face; flat faces and sharp edges (corner normal = face normal) stay flat.
    """
    position = g.Position().o.position
    flat = sample(position)
    axes = g.SeparateXYZ(flat)
    n_xyz = g.SeparateXYZ(n)
    projected = (
        sample(n.scale(n_xyz.o.x)).scale(axes.o.x)
        + sample(n.scale(n_xyz.o.y)).scale(axes.o.y)
        + sample(n.scale(n_xyz.o.z)).scale(axes.o.z)
        - sample(n.scale(position.dot(n)))
    )
    normal = sample(n).normalize()
    height = (-projected.dot(normal) * SMOOTH_SHAPE).max(0.0)
    return flat + normal.scale(height), normal


def _stamp(tree) -> None:
    tree[_VERSION_KEY] = TREE_VERSION


def _is_current(name: str) -> bool:
    tree = bpy.data.node_groups.get(name)
    return tree is not None and tree.get(_VERSION_KEY) == TREE_VERSION


def build_cage_tree() -> bpy.types.GeometryNodeTree:
    g = _nodebpy_geometry()

    with g.tree(CAGE_TREE_NAME, clear=True, is_modifier=True) as tree:
        geo = tree.inputs.geometry("Geometry")
        host = tree.inputs.object("Host")
        offset = tree.inputs.float("Offset", DEFAULT_OFFSET, min_value=0.0, subtype="DISTANCE")

        grid, host_normal = _grid_area(g, host)

        def sample(field):
            return g.SampleNearestSurface(grid, field, sample_position=g.Position(), data_type="FLOAT_VECTOR").o.value

        surface, normal = _smooth_surface(g, sample, host_normal)
        position = surface + _lift(g, normal, offset)
        g.SetPosition(geo, position=position) >> tree.outputs.geometry("Geometry")
    _stamp(tree.tree)
    return tree.tree


def build_shape_tree() -> bpy.types.GeometryNodeTree:
    g = _nodebpy_geometry()

    with g.tree(SHAPE_TREE_NAME, clear=True, is_modifier=True) as tree:
        geo = tree.inputs.geometry("Geometry")
        host = tree.inputs.object("Host")
        offset = tree.inputs.float("Offset", DEFAULT_OFFSET, min_value=0.0, subtype="DISTANCE")
        segments = tree.inputs.integer("Corner Segments", 6, min_value=1, max_value=64)
        detail = tree.inputs.integer("Surface Detail", 4, min_value=0, max_value=6)

        grid, host_normal = _grid_area(g, host)
        grid_uv = g.NamedAttribute.vector(GRID_UV_ATTR).o.attribute

        # Flatten: each vertex goes to the grid (u, v) of its nearest surface point (world units).
        uv = g.SampleNearestSurface(grid, grid_uv, sample_position=g.Position(), data_type="FLOAT_VECTOR")
        uv_xyz = g.SeparateXYZ(uv.o.value)
        flat = g.SetPosition(geo, position=g.CombineXYZ(uv_xyz.o.x, uv_xyz.o.y, 0.0))

        radius = g.NamedAttribute.float(CORNER_RADIUS_ATTR).o.attribute
        rounded = g.MeshBevel(
            flat,
            selection=radius > 0.0,
            affect_kind="Vertices",
            offset=radius,
            segments=segments,
        )
        # Beauty triangles first: subdividing an n-gon directly makes long fan quads that cut under the host.
        tris = g.Triangulate(rounded.o.mesh, quad_method="Beauty", n_gon_method="Beauty")
        dense = g.SubdivideMesh(tris, level=detail)

        # Back onto the surface.
        def sample(field):
            return g.SampleUVSurface.vector(grid, field, grid_uv, g.Position()).o.value

        on_grid = g.SampleUVSurface.vector(grid, g.Position(), grid_uv, g.Position()).o.is_valid
        surface, normal = _smooth_surface(g, sample, host_normal)
        position = surface + _lift(g, normal, offset)
        g.SetPosition(dense, on_grid, position) >> tree.outputs.geometry("Geometry")
    _stamp(tree.tree)
    return tree.tree


def ensure_sticker_trees() -> tuple[bpy.types.GeometryNodeTree, bpy.types.GeometryNodeTree]:
    """The cage and shape trees, built (or rebuilt after an update) on first use."""
    cage = bpy.data.node_groups[CAGE_TREE_NAME] if _is_current(CAGE_TREE_NAME) else build_cage_tree()
    shape = bpy.data.node_groups[SHAPE_TREE_NAME] if _is_current(SHAPE_TREE_NAME) else build_shape_tree()
    return cage, shape


def _input_identifiers(tree) -> dict[str, str]:
    return {
        item.name: item.identifier
        for item in tree.interface.items_tree
        if item.item_type == "SOCKET" and item.in_out == "INPUT"
    }


def input_identifier(tree, name: str) -> str | None:
    return _input_identifiers(tree).get(name)


def _modifier_input(mod: bpy.types.NodesModifier, name: str):
    # Blender 5: modifier inputs live on mod.properties.inputs, not as ID properties.
    return getattr(mod.properties.inputs, _input_identifiers(mod.node_group)[name])


def set_modifier_input(mod: bpy.types.NodesModifier, name: str, value) -> None:
    _modifier_input(mod, name).value = value


def get_modifier_input(mod: bpy.types.NodesModifier, name: str):
    return _modifier_input(mod, name).value
