# Geo-Stickers — Spec (Grid-First)

Geo-Stickers will let artists draw vector shapes (lines, filled shapes, 2D booleans, vertex-color
gradients) that conform to a mesh surface. The first attempt tried to build all of that at once and
became slow and confusing, so the branch was reset to **one deliverable: a sticker grid the user is
fully in control of.** Drawing, layers, booleans and baking come back later, built on this grid.

Target: Blender **5.3.0+** (`blender_manifest.toml`), bundled `nodebpy` wheel kept for the later
Geometry Nodes stages.

---

## 1. Creating the Grid

| Step | Behavior |
| :--- | :--- |
| **Area** | Exactly the faces selected in Edit Mode. No angle-threshold flood fill; grow the selection with Blender's own tools (Select Linked, Grow, Similar). Hidden faces are ignored. |
| **Flatten** | Blender's built-in `uv.unwrap` (default `CONFORMAL`; `ANGLE_BASED` / `MINIMUM_STRETCH` selectable) into a temporary UV map. The user's UV maps, active UV map and selection are restored afterwards. |
| **Seams** | The user's marked seams are respected. Closed selections (a full ring around a cylinder) need a seam; HUE warns when the flatten folds over itself (flipped faces) or fails (degenerate island). |
| **Orientation** | Derived from the viewport at creation: view **right = +U**, view **up = +V**. Each flattened island is rotated (orthogonal Procrustes fit, weighted by how much each face faces the viewer) so its grid matches what the user sees. |
| **Scale** | Grid coordinates are **world units on the surface** (island scale = √(3D area / flattened area)). |
| **Origin** | `(0, 0)` = area-weighted center of the selection. |
| **Align to edge** | If the active element is an edge (Edge select mode), the grid turns so that edge runs along **U** (or **V**, redo panel). Of the edge's two directions, the one closer to the view's axis is used, so the grid turns at most 90° and still reads left→right / bottom→top. Falls back to the view (with a warning) if the edge isn't on the grid area. The edge is remembered for *Recreate*. |
| **Adjust (F9 / redo panel)** | Unwrap method, Align (View / Active Edge), edge axis, extra rotation, flip U, flip V — re-solves instantly. Rotation and flips are applied after alignment. |
| **Redo later** | *Recreate from View* re-solves the stored area from the current viewport at any time. Future drawings are stored in grid `(u, v)` coordinates, so they **re-align to the new grid** (a square stays a square in grid cells). |

One grid per host object; recreating replaces it.

## 2. Data on the Host Mesh

| Attribute | Domain | Type | Purpose |
| :--- | :--- | :--- | :--- |
| `.hue_grid_uv` | `CORNER` | `FLOAT_VECTOR` | `(u, v, 0)` grid coordinates in world units. Dot-prefixed + non-`FLOAT2` so it never appears in the UV Maps list. |
| `.hue_grid_face` | `FACE` | `BOOLEAN` | Which faces belong to the grid area. |

`Object.hue_sticker_grid` stores: `has_grid`, `show_grid`, `cell_size` (world units, display/snap
only — changing it never re-solves), the last unwrap method / rotation / flips, and solve
diagnostics (faces, islands, flipped faces, solve time).

## 3. Grid Overlay

* Persistent `POST_VIEW` draw handler (like a Blender overlay): drawn for every visible object with
  a grid and **Show Grid** on, in Object and Edit Mode; respects the viewport's *Overlays* toggle.
* Lines are iso-contours of `u` and `v` at multiples of `cell_size`, extracted per triangle in numpy
  and cached as GPU batches. The cache is invalidated by geometry edits (depsgraph), cell-size
  changes and re-solves — not every frame. Object transforms are applied at draw time.
* `u = 0` / `v = 0` axes drawn red / green, grid-area boundary drawn brighter. When cells are too
  dense to display, every *n*-th line is shown.

## 4. Performance Targets (tested)

* Grid creation **< 100 ms** for a ~5k-face selection.
* Overlay rebuild (cache miss) **< 50 ms** for the same patch.

## 5. Module Layout

```text
HUE/
├── utilities/sticker_grid_utilities.py        # solve (unwrap → align → scale) + contour extraction
├── operators/sticker_grid.py                  # create / clear / select-area operators + overlay handler
├── property_groups/sticker_grid_properties.py # Object.hue_sticker_grid
└── ui/tools_panel/sticker_grid_tool_panel.py  # "Sticker Grid" sidebar panel
Tests/test_sticker_grid.py
```

## 6. Later Stages (not in scope now)

1. Snapping vertices / a draw tool to the grid (`(u, v)`-stored shapes).
2. Lines with thickness & filled shapes (Geometry Nodes via `nodebpy`).
3. Stable 2D booleans.
4. Vertex-color fills & gradients in grid space.
