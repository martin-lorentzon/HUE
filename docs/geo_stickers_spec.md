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
| **Redo later** | *Recreate from View* re-solves the stored area from the current viewport at any time. Drawings stay where they are on the surface. |

One grid per host object; recreating replaces it.

## 2. Data on the Host Mesh

| Attribute | Domain | Type | Purpose |
| :--- | :--- | :--- | :--- |
| `.hue_grid_uv` | `CORNER` | `FLOAT2` | `(u, v)` grid coordinates in world units. A UV map so modifiers (e.g. Bevel) carry it onto the faces they add; listed under UV Maps but never made the active or render map. Older files store `FLOAT_VECTOR` `(u, v, 0)`, still read; Recreate converts. |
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

## 4. Sticker Pen (drawing on the grid)

`hue.sticker_pen` (Sticker Grid panel ▸ **Sticker Pen**) is a modal tool. Run it with the host (or its
sticker object) active, in Object Mode or with the sticker object in Edit Mode.

| Input | Action |
| :--- | :--- |
| Click | Place a point. Points snap to grid corners by default. |
| Click again | Adds a point joined to the last one by a line (edge). |
| Click the first point (3+ points) | Closes the loop and fills it (face). |
| Click the last point again / Space | Ends the path as an open line (a single point stays a loose vertex). |
| Click an existing point (not drawing) | Selects it; Shift / Ctrl + click toggles it in the selection. The panel's *Corner Radius* edits the selection while the pen runs. |
| Double-click / Alt + click an existing point | Starts a path from it. While drawing, clicking an existing point connects to it. |
| Ctrl (hold) | No snapping. |
| Shift (hold) | Constrain to 45° steps from the last point (snaps the distance along that ray). |
| Backspace / Ctrl+Z | Remove the last point. |
| Enter / Esc / Right-click | Done (an unfinished path is kept: as a line with Esc/Right-click when it has 2+ points). |

Points are drawn as round dots (existing points grey, selected orange); the preview follows the surface.
Clicks over the sidebar pass through, so the panel stays usable. The session is one undo step.

### Sticker object

Shapes are **regular Blender geometry** — points are vertices, lines edges, fills faces — on one
sticker object per host (`<host>.Stickers`, parented to the host, created on the first stroke). Edit
them in Edit Mode with Blender's own tools.

* Vertices are host-local 3D positions on the surface. Moving them anywhere is safe: the modifiers
  put each one back on the nearest point of the grid area. Recreating the grid keeps shapes where
  they are on the surface.
* `hue_corner_radius` (point, float): corner rounding in **world units**, 0 = sharp. Set it from the
  panel's *Corner Radius* (acts on selected points, in Object or Edit Mode) or *Mesh ▸ Set Attribute*.
* *Offset* (panel) lifts shapes off the host in **world units**, whatever the host's scale (imported
  LDraw parts are often scaled 0.01); it sets both modifiers.
* Two Geometry Nodes modifiers, built from Python with the bundled `nodebpy`
  (`utilities/sticker_nodes.py`, rebuilt when `TREE_VERSION` changes):
  * **HUE Sticker Cage** — moves vertices to the nearest grid-area point (+ offset), topology
    unchanged, *on cage*: Edit Mode shows them on the surface.
  * **HUE Sticker Shape** — flattens to grid `(u, v)` (Sample Nearest Surface of `.hue_grid_uv`),
    rounds corners (native **Mesh Bevel** node, vertex mode), Beauty-triangulates and subdivides
    (*Surface Detail*), then lays it back on the surface (Sample UV Surface) + offset.

Known limit: sticker triangles do not follow the host's facet edges, so across sharp creases they can
dip under the host when *Offset* is small. Cutting along host edges comes with the 2D-boolean stage.

Known bug (open, 2026-12-10): when part of a line/shape goes beyond the grid area, the sticker gets
a long sliver stretching from the shape toward the middle of the grid. Suspected cause, not yet
confirmed: **HUE Sticker Shape**'s Sample UV Surface finds no triangle for `(u, v)` outside the grid
and returns a default position, pulling those vertices toward it. Possible fixes: clamp to the grid
boundary, or drop/clip the geometry outside it.

## 5. Performance Targets (tested)

* Grid creation **< 100 ms** for a ~5k-face selection.
* Overlay rebuild (cache miss) **< 50 ms** for the same patch.

## 6. Module Layout

```text
HUE/
├── utilities/sticker_grid_utilities.py        # solve (unwrap → align → scale) + contour extraction
├── utilities/sticker_pen_utilities.py         # grid <-> surface mapping, snapping, sticker objects, path writing
├── utilities/sticker_nodes.py                 # cage / shape Geometry Nodes trees (nodebpy)
├── operators/sticker_grid.py                  # create / clear / select-area operators + overlay handler
├── operators/sticker_pen.py                   # Sticker Pen modal operator
├── property_groups/sticker_grid_properties.py # Object.hue_sticker_grid
└── ui/tools_panel/sticker_grid_tool_panel.py  # "Sticker Grid" sidebar panel
Tests/test_sticker_grid.py
Tests/test_sticker_pen.py
```

## 7. Later Stages (not in scope now)

1. ~~Draw tool on the grid~~ (Sticker Pen, above). Grid snapping while editing existing vertices.
2. Lines with thickness (open edges render as nothing yet).
3. Stable 2D booleans.
4. Vertex-color fills & gradients in grid space.
