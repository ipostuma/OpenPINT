# Patient Rotation Example

This example creates a cylindrical phantom with its axis along Z and a tumour
centroid 2 cm inside the skin along +Y. It then computes:

- the GTV centroid in RAS millimetres;
- the closest patient-surface point to that centroid;
- the MCNP rigid transform that places the selected skin/surface point at the
  beam port `(0, 0, 54)` cm and aligns the skin-to-tumour direction with a beam
  axis along +Z.

The GTV centroid is the mean physical coordinate of all foreground GTV voxels.
The candidate entry surface is derived from the external patient mask as the
inner boundary shell. The selected skin-entry point is the exposed physical
surface point nearest to the GTV centroid, and the treatment direction is always
defined as `normalize(GTV centroid - skin entry)`. Coordinates are computed in
NIfTI RAS millimetres first, converted to the centered MCNP local frame in
centimetres for the transform card, and written to MCNP in centimetres. Future
entry restrictions can be added by intersecting the candidate surface with an
allowed-entry mask before the nearest-point search.

The phantom is written with a positive-diagonal affine. This is required by the
MCNP local-coordinate conversion used by the positioning utilities.

Run from the repository root:

```bash
python3 examples/patient_rotation/generate_patient_rotation_mcnp.py
```

To regenerate figures without overwriting an existing case, use a separate
output directory:

```bash
python3 examples/patient_rotation/generate_patient_rotation_mcnp.py \
  --output-dir /tmp/openpint_patient_rotation
```

Or open and run:

```text
examples/patient_rotation/patient_rotation.ipynb
```

The notebook uses PyVista/VTK for the 3D geometry visualization. Install the
optional visualization dependency if needed:

```bash
pip install pyvista
```

For richer interactive rendering in some notebook frontends, also install:

```bash
pip install trame
```

Generated files are written to `examples/patient_rotation/generated_case/`,
including `mcnp.in`, NIfTI masks, `CT.nii.gz`, `SIM_mask.nii.gz`, and
`case_summary.json`. The script also writes improved beam-alignment figures to
`examples/patient_rotation/generated_case/beam_alignment/`:

- `point_definition.png` and `.pdf`;
- `aligned_patient_at_beam_port.png` and `.pdf`;
- `aligned_patient_3d_matplotlib.png` and `.pdf`, a static 3D fallback that
  does not require an OpenGL render context and is regenerated even when
  PyVista rendering succeeds;
- `aligned_patient_3d_pyvista.gltf`, an interactive PyVista-built 3D scene that
  can be opened by GLTF viewers or reloaded in PyVista;
- `aligned_patient_3d_paraview.vtm`, a ParaView-readable VTK multiblock scene
  for publication-quality rendering and high-resolution image export;
- `aligned_patient_3d_stl/`, separate STL surfaces for each named object,
  useful if ParaView's interactive LOD renderer reports Viskores warnings;
- `aligned_patient_3d.png` when optional PyVista rendering dependencies are
  installed and available in the current environment.

### Figure conventions

The Matplotlib 3D view shows only the skin and GTV surfaces by default, together
with the positioning markers and beam annotations. The patient-body, brain,
and bone surfaces are omitted from this view and its legend.

All positioning figures use translucent red for the GTV, a black circle with a
white outline for its centroid, a blue diamond with a black outline for the
selected skin-entry point, and cyan for the skin-to-GTV segment. Only the
aligned views identify the entry point as coincident with the beam port.
Labels are placed outside the anatomy and connected to the true point locations
by leader lines. Spatial axes are in centimetres with equal physical aspect
ratios.

In the Matplotlib and PyVista 3D views, the markers and cyan segment are drawn
as foreground projections so transparent surfaces cannot hide them. Their
positions are projected from the unchanged 3D coordinates on every redraw;
they are not moved toward the camera. Their visibility therefore does not
indicate that the centroid lies on the external surface. Marker sizes are
display sizes, not anatomical dimensions. The underlying 3D surfaces and
positioning calculations are unchanged.

PyVista's screen-space annotations are part of the rendered view and PNG, not
the GLTF or ParaView/STL geometry exports. The GLTF retains the physical point
meshes and cyan connecting segment, but a separate viewer controls their
visibility and styling. ParaView/STL blocks likewise require viewer-side styles.

On macOS the script skips the PyVista screenshot by default because an OpenGL
context may be unavailable during headless execution. To request it from an
environment with working VTK/OpenGL rendering:

```bash
PYVISTA_ENABLE_3D_RENDER=1 python3 examples/patient_rotation/generate_patient_rotation_mcnp.py \
  --output-dir /tmp/openpint_patient_rotation
```

Check the terminal for any skipped-rendering messages. A Matplotlib export does
not imply that the PyVista PNG was also regenerated; an older PNG in an existing
output directory may remain unchanged if that backend is skipped.

The manuscript uses `point_definition.png` and
`aligned_patient_at_beam_port.png`, copied respectively to
`new_overleaf/figures/patient_rotation_point_definition.png` and
`new_overleaf/figures/patient_rotation_aligned_patient_at_beam_port.png`.
Refresh these assets from the same verified run when updating the figures.

The reusable static 3D helper is:

```python
from OpenPINT.mcgenerator import plot_patient_entry_alignment_3d_matplotlib

plot_patient_entry_alignment_3d_matplotlib(
    mask_images=mask_images,
    ct_img=ct_img,
    positioning=positioning,
    output_png="beam_alignment/aligned_patient_3d_matplotlib.png",
)
```

The optional PyVista helper uses the same geometry and can be used where
VTK/OpenGL rendering is available:

```python
from OpenPINT.mcgenerator import plot_patient_entry_alignment_3d_pyvista

plot_patient_entry_alignment_3d_pyvista(
    mask_images=mask_images,
    ct_img=ct_img,
    positioning=positioning,
    output_png="beam_alignment/aligned_patient_3d.png",
    output_gltf="beam_alignment/aligned_patient_3d_pyvista.gltf",
)
```

For publication images, the recommended workflow is to open
`aligned_patient_3d_paraview.vtm` in ParaView, assign colours/opacities to the
named blocks, set camera and clipping planes, then export a high-resolution
PNG/TIFF from ParaView. If ParaView emits Viskores level-of-detail warnings,
open the separate STL files in `aligned_patient_3d_stl/` instead, or disable
interactive LOD rendering in ParaView.
