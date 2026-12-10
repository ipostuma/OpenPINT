# Patient Rotation Example

This example creates a cylindrical phantom with its axis along Z and a tumour
centroid at the configured position. It then computes:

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
pip install ".[visualization]"
```

For richer interactive rendering in some notebook frontends, also install:

```bash
pip install trame
```

Generated files are written to `examples/patient_rotation/generated_case/`,
including `mcnp.in`, NIfTI masks, `CT.nii.gz`, `SIM_mask.nii.gz`, and
`case_summary.json`. Both the script and notebook write the new 3D figures to
`examples/patient_rotation/generated_case/beam_alignment/`:

- `point_definition.png` and `.pdf`;
- `aligned_patient_at_beam_port.png` and `.pdf`;
- `aligned_patient_3d_pyvista.gltf`, an interactive PyVista-built 3D scene that
  can be opened by GLTF viewers or reloaded in PyVista;
- `aligned_patient_3d_paraview.vtm`, a ParaView-readable VTK multiblock scene
  for publication-quality rendering and high-resolution image export;
- `aligned_patient_3d_stl/`, separate STL surfaces for each named object,
  useful if ParaView's interactive LOD renderer reports Viskores warnings;
- `aligned_patient_3d.png` when optional PyVista rendering dependencies are
  installed and available in the current environment;
- `anatomical.png`, `cutaway.png` and `treatment_alpha_180.png`;
- `treatment_alpha_0.png`, `treatment_alpha_90.png` and
  `treatment_alpha_270.png`, with numbered `comparison_*.png` copies.

The notebook also displays these figures inline. Both workflows require PyVista
and a working graphics backend to generate the 3D figures. The notebook's 2D
figure filenames remain `patient_entry_definition` and
`patient_entry_alignment` in the case directory.

### 3D rendering

Install `pip install ".[visualization]"`. By default the script renders all
three presets and the rotation comparisons. To render just one preset:

```bash
python3 examples/patient_rotation/generate_patient_rotation_mcnp.py --preset treatment
python3 examples/patient_rotation/generate_patient_rotation_mcnp.py --preset anatomical
python3 examples/patient_rotation/generate_patient_rotation_mcnp.py --preset cutaway
```

The default treatment view combines translucent mask surfaces with the tumour,
nominal beam envelope, first surface intersection and dashed internal beam
axis. The dashed line is geometry only: it is not neutron fluence or dose. The
anatomical preset uses GPU CT volume rendering and mask overlays; cutaway clips
the anatomical surfaces through the tumour while leaving the tumour intact.
Use `--ct-rendering surfaces`, `volume` or `hybrid` to override the CT/surface
mix. The cutaway always displays clipped surfaces and omits the CT volume.
`--clip-origin-mm X Y Z` and `--clip-normal X Y Z` set the clipping plane in
the aligned scene; the normal points towards the removed half-space.

The visualization uses **millimetres** in the aligned MCNP frame. NIfTI voxel
centres are transformed through the image affine and existing OpenPINT
positioning transform; OpenPINT's input and MCNP cards retain centimetres. The
positioning API requires a positive-diagonal reference affine; image and mask
affines are otherwise used for their respective geometry. Surface smoothing and
clipping affect display meshes only. CT and masks used for simulation are not
changed. The exported VTK, STL and GLTF coordinates are also in millimetres.

The circular aperture defaults to 60 mm radius, matching surface 603 (`cz 6`,
in cm) of the example BSA template. `--beam-radius-mm` overrides the displayed
nominal aperture and **does not change the MCNP geometry**. Parallel rays are
traced from an upstream plane to the first intersection with the unsmoothed
external patient surface. Rays that miss do not create a footprint. The sampled
footprint and envelope are visual approximations and are not a transport model.
`--beam-length-mm` sets the minimum upstream extent; it is increased if needed
to start outside the patient. The displayed entry is the mesh intersection,
which may differ by about a voxel from the original selected skin voxel centre.
The beam direction is taken directly from positioning; no alignment with the
tumour is assumed by the renderer.

Generate comparable views for several initial patient rotations:

```bash
python3 examples/patient_rotation/generate_patient_rotation_mcnp.py \
  --angles 0 90 270 --output-dir /tmp/openpint-rotations
```

The main `aligned_patient_3d.png` uses the original initial alpha of 180°;
`treatment_alpha_0.png`, etc., follow the requested angles. They share projection,
viewpoint, zoom, colours and image dimensions, with framing based on the union
of patient and beam bounds. The angles are the **initial** alpha inputs to
OpenPINT's positioning calculation, which also applies a corrective rotation to
align the skin-to-tumour vector with the beam. These additional figures do not
alter the generated MCNP input, which remains the 180° configuration.

Use `--angles` followed by no values to skip additional comparisons, or pass
the desired angles. When `--preset` selects a single preset, comparisons use
that preset. The notebook's `comparison_angles` variable provides the same
control.

Example outputs in `visualization_examples/` include anatomical and cutaway
views and treatment views for initial alpha 0°, 90°, 180° and 270°.

Use `--resolution WIDTH HEIGHT`, `--transparent-background`, `--no-axes`,
`--no-annotations` and `--no-legend` to configure a static PNG. Run with
`--interactive` for a native PyVista window: drag to rotate, pan and zoom;
use the checkboxes and sliders to control structure visibility and opacity;
press 1, 2 or 3 for anatomical, treatment and cutaway. Starting with
`--preset cutaway --interactive` also provides a draggable clipping plane.
An explicit `--ct-rendering` selection remains in effect when switching views.

A working VTK/OpenGL backend is required, including for off-screen rendering.
On a machine without one, use the script's `--skip-3d-render` option or set
`generate_3d_figures = False` in the notebook. The PyVista scene and VTK export
require the optional dependencies. A skipped render may leave an old
PNG in an existing output directory, so use a fresh `--output-dir` to verify a
new run. GLTF represents surface scenes only and is omitted for CT volume or
hybrid export; volume data is not included in the VTK/STL mesh export.

The manuscript uses `point_definition.png` and
`aligned_patient_at_beam_port.png`, copied respectively to
`new_overleaf/figures/patient_rotation_point_definition.png` and
`new_overleaf/figures/patient_rotation_aligned_patient_at_beam_port.png`.
Refresh these assets from the same verified run when updating the figures.

The reusable PyVista helper can be used where VTK/OpenGL rendering is available:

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
