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
  does not require an OpenGL render context;
- `aligned_patient_3d_pyvista.gltf`, an interactive PyVista-built 3D scene that
  can be opened by GLTF viewers or reloaded in PyVista;
- `aligned_patient_3d_paraview.vtm`, a ParaView-readable VTK multiblock scene
  for publication-quality rendering and high-resolution image export;
- `aligned_patient_3d_stl/`, separate STL surfaces for each named object,
  useful if ParaView's interactive LOD renderer reports Viskores warnings;
- `aligned_patient_3d.png` when optional PyVista rendering dependencies are
  installed and available in the current environment.

The reusable static 3D helper is:

```python
from BNCTDosimetry.mcgenerator import plot_patient_entry_alignment_3d_matplotlib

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
from BNCTDosimetry.mcgenerator import plot_patient_entry_alignment_3d_pyvista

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
