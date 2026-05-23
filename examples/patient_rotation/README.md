# Patient Rotation Example

This example creates a cylindrical phantom with its axis along Z and a tumour
centroid 2 cm inside the skin along +Y. It then computes:

- the GTV centroid in RAS millimetres;
- the closest skin point to that centroid;
- the MCNP rigid transform that places the selected skin/surface point at the
  beam port `(0, 0, 54)` cm and aligns the skin-to-tumour direction with a beam
  axis along +Z.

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
`case_summary.json`.
