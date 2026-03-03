# MC Input Generator Example

`generate_bsa_cylindrical_mcnp.py` creates a cylindrical phantom MCNP input from the local `mcnp_input/BSA.in` template without modifying the `BNCTDosimetry` package.

## Basic usage

Run it from the repository root:

```bash
python examples/mc_input_generator/generate_bsa_cylindrical_mcnp.py \
  examples/cylindrical_phantom_generator/mask_patient.nii.gz \
  --output-dir examples/mc_input_generator/generated_case \
  --patient-radius-mm 100 \
  --cylinder-height-mm 240 \
  --tumour-radius-mm 20 \
  --tumour-depth-mm 25 \
  --mesh-sx 100 \
  --mesh-sy 100 \
  --mesh-sz 120
```

This writes:

- `mask_*.nii.gz`
- `SIM_mask.nii.gz`
- `mcnp.in`
- `case_summary.json`
- `bounding_box.json` when bbox cropping is enabled

## Bounding box behavior

By default, the script computes the tight bounding box of `mask_patient` and crops the exported lattice to remove unnecessary air before writing `SIM_mask.nii.gz` and `mcnp.in`.

Useful options:

- `--bbox-padding-voxels N` keeps `N` voxels of margin around the patient after cropping.
- `--no-crop-to-patient-bbox` disables the crop.
- `--shape NX NY NZ` lets you start from a larger lattice; the default bbox crop will then reduce it.

Note: if `--shape` is omitted, the script already builds the smallest rectangular box that contains the cylinder at the reference voxel spacing, so bbox cropping usually will not reduce it further.

## Coarser mesh tally

The geometry lattice keeps the reference-image voxel spacing. The FMESH tally can be made coarser by setting smaller `--mesh-sx`, `--mesh-sy`, and `--mesh-sz` values than the exported geometry dimensions.

Example with a deliberately oversized geometry that is cropped before export:

```bash
python examples/mc_input_generator/generate_bsa_cylindrical_mcnp.py \
  examples/cylindrical_phantom_generator/mask_patient.nii.gz \
  --output-dir /tmp/mc_case \
  --shape 260 260 260 \
  --bbox-padding-voxels 2 \
  --tumour-depth-mm 25 \
  --mesh-sx 100 \
  --mesh-sy 100 \
  --mesh-sz 120
```

For the full argument list:

```bash
python examples/mc_input_generator/generate_bsa_cylindrical_mcnp.py --help
```
