# MC Input Generator Example

`generate_bsa_cylindrical_mcnp.py` creates a cylindrical phantom MCNP input from the local `mcnp_input/BSA.in` template without modifying the `OpenPINT` package.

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

## Output parsing and dosimetric analysis

For MCNP simulations, the BNCT dose components are obtained from four component-specific flux mesh tallies. Each tally scores particle fluence on the requested spatial mesh and is converted into a dose-rate contribution using the corresponding energy-dependent kerma factors through the MCNP tally multiplier formalism.

The OpenPINT output parser reads the resulting mesh-tally blocks and converts them into 3D arrays. Four component channels are handled using a fixed semantic convention:

- `B10`: boron dose contribution from the \(^{10}\mathrm{B}(n,\alpha)^{7}\mathrm{Li}\) reaction, expressed per unit concentration of \(^{10}\mathrm{B}\);
- `N14`: nitrogen dose contribution from the \(^{14}\mathrm{N}(n,p)^{14}\mathrm{C}\) reaction;
- `n`: non-capture neutron kerma contribution;
- `g`: photon kerma contribution.

The boron kerma factors used for the `B10` channel are tabulated for 1 ppm of \(^{10}\mathrm{B}\) in the material and were calculated from ENDF/B-VI cross sections and reaction Q-values following the BNCT dosimetry data reported by Goorley et al. The neutron kerma factors used for the `N14` and `n` channels correspond to ICRU 44 brain material and were derived from ICRU Report 63 kerma data using JENDL-3.2 cross sections and Q-values, following the same reference dataset. The photon kerma factors used for the `g` channel correspond to ICRU 44 brain material and were calculated from the NIST photon mass attenuation and mass energy-absorption coefficient data of Hubbell and Seltzer.

The energy-dependent kerma factors currently used by the MCNP input generator are shown below.

![Energy-dependent kerma factors used for the four BNCT dose components](kerma_factors.png)

*Energy-dependent kerma factors used by the MCNP component-specific mesh tallies for the `B10`, `N14`, `n`, and `g` channels.*

Because the kerma conversion is applied directly within the MCNP tallies, the MCNP output is already component-wise kerma-weighted. The Python output-processing layer preserves the four physical dose components separately before boron-concentration scaling, biological weighting, dose summation, or DVH analysis is performed. This allows different biophysical weighting models and boron distributions to be applied during subsequent treatment-planning analysis.