# OpenPINT Examples

This directory contains the example workflows associated with
the OpenPINT — Open-source Planning for Isoeffective Nuclear Treatments
research manuscript. The full benchmark data and downstream workflows are
distributed separately in the supplementary archive.

## Find examples by software layer

The [Zenodo supplementary record](https://zenodo.org/records/20734774) supplies
the `mc_input_generator/pub_sim/` benchmark directory, which is not included in
the public GitHub repository. For access to the restricted record, use the
supplementary-material access link supplied with the manuscript.

All example paths in the table are relative to `examples/`, either in the
repository or after extracting the supplementary archive.

| Layer or result | Where to start | Distribution |
| --- | --- | --- |
| Input preparation | [Cylindrical phantom](cylindrical_phantom_generator/cylindrical_patient.ipynb), [MCNP input generation](mc_input_generator/README.md), and [patient positioning](patient_rotation/README.md) | Public repository; generated data are also supplied in the archive. |
| Transport-output decoding | `mc_input_generator/pub_sim/build_pub_sim_tps_eval.py`, which invokes repository script [`bin/sim_result_2_nifti.py`](../bin/sim_result_2_nifti.py) | Benchmark workflow and transport outputs in the supplementary archive; conversion tool in the repository. |
| Analysis | `mc_input_generator/pub_sim/tps_eval/pub_sim_tps_eval.ipynb`: dose maps, weighting, brain-limited irradiation times, DVHs, and gamma summaries | Supplementary archive. |
| Final manuscript comparisons | `mc_input_generator/pub_sim/final_reference_comparison/`: comparison CSVs and figures | Supplementary archive. |

**MCNP is not required for decoding or analysis of the supplied transport
outputs.** It is required only to repeat the transport simulations. Start with
the supplementary README for environment setup, a single-case conversion
command, notebook/manifest path adaptation, and expected outputs. Saved CSVs
and figures can be inspected without executing the workflows. The `tps_eval`
notebook illustrates the processing chain; the final manuscript comparisons
cover a broader benchmark and are provided separately.

## Directory layout

- `cylindrical_phantom_generator/`: notebook-generated cylindrical phantom masks
  used as reusable input geometry examples.
- `mc_input_generator/`: MCNP input-generation examples, local MCNP templates,
  material definitions, and kerma-factor plots. The supplementary archive also
  supplies generated NIfTI masks and the `pub_sim/` benchmark simulation dataset
  used for the manuscript.
- `patient_rotation/`: geometric patient-positioning example, including the
  script and notebook used to compute the skin-entry point, beam alignment
  transform, MCNP input, and publication figures.

## Relationship to the manuscript

The main paper validates the MCNP input and dosimetric post-processing core of
OpenPINT using the cylindrical phantom benchmark. The archived
`mc_input_generator/pub_sim/` directory
contains the transport outputs, converted NIfTI component maps, summary CSV
files, and plots behind the manuscript's dose-comparison figures and tables.

The patient-positioning example is included to document an additional workflow
component that is part of OpenPINT but is not the main quantitative validation
endpoint of the paper. It demonstrates patient-surface extraction, GTV centroid
definition, beam-entry selection, rigid transform generation, and MCNP transform
card export.

## Reuse notes

The files are intended for reproducibility and method inspection. MCNP transport
outputs and NIfTI dose maps can be large, so downstream users should work from a
local copy of the archive rather than directly inside a synchronized cloud
folder. The scripts assume they are run from the repository root unless stated
otherwise in the subdirectory README files.
