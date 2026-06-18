# OpenPINT Examples

This directory contains the example workflows and benchmark data associated with
the OpenPINT — Open-source Planning for Isoeffective Nuclear Treatments
research manuscript.

## Directory layout

- `cylindrical_phantom_generator/`: notebook-generated cylindrical phantom masks
  used as reusable input geometry examples.
- `mc_input_generator/`: MCNP input-generation examples, local MCNP templates,
  material definitions, kerma-factor plots, generated NIfTI masks, and the
  `pub_sim/` benchmark simulation dataset used for the manuscript.
- `patient_rotation/`: geometric patient-positioning example, including the
  script and notebook used to compute the skin-entry point, beam alignment
  transform, MCNP input, and publication figures.

## Relationship to the manuscript

The main paper validates the MCNP input and dosimetric post-processing core of
OpenPINT using the cylindrical phantom benchmark. The `pub_sim/` directory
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
