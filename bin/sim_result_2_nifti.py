# Copyright 2022 Istituto Nazionale di Fisica Nucleare
#
# SPDX-License-Identifier: EUPL-1.2

import os
import sys
from pathlib import Path
import argparse

# Allow imports when running this file directly from `bin/`.
sys.path.append(
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "BNCTDosimetry",
    )
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert MC mesh tally output into BNCT NIfTI dose components."
    )
    parser.add_argument(
        "mesh_file_path",
        type=Path,
        help="Path to the MC simulation output mesh file.",
    )
    parser.add_argument(
        "ct_file_path",
        type=Path,
        help="Path to the original CT file (NIfTI) used as output geometry.",
    )
    parser.add_argument(
        "sim_region_shape",
        type=int,
        nargs=3,
        metavar=("NX", "NY", "NZ"),
        help="Shape of the simulated CT sub-volume.",
    )
    parser.add_argument(
        "offset",
        type=int,
        nargs=3,
        metavar=("OX", "OY", "OZ"),
        help="Offset of the simulated box inside the original CT volume.",
    )
    parser.add_argument(
        "-o",
        "--ofile",
        type=Path,
        default=Path("BNCT"),
        help=(
            "Output file prefix (default: BNCT). "
            "Saved files will be named <prefix>_B10.nii.gz, <prefix>_N14.nii.gz, etc."
        ),
    )
    parser.add_argument(
        "--resample-method",
        choices=("nearest", "linear", "cubic"),
        default="cubic",
        help=(
            "Interpolation used to resize the MCNP mesh onto the requested CT "
            "sub-volume grid (default: cubic)."
        ),
    )
    return parser.parse_args()


def validate_args(args):
    if not args.mesh_file_path.is_file():
        raise FileNotFoundError(
            f"mesh_file_path does not exist: {args.mesh_file_path}"
        )
    if not args.ct_file_path.is_file():
        raise FileNotFoundError(f"ct_file_path does not exist: {args.ct_file_path}")

    if any(v <= 0 for v in args.sim_region_shape):
        raise ValueError("sim_region_shape values must all be > 0.")
    if any(v < 0 for v in args.offset):
        raise ValueError("offset values must all be >= 0.")


def main():
    args = parse_args()
    validate_args(args)

    # Import after parsing so `--help` works even without scientific deps.
    from dose.bnct import get_dose_components

    # `ofile` is a prefix; create parent dir if the prefix contains a path.
    args.ofile.parent.mkdir(parents=True, exist_ok=True)

    get_dose_components(
        str(args.mesh_file_path),
        str(args.ct_file_path),
        tuple(args.sim_region_shape),
        tuple(args.offset),
        resample_method=args.resample_method,
        save=True,
        ofile=str(args.ofile),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
