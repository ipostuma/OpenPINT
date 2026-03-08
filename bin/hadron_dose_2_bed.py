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
        description="Resample hadron dose to CT space and convert it to BED."
    )
    parser.add_argument(
        "hadron_dose_path",
        type=Path,
        help="Path to the NIfTI file containing the hadron dose map.",
    )
    parser.add_argument(
        "orig_ct_path",
        type=Path,
        help="Path to the original CT NIfTI image used as target geometry.",
    )
    parser.add_argument(
        "fractions",
        type=int,
        help="Number of fractions used in the BED model.",
    )
    parser.add_argument(
        "ab",
        type=float,
        help="Alpha/Beta ratio for the BED model.",
    )
    parser.add_argument(
        "-o",
        "--output_path",
        type=Path,
        default=Path("."),
        help="Output directory for the generated BED NIfTI (default: current directory).",
    )
    return parser.parse_args()


def validate_args(args):
    if not args.hadron_dose_path.is_file():
        raise FileNotFoundError(
            f"hadron_dose_path does not exist: {args.hadron_dose_path}"
        )
    if not args.orig_ct_path.is_file():
        raise FileNotFoundError(f"orig_ct_path does not exist: {args.orig_ct_path}")
    if args.fractions <= 0:
        raise ValueError("fractions must be > 0.")
    if args.ab <= 0:
        raise ValueError("ab must be > 0.")


def main():
    args = parse_args()
    validate_args(args)

    # Import after parsing so `--help` works even when scientific dependencies
    # (nibabel/skimage) are not available in the current environment.
    from dose.hadron import dose2BED

    # Ensure output directory exists before writing the BED map.
    args.output_path.mkdir(parents=True, exist_ok=True)

    dose2BED(
        str(args.hadron_dose_path),
        str(args.orig_ct_path),
        args.ab,
        args.fractions,
        str(args.output_path),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
