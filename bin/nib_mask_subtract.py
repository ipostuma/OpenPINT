# Copyright 2022 Istituto Nazionale di Fisica Nucleare
#
# SPDX-License-Identifier: EUPL-1.2

import sys
import os
from pathlib import Path
import argparse
import numpy as np

# Allow imports when running this file directly from `bin/`.
sys.path.append(
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "BNCTDosimetry",
    )
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Subtract one mask from another (mask1 \\ mask2)."
    )
    parser.add_argument(
        "mask1",
        type=Path,
        help="Path to mask1 (base mask from which mask2 will be removed).",
    )
    parser.add_argument(
        "mask2",
        type=Path,
        help="Path to mask2 (region to remove from mask1).",
    )
    parser.add_argument(
        "-o",
        "--output_path",
        type=Path,
        default=Path("."),
        help="Directory where the output mask will be saved (default: current directory).",
    )
    return parser.parse_args()


def validate_inputs(mask1_path, mask2_path):
    if not mask1_path.is_file():
        raise FileNotFoundError(f"mask1 does not exist: {mask1_path}")
    if not mask2_path.is_file():
        raise FileNotFoundError(f"mask2 does not exist: {mask2_path}")

    # Import here so `--help` works even when nibabel is not installed.
    import nibabel as nib

    mask1_nii = nib.load(str(mask1_path))
    mask2_nii = nib.load(str(mask2_path))

    # Subtraction is voxel-wise, so masks must share the same array shape.
    if mask1_nii.shape != mask2_nii.shape:
        raise ValueError(
            f"Mask shape mismatch: mask1 {mask1_nii.shape} vs mask2 {mask2_nii.shape}."
        )

    # Require same spatial mapping to avoid subtracting masks on different grids.
    if not np.allclose(mask1_nii.affine, mask2_nii.affine):
        raise ValueError(
            "Mask affine mismatch: mask1 and mask2 are not defined in the same space."
        )


def main():
    args = parse_args()
    validate_inputs(args.mask1, args.mask2)

    from dose.io.mask import subtract

    # Ensure destination exists before writing the resulting shell mask.
    args.output_path.mkdir(parents=True, exist_ok=True)

    subtract(
        str(args.mask1),
        str(args.mask2),
        str(args.output_path),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
