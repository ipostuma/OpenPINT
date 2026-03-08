# Copyright 2022 Istituto Nazionale di Fisica Nucleare
#
# SPDX-License-Identifier: EUPL-1.2

import sys
import os
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

# Allow imports when running this file directly from `bin/`.
sys.path.append(
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "BNCTDosimetry",
    )
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate an organ-at-risk mask by excluding air and listed masks."
    )
    parser.add_argument(
        "ct_path",
        type=Path,
        help="Path to the original CT image [NIfTI format].",
    )
    parser.add_argument(
        "masks_csv",
        type=Path,
        help=(
            "CSV with at least 2 columns: [mask_path, foreground_value]. "
            "Rows identify structures to exclude from the limiting-organ mask."
        ),
    )
    parser.add_argument(
        "-o",
        "--output_path",
        type=Path,
        default=Path("."),
        help="Directory where output will be saved (default: current directory).",
    )
    parser.add_argument(
        "-t",
        "--threshold",
        type=float,
        default=-500.0,
        help="Air threshold in CT units (default: -500). Voxels <= threshold are excluded.",
    )
    parser.add_argument(
        "--test_iter",
        type=int,
        default=None,
        help="Optional test iteration number appended to output filename.",
    )
    return parser.parse_args()


def load_and_validate_masks_csv(masks_csv_path):
    if not masks_csv_path.is_file():
        raise FileNotFoundError(f"masks_csv does not exist: {masks_csv_path}")

    masks_df = pd.read_csv(masks_csv_path)
    if masks_df.shape[1] < 2:
        raise ValueError("masks_csv must contain at least 2 columns.")
    if masks_df.empty:
        raise ValueError("masks_csv is empty.")

    # Column 1: mask path, resolved relative to the CSV directory if needed.
    mask_paths = []
    for raw_path in masks_df.iloc[:, 0]:
        if pd.isna(raw_path):
            raise ValueError("masks_csv contains empty mask paths.")
        mask_path = Path(str(raw_path).strip()).expanduser()
        if not mask_path.is_absolute():
            mask_path = masks_csv_path.parent / mask_path
        if not mask_path.is_file():
            raise FileNotFoundError(f"Mask file listed in CSV was not found: {mask_path}")
        mask_paths.append(mask_path)

    # Column 2: foreground label; keep integer values for downstream formatting.
    foreground_series = pd.to_numeric(masks_df.iloc[:, 1], errors="coerce")
    if foreground_series.isna().any():
        raise ValueError("masks_csv foreground column contains non-numeric values.")
    if not np.all(np.isclose(foreground_series, np.round(foreground_series))):
        raise ValueError("masks_csv foreground values must be integers.")
    foregrounds = np.round(foreground_series).astype(int).tolist()

    return mask_paths, foregrounds


def validate_geometry(ct_path, mask_paths):
    if not ct_path.is_file():
        raise FileNotFoundError(f"ct_path does not exist: {ct_path}")

    # Import here so parsing `--help` does not require imaging dependencies.
    import nibabel as nib

    ct_nii = nib.load(str(ct_path))
    for mask_path in mask_paths:
        mask_nii = nib.load(str(mask_path))
        # `limiting_organ` performs voxel-wise masking, so shape/grid must match CT.
        if mask_nii.shape != ct_nii.shape:
            raise ValueError(
                f"Mask/CT shape mismatch for {mask_path}: "
                f"{mask_nii.shape} vs {ct_nii.shape}."
            )
        if not np.allclose(mask_nii.affine, ct_nii.affine):
            raise ValueError(
                f"Mask/CT affine mismatch for {mask_path}. "
                "Mask is not in the same spatial reference as CT."
            )


def main():
    args = parse_args()
    mask_paths, foregrounds = load_and_validate_masks_csv(args.masks_csv)
    validate_geometry(args.ct_path, mask_paths)

    from dose.io.mask import limiting_organ

    args.output_path.mkdir(parents=True, exist_ok=True)

    # `test_iter` is used as a filename suffix by `limiting_organ`.
    test_iter_suffix = "" if args.test_iter is None else str(args.test_iter)

    limiting_organ(
        str(args.ct_path),
        [str(p) for p in mask_paths],
        foregrounds,
        str(args.output_path),
        args.threshold,
        save=True,
        test_i=test_iter_suffix,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
