# Copyright 2022 Istituto Nazionale di Fisica Nucleare
#
# SPDX-License-Identifier: EUPL-1.2

import os
import sys
from pathlib import Path

# Allow importing the local BNCTDosimetry package when running this script directly.
sys.path.append(
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "BNCTDosimetry",
    )
)

import argparse
import pandas as pd
from dose.bnct import dose_components, sum_dose_components


def parse_args():
    parser = argparse.ArgumentParser(
        description="Sum weighted BNCT dose component maps across treatment fractions."
    )
    parser.add_argument(
        "fractions_path",
        type=Path,
        help="Path to the folder containing NIfTI dose components for each fraction.",
    )
    parser.add_argument(
        "fraction_file",
        type=Path,
        help="CSV file with one row per fraction and columns: w, B10, N14, n, g.",
    )
    parser.add_argument(
        "-tn",
        "--time_normalization",
        type=float,
        default=1.0,
        help="Optional normalization factor to transform dose rate into [Gy]/[min].",
    )
    parser.add_argument(
        "-o",
        "--output_path",
        type=Path,
        default=Path("."),
        help="Directory where output component maps will be saved (default: current directory).",
    )
    return parser.parse_args()


def validate_inputs(fractions_path, fraction_file, fraction_df):
    if not fractions_path.is_dir():
        raise NotADirectoryError(
            f"fractions_path is not a directory: {fractions_path}"
        )
    if not fraction_file.is_file():
        raise FileNotFoundError(f"fraction_file does not exist: {fraction_file}")

    # Keep CSV schema checks explicit: `w` is the weight column and dose component
    # names come from `dose.bnct.dose_components`.
    required_columns = {"w", *dose_components}
    missing_columns = required_columns.difference(fraction_df.columns)
    if missing_columns:
        raise ValueError(
            "fraction_file is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )

    # `numpy.average(..., weights=w)` requires a non-zero total weight.
    weight_sum = fraction_df["w"].sum()
    if weight_sum == 0:
        raise ValueError("The sum of weights in column 'w' must be non-zero.")

    # Fail early if any referenced component map is missing on disk.
    missing_files = []
    for component in dose_components:
        for rel_path in fraction_df[component]:
            component_path = fractions_path / rel_path
            if not component_path.is_file():
                missing_files.append(str(component_path))

    if missing_files:
        preview = "\n".join(missing_files[:5])
        extra = len(missing_files) - 5
        if extra > 0:
            preview = f"{preview}\n... and {extra} more"
        raise FileNotFoundError(
            "Some component files referenced by fraction_file were not found:\n"
            f"{preview}"
        )

if __name__ == "__main__":
    args = parse_args()
    fraction_df = pd.read_csv(args.fraction_file)
    validate_inputs(args.fractions_path, args.fraction_file, fraction_df)

    # Make sure destination exists so nibabel can write one file per component.
    args.output_path.mkdir(parents=True, exist_ok=True)

    sum_dose_components(
        str(args.fractions_path),
        fraction_df,
        args.time_normalization,
        str(args.output_path),
    )
