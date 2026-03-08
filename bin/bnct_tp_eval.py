# Copyright 2022 Istituto Nazionale di Fisica Nucleare
#
# SPDX-License-Identifier: EUPL-1.2

import sys
from pathlib import Path
import argparse
import numpy as np

# Allow imports when running this file directly from `bin/`.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate BNCT treatment metrics from an Excel plan."
    )
    parser.add_argument(
        "plan_path",
        type=Path,
        help="Path to patient Excel plan file.",
    )
    parser.add_argument(
        "-d",
        "--dose_max_oar",
        "--dose_max_OAR",
        type=float,
        default=None,
        help="Optional override for Dmax limit [Gy] used for all OARs.",
    )
    parser.add_argument(
        "--rbe-weights",
        type=float,
        nargs=4,
        metavar=("BORO", "THN", "FASTN", "G"),
        default=[3.8, 3.2, 3.2, 1.0],
        help="RBE weights used for equivalent-dose rate (default: 3.8 3.2 3.2 1.0).",
    )
    parser.add_argument(
        "--isoe-boron",
        type=float,
        default=52.5,
        help="Boron concentration used for IsoE tumor dose [ppm].",
    )
    parser.add_argument(
        "--fractions",
        type=int,
        default=2,
        help="Number of treatment fractions for IsoE calculations.",
    )
    parser.add_argument(
        "--isoe-param",
        type=str,
        default="invivo_HN",
        help="IsoE radiobiological parameter set name.",
    )
    parser.add_argument(
        "--tcp-param",
        type=str,
        default="HN_Rwigema_Gonzalez",
        help="TCP parameter set name.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Print additional plan and dose statistics.",
    )
    return parser.parse_args()


def first_scalar(value):
    """Return the first scalar when Numpy indexing yields an array."""
    return float(np.asarray(value).reshape(-1)[0])


def get_limiting_oar_from_dmax(patient, rbe_weights, dose_max_override=None):
    # Populate OAR dose-rate maps used for irradiation-time estimation.
    patient.get_dose_rate_OAR_eq(rbe_weights)

    candidates = []
    for oar_name, dose_rate in patient.point_dose_rate_OAR.items():
        dmax_limit = dose_max_override
        if dmax_limit is None:
            dmax_limit = patient.limit_dose_OAR.get(oar_name, {}).get("max")

        if dmax_limit is None:
            continue
        if dose_rate <= 0:
            continue

        candidates.append((dmax_limit / dose_rate, oar_name, dmax_limit))

    if not candidates:
        raise ValueError(
            "No valid OAR Dmax constraint found. Add OAR max_dose values in the plan "
            "or pass --dose_max_oar."
        )

    irr_time, oar_name, dmax_limit = min(candidates, key=lambda x: x[0])
    oar_point = patient.point_dose_max_OAR[oar_name]
    return irr_time, oar_name, oar_point, dmax_limit


def main(args):
    # Import here so `--help` works even if optional runtime dependencies
    # (e.g. imaging/scientific packages) are not installed in the environment.
    from BNCTDosimetry.treatment import BNCT

    plan_path = args.plan_path.expanduser()
    if not plan_path.is_file():
        raise FileNotFoundError(f"Plan file not found: {plan_path}")

    patient = BNCT.from_excel(str(plan_path))

    if args.verbose:
        patient.verbose()

    irr_time, oar, poar, dmax_limit = get_limiting_oar_from_dmax(
        patient,
        tuple(args.rbe_weights),
        dose_max_override=args.dose_max_oar,
    )
    # Persist selected irradiation time so helper methods relying on this state
    # (e.g. healthy tissue summaries) are consistent with this evaluation.
    patient.irradiation_time = irr_time

    print(
        "maximum dose limit of {} Gy reached in {}\nreached in {:1.4f} min".format(
            dmax_limit,
            oar,
            irr_time,
        )
    )

    # Convert dose-rate components [Gy/min] to total dose [Gy] at the limiting OAR point.
    # B10 contribution is scaled with the OAR boron concentration, not with a hard-coded value.
    oar_boron = patient.OAR_boron[oar]
    b10 = first_scalar(patient.dose["B10"].get_fdata()[poar]) * irr_time * oar_boron
    n14 = first_scalar(patient.dose["N14"].get_fdata()[poar]) * irr_time
    fast_n = first_scalar(patient.dose["n"].get_fdata()[poar]) * irr_time
    gamma = first_scalar(patient.dose["g"].get_fdata()[poar]) * irr_time

    print("Dose components [Gy]")
    print("{:>10} {:>10} {:>10} {:>10}".format("B10", "N14", "n", "g"))
    print("{:10.4f} {:10.4f} {:10.4f} {:10.4f}".format(
        b10,
        n14,
        fast_n,
        gamma,
    ))

    isoe = patient.get_isoeffective_dose(
        b_conc=args.isoe_boron,
        n=args.fractions,
        RB_param=args.isoe_param,
        irr_time=irr_time,
    )

    print("Maximum isoeffective dose {:1.4f} GyIsoE".format(isoe.max()))

    if args.verbose:
        patient.get_isoeffective_dose_dict(verbose=True)

    tcp_dict = patient.get_TCP(args.tcp_param, plot=False)

    for k, v in tcp_dict.items():
        print("{:<28} : {:1.4f}".format(k, v))

    if args.verbose:
        patient.get_isoeffective_HT_dict(verbose=True, irr_time=irr_time)

    return 0


if __name__ == "__main__":
    raise SystemExit(main(parse_args()))
