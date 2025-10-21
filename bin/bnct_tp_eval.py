# Copyright 2022 Istituto Nazionale di Fisica Nucleare
#
# SPDX-License-Identifier: EUPL-1.2

import sys
import os

sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),"BNCTDosimetry"))

from dose.io.utils import check_path
from treatment import BNCT
import argparse



def main(plan_path, verbose=False):
    patient = BNCT(plan_path)

    if verbose:
        patient.verbose()

    irr_time, oar, poar = patient.get_irradiation_time()

    print("maximum dose of {} reached in {}\nreached in {:1.4f} min".format(
        patient.dose_max_OAR[oar],
        oar,
        irr_time
    ))
    
    print("Dose components [Gy]")
    print("{:>10} {:>10} {:>10} {:>10}".format("B10","N14","n","g"))
    print("{:10.4f} {:10.4f} {:10.4f} {:10.4f}".format(
        patient.dose["B10"].get_fdata()[poar][0]*irr_time*30,
        patient.dose["N14"].get_fdata()[poar][0]*irr_time,
        patient.dose["n"].get_fdata()[poar][0]*irr_time,
        patient.dose["g"].get_fdata()[poar][0]*irr_time,
    ))

    isoe = patient.get_isoeffective_dose(52.5,2,"invivo_HN")

    print("Maximum isoeffective dose {:1.4f} GyIsoE".format(isoe.max()))

    isoe_dict = patient.get_isoeffective_dose_dict(verbose=True)

    tcp_dict = patient.get_TCP("HN_Rwigema_Gonzalez", plot=False)

    for k,v in tcp_dict.items():
        print("{:<28} : {:1.4f}".format(k,v))

    hom_dict = patient.get_isoeffective_HT_dict(verbose=True)

    #for k,v in hom_dict.items():
    #    print("{:<28} : {:1.4f}".format(k,v.max()*irr_time))

    return 0

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("plan_path", type=str, 
        help="Path to patient excel plan file")
    parser.add_argument("-d","--dose_max_OAR", type=float, 
        help="Maximum dose to OAR in Gy")
    args = parser.parse_args()

    plan_path = check_path(args.plan_path,args.plan_path)
    dose_max_OAR = 6
    if args.dose_max_OAR:
        dose_max_OAR = args.dose_max_OAR

    main(plan_path)