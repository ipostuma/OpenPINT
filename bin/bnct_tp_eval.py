import sys
import os

sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),"BNCTDosimetry"))

from dose.io.utils import check_path
from treatment import Plan
import argparse
import pandas as pd

def main(plan_path, dose_max_OAR, verbose=False):

    bnct = pd.read_excel(plan_path, sheet_name='bnct')["path"].tolist()
    ct = pd.read_excel(plan_path, sheet_name='ct')["path"].tolist()[0]
    GTV = pd.read_excel(plan_path, sheet_name='GTV')["path"].tolist()
    CTV = pd.read_excel(plan_path, sheet_name='CTV')["path"].tolist()
    PTV = pd.read_excel(plan_path, sheet_name='PTV')["path"].tolist()
    HOM = pd.read_excel(plan_path, sheet_name='HOM')["path"].tolist()
    OAR = pd.read_excel(plan_path, sheet_name='OAR')["path"].tolist()[0]

    patient = Plan(bnct[0],
            bnct[1],
            bnct[2],
            bnct[3],
            ct,
            GTV,
            CTV,
            PTV,
            HOM,
            OAR)

    if verbose:
        patient.verbose()

    p_OAR = patient.get_high_dose_point_OAR()
    irr_time = patient.get_irradiation_time(dose_max_OAR)

    print("maximum dose of {} Gy\nreached in ({}, {}, {})\nin {:1.4f} min".format(
        dose_max_OAR,
        *p_OAR,
        irr_time
    ))

    print("Dose components\n10B {:1.4f} Gy\n14N {:1.4f} Gy\nn {:1.4f} Gy\ng {:1.4f} Gy".format(
        patient.dose["B10"].get_fdata()[p_OAR][0]*irr_time*30,
        patient.dose["N14"].get_fdata()[p_OAR][0]*irr_time,
        patient.dose["n"].get_fdata()[p_OAR][0]*irr_time,
        patient.dose["g"].get_fdata()[p_OAR][0]*irr_time,
    ))

    patient.get_isoeffective_dose(52.5,2,"invivo_HN")

    tcp_dict = patient.get_TCP("HN_Rwigema_Gonzalez")

    for k,v in tcp_dict.items():
        print("{:<28} : {:1.4f}".format(k,v))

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

    main(plan_path, dose_max_OAR)