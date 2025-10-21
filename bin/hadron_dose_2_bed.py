# Copyright 2022 Istituto Nazionale di Fisica Nucleare
#
# SPDX-License-Identifier: EUPL-1.2

import os
import sys

sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),"BNCTDosimetry"))

from dose.hadron import dose2BED
from dose.io.utils import check_path
import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("hadron_dose_path", type=str, 
       help="Path to the file containing the hadrotherapy dose")
    parser.add_argument("orig_cd_path", type=str, 
       help="path to the original CT image")
    parser.add_argument("fractions",type=int,
       help="number of fractions")
    parser.add_argument("ab",type=float,
       help="alpha/beta for the BED model")
    parser.add_argument("-o", "--output_path", type=str, 
       help="output path")
    args = parser.parse_args()

    hadron_path = check_path(args.hadron_dose_path,"hadron_dose_path")
    orig_ct_path = check_path(args.orig_cd_path,"orig_cd_path")
    ab = args.ab
    nf = args.fractions
    opath = "./"
    if args.output_path:
        opath = args.output_path

    dose2BED(hadron_path,orig_ct_path,ab,nf,opath)

    