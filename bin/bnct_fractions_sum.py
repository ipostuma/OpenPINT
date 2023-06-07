# Copyright 2022 Istituto Nazionale di Fisica Nucleare
#
# SPDX-License-Identifier: EUPL-1.2

import os
import sys

sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),"BNCTDosimetry"))

from dose.io.utils import check_path
from dose.bnct import sum_dose_components
import argparse
import pandas as pd

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("fractions_path", type=str, 
       help="Path to the folder contating the BNCT irradiation fraction components")
    parser.add_argument("fraction_file", type=str, 
       help="file containing treatment information such as fractions file name and fraction weight")
    parser.add_argument("-tn","--time_normalization",type=float,
       help="Normalization factor to transform the dose rate in [Gy]/[min]")
    parser.add_argument("-o","--output_path",type=str,
       help="path where to save the output")
    args = parser.parse_args()

    f_path = args.fractions_path
    f_f = check_path(args.fraction_file,"fraction_file")
    f_f = pd.read_csv(f_f)
    
    tn = 1
    if args.time_normalization:
        tn = args.time_normalization

    opath = "./"
    if args.output_path:
       opath = args.output_path

    sum_dose_components(f_path,f_f,tn,opath)

    
