# this script should be able to import fraction components
# sum them together one by one taking into account fraction weights
# and time normalisation to report the dose rate in Gy/min
#
# to do: define function that reads fraction files, sums them and generates a
# combined fraction nii image for each dose component

import argparse
import nibabel as nib
from lib.utils import check_path
import os
import pandas as pd

# general variables
dose_components = ["B10","N14","n","g"]

def sum_dose_components(f_path,f_f,tn):
    doses = {}
    for d in dose_components:
        os.path.join(f_path,"f")



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("fractions_path", type=str, 
       help="Path to the folder contating the BNCT irradiation fraction components")
    parser.add_argument("fraction_file", type=str, 
       help="file containing treatment information such as fractions file name and fraction weight")
    parser.add_argument("-tn","--time_normalization",type=float,
       help="Normalization factor to transform the dose rate in [Gy]/[min]")
    args = parser.parse_args()

    f_path = args.fractions_path
    f_f = check_path(args.fraction_file,"fraction_file")
    f_f = pd.read_csv(f_f)
    print(f_f["w"].to_numpy())
    print(f_f[dose_components].to_numpy())

    tn = args.time_normalization

    