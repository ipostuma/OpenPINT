# Copyright 2022 Istituto Nazionale di Fisica Nucleare
#
# SPDX-License-Identifier: EUPL-1.2

import sys
import os

sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),"BNCTDosimetry"))

from dose.io.mask import limiting_organ
from dose.io.utils import check_path
import argparse
import pandas as pd

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("ct_path", type=str, 
        help="path the the original CT image [nifti format]")
    parser.add_argument("masks_csv", type=str, 
        help="file containing 2 columns, the first of paths to mask images which are not organs at risk and the second the value of the foreground image")
    parser.add_argument("-o","--output_path",type=str,
        help="path where to save the output")
    parser.add_argument("-t","--threshold",type=float,
        help="air threshold value in appropriate units according to input image")
    parser.add_argument("--test_iter",type=int,
        help="test iteration number")
    args = parser.parse_args()

    ct_path = check_path(args.ct_path,"ct_path")
    masks_csv = check_path(args.masks_csv,"masks_csv")

    opath = "./"
    if args.output_path:
       opath = args.output_path

    threshold = -500
    if args.threshold:
       opath = args.threshold

    test_iter = ""
    if args.test_iter:
       test_iter=args.test_iter

    masks_df = pd.read_csv(masks_csv)
    masks = masks_df.iloc[:, 0].tolist()
    foregrounds = masks_df.iloc[:, 1].tolist()
    limiting_organ(ct_path,masks,foregrounds,opath,threshold,save=True,test_i=test_iter)