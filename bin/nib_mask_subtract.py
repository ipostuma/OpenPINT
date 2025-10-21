# Copyright 2022 Istituto Nazionale di Fisica Nucleare
#
# SPDX-License-Identifier: EUPL-1.2

import sys
import os

sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),"BNCTDosimetry"))

from dose.io.mask import subtract
import argparse
from dose.io.utils import check_path

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mask1", type=str, 
       help="path to mask1 from which to subtract mask2")
    parser.add_argument("mask2", type=str, 
       help="path to mask2")
    parser.add_argument("-o","--output_path",type=str,
       help="path where to save the output")
    args = parser.parse_args()

    mask1_path = check_path(args.mask1,"mask1")
    mask2_path = check_path(args.mask2,"mask2")

    opath = "./"
    if args.output_path:
       opath = args.output_path

    subtract(mask1_path,mask2_path,opath)