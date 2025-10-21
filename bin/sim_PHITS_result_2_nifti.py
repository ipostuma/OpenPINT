# Copyright 2022 Istituto Nazionale di Fisica Nucleare
#
# SPDX-License-Identifier: EUPL-1.2

import os
import sys

sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),"BNCTDosimetry"))

from dose.io.utils import check_path, check_len
from dose.bnct import get_dose_components_phits
import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mesh_file_dict", type=str, nargs=4, 
       help="Path to the MC simulation output mesh file")
    parser.add_argument("ct_file_path", type=str, 
       help="Path to the original CT file")
    parser.add_argument("sim_rejon_shape", type=int, nargs=3, 
       help="shape off the simulated CT volume that was simulated")
    parser.add_argument("offset", type=int, nargs=3, 
       help="offset (i.e. lowest point) of the simulated box within the original image.")
    parser.add_argument("-o","--ofile", type=str, 
       help="path to output file")
    args = parser.parse_args()

    #mesh_file_path = check_path(args.mesh_file_path,"mesh_file_path")
    mesh_file_dict = args.mesh_file_dict
    ct_file_path = check_path(args.ct_file_path,"ct_file_path")
    sim_rejon_shape = tuple(check_len(args.sim_rejon_shape,3))
    offset = check_len(args.offset,3)
    ofile = args.ofile

    get_dose_components_phits(mesh_file_dict,
                    ct_file_path,
                    sim_rejon_shape,
                    offset,
                    save=True,
                    ofile=ofile)