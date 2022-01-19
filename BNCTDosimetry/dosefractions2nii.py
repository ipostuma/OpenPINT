import argparse
import nibabel as nib
from functions.utils import check_path
import os
import pandas as pd
import numpy as np

# general variables
dose_components = ["B10","N14","n","g"]

def sum_dose_components(f_path,f_f,tn,opath):
    f = f_f["w"].to_numpy()
    print(f_f[dose_components].to_numpy())
    for c in dose_components:
        print(c)
        files = f_f[c].to_numpy()
        files_path = [os.path.join(f_path,file) for file in files]
        nib_images = [nib.load(file) for file in files_path]
        images = np.stack([img.get_fdata() for img in nib_images],axis=-1)
        dump = nib.Nifti1Image(np.average(images,axis=-1,weights=f)*tn, nib_images[0].affine, nib_images[0].header)
        nib.save(dump,
            os.path.join(opath,"{}.nii.gz".format(c)))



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

    