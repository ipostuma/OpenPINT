import argparse
import nibabel as nib
from functions.utils import check_path
import os

def subtract(mask1_path,mask2_path,opath):
    mask1_nii = nib.load(mask1_path)
    mask2_nii = nib.load(mask2_path)
    # definisco una maschera del ptv_ld senza l'interno dell'hd
    sub = mask1_nii.get_fdata().copy()
    sub[mask2_nii.get_fdata()==1] = 0
    dump = nib.Nifti1Image(sub, 
        mask1_nii.affine, 
        mask1_nii.header)
    b1 = os.path.basename(mask1_path).split(".nii")[0]
    b2 = os.path.basename(mask2_path).split(".nii")[0]
    nib.save(dump,
        os.path.join(opath,"{}-{}_shell.nii.gz".format(b1,b2)))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mask1", type=str, 
       help="path to mask1 from which to subtract mask 2")
    parser.add_argument("mask2", type=str, 
       help="path to mask 2")
    parser.add_argument("-o","--output_path",type=str,
       help="path where to save the output")
    args = parser.parse_args()

    mask1_path = check_path(args.mask1,"mask1")
    mask2_path = check_path(args.mask2,"mask2")

    opath = "./"
    if args.output_path:
       opath = args.output_path

    subtract(mask1_path,mask2_path,opath)