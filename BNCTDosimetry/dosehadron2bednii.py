import argparse
import nibabel as nib
from functions.utils import check_path
from Model_db.models import BED
import skimage
import os
import numpy as np

def dose2BED(hadron_path,orig_ct_path,ab,nf,opath):

    nib_h = nib.load(hadron_path)
    org_shape = nib.load(orig_ct_path).shape
    dm = skimage.transform.resize(nib_h.get_fdata(),
                             org_shape,
                             mode='constant',
                             cval=0,
                             anti_aliasing=True,
                             preserve_range=True,
                             order=3)
    dm_bed = BED(dm,nf,ab)

    dump = nib.Nifti1Image(dm_bed, 
       nib_h.affine, 
       nib_h.header)
    b = os.path.basename(hadron_path).split(".nii")[0]
    nib.save(dump,
        os.path.join(opath,"{}_BED.nii.gz".format(b)))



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

    