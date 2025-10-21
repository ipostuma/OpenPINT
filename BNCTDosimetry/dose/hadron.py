# Copyright 2022 Istituto Nazionale di Fisica Nucleare
#
# SPDX-License-Identifier: EUPL-1.2

import nibabel as nib
from .Model_db.models import BED
import skimage
import os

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
    