# Copyright 2022 Istituto Nazionale di Fisica Nucleare
#
# SPDX-License-Identifier: EUPL-1.2

import nibabel as nib
import os
from .utils import check_path
import numpy as np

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

def limiting_organ(ct_path,masks,foregrounds,opath,air_thresh,save=True,test_i=""):
    list_check = isinstance(masks, list)
    if not list_check:
        print("Error: masks should be a list")
        return 1
    masks_nib = {}
    ct_path = check_path(ct_path,ct_path)
    ct_nib = nib.load(ct_path)
    for m,f in zip(masks,foregrounds):
        m_path = check_path(m,m)
        b = os.path.basename(m_path).split(".nii")[0]
        masks_nib[b] = [nib.load(m_path),f]
    # create the limiting organ mask
    # let's start by excluding air
    lim_o_mask = np.ones(ct_nib.shape)
    lim_o_mask[ct_nib.get_fdata() <= air_thresh] = 0
    for k,v in masks_nib.items():
        if save:
            print("processing : {:<20s} {:d}".format(k,v[1]))
        lim_o_mask[v[0].get_fdata() == v[1]] = 0
    if save:
        dump = nib.Nifti1Image(lim_o_mask, 
           ct_nib.affine, 
           ct_nib.header)
        ofile = os.path.join(opath,
            "organ_at_risk{}.nii.gz".format(test_i))
        nib.save(dump,ofile)
    return lim_o_mask

    