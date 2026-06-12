# Copyright 2022 Istituto Nazionale di Fisica Nucleare
#
# SPDX-License-Identifier: EUPL-1.2

import nibabel as nib
import os
import numpy as np
from .io.utils import reshape_dm
from .io import read_mcnp_mesh as rmm
from .io import read_phits_mesh as rpm

# general variables
dose_components = ["B10","N14","n","g"]

# general variables
Tally_Number = {"B10" : 14,
                "N14" : 24,
                "n" : 34,
                "g" : 44}

# get dose distribution from mesh tally output
def get_dm_and_relerr(mesh_file, tally_num):
    mcnp_mesh = rmm.read_mcnp_mesh(mesh_file,tally_num)
    tally = mcnp_mesh.result[0,:,:,:,0]
    return tally[:,:,:,-2], tally[:,:,:,-1]

def get_dm(mesh_file, tally_num):
    values, _ = get_dm_and_relerr(mesh_file, tally_num)
    return values

def get_dm_relerr(mesh_file, tally_num):
    _, relerr = get_dm_and_relerr(mesh_file, tally_num)
    return relerr

def get_dm_phits(mesh_file):
    mcnp_mesh = rpm.read_phits_mesh(mesh_file)
    return mcnp_mesh.result[0,:,:,:,0]

def get_dose_components(mesh_file_path,
                    ct_file_path,
                    sim_rejon_shape,
                    offset,
                    resample_method="cubic",
                    save=True,
                    ofile="BNCT"):
    # loop through tally number to get doses
    dm = { k : get_dm(mesh_file_path, v) for k,v in Tally_Number.items()}
    # load original image shape
    img_shape = nib.load(ct_file_path).shape
    img_header = nib.load(ct_file_path).header
    img_affine = nib.load(ct_file_path).affine
    # reshape dose matrix (dm) dictionary values
    dm_new = { k : reshape_dm(v,
       sim_rejon_shape,
       img_shape,
       offset,
       method=resample_method) for k,v in dm.items()}

    # create and save new nifti images
    if save:
        for k,v in dm_new.items():
            print("save {} component".format(k))
            dump = nib.Nifti1Image(v, img_affine, img_header)
            nib.save(dump,"{}_{}.nii.gz".format(ofile,k))

    return dm_new

def get_dose_component_sigmas(mesh_file_path,
                    ct_file_path,
                    sim_rejon_shape,
                    offset,
                    resample_method="cubic"):
    sigma = {}
    for key, tally_num in Tally_Number.items():
        values, relerr = get_dm_and_relerr(mesh_file_path, tally_num)
        sigma[key] = values * relerr

    img_shape = nib.load(ct_file_path).shape
    sigma_new = {
        key: reshape_dm(value,
                        sim_rejon_shape,
                        img_shape,
                        offset,
                        method=resample_method)
        for key, value in sigma.items()
    }
    return sigma_new

def get_dose_components_phits(mesh_files,
                    ct_file_path,
                    sim_rejon_shape,
                    offset,
                    resample_method="cubic",
                    save=True,
                    ofile="BNCT"):
    mesh_file_dict = {k:v for k,v in zip(Tally_Number.keys(),mesh_files)}
    # loop through tally number to get doses
    dm = { k : get_dm_phits(v) for k,v in mesh_file_dict.items()}
    # load original image shape
    img_shape = nib.load(ct_file_path).shape
    img_header = nib.load(ct_file_path).header
    img_affine = nib.load(ct_file_path).affine
    # reshape dose matrix (dm) dictionary values
    dm_new = { k : reshape_dm(v,
       sim_rejon_shape,
       img_shape,
       offset,
       method=resample_method) for k,v in dm.items()}

    # create and save new nifti images
    if save:
        for k,v in dm_new.items():
            print("save {} component".format(k))
            dump = nib.Nifti1Image(v, img_affine, img_header)
            nib.save(dump,"{}_{}.nii.gz".format(ofile,k))

    return dm_new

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
