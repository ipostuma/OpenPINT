from typing import Dict, List

import numpy as np
import nibabel as nib

from BNCTDosimetry.mcgenerator.nifti import nifti_from_mask


def build_material_masks(mask_paths: Dict[str, str], mask_name: List[str]) -> Dict[str, np.ndarray]:
    """
    Load masks by name and compute AIR as background.
    Returns dict of numpy arrays keyed by mask name.
    """
    nib_masks = {name: nib.load(path) for name, path in mask_paths.items()}

    brain = nib_masks['BRAIN'].get_fdata()
    skull = nib_masks['BONE'].get_fdata()
    skin = nib_masks['SKIN'].get_fdata()
    gtv = nib_masks['GTV'].get_fdata()
    air = (brain + skull + skin + gtv) == 0

    data = {
        'BONE': skull.astype(np.uint8),
        'BRAIN': brain.astype(np.uint8),
        'SKIN': skin.astype(np.uint8),
        'AIR': air.astype(np.uint8),
        'GTV': gtv.astype(np.uint8),
    }

    return {k: data[k] for k in mask_name}


def build_sim_mask(masks_data: List[np.ndarray]) -> np.ndarray:
    """Return labeled SIM mask using 1..N labels following masks_data order."""
    mask = np.zeros(masks_data[0].shape, dtype=np.uint8)
    for i, data in enumerate(masks_data):
        mask[data == 1] = i + 1
    return mask


def save_sim_mask(sim_mask: np.ndarray, ref_img: nib.Nifti1Image, out_path: str) -> None:
    """Save SIM mask with affine built from ref_img voxel sizes."""
    img = nifti_from_mask(sim_mask, ref_img.header.get_zooms(), edge_aligned=False)
    nib.save(img, out_path)
