import os
from typing import Dict, Tuple, Union

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to
import matplotlib.pyplot as plt
import matplotlib
import matplotlib.patches as mpatches


Scale = Union[float, Tuple[float, float, float]]


def _normalize_spacing(scale_mm: Scale) -> Tuple[float, float, float]:
    if isinstance(scale_mm, (int, float)):
        return float(scale_mm), float(scale_mm), float(scale_mm)
    sx, sy, sz = scale_mm
    return float(sx), float(sy), float(sz)


def nifti_from_mask(
    mask: np.ndarray,
    scale_mm: Scale,
    edge_aligned: bool = True,
) -> nib.Nifti1Image:
    """
    Create a NIfTI image from a mask with an affine defined by voxel scale.

    If edge_aligned is True, shift the affine by half a voxel so that
    voxel edges land on integer coordinates in mm (centers at half-steps).
    """
    sx, sy, sz = _normalize_spacing(scale_mm)

    affine = np.eye(4, dtype=float)
    affine[0, 0] = sx
    affine[1, 1] = sy
    affine[2, 2] = sz

    center_voxel = (np.array(mask.shape, dtype=float) - 1.0) / 2.0
    affine[:3, 3] = -center_voxel * np.array([sx, sy, sz], dtype=float)
    if edge_aligned:
        affine[:3, 3] -= np.array([sx, sy, sz], dtype=float) * 0.5

    return nib.Nifti1Image(mask.astype(np.uint8), affine)


def save_masks(
    masks: Dict[str, np.ndarray],
    out_dir: str,
    scale_mm: Scale,
    prefix: str = "mask_",
    edge_aligned: bool = True,
) -> Dict[str, str]:
    """Save masks as NIfTI files and return a name->path dict."""
    os.makedirs(out_dir, exist_ok=True)

    paths: Dict[str, str] = {}
    for name, mask in masks.items():
        filename = f"{prefix}{name}.nii.gz"
        path = os.path.join(out_dir, filename)
        nib.save(nifti_from_mask(mask, scale_mm, edge_aligned=edge_aligned), path)
        paths[name] = path

    return paths


def load_nifti_positive_affine(path: str, order: int = 0) -> nib.Nifti1Image:
    """
    Load a NIfTI file and resample it to a positive-diagonal affine.

    The output affine has positive voxel sizes and the translation set to the
    minimum world-space corner of the original volume.
    """
    img = nib.load(path)
    data = img.get_fdata()
    aff = img.affine

    voxel_sizes = np.abs(np.diag(aff)[:3])
    shape = np.array(data.shape)

    corners = np.array([
        [0, 0, 0, 1],
        [shape[0]-1, 0, 0, 1],
        [0, shape[1]-1, 0, 1],
        [0, 0, shape[2]-1, 1],
        [shape[0]-1, shape[1]-1, 0, 1],
        [shape[0]-1, 0, shape[2]-1, 1],
        [0, shape[1]-1, shape[2]-1, 1],
        [shape[0]-1, shape[1]-1, shape[2]-1, 1],
    ])
    world = (aff @ corners.T).T[:, :3]
    min_world = world.min(axis=0)

    new_aff = np.eye(4, dtype=float)
    new_aff[0, 0], new_aff[1, 1], new_aff[2, 2] = voxel_sizes
    new_aff[:3, 3] = min_world

    target = (tuple(shape.tolist()), new_aff)
    return resample_from_to(img, target, order=order)