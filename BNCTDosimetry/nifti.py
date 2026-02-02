import os
from typing import Dict, Tuple, Union

import nibabel as nib
import numpy as np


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
