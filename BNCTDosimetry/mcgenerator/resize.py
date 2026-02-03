import numpy as np
import nibabel as nib
from nibabel.processing import resample_from_to


def compute_resize_shape(mask_img: nib.Nifti1Image, target_vox_mm: float, verbose=False) -> np.ndarray:
    px_mm = 1.0/np.array(mask_img.header.get_zooms(), dtype=np.float64)
    mm_px = np.array(mask_img.header.get_zooms(), dtype=np.float64) / 1.0
    mm = np.array(mask_img.shape, dtype=np.float64) * mm_px
    resize_shape = np.round(mm / target_vox_mm).astype(np.int32)
    sim_vox = np.around((np.array(mask_img.shape, dtype=np.float64) * np.array(mask_img.header.get_zooms(), dtype=np.float64)) / resize_shape, 4)
    target_shape = tuple(resize_shape.tolist())
    if verbose:
        print(f"Original shape: {mask_img.shape}, voxel size (mm): {mask_img.header.get_zooms()}, physical size (mm): {mm}")
        print(f"Target voxel size (mm): {target_vox_mm}, pixels per mm: {px_mm}")
        print(f"Computed resize shape: {resize_shape}, actual voxel size after resampling (mm): {sim_vox}")
    return resize_shape, sim_vox, target_shape

def resample_mask_to_shape(mask_img: nib.Nifti1Image, target_shape, target_vox_mm) -> nib.Nifti1Image:
    target_shape = tuple(np.array(target_shape).tolist())
    target_affine = np.diag([target_vox_mm[0], target_vox_mm[1], target_vox_mm[2], 1.0])
    mm_px = np.array(mask_img.header.get_zooms(), dtype=np.float64)
    sim_vox_mm = np.array(target_vox_mm, dtype=np.float64) / 1.0
    # Keep same physical edge alignment
    target_affine[:3, 3] = mask_img.affine[:3, 3] - mm_px * 0.5 + sim_vox_mm * 0.5
    return resample_from_to(mask_img, (target_shape, target_affine), order=0, cval=4, mode='wrap')
