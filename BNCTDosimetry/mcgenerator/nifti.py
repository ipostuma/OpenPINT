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

def ColorLegend(im, values, ax, mask_name):
    colors = [im.cmap(im.norm(value)) for value in values]
    patches = [mpatches.Patch(color=colors[i], label=f'{mask_name[values[i]-1]}') for i in range(len(values))]
    ax.legend(handles=patches, bbox_to_anchor=(1.05, 1), loc=2, borderaxespad=0.)

def plot_mask_POINT_from_nifti(img, mask_name, my_cmap, point_mm=None, alpha=0.3, linewidth=0.3, major_tick=5, title_str="", verbose=False):
    mask_BB = img.get_fdata()
    sim_vox = img.header.get_zooms()
    Affine_D = np.diag(img.affine[0:3, 0:3])
    Affine_P = img.affine[0:3, 3]
    TOT_SIZE = Affine_D * np.array(img.shape)

    # Compute P_px (voxel index)
    if point_mm is None:
        P_px = (np.array(img.shape) // 2).astype(int)
    else:
        point_mm = np.array(point_mm, dtype=float)
        DIST = point_mm - Affine_P + Affine_D * 0.5
        P_px = (DIST / Affine_D).astype(int)

    values = range(1, len(mask_name) + 1)
    x_dim, y_dim, z_dim = sim_vox
    yz_corr = y_dim / z_dim
    xz_corr = z_dim / x_dim
    xy_corr = x_dim / y_dim

    xm, ym, zm = map(int, P_px)
    if verbose:
        print(f"Point in mm: {point_mm}, voxel index: {P_px}")
        print(f"Affine_D: {Affine_D}, Affine_P: {Affine_P}, TOT_SIZE: {TOT_SIZE}")
        print(f"Image shape: {img.shape}, voxel size (mm): {sim_vox}")
        print(f"Displaying slices at voxel indices X={xm}, Y={ym}, Z={zm}")

    xmin = Affine_P[0] - abs(Affine_D[0]) * 0.5
    xmax = xmin + TOT_SIZE[0]
    ymin = Affine_P[1] - abs(Affine_D[1]) * 0.5
    ymax = ymin + TOT_SIZE[1]
    zmin = Affine_P[2] - abs(Affine_D[2]) * 0.5
    zmax = zmin + TOT_SIZE[2]

    fig, ax = plt.subplots(1, 3, figsize=(18, 7), tight_layout=True)
    fig.suptitle(f"the image has {mask_BB.size} voxels - {title_str}", fontsize=28)

    def _add_grid(a, x_min, x_max, y_min, y_max, dx, dy):
        a.set_xticks(np.arange(x_min, x_max + 1, dx * major_tick))
        a.set_yticks(np.arange(y_min, y_max + 1, dy * major_tick))
        a.set_xticks(np.arange(x_min, x_max, dx), minor=True)
        a.set_yticks(np.arange(y_min, y_max, dy), minor=True)
        a.grid(which='both', color='black', linewidth=linewidth, alpha=alpha)
        a.tick_params(which='major', bottom=True, left=True, labelbottom=True, labelleft=True)

    # ZY (X slice)
    extent = [zmin, zmax, ymin, ymax]
    im1 = ax[0].imshow(mask_BB[xm, ...], origin='lower', aspect=yz_corr,
                       cmap=my_cmap, vmin=1, vmax=len(mask_name), extent=extent)
    ColorLegend(im1, values, ax[0], mask_name)
    if point_mm is not None:
        ax[0].plot(point_mm[2], point_mm[1], 'ro')
    ax[0].set_title("ZY", size=28)
    _add_grid(ax[0], zmin, zmax, ymin, ymax, Affine_D[2], Affine_D[1])

    # ZX (Y slice)
    extent = [zmin, zmax, xmin, xmax]
    im2 = ax[1].imshow(mask_BB[:, ym, :], origin='lower', aspect=xz_corr,
                       cmap=my_cmap, vmin=1, vmax=len(mask_name), extent=extent)
    ColorLegend(im2, values, ax[1], mask_name)
    if point_mm is not None:
        ax[1].plot(point_mm[2], point_mm[0], 'ro')
    ax[1].set_title("ZX", size=28)
    _add_grid(ax[1], zmin, zmax, xmin, xmax, Affine_D[2], Affine_D[0])

    # YX (Z slice)
    extent = [ymin, ymax, xmin, xmax]
    im3 = ax[2].imshow(mask_BB[..., zm], origin='lower', aspect=xy_corr,
                       cmap=my_cmap, vmin=1, vmax=len(mask_name), extent=extent)
    ColorLegend(im3, values, ax[2], mask_name)
    if point_mm is not None:
        ax[2].plot(point_mm[1], point_mm[0], 'ro')
    ax[2].set_title("YX", size=28)
    _add_grid(ax[2], ymin, ymax, xmin, xmax, Affine_D[1], Affine_D[0])

    for a in ax:
        a.set_xlabel('mm')
        a.set_ylabel('mm')

    plt.show()
    plt.close()