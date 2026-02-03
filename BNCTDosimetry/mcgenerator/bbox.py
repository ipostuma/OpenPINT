from typing import Dict

import numpy as np
import nibabel as nib


def compute_tight_bbox_from_mask(mask_img: nib.Nifti1Image) -> Dict:
    data = mask_img.get_fdata()
    coords = np.array(np.nonzero(data > 0))
    if coords.size == 0:
        raise ValueError("Mask is empty: cannot compute bounding box.")

    xmin = int(coords[0].min())
    xmax = int(coords[0].max()) + 1
    ymin = int(coords[1].min())
    ymax = int(coords[1].max()) + 1
    zmin = int(coords[2].min())
    zmax = int(coords[2].max()) + 1

    aff = mask_img.affine
    spacing = np.array(mask_img.header.get_zooms())

    mins = coords.min(axis=1)
    maxs = coords.max(axis=1)
    min_center = (aff @ np.array([mins[0], mins[1], mins[2], 1.0]))[:3]
    max_center = (aff @ np.array([maxs[0], maxs[1], maxs[2], 1.0]))[:3]

    min_edge = min_center - 0.5 * spacing
    max_edge = max_center + 0.5 * spacing

    return {
        "index": {"xmin": xmin, "xmax": xmax, "ymin": ymin, "ymax": ymax, "zmin": zmin, "zmax": zmax},
        "mm_center": {
            "xmin": float(min_center[0]), "xmax": float(max_center[0]),
            "ymin": float(min_center[1]), "ymax": float(max_center[1]),
            "zmin": float(min_center[2]), "zmax": float(max_center[2]),
        },
        "mm_edge": {
            "xmin": float(min_edge[0]), "xmax": float(max_edge[0]),
            "ymin": float(min_edge[1]), "ymax": float(max_edge[1]),
            "zmin": float(min_edge[2]), "zmax": float(max_edge[2]),
        },
    }


def crop_to_bbox(img: nib.Nifti1Image, bbox: Dict) -> nib.Nifti1Image:
    b = bbox["index"]
    return img.slicer[b["xmin"]:b["xmax"], b["ymin"]:b["ymax"], b["zmin"]:b["zmax"]]


def save_bbox_json(bbox: Dict, path: str) -> None:
    import json
    with open(path, 'w') as f:
        json.dump(bbox, f, indent=2)
