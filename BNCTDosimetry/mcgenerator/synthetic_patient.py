from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import nibabel as nib

from BNCTDosimetry.mcgenerator.geometry import (
    generate_patient_skull_skin_sphere_masks,
)
from BNCTDosimetry.mcgenerator.nifti import nifti_from_mask


@dataclass
class SyntheticPatientGenerator:
    """
    Generate synthetic patient geometry masks.

    Parameters are in mm unless noted otherwise.
    """
    shape: Tuple[int, int, int]
    spacing: Tuple[float, float, float]
    patient_radius_mm: float
    cylinder_height_mm: float
    sphere_radius_mm: float
    sphere_distance_mm: float
    skull_thickness_mm: float
    skin_thickness_mm: float

    def generate_masks(self) -> Dict[str, np.ndarray]:
        brain_mask, tumour_mask, skull_mask, skin_mask = (
            generate_patient_skull_skin_sphere_masks(
                self.shape,
                self.spacing,
                self.patient_radius_mm,
                self.cylinder_height_mm,
                self.sphere_radius_mm,
                self.sphere_distance_mm,
                self.skull_thickness_mm,
                self.skin_thickness_mm,
            )
        )

        # Ensure the tumour overrides any overlap with other masks.
        tumour_bool = tumour_mask.astype(bool)
        brain_mask = (brain_mask.astype(bool) & (~tumour_bool)).astype(np.uint8)
        skull_mask = (skull_mask.astype(bool) & (~tumour_bool)).astype(np.uint8)
        skin_mask = (skin_mask.astype(bool) & (~tumour_bool)).astype(np.uint8)

        # Labeled patient mask: brain=1, skull=2, skin=3, tumour=4.
        patient_mask = np.zeros_like(brain_mask, dtype=np.uint8)
        patient_mask[brain_mask == 1] = 1
        patient_mask[skull_mask == 1] = 2
        patient_mask[skin_mask == 1] = 3
        patient_mask[tumour_mask == 1] = 4

        masks = {
            "patient": patient_mask,
            "brain": brain_mask,
            "tumour": tumour_mask,
            "skull": skull_mask,
            "skin": skin_mask,
        }

        # Warn if any masks overlap
        names = [n for n in masks.keys() if n != "patient"]
        overlaps = []
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a = masks[names[i]].astype(bool)
                b = masks[names[j]].astype(bool)
                if np.any(a & b):
                    overlaps.append((names[i], names[j]))
        if overlaps:
            pairs = ", ".join([f"{a}-{b}" for a, b in overlaps])
            print(f"Warning: overlapping masks detected: {pairs}")

        return masks

    def to_nifti(self, scale_mm=None) -> Dict[str, nib.Nifti1Image]:
        """
        Convert generated masks to NIfTI images (no disk I/O).
        """
        if scale_mm is None:
            scale_mm = self.spacing

        masks = self.generate_masks()
        return {name: nifti_from_mask(mask, scale_mm) for name, mask in masks.items()}
