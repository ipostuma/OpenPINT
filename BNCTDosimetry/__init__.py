"""Top-level package exports for BNCTDosimetry."""

from BNCTDosimetry.synthetic_patient import SyntheticPatientGenerator
from BNCTDosimetry.geometry import (
    meshgrid,
    generate_cylinder_mask,
    generate_cylindrical_hollow_mask,
    generate_sphere_mask,
    generate_patient_skull_skin_sphere_masks,
)
from BNCTDosimetry.nifti import nifti_from_mask, save_masks

__all__ = [
    "SyntheticPatientGenerator",
    "meshgrid",
    "generate_cylinder_mask",
    "generate_cylindrical_hollow_mask",
    "generate_sphere_mask",
    "generate_patient_skull_skin_sphere_masks",
    "nifti_from_mask",
    "save_masks",
]
