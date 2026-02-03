"""Monte Carlo geometry and synthetic patient utilities."""

from BNCTDosimetry.mcgenerator.geometry import (
    meshgrid,
    generate_cylinder_mask,
    generate_cylindrical_hollow_mask,
    generate_sphere_mask,
    generate_patient_skull_skin_sphere_masks,
    edge_radius_to_center_radius,
    edge_height_to_center_height,
)
from BNCTDosimetry.mcgenerator.nifti import (
    nifti_from_mask,
    save_masks,
    load_nifti_positive_affine,
    plot_mask_POINT_from_nifti,
)
from BNCTDosimetry.mcgenerator.synthetic_patient import SyntheticPatientGenerator

__all__ = [
    "meshgrid",
    "generate_cylinder_mask",
    "generate_cylindrical_hollow_mask",
    "generate_sphere_mask",
    "generate_patient_skull_skin_sphere_masks",
    "edge_radius_to_center_radius",
    "edge_height_to_center_height",
    "nifti_from_mask",
    "save_masks",
    "load_nifti_positive_affine",
    "SyntheticPatientGenerator",
    "plot_mask_POINT_from_nifti",
]
