"""Top-level package exports for BNCTDosimetry."""

from BNCTDosimetry.mcgenerator import (
    meshgrid,
    generate_cylinder_mask,
    generate_cylindrical_hollow_mask,
    generate_sphere_mask,
    generate_patient_skull_skin_sphere_masks,
    edge_radius_to_center_radius,
    edge_height_to_center_height,
    nifti_from_mask,
    save_masks,
    load_nifti_positive_affine,
    SyntheticPatientGenerator,
    plot_mask_POINT_from_nifti,
)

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
