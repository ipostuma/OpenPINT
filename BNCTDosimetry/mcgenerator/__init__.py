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
)
from BNCTDosimetry.mcgenerator.synthetic_patient import SyntheticPatientGenerator
from BNCTDosimetry.mcgenerator.io import load_materials, load_material_colors
from BNCTDosimetry.mcgenerator.masks import build_material_masks, build_sim_mask, save_sim_mask
from BNCTDosimetry.mcgenerator.bbox import compute_tight_bbox_from_mask, crop_to_bbox, save_bbox_json
from BNCTDosimetry.mcgenerator.resize import compute_resize_shape, resample_mask_to_shape
from BNCTDosimetry.mcgenerator.mcnp import build_lattice, build_material_cells, build_material_cards, write_mcnp_input,build_simulation_volume
from BNCTDosimetry.mcgenerator.plotting import plot_mask_POINT_from_nifti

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
    "load_materials",
    "load_material_colors",
    "build_material_masks",
    "build_sim_mask",
    "save_sim_mask",
    "compute_tight_bbox_from_mask",
    "crop_to_bbox",
    "save_bbox_json",
    "compute_resize_shape",
    "resample_mask_to_shape",
    "build_lattice",
    "build_material_cells",
    "build_material_cards",
    "write_mcnp_input",
    "plot_mask_POINT_from_nifti",
    "build_simulation_volume",
]
