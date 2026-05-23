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
from BNCTDosimetry.mcgenerator.transforms import (
    normalize,
    rotation_x,
    rotation_y,
    rotation_z,
    rotation_from_vectors,
    rotate_about_center,
    rotation_matrix_to_axis_angle,
    is_rotation_matrix,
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
from BNCTDosimetry.mcgenerator.mcnp import (
    build_lattice,
    build_material_cells,
    build_material_cards,
    write_mcnp_input,
    build_simulation_volume,
    matrix_to_mcnp_rotation_block,
    format_mcnp_tr_card,
)
from BNCTDosimetry.mcgenerator.patient_positioning import (
    MCNPLocalFrame,
    AirVoxelSearchResult,
    PatientPositioningResult,
    PatientEntryTransformResult,
    compute_tumor_centroid_ras,
    extract_patient_surface_mask_from_ct,
    compute_closest_skin_point_ras,
    compute_auto_beta_deg,
    compute_patient_rotation,
    compute_patient_entry_mcnp_transform,
    first_air_voxel_along_ray,
    compute_patient_mcnp_transform,
)
from BNCTDosimetry.mcgenerator.plotting import plot_mask_POINT_from_nifti

__all__ = [
    "meshgrid",
    "generate_cylinder_mask",
    "generate_cylindrical_hollow_mask",
    "generate_sphere_mask",
    "generate_patient_skull_skin_sphere_masks",
    "edge_radius_to_center_radius",
    "edge_height_to_center_height",
    "normalize",
    "rotation_x",
    "rotation_y",
    "rotation_z",
    "rotation_from_vectors",
    "rotate_about_center",
    "rotation_matrix_to_axis_angle",
    "is_rotation_matrix",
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
    "matrix_to_mcnp_rotation_block",
    "format_mcnp_tr_card",
    "plot_mask_POINT_from_nifti",
    "build_simulation_volume",
    "MCNPLocalFrame",
    "AirVoxelSearchResult",
    "PatientPositioningResult",
    "PatientEntryTransformResult",
    "compute_tumor_centroid_ras",
    "extract_patient_surface_mask_from_ct",
    "compute_closest_skin_point_ras",
    "compute_auto_beta_deg",
    "compute_patient_rotation",
    "compute_patient_entry_mcnp_transform",
    "first_air_voxel_along_ray",
    "compute_patient_mcnp_transform",
]
