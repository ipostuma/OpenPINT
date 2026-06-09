import numpy as np


def meshgrid(shape, pixel_spacing):
    """
    Create a centered 3D meshgrid in mm.

    Parameters
    ----------
    shape : tuple[int, int, int]
        Volume shape (nx, ny, nz).
    pixel_spacing : tuple[float, float, float]
        Voxel spacing in mm (sx, sy, sz).
    """
    nx, ny, nz = shape
    sx, sy, sz = pixel_spacing

    # Edge-aligned centers: half-voxel offset so centers sit at +/-0.5, +/-1.5, ...
    x = (np.arange(nx) - nx / 2 + 0.5) * sx
    y = (np.arange(ny) - ny / 2 + 0.5) * sy
    z = (np.arange(nz) - nz / 2 + 0.5) * sz

    return np.meshgrid(x, y, z, indexing="ij")


def generate_cylinder_mask(shape, pixel_spacing, radius_mm, height_mm):
    """Generate a centered cylinder aligned with Z."""
    X, Y, Z = meshgrid(shape, pixel_spacing)
    r2 = X ** 2 + Y ** 2
    mask = (r2 <= radius_mm ** 2) & (np.abs(Z) <= height_mm / 2)
    return mask.astype(np.uint8)


def edge_radius_to_center_radius(edge_radius_mm, pixel_spacing):
    """
    Convert an edge-defined radius (mm) to the equivalent center-based radius.
    """
    sx, sy, _ = pixel_spacing
    return max(edge_radius_mm - 0.5 * min(sx, sy), 0.0)


def edge_height_to_center_height(edge_height_mm, pixel_spacing):
    """
    Convert an edge-defined height (mm) to the equivalent center-based height.
    """
    _, _, sz = pixel_spacing
    return max(edge_height_mm - sz, 0.0)


def generate_cylindrical_hollow_mask(
    shape,
    pixel_spacing,
    thickness_mm,
    outer_radius_mm,
    height_mm,
):
    """
    Generate a hollow closed cylinder (walls + top/bottom caps).

    The shape is defined as outer cylinder minus inner cylinder, where
    the inner cylinder is reduced in both radius and height by thickness_mm.
    """
    X, Y, Z = meshgrid(shape, pixel_spacing)
    r2 = X ** 2 + Y ** 2

    inner_radius_mm = outer_radius_mm - thickness_mm
    inner_height_mm = height_mm - 2 * thickness_mm

    outer = (r2 <= outer_radius_mm ** 2) & (np.abs(Z) <= height_mm / 2)

    if inner_radius_mm <= 0 or inner_height_mm <= 0:
        inner = np.zeros_like(outer, dtype=bool)
    else:
        inner = (r2 <= inner_radius_mm ** 2) & (np.abs(Z) <= inner_height_mm / 2)

    return (outer & (~inner)).astype(np.uint8)


def generate_sphere_mask(
    shape,
    pixel_spacing,
    sphere_radius_mm,
    sphere_distance_mm,
):
    """Generate a sphere centered on +X axis at sphere_distance_mm."""
    return generate_sphere_mask_at_center(
        shape,
        pixel_spacing,
        sphere_radius_mm,
        (sphere_distance_mm, 0.0, 0.0),
    )


def generate_sphere_mask_at_center(
    shape,
    pixel_spacing,
    sphere_radius_mm,
    sphere_center_mm,
):
    """Generate a sphere at an explicit centered-grid coordinate in mm."""
    X, Y, Z = meshgrid(shape, pixel_spacing)

    sphere_center_mm = np.asarray(sphere_center_mm, dtype=float)
    if sphere_center_mm.shape != (3,):
        raise ValueError("sphere_center_mm must be a three-element coordinate")
    x0, y0, z0 = sphere_center_mm

    mask = (X - x0) ** 2 + (Y - y0) ** 2 + (Z - z0) ** 2 <= sphere_radius_mm ** 2
    return mask.astype(np.uint8)


def generate_patient_skull_skin_sphere_masks(
    shape,
    pixel_spacing,
    patient_radius_mm,
    cylinder_height_mm,
    sphere_radius_mm,
    sphere_distance_mm,
    skull_thickness_mm,
    skin_thickness_mm,
):
    """
    Generate patient, tumour, skull, and skin masks.

    The cylinder_height_mm represents the full external height (skin surface).
    The brain (inner) cylinder is shortened to leave room for skull/skin caps
    at the ends, and the skull/skin are concentric shells around the brain.
    """

    brain_height = cylinder_height_mm - 2 * (skull_thickness_mm + skin_thickness_mm)
    brain_radius_mm = patient_radius_mm - skull_thickness_mm - skin_thickness_mm
    brain_mask = generate_cylinder_mask(
        shape, pixel_spacing, brain_radius_mm, brain_height
    )

    sphere_mask = generate_sphere_mask(
        shape,
        pixel_spacing,
        sphere_radius_mm,
        -patient_radius_mm + sphere_radius_mm + sphere_distance_mm,
    )

    skull_inner = brain_radius_mm
    skull_outer = skull_inner + skull_thickness_mm
    skin_inner = skull_outer
    skin_outer = skin_inner + skin_thickness_mm

    skull_mask = generate_cylindrical_hollow_mask(
        shape, pixel_spacing, skull_thickness_mm, skull_outer, cylinder_height_mm - 2 * skin_thickness_mm
    )
    skin_mask = generate_cylindrical_hollow_mask(
        shape, pixel_spacing, skin_thickness_mm, skin_outer, cylinder_height_mm
    )

    return brain_mask, sphere_mask, skull_mask, skin_mask
