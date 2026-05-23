"""Patient positioning utilities for MCNP geometry generation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import nibabel as nib
import numpy as np
from skimage.measure import label
from skimage.morphology import (
    ball,
    binary_closing,
    binary_dilation,
    binary_opening,
    erosion,
)

from BNCTDosimetry.mcgenerator.transforms import (
    normalize,
    rotate_about_center,
    rotation_from_vectors,
    rotation_x,
    rotation_y,
    rotation_z,
)


AirSearchSide = Literal["upstream", "downstream"]


@dataclass(frozen=True)
class MCNPLocalFrame:
    """Coordinate converter between NIfTI RAS/IJK and centered MCNP local cm."""

    shape: tuple[int, int, int]
    affine: np.ndarray
    voxel_size_cm: np.ndarray

    @classmethod
    def from_nifti(cls, image: nib.Nifti1Image) -> "MCNPLocalFrame":
        affine = np.asarray(image.affine, dtype=float)
        linear = affine[:3, :3]
        offdiag = linear - np.diag(np.diag(linear))
        if not np.allclose(offdiag, 0.0, atol=1e-8):
            raise ValueError(
                "oblique/non-diagonal affine is not supported for MCNP local conversion"
            )
        if np.any(np.diag(linear) <= 0.0):
            raise ValueError(
                "MCNP local conversion requires a positive-diagonal affine; "
                "resample/reorient the image before positioning"
            )

        voxel_size_cm = np.abs(np.diag(linear)) / 10.0
        return cls(
            shape=tuple(int(value) for value in image.shape[:3]),
            affine=affine,
            voxel_size_cm=voxel_size_cm.astype(float),
        )

    @property
    def center_ijk(self) -> np.ndarray:
        return (np.array(self.shape, dtype=float) - 1.0) / 2.0

    @property
    def center_local_cm(self) -> np.ndarray:
        return self.ijk_to_mcnp_local(self.center_ijk)

    def ras_to_ijk(self, point_ras_mm: np.ndarray) -> np.ndarray:
        point_ras_mm = np.asarray(point_ras_mm, dtype=float)
        point_h = np.array([point_ras_mm[0], point_ras_mm[1], point_ras_mm[2], 1.0])
        return (np.linalg.inv(self.affine) @ point_h)[:3]

    def ijk_to_mcnp_local(self, ijk: np.ndarray) -> np.ndarray:
        ijk = np.asarray(ijk, dtype=float)
        shape = np.array(self.shape, dtype=float)
        return -(shape * self.voxel_size_cm) / 2.0 + (ijk + 0.5) * self.voxel_size_cm

    def ras_to_mcnp_local(self, point_ras_mm: np.ndarray) -> np.ndarray:
        return self.ijk_to_mcnp_local(self.ras_to_ijk(point_ras_mm))

    def mcnp_local_to_ijk(self, point_local_cm: np.ndarray) -> np.ndarray:
        point_local_cm = np.asarray(point_local_cm, dtype=float)
        shape = np.array(self.shape, dtype=float)
        return (point_local_cm + (shape * self.voxel_size_cm) / 2.0) / self.voxel_size_cm - 0.5

    def ijk_float_to_index(self, ijk: np.ndarray) -> np.ndarray:
        return np.floor(np.asarray(ijk, dtype=float)).astype(int)

    def is_inside_index(self, index: np.ndarray) -> bool:
        i, j, k = np.asarray(index, dtype=int)
        sx, sy, sz = self.shape
        return (0 <= i < sx) and (0 <= j < sy) and (0 <= k < sz)

    def voxel_center_from_index(self, index: np.ndarray) -> np.ndarray:
        return self.ijk_to_mcnp_local(np.asarray(index, dtype=float))


@dataclass(frozen=True)
class AirVoxelSearchResult:
    """Result of searching a CT ray for the first air voxel."""

    index: np.ndarray
    center_local_cm: np.ndarray
    crossed_voxel_count: int
    traversed_voxels: tuple[tuple[int, int, int], ...]


@dataclass(frozen=True)
class PatientPositioningResult:
    """Rigid transform and diagnostics needed to position a patient in MCNP."""

    frame: MCNPLocalFrame
    rotation: np.ndarray
    correction_rotation: np.ndarray
    translation_cm: np.ndarray
    beta_deg: float
    tumor_local_cm: np.ndarray
    skin_point_local_cm: np.ndarray
    air_voxel_index: np.ndarray
    air_voxel_local_cm: np.ndarray
    air_voxel_mcnp_cm: np.ndarray
    tumor_mcnp_cm: np.ndarray
    skin_point_mcnp_cm: np.ndarray
    beam_axis: np.ndarray
    target_beam_port_cm: np.ndarray
    traversed_voxels: tuple[tuple[int, int, int], ...]


@dataclass(frozen=True)
class PatientEntryTransformResult:
    """Rigid transform that maps a selected skin entrance point to a beam port."""

    frame: MCNPLocalFrame
    rotation: np.ndarray
    correction_rotation: np.ndarray
    translation_cm: np.ndarray
    tumor_local_cm: np.ndarray
    skin_entry_local_cm: np.ndarray
    tumor_mcnp_cm: np.ndarray
    skin_entry_mcnp_cm: np.ndarray
    beam_axis: np.ndarray
    beam_port_cm: np.ndarray


def _foreground_indices(mask_img: nib.Nifti1Image, threshold: float) -> np.ndarray:
    data = np.asarray(mask_img.get_fdata(), dtype=float)
    indices = np.argwhere(data > threshold)
    if indices.size == 0:
        raise ValueError("mask contains no foreground voxels")
    return indices


def _indices_to_ras_mm(image: nib.Nifti1Image, indices: np.ndarray) -> np.ndarray:
    indices = np.asarray(indices, dtype=float)
    homogeneous = np.column_stack([indices, np.ones(indices.shape[0], dtype=float)])
    return (np.asarray(image.affine, dtype=float) @ homogeneous.T).T[:, :3]


def compute_tumor_centroid_ras(
    gtv_mask_img: nib.Nifti1Image,
    mask_threshold: float = 0.5,
) -> np.ndarray:
    """
    Compute the GTV centroid in RAS coordinates, in millimetres.

    Parameters
    ----------
    gtv_mask_img
        Binary or probabilistic NIfTI mask of the gross tumour volume. The mask
        affine is used to convert voxel indices to RAS millimetres.
    mask_threshold
        Voxels with values greater than this threshold are included in the GTV.
        Use 0.5 for binary masks encoded as 0/1.

    Returns
    -------
    numpy.ndarray
        Three-element ``[R, A, S]`` centroid coordinate in millimetres.
    """
    indices = _foreground_indices(gtv_mask_img, mask_threshold)
    points_ras_mm = _indices_to_ras_mm(gtv_mask_img, indices)
    return points_ras_mm.mean(axis=0)


def _largest_connected_component(mask: np.ndarray) -> np.ndarray:
    labels = label(mask, connectivity=1)
    component_ids, counts = np.unique(labels[labels > 0], return_counts=True)
    if component_ids.size == 0:
        raise ValueError("patient mask contains no connected foreground component")
    return labels == component_ids[np.argmax(counts)]


def _extract_patient_mask_from_ct(
    ct_img: nib.Nifti1Image,
    patient_threshold_hu: float,
    max_hu: float | None,
    morph_radius_voxels: int,
    keep_largest_component: bool,
) -> np.ndarray:
    if morph_radius_voxels < 0:
        raise ValueError("morph_radius_voxels must be >= 0")

    ct_data = np.asarray(ct_img.get_fdata(), dtype=float)
    patient_mask = ct_data > patient_threshold_hu
    if max_hu is not None:
        patient_mask &= ct_data <= max_hu

    if morph_radius_voxels > 0:
        footprint = ball(morph_radius_voxels)
        patient_mask = binary_opening(patient_mask, footprint)
        patient_mask = binary_closing(patient_mask, footprint)

    if keep_largest_component:
        patient_mask = _largest_connected_component(patient_mask)

    return patient_mask


def extract_patient_surface_mask_from_ct(
    ct_img: nib.Nifti1Image,
    patient_threshold_hu: float = -500.0,
    max_hu: float | None = None,
    morph_radius_voxels: int = 2,
    keep_largest_component: bool = True,
    surface_thickness_voxels: int = 1,
) -> np.ndarray:
    """
    Derive a patient-surface mask from a CT image when no skin mask is available.

    Parameters
    ----------
    ct_img
        CT NIfTI image in Hounsfield Units. Its affine defines the returned
        surface-mask grid.
    patient_threshold_hu
        Lower HU threshold used to separate patient tissue from air. Voxels with
        HU greater than this value are treated as candidate patient voxels.
    max_hu
        Optional upper HU threshold. When set, voxels above this value are
        excluded before morphology, which can help suppress metal artifacts.
    morph_radius_voxels
        Radius of the spherical structuring element used for binary opening and
        closing. Opening removes small bright artifacts; closing fills small
        gaps. Set to 0 to disable these morphology steps.
    keep_largest_component
        If True, keep only the largest connected component after thresholding
        and morphology. This is useful for dropping isolated bed or implant
        fragments.
    surface_thickness_voxels
        Thickness of the extracted inner surface shell. A value of 1 returns
        boundary voxels from ``patient_mask & ~eroded(patient_mask)``. Larger
        values dilate that shell.

    Returns
    -------
    numpy.ndarray
        Boolean array on the CT grid where True marks candidate skin/surface
        voxels.
    """
    if morph_radius_voxels < 0:
        raise ValueError("morph_radius_voxels must be >= 0")
    if surface_thickness_voxels < 1:
        raise ValueError("surface_thickness_voxels must be >= 1")

    patient_mask = _extract_patient_mask_from_ct(
        ct_img=ct_img,
        patient_threshold_hu=patient_threshold_hu,
        max_hu=max_hu,
        morph_radius_voxels=morph_radius_voxels,
        keep_largest_component=keep_largest_component,
    )
    eroded = erosion(patient_mask, ball(1), mode="constant", cval=False)
    surface_mask = patient_mask & (~eroded)

    if surface_thickness_voxels > 1:
        surface_mask = binary_dilation(surface_mask, ball(surface_thickness_voxels - 1))
        surface_mask &= patient_mask

    if not np.any(surface_mask):
        raise ValueError("derived patient surface mask is empty")
    return surface_mask


def _closest_patient_boundary_point_ras(
    patient_mask: np.ndarray,
    reference_img: nib.Nifti1Image,
    point_ras_mm: np.ndarray,
) -> np.ndarray:
    affine = np.asarray(reference_img.affine, dtype=float)
    linear = affine[:3, :3]
    offdiag = linear - np.diag(np.diag(linear))
    if not np.allclose(offdiag, 0.0, atol=1e-8):
        raise ValueError("boundary point calculation requires a non-oblique affine")
    spacing = np.diag(linear)
    if np.any(spacing <= 0.0):
        raise ValueError("boundary point calculation requires a positive-diagonal affine")

    point_ras_mm = np.asarray(point_ras_mm, dtype=float)
    best_point = None
    best_distance_sq = np.inf
    shape = np.array(patient_mask.shape, dtype=int)

    for index in np.argwhere(patient_mask):
        center = (affine @ np.array([index[0], index[1], index[2], 1.0], dtype=float))[:3]
        lower = center - 0.5 * spacing
        upper = center + 0.5 * spacing

        for axis in range(3):
            for side in (-1, 1):
                neighbor = index.copy()
                neighbor[axis] += side
                inside_volume = np.all((neighbor >= 0) & (neighbor < shape))
                if inside_volume and patient_mask[tuple(neighbor)]:
                    continue

                candidate = np.clip(point_ras_mm, lower, upper)
                candidate[axis] = lower[axis] if side < 0 else upper[axis]
                distance_sq = float(np.sum((candidate - point_ras_mm) ** 2))
                if distance_sq < best_distance_sq:
                    best_distance_sq = distance_sq
                    best_point = candidate.copy()

    if best_point is None:
        raise ValueError("patient mask has no exposed boundary faces")
    return best_point


def compute_closest_skin_point_ras(
    tumor_centroid_ras_mm: np.ndarray,
    skin_mask_img: nib.Nifti1Image | None = None,
    ct_img: nib.Nifti1Image | None = None,
    skin_mask_threshold: float = 0.5,
    patient_threshold_hu: float = -500.0,
    max_hu: float | None = None,
    morph_radius_voxels: int = 2,
    keep_largest_component: bool = True,
    surface_thickness_voxels: int = 1,
    return_boundary_point: bool = True,
) -> np.ndarray:
    """
    Compute the skin/surface voxel closest to a tumour centroid in RAS mm.

    Parameters
    ----------
    tumor_centroid_ras_mm
        Three-element tumour centroid coordinate ``[R, A, S]`` in millimetres.
    skin_mask_img
        Optional binary or probabilistic NIfTI skin mask. When provided, this is
        used directly as the candidate skin surface.
    ct_img
        CT NIfTI image in Hounsfield Units. Required only when ``skin_mask_img``
        is not provided; in that case a surface mask is derived from HU
        thresholding and morphology.
    skin_mask_threshold
        Voxels with values greater than this threshold are included when
        ``skin_mask_img`` is provided.
    patient_threshold_hu
        Lower HU threshold used to derive the patient mask from ``ct_img`` when
        no skin mask is available.
    max_hu
        Optional upper HU threshold used during CT-derived patient extraction to
        suppress very high-HU artifacts.
    morph_radius_voxels
        Radius of the binary opening/closing structuring element used for the
        CT-derived patient mask. Set to 0 to disable morphology.
    keep_largest_component
        If True, retain only the largest connected patient component when using
        CT-derived skin extraction.
    surface_thickness_voxels
        Thickness of the extracted CT-derived skin/surface shell in voxels.
    return_boundary_point
        When using ``ct_img`` without ``skin_mask_img``, return the closest
        point on the exposed patient-mask boundary faces. This gives a physical
        surface coordinate rather than the centre of the nearest surface voxel.

    Returns
    -------
    numpy.ndarray
        Three-element closest skin/surface coordinate ``[R, A, S]`` in
        millimetres.
    """
    tumor_centroid_ras_mm = np.asarray(tumor_centroid_ras_mm, dtype=float)
    if tumor_centroid_ras_mm.shape != (3,):
        raise ValueError("tumor_centroid_ras_mm must be a 3-vector")

    if skin_mask_img is not None:
        candidate_img = skin_mask_img
        candidate_indices = _foreground_indices(skin_mask_img, skin_mask_threshold)
    else:
        if ct_img is None:
            raise ValueError("ct_img is required when skin_mask_img is not provided")
        candidate_img = ct_img
        patient_mask = _extract_patient_mask_from_ct(
            ct_img=ct_img,
            patient_threshold_hu=patient_threshold_hu,
            max_hu=max_hu,
            morph_radius_voxels=morph_radius_voxels,
            keep_largest_component=keep_largest_component,
        )
        if return_boundary_point:
            return _closest_patient_boundary_point_ras(
                patient_mask=patient_mask,
                reference_img=ct_img,
                point_ras_mm=tumor_centroid_ras_mm,
            )

        eroded = erosion(patient_mask, ball(1), mode="constant", cval=False)
        surface_mask = patient_mask & (~eroded)
        if surface_thickness_voxels > 1:
            surface_mask = binary_dilation(surface_mask, ball(surface_thickness_voxels - 1))
            surface_mask &= patient_mask
        if not np.any(surface_mask):
            raise ValueError("derived patient surface mask is empty")
        candidate_indices = np.argwhere(surface_mask)

    candidate_points_ras_mm = _indices_to_ras_mm(candidate_img, candidate_indices)
    distances_sq = np.sum((candidate_points_ras_mm - tumor_centroid_ras_mm) ** 2, axis=1)
    return candidate_points_ras_mm[int(np.argmin(distances_sq))]


def compute_auto_beta_deg(
    skin_point_local_cm: np.ndarray,
    center_local_cm: np.ndarray,
) -> float:
    """Compute notebook-style beta angle in the local X-Z plane."""
    v_beta = np.asarray(skin_point_local_cm, dtype=float) - np.asarray(center_local_cm, dtype=float)
    return float(np.degrees(np.arctan2(v_beta[0], -v_beta[2])))


def compute_patient_rotation(
    tumor_local_cm: np.ndarray,
    skin_point_local_cm: np.ndarray,
    center_local_cm: np.ndarray,
    beam_axis: np.ndarray,
    alpha_deg: float = 0.0,
    beta_deg: float = 0.0,
    gamma_deg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return final and corrective rotations for aligning skin-to-tumor with beam."""
    initial_rotation = (
        rotation_z(np.radians(alpha_deg))
        @ rotation_y(np.radians(beta_deg))
        @ rotation_x(np.radians(gamma_deg))
    )

    skin_rot = rotate_about_center(skin_point_local_cm, center_local_cm, initial_rotation)
    tumor_rot = rotate_about_center(tumor_local_cm, center_local_cm, initial_rotation)
    skin_to_tumor = normalize(tumor_rot - skin_rot)

    correction_rotation = rotation_from_vectors(skin_to_tumor, beam_axis)
    return correction_rotation @ initial_rotation, correction_rotation


def compute_patient_entry_mcnp_transform(
    ct_img: nib.Nifti1Image,
    tumor_centroid_ras_mm: np.ndarray,
    skin_entry_point_ras_mm: np.ndarray,
    beam_port_cm: np.ndarray,
    beam_axis: np.ndarray | None = None,
    alpha_deg: float = 0.0,
    beta_deg: float = 0.0,
    gamma_deg: float = 0.0,
) -> PatientEntryTransformResult:
    """
    Compute a patient transform using the selected skin entrance point as anchor.

    The returned transform satisfies both:

    - ``translation_cm + rotation @ skin_entry_local_cm == beam_port_cm``
    - the transformed skin-entry-to-tumour direction is parallel to
      ``beam_axis``.
    """
    frame = MCNPLocalFrame.from_nifti(ct_img)
    beam_axis = normalize(np.array([0.0, 0.0, 1.0]) if beam_axis is None else beam_axis)
    beam_port_cm = np.asarray(beam_port_cm, dtype=float)

    tumor_local_cm = frame.ras_to_mcnp_local(tumor_centroid_ras_mm)
    skin_entry_local_cm = frame.ras_to_mcnp_local(skin_entry_point_ras_mm)

    rotation, correction_rotation = compute_patient_rotation(
        tumor_local_cm=tumor_local_cm,
        skin_point_local_cm=skin_entry_local_cm,
        center_local_cm=frame.center_local_cm,
        beam_axis=beam_axis,
        alpha_deg=alpha_deg,
        beta_deg=beta_deg,
        gamma_deg=gamma_deg,
    )
    translation_cm = beam_port_cm - rotation @ skin_entry_local_cm
    skin_entry_mcnp_cm = translation_cm + rotation @ skin_entry_local_cm
    tumor_mcnp_cm = translation_cm + rotation @ tumor_local_cm

    return PatientEntryTransformResult(
        frame=frame,
        rotation=rotation,
        correction_rotation=correction_rotation,
        translation_cm=translation_cm,
        tumor_local_cm=tumor_local_cm,
        skin_entry_local_cm=skin_entry_local_cm,
        tumor_mcnp_cm=tumor_mcnp_cm,
        skin_entry_mcnp_cm=skin_entry_mcnp_cm,
        beam_axis=beam_axis,
        beam_port_cm=beam_port_cm,
    )


def first_air_voxel_along_ray(
    frame: MCNPLocalFrame,
    start_local_cm: np.ndarray,
    direction_local: np.ndarray,
    ct_data: np.ndarray,
    air_threshold_hu: float = -900.0,
    max_search_cm: float = 20.0,
    step_fraction: float = 0.2,
) -> AirVoxelSearchResult:
    """Find the first air voxel crossed by a ray in the MCNP local frame."""
    if step_fraction <= 0.0:
        raise ValueError("step_fraction must be > 0")
    if max_search_cm <= 0.0:
        raise ValueError("max_search_cm must be > 0")

    direction_local = normalize(direction_local)
    step_cm = step_fraction * float(np.min(frame.voxel_size_cm))
    max_steps = int(np.ceil(max_search_cm / step_cm))

    start_idx = frame.ijk_float_to_index(frame.mcnp_local_to_ijk(start_local_cm))
    if not frame.is_inside_index(start_idx):
        raise ValueError("ray start point is outside the CT volume")

    visited = {tuple(int(value) for value in start_idx)}
    traversed_voxels = [tuple(int(value) for value in start_idx)]
    crossed_voxel_count = 0
    point = np.asarray(start_local_cm, dtype=float)

    for _ in range(max_steps):
        point = point + step_cm * direction_local
        idx = frame.ijk_float_to_index(frame.mcnp_local_to_ijk(point))

        if not frame.is_inside_index(idx):
            raise RuntimeError("ray exited the CT volume before finding an air voxel")

        idx_t = tuple(int(value) for value in idx)
        if idx_t in visited:
            continue

        visited.add(idx_t)
        traversed_voxels.append(idx_t)
        crossed_voxel_count += 1

        if ct_data[idx_t] <= air_threshold_hu:
            return AirVoxelSearchResult(
                index=np.asarray(idx, dtype=int),
                center_local_cm=frame.voxel_center_from_index(idx),
                crossed_voxel_count=crossed_voxel_count,
                traversed_voxels=tuple(traversed_voxels),
            )

    raise RuntimeError("no air voxel found within max_search_cm")


def compute_patient_mcnp_transform(
    ct_img: nib.Nifti1Image,
    tumor_centroid_ras_mm: np.ndarray,
    closest_skin_point_ras_mm: np.ndarray,
    target_beam_port_cm: np.ndarray,
    beam_axis: np.ndarray | None = None,
    alpha_deg: float = 0.0,
    beta_deg: float | None = None,
    gamma_deg: float = 0.0,
    air_threshold_hu: float = -900.0,
    air_search_side: AirSearchSide = "upstream",
    max_search_cm: float = 20.0,
    step_fraction: float = 0.2,
    extra_shift_cm: np.ndarray | None = None,
) -> PatientPositioningResult:
    """Compute the MCNP rigid transform that positions patient anatomy on a beam."""
    frame = MCNPLocalFrame.from_nifti(ct_img)
    beam_axis = normalize(np.array([0.0, 0.0, 1.0]) if beam_axis is None else beam_axis)
    target_beam_port_cm = np.asarray(target_beam_port_cm, dtype=float)
    extra_shift_cm = (
        np.zeros(3, dtype=float)
        if extra_shift_cm is None
        else np.asarray(extra_shift_cm, dtype=float)
    )

    tumor_local_cm = frame.ras_to_mcnp_local(tumor_centroid_ras_mm)
    skin_point_local_cm = frame.ras_to_mcnp_local(closest_skin_point_ras_mm)

    if beta_deg is None:
        beta_deg = compute_auto_beta_deg(skin_point_local_cm, frame.center_local_cm)

    rotation, correction_rotation = compute_patient_rotation(
        tumor_local_cm=tumor_local_cm,
        skin_point_local_cm=skin_point_local_cm,
        center_local_cm=frame.center_local_cm,
        beam_axis=beam_axis,
        alpha_deg=alpha_deg,
        beta_deg=beta_deg,
        gamma_deg=gamma_deg,
    )

    beam_dir_local = normalize(rotation.T @ beam_axis)
    if air_search_side == "upstream":
        air_search_dir_local = -beam_dir_local
    elif air_search_side == "downstream":
        air_search_dir_local = beam_dir_local
    else:
        raise ValueError("air_search_side must be 'upstream' or 'downstream'")

    air_result = first_air_voxel_along_ray(
        frame=frame,
        start_local_cm=skin_point_local_cm,
        direction_local=air_search_dir_local,
        ct_data=ct_img.get_fdata(),
        air_threshold_hu=air_threshold_hu,
        max_search_cm=max_search_cm,
        step_fraction=step_fraction,
    )

    translation_cm = target_beam_port_cm - rotation @ air_result.center_local_cm + extra_shift_cm

    air_voxel_mcnp_cm = translation_cm + rotation @ air_result.center_local_cm
    skin_point_mcnp_cm = translation_cm + rotation @ skin_point_local_cm
    tumor_mcnp_cm = translation_cm + rotation @ tumor_local_cm

    return PatientPositioningResult(
        frame=frame,
        rotation=rotation,
        correction_rotation=correction_rotation,
        translation_cm=translation_cm,
        beta_deg=float(beta_deg),
        tumor_local_cm=tumor_local_cm,
        skin_point_local_cm=skin_point_local_cm,
        air_voxel_index=air_result.index,
        air_voxel_local_cm=air_result.center_local_cm,
        air_voxel_mcnp_cm=air_voxel_mcnp_cm,
        tumor_mcnp_cm=tumor_mcnp_cm,
        skin_point_mcnp_cm=skin_point_mcnp_cm,
        beam_axis=beam_axis,
        target_beam_port_cm=target_beam_port_cm,
        traversed_voxels=air_result.traversed_voxels,
    )
