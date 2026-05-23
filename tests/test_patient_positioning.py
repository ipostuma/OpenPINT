import unittest

import nibabel as nib
import numpy as np

from BNCTDosimetry.mcgenerator.mcnp import format_mcnp_tr_card
from BNCTDosimetry.mcgenerator.patient_positioning import (
    MCNPLocalFrame,
    compute_closest_skin_point_ras,
    compute_patient_entry_mcnp_transform,
    compute_patient_mcnp_transform,
    compute_tumor_centroid_ras,
    first_air_voxel_along_ray,
)
from BNCTDosimetry.mcgenerator.transforms import (
    normalize,
    rotation_from_vectors,
)


def make_test_ct(shape=(5, 5, 5), spacing_mm=(1.0, 1.0, 1.0)):
    data = np.zeros(shape, dtype=np.float32)
    affine = np.eye(4, dtype=float)
    affine[0, 0] = spacing_mm[0]
    affine[1, 1] = spacing_mm[1]
    affine[2, 2] = spacing_mm[2]
    return nib.Nifti1Image(data, affine)


class TestPatientPositioning(unittest.TestCase):
    def test_rotation_matrix_aligns_vector_a_to_b(self):
        source = np.array([1.0, 1.0, 0.0])
        target = np.array([0.0, 0.0, 1.0])

        rotation = rotation_from_vectors(source, target)

        self.assertTrue(np.allclose(rotation @ normalize(source), normalize(target), atol=1e-8))
        self.assertTrue(np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-8))
        self.assertAlmostEqual(np.linalg.det(rotation), 1.0, places=8)

    def test_ras_ijk_mcnp_local_conversion_is_consistent(self):
        img = make_test_ct(shape=(4, 6, 8), spacing_mm=(2.0, 3.0, 4.0))
        frame = MCNPLocalFrame.from_nifti(img)

        point_ras = np.array([2.0, 6.0, 12.0])
        ijk = frame.ras_to_ijk(point_ras)
        local = frame.ijk_to_mcnp_local(ijk)
        roundtrip_ijk = frame.mcnp_local_to_ijk(local)

        self.assertTrue(np.allclose(ijk, [1.0, 2.0, 3.0], atol=1e-8))
        self.assertTrue(np.allclose(roundtrip_ijk, ijk, atol=1e-8))
        self.assertTrue(np.allclose(frame.center_local_cm, [0.0, 0.0, 0.0], atol=1e-8))

    def test_mcnp_local_frame_rejects_negative_diagonal_affine(self):
        data = np.zeros((4, 4, 4), dtype=np.float32)
        affine = np.diag([-1.0, 1.0, 1.0, 1.0])
        img = nib.Nifti1Image(data, affine)

        with self.assertRaisesRegex(ValueError, "positive-diagonal affine"):
            MCNPLocalFrame.from_nifti(img)

    def test_first_air_voxel_search_on_synthetic_ct(self):
        img = make_test_ct()
        data = img.get_fdata()
        data[2, 2, 1] = -1000.0
        frame = MCNPLocalFrame.from_nifti(img)
        start = frame.voxel_center_from_index(np.array([2, 2, 2]))

        result = first_air_voxel_along_ray(
            frame=frame,
            start_local_cm=start,
            direction_local=np.array([0.0, 0.0, -1.0]),
            ct_data=data,
            air_threshold_hu=-900.0,
            max_search_cm=1.0,
        )

        self.assertTrue(np.array_equal(result.index, [2, 2, 1]))
        self.assertEqual(result.crossed_voxel_count, 1)
        self.assertEqual(result.traversed_voxels[0], (2, 2, 2))

    def test_tumor_centroid_and_closest_skin_point_from_masks(self):
        gtv = np.zeros((5, 5, 5), dtype=np.uint8)
        gtv[1, 2, 2] = 1
        gtv[3, 2, 2] = 1
        gtv_img = nib.Nifti1Image(gtv, np.eye(4))

        skin = np.zeros((5, 5, 5), dtype=np.uint8)
        skin[0, 2, 2] = 1
        skin[4, 2, 2] = 1
        skin_img = nib.Nifti1Image(skin, np.eye(4))

        centroid = compute_tumor_centroid_ras(gtv_img)
        closest_skin = compute_closest_skin_point_ras(centroid, skin_mask_img=skin_img)

        self.assertTrue(np.allclose(centroid, [2.0, 2.0, 2.0], atol=1e-8))
        self.assertTrue(
            np.allclose(closest_skin, [0.0, 2.0, 2.0], atol=1e-8)
            or np.allclose(closest_skin, [4.0, 2.0, 2.0], atol=1e-8)
        )

    def test_closest_skin_point_from_ct_threshold_surface(self):
        data = np.full((7, 7, 7), -1000.0, dtype=np.float32)
        data[1:6, 1:6, 1:6] = 0.0
        ct_img = nib.Nifti1Image(data, np.eye(4))

        closest_skin = compute_closest_skin_point_ras(
            tumor_centroid_ras_mm=np.array([3.0, 3.0, 3.0]),
            ct_img=ct_img,
            patient_threshold_hu=-500.0,
            morph_radius_voxels=0,
        )

        self.assertTrue(np.isclose(np.linalg.norm(closest_skin - [3.0, 3.0, 3.0]), 2.5))

    def test_closest_skin_point_from_ct_returns_boundary_not_voxel_center(self):
        shape = (100, 100, 120)
        spacing = np.array([2.0, 2.0, 2.0])
        affine = np.eye(4)
        affine[0, 0] = spacing[0]
        affine[1, 1] = spacing[1]
        affine[2, 2] = spacing[2]
        affine[:3, 3] = [-99.0, -99.0, -119.0]

        coords = [
            affine[axis, axis] * np.arange(shape[axis]) + affine[axis, 3]
            for axis in range(3)
        ]
        x, y, z = np.meshgrid(coords[0], coords[1], coords[2], indexing="ij")
        patient = (x**2 + y**2 <= 100.0**2) & (np.abs(z) <= 119.0)
        data = np.full(shape, -1000.0, dtype=np.float32)
        data[patient] = 0.0
        ct_img = nib.Nifti1Image(data, affine)

        closest_skin = compute_closest_skin_point_ras(
            tumor_centroid_ras_mm=np.array([0.0, 80.0, 0.0]),
            ct_img=ct_img,
            patient_threshold_hu=-500.0,
            morph_radius_voxels=0,
        )

        self.assertTrue(np.allclose(closest_skin, [0.0, 100.0, 0.0], atol=1e-8))

    def test_patient_transform_places_air_voxel_and_aligns_beam(self):
        img = make_test_ct()
        data = img.get_fdata()
        data[2, 2, 1] = -1000.0
        img = nib.Nifti1Image(data, img.affine)

        result = compute_patient_mcnp_transform(
            ct_img=img,
            tumor_centroid_ras_mm=np.array([2.0, 2.0, 3.0]),
            closest_skin_point_ras_mm=np.array([2.0, 2.0, 2.0]),
            target_beam_port_cm=np.array([0.0, 0.0, 54.0]),
            beam_axis=np.array([0.0, 0.0, 1.0]),
            beta_deg=0.0,
            extra_shift_cm=np.array([0.0, 0.0, 7.0]),
            max_search_cm=1.0,
        )

        expected_air_position = np.array([0.0, 0.0, 61.0])
        skin_to_tumor = normalize(result.tumor_mcnp_cm - result.skin_point_mcnp_cm)

        self.assertTrue(np.allclose(result.air_voxel_mcnp_cm, expected_air_position, atol=1e-8))
        self.assertTrue(np.allclose(skin_to_tumor, result.beam_axis, atol=1e-8))
        self.assertTrue(format_mcnp_tr_card(51, result.translation_cm, result.rotation).startswith("TR51"))

    def test_patient_entry_transform_places_skin_entry_at_beam_port(self):
        img = make_test_ct()

        result = compute_patient_entry_mcnp_transform(
            ct_img=img,
            tumor_centroid_ras_mm=np.array([2.0, 2.0, 3.0]),
            skin_entry_point_ras_mm=np.array([2.0, 2.0, 2.0]),
            beam_port_cm=np.array([0.0, 0.0, 54.0]),
            beam_axis=np.array([0.0, 0.0, 1.0]),
            alpha_deg=180.0,
        )
        skin_to_tumor = normalize(result.tumor_mcnp_cm - result.skin_entry_mcnp_cm)

        self.assertTrue(np.allclose(result.skin_entry_mcnp_cm, [0.0, 0.0, 54.0], atol=1e-8))
        self.assertTrue(np.allclose(skin_to_tumor, result.beam_axis, atol=1e-8))


if __name__ == "__main__":
    unittest.main()
