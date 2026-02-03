import unittest
import numpy as np

from BNCTDosimetry.mcgenerator.geometry import (
    generate_cylindrical_hollow_mask,
    generate_patient_skull_skin_sphere_masks,
)
from BNCTDosimetry.mcgenerator.nifti import nifti_from_mask
from BNCTDosimetry.mcgenerator.synthetic_patient import SyntheticPatientGenerator


class TestSyntheticPatient(unittest.TestCase):
    def test_hollow_cylinder_closed_for_odd_thickness(self):
        shape = (50, 50, 50)
        spacing = (1.0, 1.0, 1.0)
        thickness = 5
        outer_radius = 15
        height = 40

        mask = generate_cylindrical_hollow_mask(
            shape, spacing, thickness, outer_radius, height
        )

        # Ensure the center voxel is empty (inside cavity)
        center = tuple((np.array(shape) // 2).tolist())
        self.assertEqual(mask[center], 0)

        # Ensure a cap voxel at +Z end exists
        z_cap = center[2] + int(height / 2) - 1
        self.assertEqual(mask[center[0], center[1], z_cap], 1)

    def test_affine_centers_volume(self):
        shape = (10, 12, 14)
        mask = np.zeros(shape, dtype=np.uint8)
        img = nifti_from_mask(mask, (2.0, 3.0, 4.0), edge_aligned=False)

        center_voxel = (np.array(shape, dtype=float) - 1.0) / 2.0
        voxel_h = np.array([*center_voxel, 1.0])
        world = img.affine @ voxel_h
        self.assertTrue(np.allclose(world[:3], [0.0, 0.0, 0.0], atol=1e-6))

    def test_generator_outputs_shapes(self):
        gen = SyntheticPatientGenerator(
            shape=(60, 60, 60),
            spacing=(1.0, 1.0, 1.0),
            patient_radius_mm=20,
            cylinder_height_mm=40,
            sphere_radius_mm=6,
            sphere_distance_mm=4,
            skull_thickness_mm=4,
            skin_thickness_mm=2,
        )
        masks = gen.generate_masks()
        self.assertEqual(set(masks.keys()), {"patient", "brain", "tumour", "skull", "skin"})
        for mask in masks.values():
            self.assertEqual(mask.shape, (60, 60, 60))


if __name__ == "__main__":
    unittest.main()
