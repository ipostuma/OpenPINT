import unittest
import importlib.util
from pathlib import Path

import numpy as np

from BNCTDosimetry.mcgenerator.geometry import (
    generate_cylindrical_hollow_mask,
    generate_patient_skull_skin_sphere_masks,
)
from BNCTDosimetry.mcgenerator.nifti import nifti_from_mask
from BNCTDosimetry.mcgenerator.synthetic_patient import SyntheticPatientGenerator


def load_patient_rotation_example():
    module_path = (
        Path(__file__).resolve().parents[1]
        / "examples"
        / "patient_rotation"
        / "generate_patient_rotation_mcnp.py"
    )
    spec = importlib.util.spec_from_file_location(
        "generate_patient_rotation_mcnp",
        module_path,
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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

    def test_generator_accepts_explicit_tumour_center(self):
        gen = SyntheticPatientGenerator(
            shape=(80, 80, 80),
            spacing=(1.0, 1.0, 1.0),
            patient_radius_mm=30,
            cylinder_height_mm=60,
            sphere_radius_mm=4,
            sphere_distance_mm=5,
            skull_thickness_mm=4,
            skin_thickness_mm=2,
            sphere_center_mm=(8.0, -6.0, 10.0),
        )

        tumour_indices = np.argwhere(gen.generate_masks()["tumour"])
        coordinate_centroid = (
            tumour_indices - np.array(gen.shape, dtype=float) / 2.0 + 0.5
        ) * np.array(gen.spacing)

        self.assertTrue(
            np.allclose(
                coordinate_centroid.mean(axis=0),
                gen.tumour_center_mm(),
                atol=0.25,
            )
        )

    def test_random_tumour_center_is_reproducible_and_contained(self):
        gen = SyntheticPatientGenerator(
            shape=(80, 80, 80),
            spacing=(1.0, 1.0, 1.0),
            patient_radius_mm=30,
            cylinder_height_mm=60,
            sphere_radius_mm=4,
            sphere_distance_mm=5,
            skull_thickness_mm=4,
            skin_thickness_mm=2,
        )

        center = gen.sample_random_tumour_center_mm(seed=42)

        self.assertTrue(np.allclose(center, gen.sample_random_tumour_center_mm(seed=42)))
        self.assertLessEqual(
            np.linalg.norm(center[:2]) + gen.sphere_radius_mm,
            gen.patient_radius_mm,
        )
        self.assertLessEqual(
            abs(center[2]) + gen.sphere_radius_mm,
            gen.cylinder_height_mm / 2.0,
        )

    def test_explicit_tumour_center_must_fit_inside_patient(self):
        gen = SyntheticPatientGenerator(
            shape=(80, 80, 80),
            spacing=(1.0, 1.0, 1.0),
            patient_radius_mm=30,
            cylinder_height_mm=60,
            sphere_radius_mm=4,
            sphere_distance_mm=5,
            skull_thickness_mm=4,
            skin_thickness_mm=2,
            sphere_center_mm=(28.0, 0.0, 0.0),
        )

        with self.assertRaisesRegex(ValueError, "fit within"):
            gen.generate_masks()

    def test_patient_rotation_example_has_closed_skin_and_skull_caps(self):
        example = load_patient_rotation_example()
        shape = (120, 120, 140)
        spacing = (2.0, 2.0, 2.0)
        patient_radius = 100.0
        cylinder_height = 240.0
        skull_thickness = 5.0
        skin_thickness = 3.0

        masks, _, _ = example.generate_cylindrical_patient_with_y_tumour(
            shape=shape,
            spacing_mm=spacing,
            patient_radius_mm=patient_radius,
            cylinder_height_mm=cylinder_height,
            tumour_radius_mm=10.0,
            tumour_depth_mm=20.0,
            skull_thickness_mm=skull_thickness,
            skin_thickness_mm=skin_thickness,
        )

        center = tuple((np.array(shape) // 2).tolist())
        z = np.arange(shape[2])
        z_mm = (z - shape[2] / 2 + 0.5) * spacing[2]

        top_skin = int(np.flatnonzero(z_mm <= cylinder_height / 2.0)[-1])
        top_skull = int(
            np.flatnonzero(z_mm <= (cylinder_height / 2.0 - skin_thickness))[-1]
        )
        top_brain = int(
            np.flatnonzero(
                z_mm
                <= (
                    cylinder_height / 2.0
                    - skin_thickness
                    - skull_thickness
                )
            )[-1]
        )

        self.assertEqual(masks["SKIN"][center[0], center[1], top_skin], 1)
        self.assertEqual(masks["BONE"][center[0], center[1], top_skull], 1)
        self.assertEqual(masks["BRAIN"][center[0], center[1], top_brain], 1)


if __name__ == "__main__":
    unittest.main()
