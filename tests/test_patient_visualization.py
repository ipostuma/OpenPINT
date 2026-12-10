"""Geometry checks for the optional patient visualization backend."""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import nibabel as nib
import numpy as np

from OpenPINT.mcgenerator.patient_positioning import MCNPLocalFrame
from OpenPINT.mcgenerator.plotting import (
    _nifti_to_mcnp_matrix,
)
from OpenPINT.mcgenerator.patient_visualization import (
    beam_meshes, common_scene_bounds, compute_beam_patient_intersection,
    mask_to_surface, render_patient_figure_set, voxel_to_scene_matrix,
)


class TestPatientVisualization(unittest.TestCase):
    def setUp(self):
        affine = np.diag([1.5, 2.0, 3.0, 1.0])
        affine[:3, 3] = [-10, 7, 5]
        self.data = np.zeros((12, 13, 14), dtype=np.uint8)
        self.data[2:9, 3:10, 4:11] = 1
        self.image = nib.Nifti1Image(self.data.copy(), affine)
        angle = 0.63
        rotation = np.array([[np.cos(angle), -np.sin(angle), 0],
                             [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
        self.positioning = SimpleNamespace(
            frame=MCNPLocalFrame.from_nifti(self.image), rotation=rotation,
            translation_cm=np.array([2.0, -3.0, 54.0]),
        )

    def test_matrix_maps_image_affine_through_reference_and_rigid_transform(self):
        other_affine = self.image.affine.copy()
        other_affine[:3, 3] += [3.0, -4.0, 6.0]
        other = nib.Nifti1Image(self.data, other_affine)
        ijk = np.array([4.3, 5.7, 7.2, 1.0])
        ras = (other_affine @ ijk)[:3]
        local = self.positioning.frame.ras_to_mcnp_local(ras)
        expected = self.positioning.rotation @ local + self.positioning.translation_cm
        actual = (_nifti_to_mcnp_matrix(other, self.positioning) @ ijk)[:3]
        np.testing.assert_allclose(actual, expected, atol=1e-12)
        np.testing.assert_allclose((voxel_to_scene_matrix(other, self.positioning) @ ijk)[:3],
                                   expected * 10, atol=1e-11)

    def test_comparison_bounds_cover_each_transformed_image_and_beam(self):
        from OpenPINT.mcgenerator.patient_visualization import image_bounds
        self.positioning.beam_axis = np.array([0., 0., 1.])
        self.positioning.beam_port_cm = np.array([0., 0., 54.])
        moved = SimpleNamespace(**vars(self.positioning))
        moved.translation_cm = self.positioning.translation_cm + [8., -3., 1.]
        bounds = common_scene_bounds(self.image, [self.positioning, moved], 20., 50.).reshape(3, 2)
        for positioning in (self.positioning, moved):
            corners = image_bounds(self.image, positioning)
            self.assertTrue(np.all(corners >= bounds[:, 0] - 1e-8))
            self.assertTrue(np.all(corners <= bounds[:, 1] + 1e-8))

    def test_figure_set_writes_presets_and_angle_comparisons(self):
        calls = []

        def fake_render(**options):
            calls.append(options)
            for key in ("output_png", "output_gltf"):
                path = options.get(key)
                if path:
                    Path(path).write_bytes(b"figure")
            return SimpleNamespace(close=lambda: None)

        with tempfile.TemporaryDirectory() as output_dir:
            with patch("OpenPINT.mcgenerator.patient_visualization.common_scene_bounds",
                       return_value=np.arange(6)), patch(
                           "OpenPINT.mcgenerator.patient_visualization.render_patient_scene",
                           side_effect=fake_render):
                render_patient_figure_set({}, self.image, self.positioning, output_dir,
                                          comparisons=[(0., self.positioning), (90., self.positioning)])
            names = {path.name for path in Path(output_dir).iterdir()}
            self.assertTrue({"aligned_patient_3d.png", "aligned_patient_3d_pyvista.gltf",
                             "treatment_alpha_180.png", "anatomical.png", "cutaway.png",
                             "treatment_alpha_0.png", "treatment_alpha_90.png",
                             "comparison_01.png", "comparison_02.png"} <= names)
            self.assertEqual([call["preset"] for call in calls],
                             ["treatment", "anatomical", "cutaway", "treatment", "treatment"])

    @unittest.skipUnless(importlib.util.find_spec("pyvista"), "PyVista is optional")
    def test_beam_intersects_actual_surface_and_never_extends_beyond_it(self):
        import pyvista as pv
        # A non-cylindrical rectangular surface, with a central axis which does
        # not pass through the tumour or the centre of the patient.
        body = pv.Box(bounds=(-5, 5, -4, 4, 7, 17)).triangulate()
        geometry = compute_beam_patient_intersection(body, [2, 1, 0], [0, 0, 1], 4, 20, 3, 24)
        np.testing.assert_allclose(geometry["central_entry"], [2, 1, 7], atol=1e-6)
        valid = np.isfinite(geometry["hits"]).all(axis=1)
        self.assertTrue(valid.any())
        self.assertTrue((~valid).any())  # edge rays miss the body
        np.testing.assert_allclose(geometry["hits"][valid, 2], 7, atol=1e-6)
        envelope, footprint, aperture = beam_meshes(geometry)
        self.assertGreater(envelope.n_cells, 0)
        self.assertGreater(footprint.n_cells, 0)
        self.assertGreater(aperture.n_cells, 0)
        self.assertLessEqual(envelope.points[:, 2].max(), 7 + 1e-6)

        # A beam can partly illuminate the body even when its centre misses it.
        off_axis = compute_beam_patient_intersection(body, [7, 0, 0], [0, 0, 1], 4, 20, 3, 24)
        self.assertIsNone(off_axis["central_entry"])
        self.assertGreater(len(off_axis["triangles"]), 0)
        self.assertGreater(beam_meshes(off_axis)[1].n_cells, 0)

    @unittest.skipUnless(importlib.util.find_spec("pyvista"), "PyVista is optional")
    def test_scene_surface_has_physical_dimensions_and_preserves_input(self):
        mesh = mask_to_surface(self.image, self.positioning, 0)
        expected = (_nifti_to_mcnp_matrix(self.image, self.positioning)
                    @ np.array([5., 6., 7., 1.]))[:3] * 10
        np.testing.assert_allclose(mesh.center, expected, atol=1e-4)
        self.assertEqual(mesh.n_open_edges, 0)
        np.testing.assert_array_equal(np.asarray(self.image.dataobj), self.data)


if __name__ == "__main__":
    unittest.main()
