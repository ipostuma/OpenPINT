#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


from OpenPINT.mcgenerator import (  # noqa: E402
    build_lattice,
    build_material_cards,
    build_material_cells,
    build_sim_mask,
    build_simulation_volume,
    compute_closest_skin_point_ras,
    compute_patient_entry_mcnp_transform,
    compute_tumor_centroid_ras,
    export_patient_entry_alignment_paraview,
    extract_patient_surface_mask_from_ct,
    format_mcnp_tr_card,
    generate_cylinder_mask,
    generate_cylindrical_hollow_mask,
    meshgrid,
    nifti_from_mask,
    plot_patient_entry_alignment_at_beam_port,
    plot_patient_entry_alignment_3d_matplotlib,
    plot_patient_entry_alignment_3d_pyvista,
    plot_patient_entry_point_definition,
    save_bbox_json,
    write_mcnp_input,
)
from OpenPINT.mcgenerator.bbox import (  # noqa: E402
    compute_tight_bbox_from_mask,
    crop_to_bbox,
)
from OpenPINT.mcgenerator.io import load_materials  # noqa: E402


MASK_ORDER = ["BONE", "BRAIN", "SKIN", "AIR", "GTV"]


def generate_cylindrical_patient_with_y_tumour(
    shape: tuple[int, int, int],
    spacing_mm: tuple[float, float, float],
    patient_radius_mm: float,
    cylinder_height_mm: float,
    tumour_radius_mm: float,
    tumour_depth_mm: float,
    skull_thickness_mm: float,
    skin_thickness_mm: float,
) -> tuple[dict[str, np.ndarray], np.ndarray, nib.Nifti1Image]:
    """Build masks and a simple HU CT for a cylinder along Z with tumour on +Y."""
    x, y, z = meshgrid(shape, spacing_mm)

    brain_radius_mm = patient_radius_mm - skull_thickness_mm - skin_thickness_mm
    brain_height_mm = cylinder_height_mm - 2.0 * (skull_thickness_mm + skin_thickness_mm)
    if brain_radius_mm <= 0:
        raise ValueError("patient radius must be larger than skull + skin thickness")
    if brain_height_mm <= 0:
        raise ValueError("cylinder height must be larger than twice the skull + skin thickness")

    skin_inner_radius_mm = patient_radius_mm - skin_thickness_mm
    skin = generate_cylindrical_hollow_mask(
        shape,
        spacing_mm,
        skin_thickness_mm,
        patient_radius_mm,
        cylinder_height_mm,
    ).astype(bool)
    skull = generate_cylindrical_hollow_mask(
        shape,
        spacing_mm,
        skull_thickness_mm,
        skin_inner_radius_mm,
        cylinder_height_mm - 2.0 * skin_thickness_mm,
    ).astype(bool)
    brain = generate_cylinder_mask(
        shape,
        spacing_mm,
        brain_radius_mm,
        brain_height_mm,
    ).astype(bool)
    patient = generate_cylinder_mask(
        shape,
        spacing_mm,
        patient_radius_mm,
        cylinder_height_mm,
    ).astype(bool)

    if not np.array_equal(patient, skin | skull | brain):
        raise RuntimeError(
            "Generated skin, skull, and brain masks do not fill the patient volume."
        )

    tumour_center_mm = np.array(
        [0.0, patient_radius_mm - tumour_depth_mm, 0.0],
        dtype=float,
    )
    tumour = (
        (x - tumour_center_mm[0]) ** 2
        + (y - tumour_center_mm[1]) ** 2
        + (z - tumour_center_mm[2]) ** 2
    ) <= tumour_radius_mm**2

    # Give GTV priority in the material mask.
    brain = brain & (~tumour)
    skull = skull & (~tumour)
    skin = skin & (~tumour)

    air = ~patient
    masks = {
        "BONE": skull.astype(np.uint8),
        "BRAIN": brain.astype(np.uint8),
        "SKIN": skin.astype(np.uint8),
        "AIR": air.astype(np.uint8),
        "GTV": tumour.astype(np.uint8),
    }

    ct = np.full(shape, -1000.0, dtype=np.float32)
    ct[patient] = 0.0
    ct[skull] = 700.0
    ct[tumour] = 40.0
    reference_img = nifti_from_mask(patient.astype(np.uint8), spacing_mm, edge_aligned=False)
    ct_img = nib.Nifti1Image(ct, reference_img.affine)

    return masks, tumour_center_mm, ct_img


def replace_transform_card(mcnp_path: Path, transform_card: str) -> None:
    text = mcnp_path.read_text(encoding="utf-8")
    old_card = "*TR51  0 0 59 -90 90 0 90 0 90 180 90 -90"
    if old_card not in text:
        raise RuntimeError(f"template transform card not found in {mcnp_path}")
    mcnp_path.write_text(text.replace(old_card, transform_card), encoding="utf-8")


def save_nifti_images(images: dict[str, nib.Nifti1Image], out_dir: Path) -> None:
    for name, image in images.items():
        nib.save(image, str(out_dir / f"{name}.nii.gz"))


def main() -> int:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=script_dir / "generated_case",
                        help="Output directory for the generated case and figures.")
    output_dir = parser.parse_args().output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    spacing_mm = (2.0, 2.0, 2.0)
    shape = (120, 120, 140)
    patient_radius_mm = 100.0
    cylinder_height_mm = 240.0
    tumour_radius_mm = 10.0
    tumour_depth_mm = 20.0
    skull_thickness_mm = 5.0
    skin_thickness_mm = 3.0

    masks, expected_tumour_center_mm, ct_img = generate_cylindrical_patient_with_y_tumour(
        shape=shape,
        spacing_mm=spacing_mm,
        patient_radius_mm=patient_radius_mm,
        cylinder_height_mm=cylinder_height_mm,
        tumour_radius_mm=tumour_radius_mm,
        tumour_depth_mm=tumour_depth_mm,
        skull_thickness_mm=skull_thickness_mm,
        skin_thickness_mm=skin_thickness_mm,
    )

    mask_images = {
        name: nifti_from_mask(mask, spacing_mm, edge_aligned=False)
        for name, mask in masks.items()
        if name != "AIR"
    }
    sim_mask = build_sim_mask([masks[name] for name in MASK_ORDER])
    sim_img = nifti_from_mask(sim_mask, spacing_mm, edge_aligned=False)

    bbox = compute_tight_bbox_from_mask(mask_images["SKIN"])
    save_bbox_json(bbox, str(output_dir / "bounding_box.json"))
    mask_images = {name: crop_to_bbox(image, bbox) for name, image in mask_images.items()}
    sim_img = crop_to_bbox(sim_img, bbox)
    ct_img = crop_to_bbox(ct_img, bbox)

    save_nifti_images({f"mask_{name.lower()}": image for name, image in mask_images.items()}, output_dir)
    nib.save(ct_img, str(output_dir / "CT.nii.gz"))
    nib.save(sim_img, str(output_dir / "SIM_mask.nii.gz"))

    tumour_centroid_ras_mm = compute_tumor_centroid_ras(mask_images["GTV"])
    patient_surface_mask = extract_patient_surface_mask_from_ct(
        ct_img,
        patient_threshold_hu=-500.0,
        morph_radius_voxels=0,
    )
    patient_surface_img = nib.Nifti1Image(
        patient_surface_mask.astype(np.uint8),
        ct_img.affine,
    )
    nib.save(patient_surface_img, str(output_dir / "mask_patient_surface.nii.gz"))
    closest_skin_point_ras_mm = compute_closest_skin_point_ras(
        tumour_centroid_ras_mm,
        ct_img=ct_img,
        patient_threshold_hu=-500.0,
        morph_radius_voxels=0,
    )

    beam_axis = np.array([0.0, 0.0, 1.0], dtype=float)
    beam_port_cm = np.array([0.0, 0.0, 54.0], dtype=float)
    positioning = compute_patient_entry_mcnp_transform(
        ct_img=ct_img,
        tumor_centroid_ras_mm=tumour_centroid_ras_mm,
        skin_entry_point_ras_mm=closest_skin_point_ras_mm,
        beam_port_cm=beam_port_cm,
        beam_axis=beam_axis,
        alpha_deg=180.0,
        beta_deg=0.0,
        gamma_deg=0.0,
    )

    figures_dir = output_dir / "beam_alignment"
    point_fig, _ = plot_patient_entry_point_definition(
        surface_mask=patient_surface_mask,
        gtv_mask=mask_images["GTV"].get_fdata() > 0.5,
        positioning=positioning,
        output_png=figures_dir / "point_definition.png",
        output_pdf=figures_dir / "point_definition.pdf",
    )
    alignment_fig, _ = plot_patient_entry_alignment_at_beam_port(
        surface_mask=patient_surface_mask,
        gtv_mask=mask_images["GTV"].get_fdata() > 0.5,
        positioning=positioning,
        output_png=figures_dir / "aligned_patient_at_beam_port.png",
        output_pdf=figures_dir / "aligned_patient_at_beam_port.pdf",
    )
    plt.close(point_fig)
    plt.close(alignment_fig)
    can_attempt_3d_render = (
        platform.system() != "Darwin"
        or os.environ.get("PYVISTA_ENABLE_3D_RENDER") == "1"
    )
    try:
        plot_patient_entry_alignment_3d_pyvista(
            mask_images=mask_images,
            ct_img=ct_img,
            positioning=positioning,
            output_png=figures_dir / "aligned_patient_3d.png" if can_attempt_3d_render else None,
            output_gltf=figures_dir / "aligned_patient_3d_pyvista.gltf",
            off_screen=True,
        )
    except ImportError as exc:
        print(f"Skipping 3D PyVista scene: {exc}")
    except RuntimeError as exc:
        print(f"Skipping 3D PyVista scene: {exc}")

    if not can_attempt_3d_render:
        print(
            "Skipping 3D PyVista PNG screenshot on macOS headless run. "
            "Set PYVISTA_ENABLE_3D_RENDER=1 in an environment with OpenGL rendering."
        )
    # Always refresh the static exports, including when PyVista succeeds.
    mpl_3d_fig, _ = plot_patient_entry_alignment_3d_matplotlib(
        mask_images=mask_images,
        ct_img=ct_img,
        positioning=positioning,
        output_png=figures_dir / "aligned_patient_3d_matplotlib.png",
        output_pdf=figures_dir / "aligned_patient_3d_matplotlib.pdf",
    )
    plt.close(mpl_3d_fig)
    try:
        export_patient_entry_alignment_paraview(
            mask_images=mask_images,
            ct_img=ct_img,
            positioning=positioning,
            output_vtm=figures_dir / "aligned_patient_3d_paraview.vtm",
            output_stl_dir=figures_dir / "aligned_patient_3d_stl",
            max_cells_per_block=20000,
        )
    except ImportError as exc:
        print(f"Skipping ParaView VTK scene export: {exc}")

    lattice = build_lattice(sim_img, air_label=4)
    materials_path = REPO_ROOT / "examples" / "mc_input_generator" / "mcnp_input" / "materials.json"
    template_path = REPO_ROOT / "examples" / "mc_input_generator" / "mcnp_input" / "BSA.in"
    materials = load_materials(str(materials_path))
    material_cards = build_material_cards(MASK_ORDER, materials)
    material_cells_lattice, mair = build_material_cells(MASK_ORDER, materials)

    (
        x_shape,
        y_shape,
        z_shape,
        universe_rpp,
        lattice_container,
        lattice_box,
        pmin,
        pmax,
        lattice_shape,
    ) = build_simulation_volume(sim_img, np.array([0.0, 0.0, 0.0], dtype=float))

    write_mcnp_input(
        str(template_path),
        str(output_dir / "mcnp.in"),
        {
            "x_shape": x_shape - 1,
            "y_shape": y_shape - 1,
            "z_shape": z_shape - 1,
            "lattice": lattice,
            "Mair": mair,
            "material_cells_lattice": material_cells_lattice,
            "materials": material_cards,
            "universe_rpp": universe_rpp,
            "lattice_container": lattice_container,
            "lattice_box": lattice_box,
            "Pxm": pmin[0],
            "Pym": pmin[1],
            "Pzm": pmin[2],
            "PxM": pmax[0],
            "PyM": pmax[1],
            "PzM": pmax[2],
            "Sx": lattice_shape[0],
            "Sy": lattice_shape[1],
            "Sz": lattice_shape[2],
        },
    )

    transform_card = format_mcnp_tr_card(
        tr_id=51,
        translation_cm=positioning.translation_cm,
        rotation=positioning.rotation,
    )
    replace_transform_card(output_dir / "mcnp.in", transform_card)

    skin_to_tumour = positioning.tumor_mcnp_cm - positioning.skin_entry_mcnp_cm
    skin_to_tumour_unit = skin_to_tumour / np.linalg.norm(skin_to_tumour)

    summary = {
        "phantom": {
            "axis": "z",
            "spacing_mm": list(spacing_mm),
            "shape": list(shape),
            "patient_radius_mm": patient_radius_mm,
            "cylinder_height_mm": cylinder_height_mm,
            "tumour_radius_mm": tumour_radius_mm,
            "tumour_depth_from_skin_to_centroid_mm": tumour_depth_mm,
            "expected_tumour_center_mm": expected_tumour_center_mm.tolist(),
        },
        "positioning": {
            "tumour_centroid_ras_mm": tumour_centroid_ras_mm.tolist(),
            "closest_skin_point_ras_mm": closest_skin_point_ras_mm.tolist(),
            "beam_axis": positioning.beam_axis.tolist(),
            "beam_port_cm": positioning.beam_port_cm.tolist(),
            "translation_cm": positioning.translation_cm.tolist(),
            "rotation": positioning.rotation.tolist(),
            "correction_rotation": positioning.correction_rotation.tolist(),
            "skin_point_mcnp_cm": positioning.skin_entry_mcnp_cm.tolist(),
            "tumour_mcnp_cm": positioning.tumor_mcnp_cm.tolist(),
            "skin_to_tumour_unit_after_transform": skin_to_tumour_unit.tolist(),
            "mcnp_transform_card": transform_card,
        },
    }
    with (output_dir / "case_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print(f"Tumour centroid RAS mm: {tumour_centroid_ras_mm}")
    print(f"Closest skin point RAS mm: {closest_skin_point_ras_mm}")
    print(f"Skin point after transform cm: {positioning.skin_entry_mcnp_cm}")
    print(f"Skin-to-tumour direction after transform: {skin_to_tumour_unit}")
    print("MCNP transform card:")
    print(transform_card)
    print(f"Generated MCNP input: {output_dir / 'mcnp.in'}")
    print(f"Generated beam-alignment figures: {figures_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
