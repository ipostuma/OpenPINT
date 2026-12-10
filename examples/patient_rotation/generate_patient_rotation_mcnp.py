#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from dataclasses import replace


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


from OpenPINT.mcgenerator import (  # noqa: E402
    SyntheticPatientGenerator,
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
    nifti_from_mask,
    plot_patient_entry_alignment_at_beam_port,
    plot_patient_entry_point_definition,
    save_bbox_json,
    write_mcnp_input,
)
from OpenPINT.mcgenerator.bbox import (  # noqa: E402
    compute_tight_bbox_from_mask,
    crop_to_bbox,
)
from OpenPINT.mcgenerator.io import load_materials  # noqa: E402
from OpenPINT.mcgenerator.patient_visualization import render_patient_figure_set  # noqa: E402


MASK_ORDER = ["BONE", "BRAIN", "SKIN", "AIR", "GTV"]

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
    parser.add_argument("--ct-rendering", choices=("surfaces", "volume", "hybrid"),
                        default=None, help="Override the preset's CT/surface rendering mode.")
    parser.add_argument("--preset", choices=("anatomical", "treatment", "cutaway"),
                        default=None, help="Render only this preset (default: all three).")
    parser.add_argument("--angles", type=float, nargs="*", default=(0., 90., 270.), metavar="DEG",
                        help="Additional initial alpha rotations (default: 0 90 270; omit values for none).")
    parser.add_argument("--beam-radius-mm", type=float, default=60.,
                        help="Nominal circular aperture radius in mm (BSA template: 60).")
    parser.add_argument("--beam-length-mm", type=float, default=120.,
                        help="Minimum upstream extent of the displayed beam envelope in mm.")
    parser.add_argument("--clip-origin-mm", nargs=3, type=float, metavar=("X", "Y", "Z"),
                        help="Cutaway plane origin in aligned MCNP millimetres (default: tumour).")
    parser.add_argument("--clip-normal", nargs=3, type=float, metavar=("X", "Y", "Z"),
                        help="Cutaway plane normal, directed towards the part to remove.")
    parser.add_argument("--resolution", nargs=2, type=int, default=(1400, 1000), metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--transparent-background", action="store_true")
    parser.add_argument("--no-axes", action="store_true")
    parser.add_argument("--no-annotations", action="store_true")
    parser.add_argument("--no-legend", action="store_true")
    parser.add_argument("--interactive", action="store_true", help="Open a window with view and structure controls.")
    parser.add_argument("--skip-3d-render", action="store_true",
                        help="Skip PyVista screenshots and GLTF when no graphics backend is available.")
    args = parser.parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------
    # Synthetic patient parameters
    # --------------------------------------------------

    spacing_mm = (2.0, 2.0, 2.0)
    shape = (120, 120, 140)

    patient_radius_mm = 100.0
    cylinder_height_mm = 240.0

    tumour_radius_mm = 10.0

    # Available modes:
    # "surface_distance", "explicit", "random"

    tumour_placement_mode = "explicit"
    tumour_surface_distance_mm = 10.0
    explicit_tumour_center_mm = (20.0, 30.0, 40.0)
    random_seed = 20260605

    skull_thickness_mm = 5.0
    skin_thickness_mm = 3.0

    # --------------------------------------------------
    # Generate the synthetic patient using OpenPINT
    # --------------------------------------------------

    generator = SyntheticPatientGenerator(
        shape=shape,
        spacing=spacing_mm,
        patient_radius_mm=patient_radius_mm,
        cylinder_height_mm=cylinder_height_mm,
        sphere_radius_mm=tumour_radius_mm,
        sphere_distance_mm=tumour_surface_distance_mm,
        skull_thickness_mm=skull_thickness_mm,
        skin_thickness_mm=skin_thickness_mm,
    )

    # --------------------------------------------------
    # Select the GTV placement mode
    # --------------------------------------------------

    if tumour_placement_mode == "surface_distance":
        pass

    elif tumour_placement_mode == "explicit":
        generator = replace(
            generator,
            sphere_center_mm=explicit_tumour_center_mm,
        )

    elif tumour_placement_mode == "random":
        random_center_mm = (
            generator.sample_random_tumour_center_mm(
                seed=random_seed
            )
        )

        generator = replace(
            generator,
            sphere_center_mm=tuple(random_center_mm),
        )

    else:
        raise ValueError(
            f"Unknown tumour placement mode: "
            f"{tumour_placement_mode!r}"
        )

    # --------------------------------------------------
    # Generate patient masks
    # --------------------------------------------------

    generated_masks = generator.generate_masks()

    expected_tumour_center_mm = (
        generator.tumour_center_mm()
    )

    patient = generated_masks["patient"] > 0

    masks = {
        "BONE": generated_masks["skull"],
        "BRAIN": generated_masks["brain"],
        "SKIN": generated_masks["skin"],
        "AIR": (~patient).astype(np.uint8),
        "GTV": generated_masks["tumour"],
    }

    # --------------------------------------------------
    # Generate synthetic CT
    # --------------------------------------------------

    ct = np.full(
        shape,
        -1000.0,
        dtype=np.float32,
    )

    ct[patient] = 0.0
    ct[masks["BONE"] > 0] = 700.0
    ct[masks["GTV"] > 0] = 40.0

    reference_img = nifti_from_mask(
        patient.astype(np.uint8),
        spacing_mm,
        edge_aligned=False,
    )

    ct_img = nib.Nifti1Image(
        ct,
        reference_img.affine,
    )

    print("Tumour placement mode:", tumour_placement_mode)
    print("Expected tumour centre (mm):", expected_tumour_center_mm)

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
    comparison_positionings = [
        (angle, compute_patient_entry_mcnp_transform(
            ct_img=ct_img, tumor_centroid_ras_mm=tumour_centroid_ras_mm,
            skin_entry_point_ras_mm=closest_skin_point_ras_mm,
            beam_port_cm=beam_port_cm, beam_axis=beam_axis,
            alpha_deg=angle, beta_deg=0.0, gamma_deg=0.0,
        )) for angle in args.angles
    ]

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
    if args.skip_3d_render:
        print("Skipping 3D screenshots and GLTF (--skip-3d-render).")
    else:
        try:
            written = render_patient_figure_set(
                mask_images=mask_images, ct_img=ct_img, positioning=positioning,
                output_dir=figures_dir, comparisons=comparison_positionings,
                presets=(args.preset,) if args.preset else ("treatment", "anatomical", "cutaway"),
                ct_mode=args.ct_rendering, beam_radius_mm=args.beam_radius_mm,
                beam_length_mm=args.beam_length_mm, clip_origin_mm=args.clip_origin_mm,
                clip_normal=args.clip_normal, window_size=tuple(args.resolution),
                transparent_background=args.transparent_background,
                show_axes=not args.no_axes, annotations=not args.no_annotations,
                show_legend=not args.no_legend, interactive=args.interactive,
            )
            for name, path in written.items():
                print(f"3D {name}: {path}")
        except ImportError as exc:
            print(f"Skipping 3D PyVista scenes: {exc}. Install with pip install '.[visualization]'.")
        except RuntimeError as exc:
            print(f"Skipping 3D PyVista scenes: {exc}")

    try:
        export_patient_entry_alignment_paraview(
            mask_images=mask_images,
            ct_img=ct_img,
            positioning=positioning,
            output_vtm=figures_dir / "aligned_patient_3d_paraview.vtm",
            output_stl_dir=figures_dir / "aligned_patient_3d_stl",
            max_cells_per_block=20000,
            beam_radius_mm=args.beam_radius_mm,
            beam_length_mm=args.beam_length_mm,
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
            "tumour_placement_mode": tumour_placement_mode,
            "tumour_surface_distance_mm": (
                tumour_surface_distance_mm
                if tumour_placement_mode == "surface_distance"
                else None
            ),

            "random_seed": (
                random_seed
                if tumour_placement_mode == "random"
                else None
            ),

            "expected_tumour_center_mm": (
                expected_tumour_center_mm.tolist()
            ),

            "tumour_depth_from_skin_to_centroid_mm": float(
                np.linalg.norm(
                    tumour_centroid_ras_mm
                    - closest_skin_point_ras_mm
                )
            ),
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
