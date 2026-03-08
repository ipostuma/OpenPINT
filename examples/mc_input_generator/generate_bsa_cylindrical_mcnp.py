#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


from BNCTDosimetry.mcgenerator import (  # noqa: E402
    SyntheticPatientGenerator,
    build_lattice,
    build_material_cards,
    build_material_cells,
    build_sim_mask,
    build_simulation_volume,
    compute_tight_bbox_from_mask,
    crop_to_bbox,
    load_materials,
    nifti_from_mask,
    save_bbox_json,
    write_mcnp_input,
)


MASK_ORDER = ["BONE", "BRAIN", "SKIN", "AIR", "GTV"]


def positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0.0:
        raise argparse.ArgumentTypeError("value must be > 0")
    return parsed


def nonnegative_float(value: str) -> float:
    parsed = float(value)
    if parsed < 0.0:
        raise argparse.ArgumentTypeError("value must be >= 0")
    return parsed


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be > 0")
    return parsed


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent

    parser = argparse.ArgumentParser(
        description=(
            "Generate a cylindrical phantom MCNP input from the local BSA template. "
            "The geometry uses the voxel spacing of a reference NIfTI image, while "
            "the FMESH tally can use independent Sx/Sy/Sz values."
        )
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=script_dir / "generated_case",
        help="Directory where masks, SIM_mask.nii.gz, summary JSON, and mcnp.in are written. (default={:s}/generated_case)".format(str(script_dir)),
    )
    parser.add_argument(
        "--voxel_spacing_mm",
        type=float,
        nargs=3,
        default=(1, 1, 1),
        metavar=("NX", "NY", "NZ"),
        help="Reference NIfTI image used only to read voxel spacing.",
    )
    parser.add_argument(
        "--patient-radius-mm",
        type=positive_float,
        default=100.0,
        help="Outer radius of the cylindrical phantom in mm. (default=100.0 mm)",
    )
    parser.add_argument(
        "--cylinder-height-mm",
        type=positive_float,
        default=240.0,
        help="Outer cylinder height in mm. (default=240.0 mm)",
    )
    parser.add_argument(
        "--tumour-radius-mm",
        type=positive_float,
        default=20.0,
        help="Tumour sphere radius in mm. (default=20.0 mm)",
    )
    parser.add_argument(
        "--tumour-depth-mm",
        type=positive_float,
        default=25.0,
        help="Depth in mm from the cylindrical outer surface to the tumour center. (default=25.0 mm)",
    )
    parser.add_argument(
        "--skull-thickness-mm",
        type=nonnegative_float,
        default=5.0,
        help="Skull thickness in mm. (default=5.0 mm)",
    )
    parser.add_argument(
        "--skin-thickness-mm",
        type=nonnegative_float,
        default=3.0,
        help="Skin thickness in mm. (default=3.0 mm)",
    )
    parser.add_argument(
        "--shape",
        type=positive_int,
        nargs=3,
        metavar=("NX", "NY", "NZ"),
        help=(
            "Optional lattice shape in voxels. If omitted, the script computes the "
            "smallest box that contains the external cylinder at the reference spacing."
        ),
    )
    parser.add_argument(
        "--margin-voxels",
        type=int,
        default=0,
        help="Extra voxels added on each side when --shape is not provided. (default=0)",
    )
    parser.add_argument(
        "--bbox-padding-voxels",
        type=int,
        default=0,
        help="Padding added around the tight patient bounding box before exporting the lattice. (default=0)",
    )
    parser.add_argument(
        "--no-crop-to-patient-bbox",
        action="store_true",
        help="Disable the default crop to the patient bounding box.",
    )
    parser.add_argument(
        "--mesh-sx",
        type=positive_int,
        help="FMESH iints value. Use a smaller value than NX for larger tally voxels.",
    )
    parser.add_argument(
        "--mesh-sy",
        type=positive_int,
        help="FMESH jints value. Use a smaller value than NY for larger tally voxels.",
    )
    parser.add_argument(
        "--mesh-sz",
        type=positive_int,
        help="FMESH kints value. Use a smaller value than NZ for larger tally voxels.",
    )
    parser.add_argument(
        "--irradiation-point-mm",
        type=float,
        nargs=3,
        default=(-100.0, 0.0, 0.0),
        metavar=("X", "Y", "Z"),
        help="Beam reference point in mm passed to build_simulation_volume. Defaults to (-100, 0, 0).",
    )
    parser.add_argument(
        "--template",
        type=Path,
        default=script_dir / "mcnp_input" / "BSA.in",
        help="MCNP template file. Defaults to the local BSA template. (default={:s}/mcnp_input/BSA.in)".format(str(script_dir)),
    )
    parser.add_argument(
        "--materials",
        type=Path,
        default=script_dir / "mcnp_input" / "materials.json",
        help="JSON file with the MCNP material definitions. (default={:s}/mcnp_input/materials.json)".format(str(script_dir)),
    )
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    return path.expanduser().resolve()


def read_spacing_mm(reference_image: Path) -> tuple[float, float, float]:
    if not reference_image.is_file():
        raise FileNotFoundError(f"reference image not found: {reference_image}")

    zooms = nib.load(str(reference_image)).header.get_zooms()
    if len(zooms) < 3:
        raise ValueError(f"reference image has invalid voxel spacing: {reference_image}")

    return tuple(float(value) for value in zooms[:3])


def compute_geometry_shape(
    spacing_mm: tuple[float, float, float],
    patient_radius_mm: float,
    cylinder_height_mm: float,
    requested_shape: tuple[int, int, int] | None,
    margin_voxels: int,
) -> tuple[int, int, int]:
    if requested_shape is not None:
        return tuple(int(value) for value in requested_shape)

    if margin_voxels < 0:
        raise ValueError("margin_voxels must be >= 0")

    sx, sy, sz = spacing_mm
    nx = int(np.ceil((2.0 * patient_radius_mm) / sx)) + 2 * margin_voxels
    ny = int(np.ceil((2.0 * patient_radius_mm) / sy)) + 2 * margin_voxels
    nz = int(np.ceil(cylinder_height_mm / sz)) + 2 * margin_voxels

    return max(nx, 1), max(ny, 1), max(nz, 1)


def validate_inputs(
    shape: tuple[int, int, int],
    spacing_mm: tuple[float, float, float],
    patient_radius_mm: float,
    cylinder_height_mm: float,
    tumour_radius_mm: float,
    tumour_depth_mm: float,
    skull_thickness_mm: float,
    skin_thickness_mm: float,
) -> None:
    shell_thickness_mm = skull_thickness_mm + skin_thickness_mm
    if patient_radius_mm <= shell_thickness_mm:
        raise ValueError("patient radius must be larger than skull + skin thickness")
    if cylinder_height_mm <= 2.0 * shell_thickness_mm:
        raise ValueError("cylinder height must be larger than twice the skull + skin thickness")
    if tumour_depth_mm < tumour_radius_mm:
        raise ValueError("tumour depth must be at least the tumour radius")
    if tumour_depth_mm > patient_radius_mm:
        raise ValueError(
            "tumour depth must be <= patient radius so the centre stays between the surface and cylinder axis"
        )

    physical_size_mm = np.array(shape, dtype=np.float64) * np.array(spacing_mm, dtype=np.float64)
    required_size_mm = np.array(
        [2.0 * patient_radius_mm, 2.0 * patient_radius_mm, cylinder_height_mm],
        dtype=np.float64,
    )
    if np.any(physical_size_mm + 1e-9 < required_size_mm):
        raise ValueError(
            "requested lattice shape is too small for the selected geometry: "
            f"required at least {required_size_mm.tolist()} mm, got {physical_size_mm.tolist()} mm"
        )


def build_case(
    shape: tuple[int, int, int],
    spacing_mm: tuple[float, float, float],
    patient_radius_mm: float,
    cylinder_height_mm: float,
    tumour_radius_mm: float,
    tumour_depth_mm: float,
    skull_thickness_mm: float,
    skin_thickness_mm: float,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    sphere_surface_distance_mm = tumour_depth_mm - tumour_radius_mm
    tumour_center_mm = np.array(
        [-patient_radius_mm + tumour_depth_mm, 0.0, 0.0],
        dtype=np.float64,
    )

    generator = SyntheticPatientGenerator(
        shape=shape,
        spacing=spacing_mm,
        patient_radius_mm=patient_radius_mm,
        cylinder_height_mm=cylinder_height_mm,
        sphere_radius_mm=tumour_radius_mm,
        sphere_distance_mm=sphere_surface_distance_mm,
        skull_thickness_mm=skull_thickness_mm,
        skin_thickness_mm=skin_thickness_mm,
    )
    generated_masks = generator.generate_masks()

    air_mask = (generated_masks["patient"] == 0).astype(np.uint8)
    masks = {
        "patient": generated_masks["patient"].astype(np.uint8),
        "brain": generated_masks["brain"].astype(np.uint8),
        "tumour": generated_masks["tumour"].astype(np.uint8),
        "skull": generated_masks["skull"].astype(np.uint8),
        "skin": generated_masks["skin"].astype(np.uint8),
        "air": air_mask,
    }

    sim_mask = build_sim_mask(
        [
            masks["skull"],
            masks["brain"],
            masks["skin"],
            masks["air"],
            masks["tumour"],
        ]
    )
    return masks, sim_mask, tumour_center_mm


def resolve_mesh_intervals(
    lattice_shape: tuple[int, int, int],
    mesh_sx: int | None,
    mesh_sy: int | None,
    mesh_sz: int | None,
) -> tuple[int, int, int]:
    sx = lattice_shape[0] if mesh_sx is None else mesh_sx
    sy = lattice_shape[1] if mesh_sy is None else mesh_sy
    sz = lattice_shape[2] if mesh_sz is None else mesh_sz
    return sx, sy, sz


def build_bbox_dict(
    img: nib.Nifti1Image,
    xmin: int,
    xmax: int,
    ymin: int,
    ymax: int,
    zmin: int,
    zmax: int,
) -> dict:
    spacing = np.array(img.header.get_zooms()[:3], dtype=np.float64)
    mins = np.array([xmin, ymin, zmin, 1.0], dtype=np.float64)
    maxs = np.array([xmax - 1, ymax - 1, zmax - 1, 1.0], dtype=np.float64)
    min_center = (img.affine @ mins)[:3]
    max_center = (img.affine @ maxs)[:3]
    min_edge = min_center - 0.5 * spacing
    max_edge = max_center + 0.5 * spacing

    return {
        "index": {
            "xmin": int(xmin),
            "xmax": int(xmax),
            "ymin": int(ymin),
            "ymax": int(ymax),
            "zmin": int(zmin),
            "zmax": int(zmax),
        },
        "mm_center": {
            "xmin": float(min_center[0]),
            "xmax": float(max_center[0]),
            "ymin": float(min_center[1]),
            "ymax": float(max_center[1]),
            "zmin": float(min_center[2]),
            "zmax": float(max_center[2]),
        },
        "mm_edge": {
            "xmin": float(min_edge[0]),
            "xmax": float(max_edge[0]),
            "ymin": float(min_edge[1]),
            "ymax": float(max_edge[1]),
            "zmin": float(min_edge[2]),
            "zmax": float(max_edge[2]),
        },
    }


def compute_export_bbox(mask_img: nib.Nifti1Image, padding_voxels: int) -> dict:
    if padding_voxels < 0:
        raise ValueError("bbox padding must be >= 0")

    bbox = compute_tight_bbox_from_mask(mask_img)
    if padding_voxels == 0:
        return bbox

    b = bbox["index"]
    shape = mask_img.shape[:3]
    return build_bbox_dict(
        mask_img,
        xmin=max(b["xmin"] - padding_voxels, 0),
        xmax=min(b["xmax"] + padding_voxels, shape[0]),
        ymin=max(b["ymin"] - padding_voxels, 0),
        ymax=min(b["ymax"] + padding_voxels, shape[1]),
        zmin=max(b["zmin"] - padding_voxels, 0),
        zmax=min(b["zmax"] + padding_voxels, shape[2]),
    )


def save_nifti_images(images: dict[str, nib.Nifti1Image], out_dir: Path) -> None:
    for name, img in images.items():
        nib.save(img, str(out_dir / f"mask_{name}.nii.gz"))


def write_summary(
    path: Path,
    voxel_spacing: tuple[float, float, float],
    spacing_mm: tuple[float, float, float],
    initial_geometry_shape: tuple[int, int, int],
    exported_geometry_shape: tuple[int, int, int],
    tumour_center_mm: np.ndarray,
    tumour_radius_mm: float,
    tumour_depth_mm: float,
    mesh_shape: tuple[int, int, int],
    irradiation_point_mm: tuple[float, float, float],
    bbox: dict | None,
) -> dict:
    geometry_shape_np = np.array(exported_geometry_shape, dtype=np.float64)
    spacing_np = np.array(spacing_mm, dtype=np.float64)
    mesh_shape_np = np.array(mesh_shape, dtype=np.float64)
    summary = {
        "voxel_spacing": [float(value) for value in voxel_spacing],
        "initial_geometry_shape_voxels": [int(value) for value in initial_geometry_shape],
        "geometry_shape_voxels": [int(value) for value in exported_geometry_shape],
        "geometry_voxel_mm": [float(value) for value in spacing_mm],
        "geometry_extent_mm": [float(value) for value in (geometry_shape_np * spacing_np)],
        "tumour_center_mm": [float(value) for value in tumour_center_mm],
        "tumour_radius_mm": float(tumour_radius_mm),
        "tumour_depth_from_surface_to_center_mm": float(tumour_depth_mm),
        "mesh_intervals": [int(value) for value in mesh_shape],
        "mesh_voxel_mm": [float(value) for value in ((geometry_shape_np * spacing_np) / mesh_shape_np)],
        "irradiation_point_mm": [float(value) for value in irradiation_point_mm],
        "bounding_box": bbox,
    }
    with path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    return summary


def main() -> int:
    args = parse_args()

    output_dir = resolve_path(args.output_dir)
    template_path = resolve_path(args.template)
    materials_path = resolve_path(args.materials)

    if not template_path.is_file():
        raise FileNotFoundError(f"template file not found: {template_path}")
    if not materials_path.is_file():
        raise FileNotFoundError(f"materials file not found: {materials_path}")

    spacing_mm = args.voxel_spacing_mm
    geometry_shape = compute_geometry_shape(
        spacing_mm=spacing_mm,
        patient_radius_mm=args.patient_radius_mm,
        cylinder_height_mm=args.cylinder_height_mm,
        requested_shape=None if args.shape is None else tuple(args.shape),
        margin_voxels=args.margin_voxels,
    )
    validate_inputs(
        shape=geometry_shape,
        spacing_mm=spacing_mm,
        patient_radius_mm=args.patient_radius_mm,
        cylinder_height_mm=args.cylinder_height_mm,
        tumour_radius_mm=args.tumour_radius_mm,
        tumour_depth_mm=args.tumour_depth_mm,
        skull_thickness_mm=args.skull_thickness_mm,
        skin_thickness_mm=args.skin_thickness_mm,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    masks, sim_mask, tumour_center_mm = build_case(
        shape=geometry_shape,
        spacing_mm=spacing_mm,
        patient_radius_mm=args.patient_radius_mm,
        cylinder_height_mm=args.cylinder_height_mm,
        tumour_radius_mm=args.tumour_radius_mm,
        tumour_depth_mm=args.tumour_depth_mm,
        skull_thickness_mm=args.skull_thickness_mm,
        skin_thickness_mm=args.skin_thickness_mm,
    )

    mask_images = {
        name: nifti_from_mask(mask, spacing_mm, edge_aligned=False)
        for name, mask in masks.items()
    }
    sim_img = nifti_from_mask(sim_mask, spacing_mm, edge_aligned=False)

    bbox = None
    if not args.no_crop_to_patient_bbox:
        bbox = compute_export_bbox(mask_images["patient"], args.bbox_padding_voxels)
        save_bbox_json(bbox, str(output_dir / "bounding_box.json"))
        mask_images = {
            name: crop_to_bbox(img, bbox)
            for name, img in mask_images.items()
        }
        sim_img = crop_to_bbox(sim_img, bbox)

    save_nifti_images(mask_images, output_dir)
    sim_mask_path = output_dir / "SIM_mask.nii.gz"
    nib.save(sim_img, str(sim_mask_path))

    lattice = build_lattice(sim_img, air_label=4)
    materials = load_materials(str(materials_path))
    material_cards = build_material_cards(MASK_ORDER, materials)
    material_cells_lattice, mair = build_material_cells(MASK_ORDER, materials)

    irradiation_point_mm = tuple(float(value) for value in args.irradiation_point_mm)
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
    ) = build_simulation_volume(
        sim_img,
        np.array(irradiation_point_mm, dtype=np.float64),
    )

    mesh_shape = resolve_mesh_intervals(
        lattice_shape=tuple(int(value) for value in lattice_shape),
        mesh_sx=args.mesh_sx,
        mesh_sy=args.mesh_sy,
        mesh_sz=args.mesh_sz,
    )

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
            "Sx": mesh_shape[0],
            "Sy": mesh_shape[1],
            "Sz": mesh_shape[2],
        },
    )

    summary = write_summary(
        path=output_dir / "case_summary.json",
        voxel_spacing=spacing_mm,
        spacing_mm=spacing_mm,
        initial_geometry_shape=geometry_shape,
        exported_geometry_shape=tuple(int(value) for value in sim_img.shape),
        tumour_center_mm=tumour_center_mm,
        tumour_radius_mm=args.tumour_radius_mm,
        tumour_depth_mm=args.tumour_depth_mm,
        mesh_shape=mesh_shape,
        irradiation_point_mm=irradiation_point_mm,
        bbox=bbox,
    )

    print(f"Reference voxel size (mm): {tuple(summary['geometry_voxel_mm'])}")
    print(f"Initial lattice shape: {tuple(summary['initial_geometry_shape_voxels'])}")
    print(f"Exported lattice shape: {tuple(summary['geometry_shape_voxels'])}")
    print(f"Tumour center (mm): {tuple(summary['tumour_center_mm'])}")
    print(f"FMESH intervals (Sx, Sy, Sz): {tuple(summary['mesh_intervals'])}")
    print(f"FMESH voxel size (mm): {tuple(summary['mesh_voxel_mm'])}")
    print(f"FMESH irradiation point (mm): {tuple(summary['irradiation_point_mm'])}")
    print(f"Generated files in: {output_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
