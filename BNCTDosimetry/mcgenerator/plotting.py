from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from BNCTDosimetry.mcgenerator.patient_positioning import PatientEntryTransformResult
from BNCTDosimetry.mcgenerator.transforms import normalize

def ColorLegend(im, values, ax, mask_name):
    colors = [im.cmap(im.norm(value)) for value in values]
    patches = [mpatches.Patch(color=colors[i], label=f'{mask_name[values[i]-1]}') for i in range(len(values))]
    ax.legend(handles=patches, bbox_to_anchor=(1.05, 1), loc=2, borderaxespad=0.)

def plot_mask_POINT_from_nifti(img, mask_name, my_cmap, point_mm=None, alpha=0.3, linewidth=0.3, major_tick=5, title_str="", verbose=False):
    mask_BB = img.get_fdata()
    sim_vox = img.header.get_zooms()
    Affine_D = np.diag(img.affine[0:3, 0:3])
    Affine_P = img.affine[0:3, 3]
    TOT_SIZE = Affine_D * np.array(img.shape)

    # Compute P_px (voxel index)
    if point_mm is None:
        P_px = (np.array(img.shape) // 2).astype(int)
    else:
        point_mm = np.array(point_mm, dtype=float)
        DIST = point_mm - Affine_P + Affine_D * 0.5
        P_px = (DIST / Affine_D).astype(int)

    values = range(1, len(mask_name) + 1)
    x_dim, y_dim, z_dim = sim_vox
    yz_corr = y_dim / z_dim
    xz_corr = z_dim / x_dim
    xy_corr = x_dim / y_dim

    xm, ym, zm = map(int, P_px)
    if verbose:
        print(f"Point in mm: {point_mm}, voxel index: {P_px}")
        print(f"Affine_D: {Affine_D}, Affine_P: {Affine_P}, TOT_SIZE: {TOT_SIZE}")
        print(f"Image shape: {img.shape}, voxel size (mm): {sim_vox}")
        print(f"Displaying slices at voxel indices X={xm}, Y={ym}, Z={zm}")

    xmin = Affine_P[0] - abs(Affine_D[0]) * 0.5
    xmax = xmin + TOT_SIZE[0]
    ymin = Affine_P[1] - abs(Affine_D[1]) * 0.5
    ymax = ymin + TOT_SIZE[1]
    zmin = Affine_P[2] - abs(Affine_D[2]) * 0.5
    zmax = zmin + TOT_SIZE[2]

    fig, ax = plt.subplots(1, 3, figsize=(18, 7), tight_layout=True)
    fig.suptitle(f"the image has {mask_BB.size} voxels - {title_str}", fontsize=28)

    def _add_grid(a, x_min, x_max, y_min, y_max, dx, dy):
        a.set_xticks(np.arange(x_min, x_max + 1, dx * major_tick))
        a.set_yticks(np.arange(y_min, y_max + 1, dy * major_tick))
        a.set_xticks(np.arange(x_min, x_max, dx), minor=True)
        a.set_yticks(np.arange(y_min, y_max, dy), minor=True)
        a.grid(which='both', color='black', linewidth=linewidth, alpha=alpha)
        a.tick_params(which='major', bottom=True, left=True, labelbottom=True, labelleft=True)

    # ZY (X slice)
    extent = [zmin, zmax, ymin, ymax]
    im1 = ax[0].imshow(mask_BB[xm, ...], origin='lower', aspect=yz_corr,
                       cmap=my_cmap, vmin=1, vmax=len(mask_name), extent=extent)
    ColorLegend(im1, values, ax[0], mask_name)
    if point_mm is not None:
        ax[0].plot(point_mm[2], point_mm[1], 'ro')
    ax[0].set_title("ZY", size=28)
    _add_grid(ax[0], zmin, zmax, ymin, ymax, Affine_D[2], Affine_D[1])

    # ZX (Y slice)
    extent = [zmin, zmax, xmin, xmax]
    im2 = ax[1].imshow(mask_BB[:, ym, :], origin='lower', aspect=xz_corr,
                       cmap=my_cmap, vmin=1, vmax=len(mask_name), extent=extent)
    ColorLegend(im2, values, ax[1], mask_name)
    if point_mm is not None:
        ax[1].plot(point_mm[2], point_mm[0], 'ro')
    ax[1].set_title("ZX", size=28)
    _add_grid(ax[1], zmin, zmax, xmin, xmax, Affine_D[2], Affine_D[0])

    # YX (Z slice)
    extent = [ymin, ymax, xmin, xmax]
    im3 = ax[2].imshow(mask_BB[..., zm], origin='lower', aspect=xy_corr,
                       cmap=my_cmap, vmin=1, vmax=len(mask_name), extent=extent)
    ColorLegend(im3, values, ax[2], mask_name)
    if point_mm is not None:
        ax[2].plot(point_mm[1], point_mm[0], 'ro')
    ax[2].set_title("YX", size=28)
    _add_grid(ax[2], ymin, ymax, xmin, xmax, Affine_D[1], Affine_D[0])

    for a in ax:
        a.set_xlabel('mm')
        a.set_ylabel('mm')

    plt.show()
    plt.close()


def _indices_to_local_cm(frame, indices):
    indices = np.asarray(indices, dtype=float)
    shape = np.array(frame.shape, dtype=float)
    return -(shape * frame.voxel_size_cm) / 2.0 + (indices + 0.5) * frame.voxel_size_cm


def _sample_rows(points, max_points):
    points = np.asarray(points, dtype=float)
    if len(points) <= max_points:
        return points
    step = int(np.ceil(len(points) / max_points))
    return points[::step]


def _save_figure(fig, output_png=None, output_pdf=None, dpi=220):
    for output, kwargs in (
        (output_png, {"dpi": dpi}),
        (output_pdf, {}),
    ):
        if output is None:
            continue
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, bbox_inches="tight", **kwargs)


def _format_vector(vector, precision=3):
    values = np.asarray(vector, dtype=float)
    values = np.where(np.abs(values) < 5e-10, 0.0, values)
    return "[" + ", ".join(f"{value:.{precision}f}" for value in values) + "]"


def _nifti_mask_to_transformed_mesh(mask_img, positioning, max_faces=None):
    from skimage.measure import marching_cubes

    data = (mask_img.get_fdata() > 0).astype(np.float32)
    if not np.any(data):
        return None, None

    # Padding closes surfaces that touch a cropped volume border.
    padded = np.pad(data, 1, mode="constant", constant_values=0)
    verts_ijk_padded, faces, _, _ = marching_cubes(padded, level=0.5)
    verts_ijk = verts_ijk_padded - 1.0
    verts_ras = (
        mask_img.affine
        @ np.column_stack([verts_ijk, np.ones(verts_ijk.shape[0])]).T
    ).T[:, :3]

    homogeneous = np.column_stack([verts_ras, np.ones(verts_ras.shape[0])])
    ijk = (np.linalg.inv(positioning.frame.affine) @ homogeneous.T).T[:, :3]
    verts_local = _indices_to_local_cm(positioning.frame, ijk)
    verts_mcnp = verts_local @ positioning.rotation.T + positioning.translation_cm

    if max_faces is not None and len(faces) > max_faces:
        step = int(np.ceil(len(faces) / max_faces))
        faces = faces[::step]

    return verts_mcnp, faces


def _set_equal_3d_axes(ax, points):
    points = np.asarray(points, dtype=float)
    finite = np.all(np.isfinite(points), axis=1)
    points = points[finite]
    if len(points) == 0:
        return

    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    center = 0.5 * (mins + maxs)
    radius = 0.55 * float(np.max(maxs - mins))
    if radius == 0.0:
        radius = 1.0

    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)


def _strip_vtk_data_arrays(mesh):
    mesh = mesh.copy()
    mesh.point_data.clear()
    mesh.cell_data.clear()
    mesh.field_data.clear()
    return mesh


def _prepare_paraview_mesh(mesh, max_cells=None):
    mesh = _strip_vtk_data_arrays(mesh)
    if max_cells is not None and mesh.n_cells > max_cells:
        reduction = 1.0 - float(max_cells) / float(mesh.n_cells)
        reduction = float(np.clip(reduction, 0.0, 0.95))
        try:
            mesh = mesh.decimate_pro(
                reduction,
                preserve_topology=True,
                splitting=False,
                boundary_vertex_deletion=False,
            )
        except Exception:
            mesh = mesh.decimate(reduction, volume_preservation=True)
        mesh = _strip_vtk_data_arrays(mesh)
    return mesh.clean()


def plot_patient_entry_point_definition(
    surface_mask,
    gtv_mask,
    positioning: PatientEntryTransformResult,
    output_png=None,
    output_pdf=None,
    max_surface_points=2500,
    max_gtv_points=1200,
    dpi=220,
):
    """Plot how the skin-entry point and GTV centroid define the beam vector.

    Coordinates are displayed in the centered MCNP local frame in centimetres,
    matching the coordinate system used by ``compute_patient_entry_mcnp_transform``.
    """
    surface_mask = np.asarray(surface_mask, dtype=bool)
    gtv_mask = np.asarray(gtv_mask, dtype=bool)
    if surface_mask.shape != positioning.frame.shape:
        raise ValueError("surface_mask shape must match the positioning frame")
    if gtv_mask.shape != positioning.frame.shape:
        raise ValueError("gtv_mask shape must match the positioning frame")

    surface_points = _sample_rows(
        _indices_to_local_cm(positioning.frame, np.argwhere(surface_mask)),
        max_surface_points,
    )
    gtv_points = _sample_rows(
        _indices_to_local_cm(positioning.frame, np.argwhere(gtv_mask)),
        max_gtv_points,
    )

    skin = positioning.skin_entry_local_cm
    tumor = positioning.tumor_local_cm
    direction = normalize(tumor - skin)
    depth_cm = np.linalg.norm(tumor - skin)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.0), constrained_layout=True)
    fig.suptitle("Beam-entry point definition", fontsize=16, fontweight="bold")

    panels = [
        (axes[0], (0, 1), "Transverse local view", "x [cm]", "y [cm]"),
        (axes[1], (1, 2), "Depth view", "y [cm]", "z [cm]"),
    ]
    for ax, dims, title, xlabel, ylabel in panels:
        ax.scatter(
            surface_points[:, dims[0]],
            surface_points[:, dims[1]],
            s=5,
            color="#6bb7d6",
            alpha=0.35,
            linewidths=0,
            label="candidate patient surface",
        )
        if len(gtv_points):
            ax.scatter(
                gtv_points[:, dims[0]],
                gtv_points[:, dims[1]],
                s=9,
                color="#c62828",
                alpha=0.28,
                linewidths=0,
                label="GTV voxels",
            )
        ax.scatter(
            skin[dims[0]],
            skin[dims[1]],
            s=95,
            color="#00a1d6",
            edgecolor="black",
            linewidth=0.8,
            zorder=5,
            label="selected skin entry",
        )
        ax.scatter(
            tumor[dims[0]],
            tumor[dims[1]],
            s=95,
            color="#c62828",
            edgecolor="white",
            linewidth=0.9,
            zorder=5,
            label="GTV centroid",
        )
        ax.annotate(
            "",
            xy=(tumor[dims[0]], tumor[dims[1]]),
            xytext=(skin[dims[0]], skin[dims[1]]),
            arrowprops={"arrowstyle": "->", "color": "#f2a900", "linewidth": 2.2},
            zorder=6,
        )
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(color="#d0d0d0", linewidth=0.5, alpha=0.6)

    axes[1].text(
        0.02,
        0.98,
        f"skin -> GTV unit vector: {_format_vector(direction)}\n"
        f"skin-to-GTV depth: {depth_cm:.2f} cm",
        transform=axes[1].transAxes,
        va="top",
        ha="left",
        fontsize=9,
        bbox={"facecolor": "white", "edgecolor": "#d6d6d6", "alpha": 0.92},
    )
    axes[0].legend(loc="upper right", fontsize=8, framealpha=0.92)

    _save_figure(fig, output_png=output_png, output_pdf=output_pdf, dpi=dpi)
    return fig, axes


def plot_patient_entry_alignment_at_beam_port(
    surface_mask,
    gtv_mask,
    positioning: PatientEntryTransformResult,
    output_png=None,
    output_pdf=None,
    max_surface_points=3000,
    max_gtv_points=1200,
    dpi=220,
):
    """Plot patient geometry before and after alignment at the beam port."""
    surface_mask = np.asarray(surface_mask, dtype=bool)
    gtv_mask = np.asarray(gtv_mask, dtype=bool)
    if surface_mask.shape != positioning.frame.shape:
        raise ValueError("surface_mask shape must match the positioning frame")
    if gtv_mask.shape != positioning.frame.shape:
        raise ValueError("gtv_mask shape must match the positioning frame")

    surface_before = _sample_rows(
        _indices_to_local_cm(positioning.frame, np.argwhere(surface_mask)),
        max_surface_points,
    )
    gtv_before = _sample_rows(
        _indices_to_local_cm(positioning.frame, np.argwhere(gtv_mask)),
        max_gtv_points,
    )
    surface_after = surface_before @ positioning.rotation.T + positioning.translation_cm
    gtv_after = gtv_before @ positioning.rotation.T + positioning.translation_cm

    skin_before = positioning.skin_entry_local_cm
    tumor_before = positioning.tumor_local_cm
    skin_after = positioning.skin_entry_mcnp_cm
    tumor_after = positioning.tumor_mcnp_cm
    beam_axis = positioning.beam_axis

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.0), constrained_layout=True)
    fig.suptitle("Patient alignment at beam port", fontsize=16, fontweight="bold")

    ax = axes[0]
    ax.scatter(surface_before[:, 1], surface_before[:, 2], s=5, color="#8aa0ac", alpha=0.35, linewidths=0)
    ax.scatter(gtv_before[:, 1], gtv_before[:, 2], s=9, color="#c62828", alpha=0.28, linewidths=0)
    ax.scatter(skin_before[1], skin_before[2], s=95, color="#00a1d6", edgecolor="black", linewidth=0.8, zorder=5)
    ax.scatter(tumor_before[1], tumor_before[2], s=95, color="#c62828", edgecolor="white", linewidth=0.9, zorder=5)
    ax.annotate(
        "",
        xy=(tumor_before[1], tumor_before[2]),
        xytext=(skin_before[1], skin_before[2]),
        arrowprops={"arrowstyle": "->", "color": "#f2a900", "linewidth": 2.2},
        zorder=6,
    )
    ax.set_title("Before transform, local patient frame")
    ax.set_xlabel("y [cm]")
    ax.set_ylabel("z [cm]")

    ax = axes[1]
    ax.scatter(surface_after[:, 1], surface_after[:, 2], s=5, color="#8aa0ac", alpha=0.35, linewidths=0)
    ax.scatter(gtv_after[:, 1], gtv_after[:, 2], s=9, color="#c62828", alpha=0.28, linewidths=0)
    ax.scatter(skin_after[1], skin_after[2], s=100, color="#00a1d6", edgecolor="black", linewidth=0.8, zorder=5, label="skin at beam port")
    ax.scatter(tumor_after[1], tumor_after[2], s=100, color="#c62828", edgecolor="white", linewidth=0.9, zorder=5, label="GTV centroid")
    upstream = skin_after - 5.0 * beam_axis
    downstream = tumor_after + 2.0 * beam_axis
    ax.plot(
        [upstream[1], downstream[1]],
        [upstream[2], downstream[2]],
        color="black",
        linewidth=1.4,
        linestyle="--",
        label="beam axis",
    )
    ax.annotate(
        "",
        xy=(tumor_after[1], tumor_after[2]),
        xytext=(skin_after[1], skin_after[2]),
        arrowprops={"arrowstyle": "->", "color": "#f2a900", "linewidth": 2.2},
        zorder=6,
    )
    ax.set_title("After transform, MCNP beam frame")
    ax.set_xlabel("y [cm]")
    ax.set_ylabel("z [cm]")
    ax.legend(loc="upper right", fontsize=8, framealpha=0.92)

    for ax in axes:
        ax.set_aspect("equal", adjustable="box")
        ax.grid(color="#d0d0d0", linewidth=0.5, alpha=0.6)

    axes[1].text(
        0.02,
        0.98,
        f"beam port: {_format_vector(skin_after, precision=2)} cm\n"
        f"aligned direction: {_format_vector(normalize(tumor_after - skin_after))}",
        transform=axes[1].transAxes,
        va="top",
        ha="left",
        fontsize=9,
        bbox={"facecolor": "white", "edgecolor": "#d6d6d6", "alpha": 0.92},
    )

    _save_figure(fig, output_png=output_png, output_pdf=output_pdf, dpi=dpi)
    return fig, axes


def _nifti_mask_to_mcnp_surface(
    mask_img,
    positioning: PatientEntryTransformResult,
    label,
    color,
    opacity,
    smooth_iterations,
):
    import pyvista as pv
    verts_mcnp, faces = _nifti_mask_to_transformed_mesh(mask_img, positioning)
    if verts_mcnp is None:
        return None

    pv_faces = np.column_stack(
        [np.full(faces.shape[0], 3), faces]
    ).astype(np.int64).ravel()
    mesh = pv.PolyData(verts_mcnp, pv_faces).clean()
    if smooth_iterations > 0:
        mesh = mesh.smooth(n_iter=smooth_iterations, relaxation_factor=0.08)
    return {"mesh": mesh, "label": label, "color": color, "opacity": opacity}


def plot_patient_entry_alignment_3d_pyvista(
    mask_images,
    positioning: PatientEntryTransformResult,
    output_png=None,
    output_html=None,
    output_gltf=None,
    include_patient_body=True,
    body_mask_img=None,
    ct_img=None,
    patient_threshold_hu=-500.0,
    structure_specs=None,
    window_size=(1100, 850),
    off_screen=True,
    show=False,
):
    """Render the aligned patient and beam-entry geometry with PyVista.

    ``pyvista`` and ``scikit-image`` are optional dependencies imported only
    inside this function. ``mask_images`` should map structure names to NIfTI
    mask images on the same grid used to compute ``positioning``.
    """
    import pyvista as pv

    if structure_specs is None:
        structure_specs = [
            ("BRAIN", "brain", "mediumseagreen", 0.32, 10),
            ("BONE", "bone", "wheat", 0.45, 8),
            ("SKIN", "skin material", "sandybrown", 0.35, 8),
            ("GTV", "GTV", "crimson", 0.96, 5),
        ]

    surfaces = []
    if include_patient_body:
        if body_mask_img is None:
            if ct_img is None:
                raise ValueError(
                    "body_mask_img or ct_img is required when include_patient_body=True"
                )
            import nibabel as nib

            body_mask_img = nib.Nifti1Image(
                (ct_img.get_fdata() > patient_threshold_hu).astype(np.uint8),
                ct_img.affine,
            )
        patient_surface = _nifti_mask_to_mcnp_surface(
            body_mask_img,
            positioning,
            label="patient body",
            color="lightblue",
            opacity=0.08,
            smooth_iterations=18,
        )
        if patient_surface is not None:
            surfaces.append(patient_surface)

    for name, label, color, opacity, smooth_iterations in structure_specs:
        if name not in mask_images:
            continue
        surface = _nifti_mask_to_mcnp_surface(
            mask_images[name],
            positioning,
            label=label,
            color=color,
            opacity=opacity,
            smooth_iterations=smooth_iterations,
        )
        if surface is not None:
            surfaces.append(surface)

    plotter = pv.Plotter(
        window_size=window_size,
        off_screen=off_screen,
    )
    plotter.set_background("white")

    for surface in surfaces:
        plotter.add_mesh(
            surface["mesh"],
            color=surface["color"],
            opacity=surface["opacity"],
            smooth_shading=True,
            label=surface["label"],
        )

    skin_point = positioning.skin_entry_mcnp_cm
    tumor_point = positioning.tumor_mcnp_cm
    beam_axis = positioning.beam_axis
    depth_cm = np.linalg.norm(tumor_point - skin_point)
    marker_radius = max(0.20, 0.12 * depth_cm)

    plotter.add_mesh(
        pv.Sphere(radius=marker_radius, center=skin_point),
        color="deepskyblue",
        label="skin entry / beam port",
    )
    plotter.add_mesh(
        pv.Sphere(radius=0.85 * marker_radius, center=tumor_point),
        color="black",
        label="GTV centroid",
    )

    beam_start = skin_point - beam_axis * max(9.0, 4.0 * depth_cm)
    beam_end = skin_point - beam_axis * max(0.8, 0.4 * depth_cm)
    beam_vector = beam_end - beam_start
    plotter.add_mesh(
        pv.Arrow(
            start=beam_start,
            direction=beam_vector / np.linalg.norm(beam_vector),
            scale=np.linalg.norm(beam_vector),
        ),
        color="royalblue",
        label="upstream beam outside patient",
    )

    beam_path_start = beam_start - beam_axis * 30.0
    beam_path_end = tumor_point + beam_axis * 30.0
    plotter.add_mesh(
        pv.Line(beam_path_start, beam_path_end).tube(radius=0.025),
        color="black",
        label="beam axis through patient",
    )

    plotter.add_point_labels(
        np.vstack([beam_start, beam_end, skin_point, tumor_point]),
        ["upstream beam", "beam enters skin", "skin entry / beam port", "GTV centroid"],
        point_size=0,
        font_size=12,
        text_color="black",
        shape_opacity=0.65,
    )
    plotter.add_legend(face="rectangle", bcolor="white", border=True)
    plotter.show_axes()
    plotter.enable_parallel_projection()

    view_center = 0.5 * (skin_point + tumor_point)
    plotter.camera.position = tuple(view_center + np.array([20.0, 14.0, 34.0]))
    plotter.camera.focal_point = tuple(view_center + np.array([0.0, -1.0, 0.0]))
    plotter.camera.up = (0.0, 1.0, 0.0)
    plotter.camera.parallel_scale = 11.0
    plotter.camera.clipping_range = (0.1, 1000.0)

    if output_gltf is not None:
        output_gltf = Path(output_gltf)
        output_gltf.parent.mkdir(parents=True, exist_ok=True)
        plotter.export_gltf(str(output_gltf))

    if output_html is not None:
        output_html = Path(output_html)
        output_html.parent.mkdir(parents=True, exist_ok=True)
        plotter.export_html(str(output_html))

    if output_png is not None:
        output_png = Path(output_png)
        output_png.parent.mkdir(parents=True, exist_ok=True)
        plotter.show(screenshot=str(output_png), auto_close=not show)
    elif show:
        plotter.show()

    return plotter


def export_patient_entry_alignment_paraview(
    mask_images,
    positioning: PatientEntryTransformResult,
    output_vtm,
    include_patient_body=True,
    body_mask_img=None,
    ct_img=None,
    patient_threshold_hu=-500.0,
    structure_specs=None,
    max_cells_per_block=20000,
    output_stl_dir=None,
):
    """Export the aligned patient/beam scene as a ParaView-readable VTK multiblock.

    The exported ``.vtm`` contains transformed structure surfaces plus explicit
    beam, skin-entry, and GTV-centroid geometry. ParaView can render this with
    publication-grade lighting, camera control, clipping planes, and high-DPI
    image export without relying on PyVista screenshots.
    """
    import pyvista as pv

    if structure_specs is None:
        structure_specs = [
            ("BRAIN", "brain", "mediumseagreen", 0.32, 10),
            ("BONE", "bone", "wheat", 0.45, 8),
            ("SKIN", "skin_material", "sandybrown", 0.35, 8),
            ("GTV", "gtv", "crimson", 0.96, 5),
        ]

    blocks = pv.MultiBlock()

    if include_patient_body:
        if body_mask_img is None:
            if ct_img is None:
                raise ValueError(
                    "body_mask_img or ct_img is required when include_patient_body=True"
                )
            import nibabel as nib

            body_mask_img = nib.Nifti1Image(
                (ct_img.get_fdata() > patient_threshold_hu).astype(np.uint8),
                ct_img.affine,
            )
        patient_surface = _nifti_mask_to_mcnp_surface(
            body_mask_img,
            positioning,
            label="patient_body",
            color="lightblue",
            opacity=0.08,
            smooth_iterations=18,
        )
        if patient_surface is not None:
            blocks["patient_body"] = _prepare_paraview_mesh(
                patient_surface["mesh"],
                max_cells=max_cells_per_block,
            )

    for name, label, color, opacity, smooth_iterations in structure_specs:
        if name not in mask_images:
            continue
        surface = _nifti_mask_to_mcnp_surface(
            mask_images[name],
            positioning,
            label=label,
            color=color,
            opacity=opacity,
            smooth_iterations=smooth_iterations,
        )
        if surface is not None:
            blocks[label] = _prepare_paraview_mesh(
                surface["mesh"],
                max_cells=max_cells_per_block,
            )

    skin_point = positioning.skin_entry_mcnp_cm
    tumor_point = positioning.tumor_mcnp_cm
    beam_axis = positioning.beam_axis
    depth_cm = np.linalg.norm(tumor_point - skin_point)
    marker_radius = max(0.20, 0.12 * depth_cm)

    blocks["skin_entry_beam_port"] = _prepare_paraview_mesh(
        pv.Sphere(radius=marker_radius, center=skin_point),
        max_cells=max_cells_per_block,
    )
    blocks["gtv_centroid"] = _prepare_paraview_mesh(
        pv.Sphere(radius=0.85 * marker_radius, center=tumor_point),
        max_cells=max_cells_per_block,
    )

    beam_start = skin_point - beam_axis * max(12.0, 5.0 * depth_cm)
    beam_end = tumor_point + beam_axis * max(12.0, 5.0 * depth_cm)
    blocks["beam_axis"] = _prepare_paraview_mesh(
        pv.Line(beam_start, beam_end).tube(radius=0.035),
        max_cells=max_cells_per_block,
    )

    incoming_start = skin_point - beam_axis * max(9.0, 4.0 * depth_cm)
    incoming_end = skin_point - beam_axis * max(0.8, 0.4 * depth_cm)
    incoming_vector = incoming_end - incoming_start
    blocks["incoming_beam_arrow"] = _prepare_paraview_mesh(
        pv.Arrow(
            start=incoming_start,
            direction=incoming_vector / np.linalg.norm(incoming_vector),
            scale=np.linalg.norm(incoming_vector),
        ),
        max_cells=max_cells_per_block,
    )
    blocks["skin_to_gtv"] = _prepare_paraview_mesh(
        pv.Line(skin_point, tumor_point).tube(radius=0.05),
        max_cells=max_cells_per_block,
    )

    output_vtm = Path(output_vtm)
    output_vtm.parent.mkdir(parents=True, exist_ok=True)
    blocks.save(str(output_vtm))

    if output_stl_dir is not None:
        output_stl_dir = Path(output_stl_dir)
        output_stl_dir.mkdir(parents=True, exist_ok=True)
        for index in range(blocks.n_blocks):
            name = blocks.get_block_name(index)
            mesh = blocks[index]
            if mesh is None:
                continue
            mesh.save(str(output_stl_dir / f"{name}.stl"))

    return blocks


def plot_patient_entry_alignment_3d_matplotlib(
    mask_images,
    positioning: PatientEntryTransformResult,
    output_png=None,
    output_pdf=None,
    include_patient_body=True,
    body_mask_img=None,
    ct_img=None,
    patient_threshold_hu=-500.0,
    structure_specs=None,
    max_faces_per_surface=7000,
    dpi=220,
):
    """Render a static 3D beam-alignment image with Matplotlib.

    This is a non-OpenGL fallback for headless environments where PyVista/VTK
    cannot create a render context. It still uses marching cubes from
    ``scikit-image`` to draw transformed patient/structure surfaces.
    """
    from matplotlib.lines import Line2D
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    if structure_specs is None:
        structure_specs = [
            ("BRAIN", "brain", "#2e8b57", 0.22),
            ("BONE", "bone", "#d8c08f", 0.30),
            ("SKIN", "skin material", "#c58b48", 0.26),
            ("GTV", "GTV", "#c62828", 0.86),
        ]

    surface_specs = []
    if include_patient_body:
        if body_mask_img is None:
            if ct_img is None:
                raise ValueError(
                    "body_mask_img or ct_img is required when include_patient_body=True"
                )
            import nibabel as nib

            body_mask_img = nib.Nifti1Image(
                (ct_img.get_fdata() > patient_threshold_hu).astype(np.uint8),
                ct_img.affine,
            )
        surface_specs.append((body_mask_img, "patient body", "#9ecae1", 0.10))

    for name, label, color, opacity in structure_specs:
        if name in mask_images:
            surface_specs.append((mask_images[name], label, color, opacity))

    fig = plt.figure(figsize=(10.5, 8.5), constrained_layout=True)
    ax = fig.add_subplot(111, projection="3d")
    ax.set_title("Aligned patient at BNCT beam port", fontsize=15, fontweight="bold")

    all_points = []
    legend_handles = []
    for mask_img, label, color, opacity in surface_specs:
        verts, faces = _nifti_mask_to_transformed_mesh(
            mask_img,
            positioning,
            max_faces=max_faces_per_surface,
        )
        if verts is None:
            continue
        polygons = verts[faces]
        collection = Poly3DCollection(
            polygons,
            facecolor=color,
            edgecolor="none",
            alpha=opacity,
            linewidth=0.0,
        )
        ax.add_collection3d(collection)
        all_points.append(verts)
        legend_handles.append(
            Line2D([0], [0], marker="s", color="none", label=label, markerfacecolor=color, markersize=8, alpha=max(opacity, 0.55))
        )

    skin_point = positioning.skin_entry_mcnp_cm
    tumor_point = positioning.tumor_mcnp_cm
    beam_axis = positioning.beam_axis
    depth_cm = np.linalg.norm(tumor_point - skin_point)

    ax.scatter(*skin_point, s=130, color="#00a1d6", edgecolor="black", depthshade=True, label="skin entry / beam port")
    ax.scatter(*tumor_point, s=115, color="black", edgecolor="white", depthshade=True, label="GTV centroid")

    beam_start = skin_point - beam_axis * max(9.0, 4.0 * depth_cm)
    beam_path_start = beam_start - beam_axis * 30.0
    beam_path_end = tumor_point + beam_axis * 30.0
    ax.plot(
        [beam_path_start[0], beam_path_end[0]],
        [beam_path_start[1], beam_path_end[1]],
        [beam_path_start[2], beam_path_end[2]],
        color="black",
        linestyle="--",
        linewidth=1.8,
        label="beam axis",
    )
    ax.quiver(
        beam_start[0],
        beam_start[1],
        beam_start[2],
        beam_axis[0],
        beam_axis[1],
        beam_axis[2],
        length=max(8.0, 4.0 * depth_cm),
        color="royalblue",
        linewidth=2.6,
        arrow_length_ratio=0.18,
        normalize=True,
        label="incoming beam",
    )
    ax.plot(
        [skin_point[0], tumor_point[0]],
        [skin_point[1], tumor_point[1]],
        [skin_point[2], tumor_point[2]],
        color="#f2a900",
        linewidth=3.0,
        label="skin -> GTV",
    )

    axis_focus_end = tumor_point + beam_axis * max(8.0, 4.0 * depth_cm)
    all_points.extend([np.vstack([beam_start, axis_focus_end, skin_point, tumor_point])])
    _set_equal_3d_axes(ax, np.vstack(all_points))
    ax.set_xlabel("x [cm]")
    ax.set_ylabel("y [cm]")
    ax.set_zlabel("z [cm]")
    ax.view_init(elev=22, azim=-58)
    ax.text(
        skin_point[0],
        skin_point[1],
        skin_point[2],
        " skin entry / beam port",
        fontsize=8,
        color="black",
    )
    ax.text(
        tumor_point[0],
        tumor_point[1],
        tumor_point[2],
        " GTV centroid",
        fontsize=8,
        color="black",
    )

    handles, labels = ax.get_legend_handles_labels()
    handles = legend_handles + handles
    labels = [handle.get_label() for handle in legend_handles] + labels
    ax.legend(handles, labels, loc="upper left", fontsize=8, framealpha=0.92)

    _save_figure(fig, output_png=output_png, output_pdf=output_pdf, dpi=dpi)
    return fig, ax
