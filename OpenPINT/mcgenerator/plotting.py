from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.artist import Artist

from OpenPINT.mcgenerator.patient_positioning import PatientEntryTransformResult
from OpenPINT.mcgenerator.transforms import normalize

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
        # Resample the volume instead of discarding triangles, which leaves
        # holes throughout the surface. Keep at least two samples per axis.
        step = 2
        # A step-sized border keeps both ends of a cropped mask closed.
        padded = np.pad(data, step, mode="constant", constant_values=0)
        extra = [(0, (-(size - 1)) % step) for size in padded.shape]
        padded = np.pad(padded, extra, mode="constant", constant_values=0)
        verts_ijk_padded, faces, _, _ = marching_cubes(
            padded, level=0.5, step_size=step
        )
        verts_ijk = verts_ijk_padded - step
        verts_ras = (
            mask_img.affine
            @ np.column_stack([verts_ijk, np.ones(verts_ijk.shape[0])]).T
        ).T[:, :3]
        homogeneous = np.column_stack([verts_ras, np.ones(verts_ras.shape[0])])
        ijk = (np.linalg.inv(positioning.frame.affine) @ homogeneous.T).T[:, :3]
        verts_local = _indices_to_local_cm(positioning.frame, ijk)
        verts_mcnp = verts_local @ positioning.rotation.T + positioning.translation_cm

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


# Shared visual semantics for the positioning figures (not material values).
_GTV_COLOR = "#c62828"
_ENTRY_COLOR = "#0072b2"
_PATH_COLOR = "#00b8cc"


def _entry_legend(aligned=False):
    from matplotlib.lines import Line2D

    return [
        Line2D([], [], marker="o", linestyle="none", color="black",
               markeredgecolor="white", markersize=8, label="GTV centroid"),
        Line2D([], [], marker="D", linestyle="none", color=_ENTRY_COLOR,
               markeredgecolor="black", markersize=7,
               label="Skin entry / beam port" if aligned else "Selected skin entry"),
        Line2D([], [], color=_PATH_COLOR, linewidth=3, label="Skin -> GTV"),
        mpatches.Patch(facecolor=_GTV_COLOR, alpha=0.35, label="GTV"),
    ]


def _entry_annotations_2d(ax, skin, tumor, dims, aligned=False):
    """Draw points above the anatomy and label them from clear panel margins."""
    skin_xy, tumor_xy = skin[list(dims)], tumor[list(dims)]
    ax.annotate("", xy=tumor_xy, xytext=skin_xy,
                arrowprops={"arrowstyle": "->", "color": _PATH_COLOR,
                            "linewidth": 2.6}, zorder=5)
    ax.scatter(*skin_xy, s=85, marker="D", color=_ENTRY_COLOR,
               edgecolor="black", linewidth=0.9, zorder=7)
    ax.scatter(*tumor_xy, s=85, color="black", edgecolor="white",
               linewidth=1.4, zorder=7)
    for text, point, location in [
        ("GTV centroid", tumor_xy, (0.03, 1.08)),
        ("Skin entry /\nbeam port" if aligned else "Selected skin entry",
         skin_xy, (0.54, 1.08)),
    ]:
        ax.annotate(text, xy=point, xycoords="data", xytext=location,
                    textcoords="axes fraction", ha="left", va="bottom",
                    fontsize=9, annotation_clip=False,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 2},
                    arrowprops={"arrowstyle": "-", "color": "#555555",
                                "linewidth": 0.8, "shrinkB": 7}, zorder=6)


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
    """Show entry geometry in the centred MCNP local frame, in centimetres."""
    surface_mask = np.asarray(surface_mask, dtype=bool)
    gtv_mask = np.asarray(gtv_mask, dtype=bool)
    if surface_mask.shape != positioning.frame.shape:
        raise ValueError("surface_mask shape must match the positioning frame")
    if gtv_mask.shape != positioning.frame.shape:
        raise ValueError("gtv_mask shape must match the positioning frame")
    surface_points = _sample_rows(
        _indices_to_local_cm(positioning.frame, np.argwhere(surface_mask)), max_surface_points)
    gtv_points = _sample_rows(
        _indices_to_local_cm(positioning.frame, np.argwhere(gtv_mask)), max_gtv_points)
    skin, tumor = positioning.skin_entry_local_cm, positioning.tumor_local_cm
    direction = normalize(tumor - skin)
    depth_cm = np.linalg.norm(tumor - skin)

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 5.8))
    fig.subplots_adjust(left=0.08, right=0.95, bottom=0.23, top=0.70, wspace=0.28)
    fig.suptitle("Beam-entry point definition", fontsize=16, fontweight="bold", y=0.98)
    for ax, dims, title, xlabel, ylabel in [
        (axes[0], (0, 1), "Transverse local view", "x [cm]", "y [cm]"),
        (axes[1], (1, 2), "Depth view", "y [cm]", "z [cm]"),
    ]:
        ax.scatter(surface_points[:, dims[0]], surface_points[:, dims[1]],
                   s=5, color="#6bb7d6", alpha=0.35, linewidths=0)
        if len(gtv_points):
            ax.scatter(gtv_points[:, dims[0]], gtv_points[:, dims[1]],
                       s=9, color=_GTV_COLOR, alpha=0.28, linewidths=0)
        _entry_annotations_2d(ax, skin, tumor, dims)
        ax.set_title(title, y=1.24, fontsize=12)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(color="#d0d0d0", linewidth=0.5, alpha=0.6)
    handles = _entry_legend()[2:] + [mpatches.Patch(facecolor="#6bb7d6", alpha=0.35,
                                               label="Candidate patient surface")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.09),
               ncol=3, fontsize=10, frameon=False)
    fig.text(0.5, 0.045,
             f"Skin -> GTV unit vector: {_format_vector(direction)}    |    "
             f"Skin-to-GTV depth: {depth_cm:.2f} cm",
             ha="center", fontsize=10)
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
        _indices_to_local_cm(positioning.frame, np.argwhere(surface_mask)), max_surface_points)
    gtv_before = _sample_rows(
        _indices_to_local_cm(positioning.frame, np.argwhere(gtv_mask)), max_gtv_points)
    surface_after = surface_before @ positioning.rotation.T + positioning.translation_cm
    gtv_after = gtv_before @ positioning.rotation.T + positioning.translation_cm
    skin_after, tumor_after = positioning.skin_entry_mcnp_cm, positioning.tumor_mcnp_cm
    beam_axis = positioning.beam_axis

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 5.8))
    fig.subplots_adjust(left=0.08, right=0.95, bottom=0.23, top=0.70, wspace=0.28)
    fig.suptitle("Patient alignment at beam port", fontsize=16, fontweight="bold", y=0.98)
    for ax, surface, gtv, skin, tumor, aligned in [
        (axes[0], surface_before, gtv_before, positioning.skin_entry_local_cm,
         positioning.tumor_local_cm, False),
        (axes[1], surface_after, gtv_after, skin_after, tumor_after, True),
    ]:
        ax.scatter(surface[:, 1], surface[:, 2], s=5, color="#8aa0ac", alpha=0.35, linewidths=0)
        ax.scatter(gtv[:, 1], gtv[:, 2], s=9, color=_GTV_COLOR, alpha=0.28, linewidths=0)
        _entry_annotations_2d(ax, skin, tumor, (1, 2), aligned=aligned)
        ax.set_title("After transform\nMCNP beam frame" if aligned else
                     "Before transform\nLocal patient frame", y=1.24, fontsize=11)
        ax.set_xlabel("y [cm]")
        ax.set_ylabel("z [cm]")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(color="#d0d0d0", linewidth=0.5, alpha=0.6)
    upstream, downstream = skin_after - 5.0 * beam_axis, tumor_after + 2.0 * beam_axis
    axes[1].plot([upstream[1], downstream[1]], [upstream[2], downstream[2]],
                 color="black", linewidth=1.4, linestyle="--", zorder=3)
    from matplotlib.lines import Line2D
    handles = _entry_legend()[2:] + [Line2D([], [], color="black", linestyle="--", label="Beam axis")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.09),
               ncol=3, fontsize=10, frameon=False)
    fig.text(0.5, 0.045,
             f"Beam port: {_format_vector(skin_after, precision=2)} cm    |    "
             f"Aligned direction: {_format_vector(normalize(tumor_after - skin_after))}",
             ha="center", fontsize=10)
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


def _add_pyvista_entry_overlay(plotter, skin, tumor):
    """Project true world coordinates into a foreground VTK annotation layer.

    Update on each render so camera rotation and window resizing keep the
    segment and point markers attached to the same physical coordinates.
    Screen annotations supplement, rather than replace, the exportable meshes.
    """
    from matplotlib.colors import to_rgb
    from vtkmodules.vtkCommonCore import vtkPoints
    from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
    from vtkmodules.vtkRenderingCore import vtkActor2D, vtkPolyDataMapper2D

    renderer = plotter.renderer

    def add_shape(color, width=1, polygon=False):
        points = vtkPoints()
        cells = vtkCellArray()
        data = vtkPolyData()
        data.SetPoints(points)
        if polygon:
            data.SetPolys(cells)
        else:
            data.SetLines(cells)
        mapper = vtkPolyDataMapper2D()
        mapper.SetInputData(data)
        actor = vtkActor2D()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(*to_rgb(color))
        actor.GetProperty().SetLineWidth(width)
        actor.GetProperty().SetDisplayLocationToForeground()
        renderer.AddActor2D(actor)
        item = (points, cells, data)
        return item

    def set_shape(item, coordinates):
        points, cells, data = item
        points.Reset()
        cells.Reset()
        cells.InsertNextCell(len(coordinates))
        for i, (x, y) in enumerate(coordinates):
            points.InsertNextPoint(float(x), float(y), 0)
            cells.InsertCellPoint(i)
        points.Modified()
        cells.Modified()
        data.Modified()

    halo, segment = add_shape("white", 7), add_shape(_PATH_COLOR, 4)
    leaders = [add_shape("#555555", 1.5) for _ in range(2)]
    markers = [(add_shape("black", polygon=True), add_shape(_ENTRY_COLOR, polygon=True)),
               (add_shape("white", polygon=True), add_shape("black", polygon=True))]
    for label, height in (("Skin entry / beam port", 0.24), ("GTV centroid", 0.40)):
        text = plotter.add_text(label, position=(0.73, height), viewport=True,
                                font_size=12, color="black", render=False)
        text.GetTextProperty().SetBackgroundColor(1, 1, 1)
        text.GetTextProperty().SetBackgroundOpacity(0.95)

    def update(caller=None, event=None):
        width, height = plotter.render_window.GetSize()
        projected = []
        for point in (skin, tumor):
            renderer.SetWorldPoint(*point, 1)
            renderer.WorldToDisplay()
            projected.append(np.array(renderer.GetDisplayPoint()[:2]))
        set_shape(halo, projected)
        set_shape(segment, projected)
        for i, point in enumerate(projected):
            anchor = np.array([0.73 * width, (0.24 if i == 0 else 0.40) * height])
            vector = anchor - point
            distance = np.linalg.norm(vector)
            start = point + vector / max(distance, 1) * min(11, distance)
            set_shape(leaders[i], [start, anchor + [-6, 8]])
            angles = np.linspace(0, 2 * np.pi, 4 if i == 0 else 40, endpoint=False)
            circle = np.column_stack([np.cos(angles), np.sin(angles)])
            set_shape(markers[i][0], point + 10 * circle)
            set_shape(markers[i][1], point + 7 * circle)

    # Keep the callback alive for the lifetime of the plotter.
    plotter._entry_overlay_update = update
    renderer.AddObserver("StartEvent", update)
    update()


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
            ("BRAIN", "brain", "mediumseagreen", 0.10, 10),
            ("BONE", "bone", "wheat", 0.12, 8),
            ("SKIN", "skin material", "sandybrown", 0.08, 8),
            ("GTV", "GTV", _GTV_COLOR, 0.50, 5),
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
    plotter.enable_depth_peeling(number_of_peels=20, occlusion_ratio=0.0)

    for surface in surfaces:
        plotter.add_mesh(
            surface["mesh"],
            color=surface["color"],
            opacity=surface["opacity"],
            smooth_shading=True,
            lighting=surface["label"] != "GTV",
            label=surface["label"],
        )

    skin_point = positioning.skin_entry_mcnp_cm
    tumor_point = positioning.tumor_mcnp_cm
    beam_axis = positioning.beam_axis
    depth_cm = np.linalg.norm(tumor_point - skin_point)
    marker_radius = max(0.20, 0.12 * depth_cm)

    plotter.add_mesh(
        pv.Sphere(radius=marker_radius, center=skin_point),
        color=_ENTRY_COLOR,
        label="Skin entry / beam port",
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

    beam_path_start = beam_start
    beam_path_end = tumor_point + beam_axis * max(8.0, 4.0 * depth_cm)
    plotter.add_mesh(
        pv.Line(beam_path_start, beam_path_end).tube(radius=0.025),
        color="black",
        label="beam axis through patient",
    )

    plotter.add_mesh(
        pv.Line(skin_point, tumor_point).tube(radius=0.06),
        color=_PATH_COLOR, label="Skin -> GTV",
    )
    legend_colors = {"patient body": "#4b7388", "brain": "#2e8b57",
                     "bone": "#816128", "skin material": "#875424"}
    legend_entries = [[surface["label"], legend_colors.get(surface["label"], surface["color"])]
                      for surface in surfaces]
    legend_entries.extend([["GTV centroid", "black", pv.Circle(resolution=40)],
                           ["Skin entry / beam port", _ENTRY_COLOR, pv.Polygon(n_sides=4)],
                           ["Skin -> GTV", _PATH_COLOR],
                           ["Incoming beam", "royalblue"], ["Beam axis", "black"]])
    plotter.add_legend(legend_entries, face="rectangle", bcolor="white", border=False,
                       loc="upper right", size=(0.25, 0.29))
    title = plotter.add_text("Aligned patient at BNCT beam port", position=(0.5, 0.95),
                             viewport=True, font_size=16, color="black")
    title.GetTextProperty().SetJustificationToCentered()
    note = plotter.add_text("Foreground markers and cyan segment show true projected coordinates.",
                            position=(0.5, 0.025), viewport=True, font_size=10, color="#444444")
    note.GetTextProperty().SetJustificationToCentered()
    plotter.show_axes()
    plotter.enable_parallel_projection()

    bounds = np.array([surface["mesh"].bounds for surface in surfaces])
    if len(bounds):
        lower = bounds[:, [0, 2, 4]].min(axis=0)
        upper = bounds[:, [1, 3, 5]].max(axis=0)
        view_center = (lower + upper) / 2
        view_scale = 0.8 * np.max(upper - lower)
    else:
        view_center = 0.5 * (skin_point + tumor_point)
        view_scale = max(12.0, 3.0 * depth_cm)
    plotter.camera.position = tuple(view_center + np.array([30.0, -42.0, 24.0]))
    plotter.camera.focal_point = tuple(view_center)
    plotter.camera.up = (0.0, 1.0, 0.0)
    plotter.camera.parallel_scale = view_scale
    plotter.camera.SetWindowCenter(0.30, 0.0)
    plotter.camera.clipping_range = (0.1, 1000.0)

    _add_pyvista_entry_overlay(plotter, skin_point, tumor_point)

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


class _ProjectedEntryOverlay(Artist):
    """Camera-aware foreground annotations; never move the physical 3D points."""

    def __init__(self, skin, tumor):
        super().__init__()
        self.points = np.asarray([skin, tumor], dtype=float)
        self.set_zorder(1000)

    def draw(self, renderer):
        from matplotlib.lines import Line2D
        from matplotlib.text import Annotation
        from mpl_toolkits.mplot3d import proj3d

        ax = self.axes
        x, y, _ = proj3d.proj_transform(*self.points.T, ax.get_proj())
        artists = [Line2D(x, y, color="white", linewidth=5, transform=ax.transData),
                   Line2D(x, y, color=_PATH_COLOR, linewidth=3, transform=ax.transData)]
        for i, label, location, marker, color, edge in [
            (0, "Skin entry / beam port", (1.02, 0.25), "D", _ENTRY_COLOR, "black"),
            (1, "GTV centroid", (1.02, 0.38), "o", "black", "white"),
        ]:
            artists.append(Annotation(
                label, xy=(x[i], y[i]), xycoords="data", xytext=location,
                textcoords="axes fraction", ha="left", va="center", fontsize=10,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 3},
                arrowprops={"arrowstyle": "-", "color": "#555555", "linewidth": 0.9,
                            "shrinkB": 7}, annotation_clip=False))
            artists.append(Line2D([x[i]], [y[i]], marker=marker, markersize=9,
                                  markerfacecolor=color, markeredgecolor=edge,
                                  markeredgewidth=1.5, linestyle="none", transform=ax.transData))
        for artist in artists:
            artist.set_figure(self.figure)
            artist.axes = ax
            artist.set_clip_on(False)
            artist.draw(renderer)
        self.stale = False


def plot_patient_entry_alignment_3d_matplotlib(
    mask_images,
    positioning: PatientEntryTransformResult,
    output_png=None,
    output_pdf=None,
    include_patient_body=False,
    body_mask_img=None,
    ct_img=None,
    patient_threshold_hu=-500.0,
    structure_specs=None,
    max_faces_per_surface=7000,
    dpi=220,
    view_elev=18,
    view_azim=-65,
    body_cutaway=False,
):
    """Render a static 3D beam-alignment image with Matplotlib.

    This is a non-OpenGL fallback for headless environments where PyVista/VTK
    cannot create a render context. It still uses marching cubes from
    ``scikit-image`` to draw transformed patient/structure surfaces.
    By default, only skin and GTV surfaces are shown to keep the entry geometry
    clear. Additional surfaces can be requested with ``structure_specs`` and
    ``include_patient_body``. When a mesh exceeds ``max_faces_per_surface``,
    marching cubes uses a coarser sampling step to retain a connected surface;
    the value is a threshold, not a strict face limit.

    With ``body_cutaway=True``, the patient body surface is split at a
    camera-facing plane through the GTV centroid. The far side is more opaque
    and the near side is translucent. This is a display convention.
    """
    from matplotlib.lines import Line2D
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    if structure_specs is None:
        structure_specs = [
            ("SKIN", "skin", "#c58b48", 0.42),
            ("GTV", "GTV", _GTV_COLOR, 0.35),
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
        surface_specs.append((body_mask_img, "Patient outer surface", "#c89f73", 0.18))

    for name, label, color, opacity in structure_specs:
        if name in mask_images:
            surface_specs.append((mask_images[name], label, color, opacity))

    fig = plt.figure(figsize=(11.5, 7.5), facecolor="white")
    ax = fig.add_axes([0.02, 0.09, 0.72, 0.80], projection="3d")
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
        facecolor = color
        collection_opacity = opacity
        if body_cutaway and mask_img is body_mask_img:
            from matplotlib.colors import to_rgba

            elev, azim = np.deg2rad([view_elev, view_azim])
            toward_camera = np.array([
                np.cos(elev) * np.cos(azim),
                np.cos(elev) * np.sin(azim),
                np.sin(elev),
            ])
            centroids = polygons.mean(axis=1)
            front = (centroids - positioning.tumor_mcnp_cm) @ toward_camera > 0
            normals = np.cross(polygons[:, 1] - polygons[:, 0],
                               polygons[:, 2] - polygons[:, 0])
            normal_length = np.linalg.norm(normals, axis=1)
            normal_length[normal_length == 0] = 1
            brightness = 0.80 + 0.20 * np.abs(
                (normals / normal_length[:, None]) @ toward_camera
            )
            facecolor = np.tile(to_rgba(color), (len(polygons), 1))
            facecolor[:, :3] *= brightness[:, None]
            facecolor[:, 3] = np.where(front, 0.035, 0.72)
            collection_opacity = None
        collection = Poly3DCollection(
            polygons,
            facecolor=facecolor,
            edgecolor="none",
            alpha=collection_opacity,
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

    beam_start = skin_point - beam_axis * max(7.0, 1.5 * depth_cm)
    beam_path_start = beam_start
    beam_path_end = tumor_point + beam_axis * max(6.0, 1.5 * depth_cm)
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
        length=max(6.0, 1.5 * depth_cm),
        color="royalblue",
        linewidth=2.6,
        arrow_length_ratio=0.18,
        normalize=True,
        label="incoming beam",
    )
    axis_focus_end = beam_path_end
    all_points.extend([np.vstack([beam_start, axis_focus_end, skin_point, tumor_point])])
    _set_equal_3d_axes(ax, np.vstack(all_points))
    ax.set_xlabel("x [cm]", labelpad=8)
    ax.set_ylabel("y [cm]", labelpad=8)
    ax.set_zlabel("z [cm]", labelpad=8)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((0.97, 0.98, 0.99, 1))
    ax.tick_params(labelsize=8, pad=2)
    ax.view_init(elev=view_elev, azim=view_azim)
    ax.set_box_aspect((1, 1, 1))
    overlay = _ProjectedEntryOverlay(skin_point, tumor_point)
    ax.add_artist(overlay)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles=legend_handles + _entry_legend(aligned=True)[:3] + handles,
               loc="upper left", bbox_to_anchor=(0.76, 0.87), fontsize=9,
               frameon=False)
    _save_figure(fig, output_png=output_png, output_pdf=output_pdf, dpi=dpi)
    return fig, ax
