"""Patient and nominal beam visualization in aligned MCNP coordinates (mm).

Meshes and the volume are display-only. The positioning and NIfTI data are
never modified. PyVista/VTK are optional and imported when functions are used.
"""
from pathlib import Path

import nibabel as nib
import numpy as np

from OpenPINT.mcgenerator.plotting import _nifti_to_mcnp_matrix

DEFAULT_STRUCTURES = [
    ("BRAIN", "Brain", "#bcb5aa", 0.14, 15),
    ("BONE", "Skull", "#e7dcc8", 0.23, 15),
    ("SKIN", "Skin", "#dcc6ad", 0.08, 15),
    ("GTV", "Tumour", "#a32938", 0.98, 10),
]
DEFAULT_CT_TRANSFER = [(-1000, "#ffffff", 0.0), (-500, "#eee8df", 0.0),
                       (-100, "#d4c3b0", 0.001), (40, "#d4c3b0", 0.004),
                       (300, "#e5d7bf", 0.01), (1000, "#f5ead6", 0.03)]


def voxel_to_scene_matrix(image, positioning):
    """Map voxel centres in a NIfTI RAS image into the aligned MCNP frame, mm."""
    units = np.diag([10., 10., 10., 1.])
    return units @ _nifti_to_mcnp_matrix(image, positioning)


def image_bounds(image, positioning):
    """Eight voxel-edge corners in aligned coordinates, including anisotropy."""
    corners = np.array(np.meshgrid(*[(-0.5, n - 0.5) for n in image.shape[:3]],
                                   indexing="ij")).reshape(3, -1).T
    return (np.c_[corners, np.ones(8)] @ voxel_to_scene_matrix(image, positioning).T)[:, :3]


def mask_to_surface(image, positioning, smooth_iterations=15):
    import pyvista as pv
    data = np.asarray(image.dataobj) > 0
    if data.ndim != 3:
        raise ValueError("Mask must be three-dimensional")
    if not data.any():
        return None
    grid = pv.ImageData(dimensions=tuple(np.array(data.shape) + 2), origin=(-1, -1, -1))
    grid.point_data["mask"] = np.pad(data.astype(np.uint8), 1).ravel(order="F")
    mesh = grid.contour([0.5], scalars="mask", method="flying_edges")
    mesh = mesh.transform(voxel_to_scene_matrix(image, positioning), inplace=False)
    if smooth_iterations:
        mesh = mesh.smooth_taubin(n_iter=smooth_iterations, pass_band=0.1)
    return mesh.compute_normals(point_normals=True, cell_normals=False,
                                consistent_normals=True)


def beam_basis(direction):
    axis = np.asarray(direction, dtype=float)
    norm = np.linalg.norm(axis)
    if not np.isfinite(norm) or norm < 1e-12:
        raise ValueError("Beam direction must be a nonzero finite vector")
    axis = axis / norm
    reference = np.eye(3)[np.argmin(np.abs(axis))]
    u = np.cross(axis, reference)
    u /= np.linalg.norm(u)
    return axis, u, np.cross(axis, u)


def compute_beam_patient_intersection(surface, port_mm, direction, radius_mm,
                                      length_mm=120., radial_samples=6, angular_samples=48):
    """Trace parallel rays from an upstream disk to the first patient surface.

    Return corresponding disk/hit vertices and valid triangulation. Rays which
    miss the surface create holes, never invented intersections. The source
    plane is moved upstream if needed to lie outside the entire patient.
    """
    if radius_mm <= 0 or length_mm <= 0 or radial_samples < 1 or angular_samples < 3:
        raise ValueError("Beam radius, length and sampling must be positive")
    axis, u, v = beam_basis(direction)
    port = np.asarray(port_mm, dtype=float)
    b = surface.bounds
    corners = np.array(np.meshgrid(*[(b[i], b[i+1]) for i in (0, 2, 4)],
                                   indexing="ij")).reshape(3, -1).T
    axial = (corners - port) @ axis
    upstream = max(float(length_mm), -float(axial.min()) + 1.)
    downstream = max(float(axial.max()) + 1., 1.)
    center = port - axis * upstream
    coords = [(0., 0.)]
    for ring in range(1, radial_samples + 1):
        for theta in np.arange(angular_samples) * 2 * np.pi / angular_samples:
            coords.append((radius_mm * ring / radial_samples * np.cos(theta),
                           radius_mm * ring / radial_samples * np.sin(theta)))
    starts = np.array([center + x*u + y*v for x, y in coords])
    hits = np.full_like(starts, np.nan)
    # OBB tree is cached on the mesh. The finite ray starts outside its bounds.
    for i, start in enumerate(starts):
        points, _ = surface.ray_trace(start, start + axis * (upstream + downstream), first_point=True)
        if np.asarray(points).size:
            hits[i] = points
    triangles = []
    def add(a, b, c):
        if np.isfinite(hits[[a, b, c]]).all():
            triangles.append((a, b, c))
    for j in range(angular_samples):
        add(0, 1+j, 1+(j+1) % angular_samples)
    for ring in range(1, radial_samples):
        a, b = 1 + (ring-1)*angular_samples, 1 + ring*angular_samples
        for j in range(angular_samples):
            k = (j+1) % angular_samples
            add(a+j, b+j, b+k)
            add(a+j, b+k, a+k)
    outer = np.arange(1 + (radial_samples-1)*angular_samples,
                      1 + radial_samples*angular_samples)
    return {"starts": starts, "hits": hits, "triangles": np.asarray(triangles, dtype=int).reshape(-1, 3),
            "outer": outer, "axis": axis, "center": center,
            "central_entry": hits[0] if np.isfinite(hits[0]).all() else None,
            "ray_length": upstream + downstream}


def beam_meshes(geometry):
    """Build the external envelope, curved footprint and aperture outline."""
    import pyvista as pv
    starts, hits = geometry["starts"], geometry["hits"]
    # Replace invalid hit coordinates only in unused points, keeping PolyData finite.
    finite_hits = np.where(np.isfinite(hits), hits, starts)
    n = len(starts)
    faces = []
    for a, b, c in geometry["triangles"]:
        faces.extend(([3, int(a+n), int(b+n), int(c+n)], [3, int(c), int(b), int(a)]))
    outer = geometry["outer"]
    for i, a in enumerate(outer):
        b = outer[(i+1) % len(outer)]
        if np.isfinite(hits[[a, b]]).all():
            faces.append([4, int(a), int(b), int(b+n), int(a+n)])
    envelope = pv.PolyData(np.vstack((starts, finite_hits)), np.concatenate(faces)) if faces else pv.PolyData()
    triangles = geometry["triangles"]
    footprint = pv.PolyData(finite_hits, np.c_[np.full(len(triangles), 3), triangles].ravel()) if len(triangles) else pv.PolyData()
    ring = starts[outer]
    aperture = pv.lines_from_points(np.vstack([ring, ring[0]]))
    return envelope, footprint, aperture


def add_ct_volume(plotter, image, positioning, transfer_points):
    import pyvista as pv
    from vtkmodules.vtkCommonMath import vtkMatrix4x4
    from vtkmodules.vtkCommonDataModel import vtkPiecewiseFunction
    from vtkmodules.vtkRenderingCore import vtkColorTransferFunction
    data = np.asarray(image.dataobj, dtype=np.float32)
    if data.ndim != 3:
        raise ValueError("CT must be three-dimensional")
    grid = pv.ImageData(dimensions=data.shape)
    grid.point_data["HU"] = data.ravel(order="F")
    actor = plotter.add_volume(grid, scalars="HU", mapper="gpu", shade=True,
                               show_scalar_bar=False, render=False)
    colors, opacity = vtkColorTransferFunction(), vtkPiecewiseFunction()
    for hu, color, alpha in transfer_points:
        colors.AddRGBPoint(float(hu), *pv.Color(color).float_rgb)
        opacity.AddPoint(float(hu), float(alpha))
    prop = actor.GetProperty()
    prop.SetColor(colors)
    prop.SetScalarOpacity(opacity)
    prop.SetInterpolationTypeToLinear()
    prop.SetAmbient(0.35)
    prop.SetDiffuse(0.65)
    prop.SetSpecular(0.15)
    matrix = vtkMatrix4x4()
    transform = voxel_to_scene_matrix(image, positioning)
    for row in range(4):
        for col in range(4):
            matrix.SetElement(row, col, float(transform[row, col]))
    actor.SetUserMatrix(matrix)
    return actor


def patient_meshes(mask_images, ct_img, positioning, body_mask_img=None,
                   patient_threshold_hu=-500, structure_specs=None):
    if body_mask_img is None:
        if ct_img is None:
            raise ValueError("ct_img or body_mask_img is required for the patient surface")
        body_mask_img = nib.Nifti1Image((np.asarray(ct_img.dataobj) > patient_threshold_hu).astype(np.uint8), ct_img.affine)
    # Unsmooth external surface is used for intersections to avoid changing geometry.
    body = mask_to_surface(body_mask_img, positioning, 0)
    if body is None:
        raise ValueError("The external patient mask is empty")
    specs = DEFAULT_STRUCTURES if structure_specs is None else structure_specs
    structures = []
    for name, label, color, opacity, smoothing in specs:
        if name in mask_images:
            mesh = mask_to_surface(mask_images[name], positioning, smoothing)
            if mesh is not None:
                structures.append((label, color, opacity, mesh))
    return body, structures


def scene_geometry(mask_images, ct_img, positioning, radius_mm=60., length_mm=120.,
                   body_mask_img=None, patient_threshold_hu=-500, structure_specs=None):
    body, structures = patient_meshes(mask_images, ct_img, positioning, body_mask_img,
                                     patient_threshold_hu, structure_specs)
    beam = compute_beam_patient_intersection(body, np.asarray(positioning.beam_port_cm)*10,
                                             positioning.beam_axis, radius_mm, length_mm)
    return body, structures, beam


def common_scene_bounds(image, positionings, radius_mm=60., length_mm=120.):
    """One framing for comparisons; includes transformed patient and full beam."""
    points = []
    for positioning in positionings:
        corners = image_bounds(image, positioning)
        points.extend(corners)
        axis, u, v = beam_basis(positioning.beam_axis)
        port = np.asarray(positioning.beam_port_cm)*10
        upstream = max(length_mm, -np.min((corners-port) @ axis)+1.)
        for origin in (port-axis*upstream, port):
            for i in (-1, 1):
                for j in (-1, 1):
                    points.append(origin + radius_mm*(i*u+j*v))
    points = np.asarray(points)
    return np.ravel(np.column_stack((points.min(axis=0), points.max(axis=0))))


def configure_camera(plotter, bounds):
    bounds = np.asarray(bounds).reshape(3, 2)
    center = bounds.mean(axis=1)
    extent = np.max(bounds[:, 1] - bounds[:, 0])
    direction = np.array([30., -42., 24.]); direction /= np.linalg.norm(direction)
    plotter.camera.position = tuple(center + direction * extent * 2.5)
    plotter.camera.focal_point = tuple(center)
    plotter.camera.up = (0., 1., 0.)
    # Circumscribed sphere accounts for camera angle and image aspect ratio.
    aspect = plotter.window_size[0] / plotter.window_size[1]
    plotter.camera.parallel_scale = np.linalg.norm(bounds[:, 1]-bounds[:, 0]) * 0.58 / min(1., aspect)
    plotter.camera.clipping_range = (0.1, extent * 10.)
    plotter.enable_parallel_projection()


def _dashed_line(start, end, segments=14):
    import pyvista as pv
    start, end = np.asarray(start), np.asarray(end)
    blocks = [pv.Line(start+(end-start)*i/segments, start+(end-start)*(i+0.55)/segments).tube(radius=0.45)
              for i in range(segments)]
    return pv.merge(blocks)


def render_patient_scene(mask_images, positioning, ct_img=None, output_png=None,
                         output_gltf=None, output_html=None, body_mask_img=None,
                         include_patient_body=True,
                         patient_threshold_hu=-500, structure_specs=None,
                         ct_transfer_points=None, preset="treatment", ct_mode=None,
                         beam_radius_mm=60., beam_length_mm=120.,
                         clip_origin_mm=None, clip_normal=None, camera_bounds=None,
                         window_size=(1400, 1000), background="white",
                         transparent_background=False, show_axes=True,
                         annotations=True, show_legend=True, off_screen=True, show=False,
                         rotation_label=None, interactive_controls=True,
                         show_entry=True, show_tumour_centroid=True, show_internal_axis=True):
    """Build and optionally render an anatomical, treatment, or cutaway scene.

    ``positioning`` uses OpenPINT's cm convention; every scene object is in mm.
    Beam rays terminate on the first intersection with the unsmoothed body.
    The central-axis line inside the patient is geometrical, not dose or fluence.
    """
    import pyvista as pv
    if preset not in ("anatomical", "treatment", "cutaway"):
        raise ValueError("preset must be anatomical, treatment, or cutaway")
    if ct_mode not in (None, "surfaces", "volume", "hybrid"):
        raise ValueError("ct_mode must be surfaces, volume, or hybrid")
    # Interactive switching includes the anatomical volume if CT is available.
    need_volume = ct_mode in ("volume", "hybrid") or (ct_mode is None and (preset == "anatomical" or show))
    if need_volume and ct_img is None:
        raise ValueError("CT is required for volume rendering")
    body, structures, beam = scene_geometry(mask_images, ct_img, positioning, beam_radius_mm,
                                              beam_length_mm, body_mask_img,
                                              patient_threshold_hu, structure_specs)
    envelope, footprint, aperture = beam_meshes(beam)
    entry = beam["central_entry"]
    tumor = np.asarray(positioning.tumor_mcnp_cm) * 10
    axis = beam["axis"]
    plotter = pv.Plotter(window_size=window_size, off_screen=off_screen)
    plotter.set_background(background)
    plotter.enable_depth_peeling(number_of_peels=30, occlusion_ratio=0.)
    try:
        plotter.enable_anti_aliasing("ssaa")
    except (AttributeError, RuntimeError):
        pass
    normal = np.asarray(clip_normal if clip_normal is not None else (30., -42., 24.), dtype=float)
    if np.linalg.norm(normal) < 1e-12:
        raise ValueError("Clip normal must be nonzero")
    normal /= np.linalg.norm(normal)
    origin = np.asarray(clip_origin_mm if clip_origin_mm is not None else tumor, dtype=float)
    items = ([("Patient", "#dcc6ad", 0.10, body.smooth_taubin(n_iter=15, pass_band=0.1))]
             if include_patient_body else []) + structures
    scene_actors = {}
    clipped_actors = {}
    visibility = {}
    for label, color, opacity, mesh in items:
        kwargs = dict(color=color, opacity=opacity, smooth_shading=True, ambient=0.35,
                      diffuse=0.65, specular=0.15, specular_power=20, render=False)
        actor = plotter.add_mesh(mesh, name="full_" + label, **kwargs)
        # Keep tumour complete so the clipped anatomy exposes its spatial extent.
        clipped = mesh if label.lower() in ("tumour", "gtv", "tumor") else mesh.clip(normal=normal, origin=origin, invert=True)
        clipped_actor = plotter.add_mesh(clipped, name="clipped_" + label, **kwargs)
        scene_actors[label] = actor
        clipped_actors[label] = clipped_actor
        visibility[label] = True
    volume_actor = add_ct_volume(plotter, ct_img, positioning, ct_transfer_points or DEFAULT_CT_TRANSFER) if need_volume else None
    beam_actors = []
    if envelope.n_cells:
        beam_actors.append(plotter.add_mesh(envelope, color="#55b8e4", opacity=0.18,
                                             smooth_shading=True, lighting=True, name="beam envelope"))
    if footprint.n_cells:
        beam_actors.append(plotter.add_mesh(footprint, color="#168dbb", opacity=0.42,
                                             lighting=False, name="surface footprint"))
    beam_actors.append(plotter.add_mesh(aperture.tube(radius=0.75), color="#2084ab", name="aperture outline"))
    valid_hits = beam["hits"][np.isfinite(beam["hits"]).all(axis=1)]
    arrow_reach = (float(np.min((valid_hits-beam["center"]) @ axis))
                   if len(valid_hits) else beam_length_mm)
    arrow_length = arrow_reach * 0.72
    if arrow_length > 0:
        arrow = pv.Arrow(start=beam["center"]+axis*4, direction=axis, scale=max(arrow_length-4, 1),
                         tip_length=0.14, tip_radius=0.035, shaft_radius=0.012)
        beam_actors.append(plotter.add_mesh(arrow, color="#124675", name="beam direction"))
    # Select the exit on the same axis; for disconnected bodies use the first exit.
    ray_hits, _ = body.ray_trace(beam["center"], beam["center"]+axis*beam["ray_length"])
    ray_hits = np.asarray(ray_hits).reshape(-1, 3)
    if show_internal_axis and entry is not None and len(ray_hits) >= 2:
        internal_end = ray_hits[1]
        if np.linalg.norm(internal_end-entry) > 1e-5:
            beam_actors.append(plotter.add_mesh(_dashed_line(entry, internal_end), color="#124675", name="nominal axis"))
    if show_entry and entry is not None:
        beam_actors.append(plotter.add_mesh(pv.Sphere(radius=2.1, center=entry), color="#0079aa", name="surface entry"))
    if show_tumour_centroid:
        beam_actors.append(plotter.add_mesh(pv.Sphere(radius=1.8, center=tumor), color="#3d0c12", name="tumour centroid"))
    title_actor = None
    if annotations:
        title = {"anatomical": "Anatomical view", "treatment": "Treatment planning", "cutaway": "Cutaway view"}[preset]
        if rotation_label is not None:
            title += "  |  " + str(rotation_label)
        title_actor = plotter.add_text(title, position="upper_left", font_size=16, color="#24343c", name="scene_title")
        plotter.add_text("Nominal beam axis; not fluence or dose", position="lower_left", font_size=9, color="#394a52")
    if show_legend:
        # Darken pale swatches for readable legend text on a white page.
        legend = [[label, tuple(np.asarray(pv.Color(color).float_rgb) * 0.62)]
                  for label, color, _, _ in items]
        legend += [["Beam envelope", "#55b8e4"], ["Beam axis", "#124675"], ["Entry", "#0079aa"]]
        plotter.add_legend(legend, bcolor=background, border=False, loc="upper right", size=(0.17, 0.24))
    if show_axes:
        plotter.show_axes()
    if camera_bounds is None:
        if ct_img is not None:
            camera_bounds = common_scene_bounds(ct_img, [positioning], beam_radius_mm, beam_length_mm)
        else:
            pts = np.vstack((body.points, beam["starts"]))
            camera_bounds = np.ravel(np.column_stack((pts.min(axis=0), pts.max(axis=0))))
    configure_camera(plotter, camera_bounds)

    current = {"preset": preset}
    def apply_preset(value):
        current["preset"] = value
        if title_actor is not None:
            title = {"anatomical": "Anatomical view", "treatment": "Treatment planning", "cutaway": "Cutaway view"}[value]
            if rotation_label is not None:
                title += "  |  " + str(rotation_label)
            title_actor.SetText(2, title)  # vtkCornerAnnotation.UpperLeft
        mode = ct_mode or ("hybrid" if value == "anatomical" else "surfaces")
        clipped = value == "cutaway"
        if clipped:
            mode = "surfaces"
        for label in scene_actors:
            scene_actors[label].SetVisibility(bool(visibility[label] and not clipped and mode != "volume"))
            clipped_actors[label].SetVisibility(bool(visibility[label] and clipped and mode != "volume"))
        if volume_actor is not None:
            volume_actor.SetVisibility(mode in ("volume", "hybrid") and not clipped)
        for actor in beam_actors:
            actor.SetVisibility(value != "anatomical")
        plotter.render()
    apply_preset(preset)
    if show and interactive_controls:
        # Keyboard shortcuts and controls modify actors, not patient data.
        for key, name in (("1", "anatomical"), ("2", "treatment"), ("3", "cutaway")):
            plotter.add_key_event(key, lambda name=name: apply_preset(name))
        for i, (label, _, opacity, _) in enumerate(items):
            def toggle(state, label=label):
                visibility[label] = bool(state)
                apply_preset(current["preset"])
            def change_opacity(value, label=label):
                scene_actors[label].GetProperty().SetOpacity(value)
                clipped_actors[label].GetProperty().SetOpacity(value)
                plotter.render()
            y = 0.80 - 0.07*i
            plotter.add_checkbox_button_widget(toggle, value=True, position=(10, int(window_size[1]*y)), size=18)
            plotter.add_slider_widget(change_opacity, [0, 1], value=opacity, title=label,
                                      pointa=(0.04, y), pointb=(0.20, y), style="modern")
        plotter.add_text("1 anatomy  2 treatment  3 cutaway", position="lower_right", font_size=9, color="#394a52")
        if preset == "cutaway":
            def update_plane(plane_normal, plane_origin):
                for label, _, _, mesh in items:
                    if label.lower() not in ("tumour", "gtv", "tumor"):
                        clipped_actors[label].mapper.SetInputData(
                            mesh.clip(normal=plane_normal, origin=plane_origin, invert=True))
                plotter.render()
            plotter.add_plane_widget(update_plane, normal=normal, origin=origin,
                                     bounds=body.bounds, color="#81959d", test_callback=False)
    if output_gltf:
        if ct_mode in ("volume", "hybrid") or (ct_mode is None and preset == "anatomical"):
            raise ValueError("GLTF cannot represent the CT volume; export a surface preset")
        Path(output_gltf).parent.mkdir(parents=True, exist_ok=True)
        # VTK's GLTF exporter can serialize invisible actors. Remove inactive
        # preset geometry temporarily so the exported scene matches the view.
        candidates = list(scene_actors.values()) + list(clipped_actors.values()) + beam_actors
        if volume_actor is not None:
            candidates.append(volume_actor)
        hidden = [actor for actor in candidates if not actor.GetVisibility()]
        for actor in hidden:
            plotter.renderer.RemoveViewProp(actor)
        try:
            plotter.export_gltf(str(output_gltf))
        finally:
            for actor in hidden:
                plotter.renderer.AddViewProp(actor)
    if output_html:
        Path(output_html).parent.mkdir(parents=True, exist_ok=True)
        plotter.export_html(str(output_html))
    if output_png:
        Path(output_png).parent.mkdir(parents=True, exist_ok=True)
        # In a notebook, suppress PyVista's automatic inline display here;
        # callers can display the saved PNG once at their chosen location.
        plotter.show(auto_close=False, interactive=False,
                     jupyter_backend="none" if plotter.notebook else None)
        plotter.screenshot(str(output_png), transparent_background=transparent_background)
    if show:
        plotter.show()
    return plotter


def export_patient_scene(mask_images, positioning, output_vtm, ct_img=None,
                         body_mask_img=None, patient_threshold_hu=-500,
                         include_patient_body=True,
                         structure_specs=None, beam_radius_mm=60., beam_length_mm=120.,
                         output_stl_dir=None, max_cells_per_block=None):
    """Export the same physical surface and nominal beam geometry as VTK/STL."""
    import pyvista as pv
    from OpenPINT.mcgenerator.plotting import _prepare_paraview_mesh
    body, structures, beam = scene_geometry(mask_images, ct_img, positioning, beam_radius_mm,
                                             beam_length_mm, body_mask_img,
                                             patient_threshold_hu, structure_specs)
    env, footprint, aperture = beam_meshes(beam)
    axis = beam["axis"]
    entry = beam["central_entry"]
    tumor = np.asarray(positioning.tumor_mcnp_cm)*10
    blocks = pv.MultiBlock()
    if include_patient_body:
        blocks["patient_body"] = _prepare_paraview_mesh(body, max_cells=max_cells_per_block)
    for label, _, _, mesh in structures:
        blocks[label.lower().replace(" ", "_")] = _prepare_paraview_mesh(mesh, max_cells=max_cells_per_block)
    valid_hits = beam["hits"][np.isfinite(beam["hits"]).all(axis=1)]
    arrow_reach = (float(np.min((valid_hits-beam["center"]) @ axis))
                   if len(valid_hits) else beam_length_mm)
    export_meshes = [("beam_envelope", env), ("beam_footprint", footprint),
                       ("aperture_outline", aperture.tube(radius=0.75)),
                       ("tumour_centroid", pv.Sphere(radius=1.8, center=tumor)),
                       ("beam_direction", pv.Arrow(start=beam["center"]+axis*4, direction=axis,
                                                   scale=max(arrow_reach*0.72-4, 1)))]
    if entry is not None:
        export_meshes.append(("surface_entry", pv.Sphere(radius=2.1, center=entry)))
    for name, mesh in export_meshes:
        if mesh.n_cells:
            blocks[name] = _prepare_paraview_mesh(mesh, max_cells=max_cells_per_block)
    ray_hits, _ = body.ray_trace(beam["center"], beam["center"]+axis*beam["ray_length"])
    if entry is not None and len(ray_hits) >= 2:
        blocks["nominal_axis"] = _dashed_line(entry, ray_hits[1])
    path = Path(output_vtm)
    path.parent.mkdir(parents=True, exist_ok=True)
    blocks.save(str(path))
    if output_stl_dir:
        path = Path(output_stl_dir)
        path.mkdir(parents=True, exist_ok=True)
        for index in range(blocks.n_blocks):
            blocks[index].save(str(path / (blocks.get_block_name(index) + ".stl")))
    return blocks


def render_patient_figure_set(mask_images, ct_img, positioning, output_dir,
                              comparisons=(), presets=("treatment", "anatomical", "cutaway"),
                              ct_mode=None, beam_radius_mm=60., beam_length_mm=120.,
                              clip_origin_mm=None, clip_normal=None, window_size=(1400, 1000),
                              transparent_background=False, show_axes=True, annotations=True,
                              show_legend=True, interactive=False, render_png=True):
    """Save consistent example views for the main positioning and comparisons.

    ``comparisons`` is a sequence of (initial alpha degrees, positioning) pairs.
    The first preset supplies the legacy ``aligned_patient_3d`` outputs and the
    angle comparison plots. Additional presets use the same camera framing.
    Return a mapping from descriptive names to paths written during this call.
    """
    import shutil

    presets = tuple(presets)
    comparisons = tuple(comparisons)
    if not presets:
        raise ValueError("At least one preset is required")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    bounds = common_scene_bounds(ct_img, [positioning] + [item[1] for item in comparisons],
                                 beam_radius_mm, beam_length_mm)
    options = dict(mask_images=mask_images, ct_img=ct_img, ct_mode=ct_mode,
                   beam_radius_mm=beam_radius_mm, beam_length_mm=beam_length_mm,
                   camera_bounds=bounds, clip_origin_mm=clip_origin_mm,
                   clip_normal=clip_normal, window_size=window_size,
                   transparent_background=transparent_background, show_axes=show_axes,
                   annotations=annotations, show_legend=show_legend)
    written = {}
    primary = presets[0]
    for index, preset in enumerate(presets if render_png else presets[:1]):
        name = f"{preset}_alpha_180.png" if preset == "treatment" else f"{preset}.png"
        output_png = out / ("aligned_patient_3d.png" if index == 0 else name) if render_png else None
        surface_export = ct_mode == "surfaces" or (ct_mode is None and preset != "anatomical")
        output_gltf = out / "aligned_patient_3d_pyvista.gltf" if index == 0 and surface_export else None
        plotter = render_patient_scene(positioning=positioning, preset=preset,
                                       output_png=output_png, output_gltf=output_gltf,
                                       rotation_label="initial alpha 180°",
                                       off_screen=not (interactive and index == 0),
                                       show=interactive and index == 0, **options)
        plotter.close()
        if output_gltf:
            written["gltf"] = output_gltf
        if output_png:
            written["aligned_patient_3d" if index == 0 else preset] = output_png
            if index == 0:
                alias = out / name
                shutil.copyfile(output_png, alias)
                written[preset] = alias
    if render_png:
        for index, (angle, comparison) in enumerate(comparisons, 1):
            slug = f"{angle:g}".replace("-", "minus").replace(".", "p")
            path = out / f"{primary}_alpha_{slug}.png"
            plotter = render_patient_scene(positioning=comparison, preset=primary,
                                           output_png=path,
                                           rotation_label=f"initial alpha {angle:g}°", **options)
            plotter.close()
            written[f"{primary}_alpha_{angle:g}"] = path
            # Retain the numbered filenames of the earlier command-line option.
            numbered = out / f"comparison_{index:02d}.png"
            shutil.copyfile(path, numbered)
    return written
