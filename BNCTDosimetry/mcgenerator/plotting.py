import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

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
