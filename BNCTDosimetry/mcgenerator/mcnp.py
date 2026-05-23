from typing import Dict, List

import numpy as np
import nibabel as nib
import textwrap


def build_lattice(mask_img: nib.Nifti1Image, air_label: int = 4) -> str:
    mask = mask_img.get_fdata().copy()
    mask[mask == 0] = air_label

    aff = mask_img.affine
    sx, sy, sz = np.diag(aff)[:3]

    ix = range(mask.shape[0])
    iy = range(mask.shape[1])
    iz = range(mask.shape[2])

    if sx < 0:
        ix = reversed(ix)
    if sy < 0:
        iy = reversed(iy)
    if sz < 0:
        iz = reversed(iz)

    lattice = ''
    for z in iz:
        for y in iy:
            for x in ix:
                lattice += f"{int(mask[x, y, z])} "
    return textwrap.fill(lattice, width=80, initial_indent='       ', subsequent_indent='       ')


def build_material_cells(mask_name: List[str], materials: Dict, AIR:str="AIR") -> List[str]:
    import textwrap
    lines = []
    for i, name in enumerate(mask_name):
        m = materials[name]
        line = f"{i+1} {m['mcnp_name'][1:]} -{m['density']} -1 u={i+1} imp:n,p=1 $ cell - {name}"
        line = textwrap.fill(line, width=80, initial_indent='', subsequent_indent='       ')
        lines.append(line)
    air = materials[AIR]
    mair = f"{air['mcnp_name'][1:]} -{air['density']}"
    return '\n'.join(lines), mair


def build_material_cards(mask_name: List[str], materials: Dict) -> str:
    import textwrap
    blocks = []
    for name in mask_name:
        m = materials[name]
        header = f"{m['mcnp_name']}  $ material {name}"
        comp = '     '.join([f"{c['zaid']} {c['fraction']}" for c in m['composition']])
        comp = textwrap.fill(comp, width=80, initial_indent='       ', subsequent_indent='       ')
        block = header + '\n' + comp
        if m.get('thermal_treatment'):
            block += '\n' + str(m['thermal_treatment'])
        blocks.append(block)
    return '\n'.join(blocks)


def matrix_to_mcnp_rotation_block(rotation: np.ndarray) -> tuple[float, ...]:
    """Return the row-major 9-coefficient MCNP rotation block for a matrix."""
    rotation = np.asarray(rotation, dtype=float)
    if rotation.shape != (3, 3):
        raise ValueError("rotation must be a 3x3 matrix")
    return tuple(float(value) for value in rotation.reshape(9))


def format_mcnp_tr_card(
    tr_id: int,
    translation_cm: np.ndarray,
    rotation: np.ndarray,
    precision: int = 6,
) -> str:
    """Format a standard MCNP TR card from translation and rotation matrix."""
    translation_cm = np.asarray(translation_cm, dtype=float)
    if translation_cm.shape != (3,):
        raise ValueError("translation_cm must be a 3-vector")

    coeffs = matrix_to_mcnp_rotation_block(rotation)
    fmt = f"{{:.{precision}f}}"
    t = " ".join(fmt.format(value) for value in translation_cm)
    rows = [
        " ".join(fmt.format(value) for value in coeffs[0:3]),
        " ".join(fmt.format(value) for value in coeffs[3:6]),
        " ".join(fmt.format(value) for value in coeffs[6:9]),
    ]
    return "\n".join(
        [
            f"TR{int(tr_id)}   {t}",
            f"       {rows[0]}",
            f"       {rows[1]}",
            f"       {rows[2]}",
        ]
    )

def build_simulation_volume(mask_img: nib.Nifti1Image, p_mm: np.ndarray, verbose=False) -> list:
    Affine_D = np.diag(mask_img.affine[0:3,0:3])
    Affine_P = np.round(mask_img.affine[0:3,3],4)
    TOT_SIZE = Affine_D*mask_img.shape
    DIST = p_mm-Affine_P+Affine_D*0.5
    P_min = DIST*(-1)
    P_max = P_min+TOT_SIZE
    MCNP_voxel_size = Affine_D / 10
    MCNP_P_min = P_min / 10
    MCNP_P_max = P_max / 10

    x_shape = mask_img.shape[0]
    y_shape = mask_img.shape[1]
    z_shape = mask_img.shape[2]

    # small box
    xmin = MCNP_P_min[0]
    xmax = MCNP_P_min[0] + MCNP_voxel_size[0]
    ymin = MCNP_P_min[1]
    ymax = MCNP_P_min[1] + MCNP_voxel_size[1]
    zmin = MCNP_P_min[2]
    zmax = MCNP_P_min[2] + MCNP_voxel_size[2]

    # big box
    Xmin = MCNP_P_min[0]
    Xmax = np.round(MCNP_P_min[0] + (xmax-xmin) * x_shape,6) #MCNP_P_max[0]
    Ymin = MCNP_P_min[1]
    Ymax = np.round(MCNP_P_min[1] + (ymax-ymin) * y_shape,6) 
    Zmin = MCNP_P_min[2]
    Zmax = np.round(MCNP_P_min[2] + (zmax-zmin) * z_shape,6)

    universe_rpp = '-100 100 -100 100 -100 100'
    lattice_container = f"{Xmin} {Xmax} {Ymin} {Ymax} {Zmin} {Zmax}"
    lattice_container = textwrap.fill(lattice_container, width=80, initial_indent='', subsequent_indent='       ')
    lattice_box = f"{xmin} {xmax} {ymin} {ymax} {zmin} {zmax}"
    lattice_box = textwrap.fill(lattice_box, width=80, initial_indent='', subsequent_indent='       ')

    if verbose:
        print("Affine_D",Affine_D)
        print("Affine_P",Affine_P)
        print("shape",mask_img.shape)
        print("p_mm", p_mm)
        print("DIST",DIST)
        print("TOT_SIZE",TOT_SIZE)
        print("P_min",P_min)
        print("P_max",P_max)
        print("MCNP_voxel_size",MCNP_voxel_size)
        print("MCNP_P_min",MCNP_P_min)
        print("MCNP_P_max",MCNP_P_max)
    
    return x_shape,y_shape,z_shape,universe_rpp,lattice_container,lattice_box, [Xmin,Ymin,Zmin], [Xmax,Ymax,Zmax], [x_shape,y_shape,z_shape]

def write_mcnp_input(dummy_path: str, out_path: str, replacements: Dict) -> None:
    with open(dummy_path, 'r') as f:
        template = f.read()
    with open(out_path, 'w') as f:
        f.write(template.format(**replacements))
