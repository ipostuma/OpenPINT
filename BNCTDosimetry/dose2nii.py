import argparse
import functions.read_mcnp_mesh as rmm
from functions.utils import reshape_dm, check_path, check_len
import nibabel as nib

# general variables
Tally_Number = {"B10" : 14,
                "N14" : 24,
                "n" : 34,
                "g" : 44}

print(Tally_Number)

# get dose distribution from mesh tally output
def get_dm(mesh_file, tally_num):
    mcnp_mesh = rmm.read_mcnp_mesh(mesh_file,tally_num)
    return mcnp_mesh.result[0,:,:,:,0,-2]

def dose_components(mesh_file_path,
                    ct_file_path,
                    sim_rejon_shape,
                    offset,
                    save=True,
                    ofile="BNCT"):
    # loop through tally number to get doses
    dm = { k : get_dm(mesh_file_path, v) for k,v in Tally_Number.items()}
    # load original image shape
    img_shape = nib.load(ct_file_path).shape
    img_header = nib.load(ct_file_path).header
    img_affine = nib.load(ct_file_path).affine
    # reshape dose matrix (dm) dictionary values
    dm_new = { k : reshape_dm(v,
       sim_rejon_shape,
       img_shape,
       offset) for k,v in dm.items()}

    # create and save new nifti images
    if save:
        for k,v in dm_new.items():
            print("save {} component".format(k))
            dump = nib.Nifti1Image(v, img_affine, img_header)
            nib.save(dump,"{}_{}.nii.gz".format(ofile,k))

    return dm_new

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mesh_file_path", type=str, 
       help="Path to the MC simulation output mesh file")
    parser.add_argument("ct_file_path", type=str, 
       help="Path to the original CT file")
    parser.add_argument("sim_rejon_shape", type=int, nargs=3, 
       help="shape off the simulated CT volume that was simulated")
    parser.add_argument("offset", type=int, nargs=3, 
       help="offset (i.e. lowest point) of the simulated box within the original image.")
    parser.add_argument("-o","--ofile", type=str, 
       help="path to output file")
    args = parser.parse_args()

    mesh_file_path = check_path(args.mesh_file_path,"mesh_file_path")
    ct_file_path = check_path(args.ct_file_path,"ct_file_path")
    sim_rejon_shape = tuple(check_len(args.sim_rejon_shape,3))
    offset = check_len(args.offset,3)
    ofile = args.ofile

    dose_components(mesh_file_path,
                    ct_file_path,
                    sim_rejon_shape,
                    offset,
                    save=True,
                    ofile=ofile)