# Copyright 2022 Istituto Nazionale di Fisica Nucleare
#
# SPDX-License-Identifier: EUPL-1.2

import os

import matplotlib.pyplot as plt
import numpy as np

try:
    from skimage.transform import resize as _resize
except ModuleNotFoundError:
    _resize = None
    from scipy.ndimage import zoom as _zoom

RESAMPLE_ORDERS = {
    "nearest": 0,
    "linear": 1,
    "cubic": 3,
}

def writeD2_cvs(name,dose,pxs):
    f = open(name,"w")
    f.write("# %s %1.5f mm3\n"%("Voxel Volume: ",pxs[0]*pxs[1]*pxs[2]))
    f.write("# %s %1.5f mm3\n"%("Total Volume: ",2*(len(dose)+1)))
    f.write("#%8s, %10s, %10s\n"%("Position","Dose Gy-e","Dose BED"))
    for i in range(len(dose)):
        f.write("%9i, %10.2f\n"%(i+1,dose[i]))
    f.close()

def get_dvh(D, vol=1, print_vol = False):
    Dmin = 0
    Dmax = np.amax(D)
    W = Dmax - Dmin
    steps = 100
    d = [Dmin + W*i/steps for i in range(steps)]
    Vtot = D.size
    if print_vol:
        print("voxel vol in cm3 = {:10.2f}".format(vol))
        print("total volume in cm3 = {:10.2f}".format(Vtot*vol))
    dvh = [100*np.count_nonzero( D >= i)/Vtot for i in d]
    return np.array(d),np.array(dvh),np.percentile(D,2),np.percentile(D,50),np.percentile(D,98)

def plotDose(D,img):
    vmin = np.amin(D)
    vmax = np.amax(D)

    print(vmin)
    print(vmax)

    Dperc = D / vmax * 100
    perc  = [i*10 for i in range(10)]

    for i in range(29,140):
        fig, ax = plt.subplots(1,2,figsize=(8,4))
        fig.suptitle("Dose distribution at z index {}".format(i))
        ax[0].imshow(D[:,:,i],vmin=vmin,vmax=vmax)
        ax[1].imshow(img.get_fdata()[:,:,i],"gray")
        cs = ax[1].contour(Dperc[:,:,i], levels=perc)
        ax[1].clabel(cs, cs.levels, inline=True, fmt=fmt, fontsize=10)
        for a in ax:
            a.axis("off")
        plt.show()
        plt.close()

def fmt(x):
    s = f"{x:.1f}"
    if s.endswith("0"):
        s = f"{x:.0f}"
    return rf"{s} \%" if plt.rcParams["text.usetex"] else f"{s} %"

def _resize_dm(dm, dim, method="cubic"):
    if method not in RESAMPLE_ORDERS:
        raise ValueError(
            "Unsupported resampling method '{}'. Expected one of {}.".format(
                method, sorted(RESAMPLE_ORDERS)
            )
        )
    order = RESAMPLE_ORDERS[method]
    if _resize is not None:
        return _resize(dm,
                       dim,
                       mode='constant',
                       cval=0,
                       anti_aliasing=(order > 0),
                       preserve_range=True,
                       order=order)

    # Fallback for environments without scikit-image. This keeps the
    # conversion scripts usable when scikit-image is unavailable.
    zoom_factors = tuple(dst / src for dst, src in zip(dim, dm.shape))
    return _zoom(dm, zoom=zoom_factors, order=order, mode='constant', cval=0.0)

def reshape_dm(dm,dim,shape,offset,verbose=False,method="cubic"):
    dmo = _resize_dm(dm, dim, method=method)
    
    x0 = offset[0]
    y0 = offset[1]
    z0 = offset[2]
    
    dump = np.zeros(shape)
    dump[x0:x0+dmo.shape[0],y0:y0+dmo.shape[1],z0:z0+dmo.shape[2]] = dmo
    
    if verbose:
        print(dm.shape)
        print(dmo.shape)
        print(dump.shape)

    return dump

def check_path(file_path,error_message="file_path"):
    if os.path.isfile(file_path):
        return file_path
    else:
        print("Error: {} is not a file.".format(error_message))
        return 1

def check_len(a,a_len):
    if len(a)==a_len:
        return a
    else:
        print("Error: array parameter must be {}, {} were given.".format(a_len,len(a_len)))
