import nibabel as nib
from dose.Model_db.models import sum_doses, isoE, TCP
from dose.Model_db.params import isoE as isoE_params
from dose.Model_db.params import tcp as tcp_params
import os
import numpy as np
import matplotlib.pyplot as plt

dose_components = ["B10", "N14", "n", "g"]

def get_nifty_from_dict(nib_path_list):
    names = { os.path.basename(n).split(".nii")[0]:n for n in nib_path_list}
    return { k:nib.load(v) for k,v in names.items()}

class Plan:
    def __init__(self, 
            B10_dose_nifty_path,
            N14_dose_nifty_path,
            n_dose_nifty_path,
            g_dose_nifty_path,
            ct_nifty_path,
            GTV_nifty_path_list,
            CTV_nifty_path_list,
            PTV_nifty_path_list,
            HOM_nifty_path_list,
            OAR_nifty_path_list):
        self.dose = {}
        self.dose[dose_components[0]] = nib.load(B10_dose_nifty_path)
        self.dose[dose_components[1]] = nib.load(N14_dose_nifty_path)
        self.dose[dose_components[2]] = nib.load(n_dose_nifty_path)
        self.dose[dose_components[3]] = nib.load(g_dose_nifty_path)
        self.img  = nib.load(ct_nifty_path)
        self.GTV  = get_nifty_from_dict(GTV_nifty_path_list)
        self.CTV  = get_nifty_from_dict(CTV_nifty_path_list)
        self.PTV  = get_nifty_from_dict(PTV_nifty_path_list)
        # Healthy Organs Masks
        self.HOM  = get_nifty_from_dict(HOM_nifty_path_list)
        # ORGAN AT RISK
        self.OAR  = nib.load(OAR_nifty_path_list)
        self.VoxelVol = self.img.header["pixdim"][1]*self.img.header["pixdim"][2]*self.img.header["pixdim"][3]*1e-3
        self.point_dose_max_OAR = None
        self.dep_dose = None
        self.dose_max_OAR = None
        self.irradiation_time = None
        self.dose_isoE = None

    def verbose(self):
        for k,v in self.dose.items():
            print("dose[\"{}\"].shape : ({}, {}, {})".format(k,*v.shape))
        print("ct.shape : ({}, {}, {})".format(*self.img.shape))
        for k,v in self.GTV.items():
            print("GTV[\"{}\"].shape : ({}, {}, {})".format(k,*v.shape))
        for k,v in self.CTV.items():
            print("CTV[\"{}\"].shape : ({}, {}, {})".format(k,*v.shape))
        for k,v in self.PTV.items():
            print("PTV[\"{}\"].shape : ({}, {}, {})".format(k,*v.shape))
        for k,v in self.HOM.items():
            print("HOM[\"{}\"].shape : ({}, {}, {})".format(k,*v.shape))
        print("OAR.shape : ({}, {}, {})".format(*self.OAR.shape))

    def get_dep_dose(self):
        dep_dose = sum_doses(self.dose["B10"].get_fdata(),
                             self.dose["N14"].get_fdata(),
                             self.dose["n"].get_fdata(),
                             self.dose["g"].get_fdata(),
                             30)
        return dep_dose

    def get_high_dose_point_OAR(self):
        if not self.dep_dose:
            self.dep_dose = self.get_dep_dose()
        dep_dose_OAR = np.zeros(self.dep_dose.shape)
        dep_dose_OAR[self.OAR.get_fdata()==1]=self.dep_dose[self.OAR.get_fdata()==1]
        self.point_dose_max_OAR = np.where(dep_dose_OAR == np.amax(dep_dose_OAR))
        return self.point_dose_max_OAR

    def get_irradiation_time(self, dose_max_OAR, point=None, dep_dose=None):
        self.dose_max_OAR = dose_max_OAR
        if point is not None:
            self.point_dose_max_OAR = point
        elif self.point_dose_max_OAR is None:
            self.point_dose_max_OAR = self.get_high_dose_point_OAR()
        if dep_dose is not None:
            self.dep_dose = dep_dose
        elif self.dep_dose is None:
            self.dep_dose = self.get_dep_dose()
        self.irradiation_time = (dose_max_OAR / self.dep_dose[self.point_dose_max_OAR])[0]
        return self.irradiation_time

    def get_isoeffective_dose(self, b_conc, n, RB_param):
        """
        b_conc is the mean boron concentration in the tumor
        n number of treatment sessions
        RB_param is a string which recals the parameters to be used to copute the IsoE dose
        """
        if RB_param not in list(isoE_params.keys()):
            print("Error: radiobiological parameters are not in the DB")
            print("       add the parameters in params.py file, or use one of these:")
            print(list(isoE_params.keys()))
            return 1
        
        if self.dose_isoE is None:
            self.dose_isoE = isoE(self.dose["B10"].get_fdata(),
                                  self.dose["N14"].get_fdata(),
                                  self.dose["n"].get_fdata(),
                                  self.dose["g"].get_fdata(),
                                  b_conc,
                                  self.irradiation_time*n,
                                  **isoE_params[RB_param])

        return self.dose_isoE

    def get_TCP(self, RB_param, PTV=True, GTV=True):
        if RB_param not in list(tcp_params.keys()):
            print("Error: radiobiological parameters are not in the DB")
            print("       add the parameters in params.py file, or use one of these:")
            print(list(tcp_params.keys()))
            return 1
        if self.dose_isoE is None:
            print("Error: no isoeffective dose was computed")
            return 1
        tcp_dict = {}
        if PTV:
            for k,v in self.PTV.items():
                tcp_dict[k] = TCP(self.dose_isoE[v.get_fdata()==1],
                                self.VoxelVol,
                                **tcp_params[RB_param])
        if GTV:
            for k,v in self.GTV.items():
                tcp_dict[k] = TCP(self.dose_isoE[v.get_fdata()==1],
                                self.VoxelVol,
                                **tcp_params[RB_param])

        plot_dose(self.dose_isoE,
                  self.img.get_fdata(),
                  self.PTV)
        return tcp_dict

def bbox_3D(img):
    """
    Get the BB coordinates from the BB mask generated in matlab
    """
    x = np.any(img!= np.min(img), axis=(1, 2))
    y = np.any(img!= np.min(img), axis=(0, 2))
    z = np.any(img!= np.min(img), axis=(0, 1))

    xmin, xmax = np.where(x)[0][[0, -1]]
    ymin, ymax = np.where(y)[0][[0, -1]]
    zmin, zmax = np.where(z)[0][[0, -1]]

    return np.array([[xmin, xmax], 
                     [ymin, ymax], 
                     [zmin, zmax]])
        
def plot_dose(dose,img,mask_dict):

    x_dim, y_dim, z_dim = dose.shape

    average = list()
    masks = {}
    for k,v in mask_dict.items():
        masks[k] = v.get_fdata()
        bb = bbox_3D(masks[k])
        average.append(np.average(bb,axis=-1))

    xm, ym, zm = np.average(np.array(average),axis=0).astype(np.int)

    yz_corr = z_dim / y_dim
    xz_corr = z_dim / x_dim
    xy_corr = y_dim / x_dim

    vmin = dose.min()
    vmax = dose.max()
    vmean= dose.mean()
    vstd = dose.std()

    levels = np.linspace(30, 90, num=6)

    fig, ax = plt.subplots(1,3,figsize=(16,9))
    fig.suptitle("Dose distribution")

    ax[0].set_title("x pos {}".format(xm))
    ax[0].imshow(img[xm], aspect=yz_corr,cmap="gray")
    CS = ax[0].contour(dose[xm]/vmax*100,levels,cmap="Wistia")
    for k,v in masks.items(): 
        ax[0].imshow(np.ma.masked_where(v[xm]<1,v[xm]),aspect=yz_corr,alpha=0.5, label=k)
    ax[0].clabel(CS, inline=True, fontsize=10)

    ax[1].set_title("y pos {}".format(ym))
    ax[1].imshow(img[:,ym], aspect=xz_corr,cmap="gray")
    CS = ax[1].contour(dose[:,ym]/vmax*100,levels,cmap="Wistia")
    for k,v in masks.items(): 
        ax[1].imshow(np.ma.masked_where(v[:,ym]<1,v[:,ym]), aspect=xz_corr,alpha=0.5, label=k)
    ax[1].clabel(CS, inline=True, fontsize=10)

    ax[2].set_title("z pos {}".format(zm))
    ax[2].imshow(img[...,zm], aspect=xy_corr,cmap="gray")
    CS = ax[2].contour(dose[...,zm]/vmax*100,levels,cmap="Wistia")
    for k,v in masks.items(): 
        ax[2].imshow(np.ma.masked_where(v[...,zm]<1,v[...,zm]), aspect=xy_corr,alpha=0.5, label=k)
    ax[2].clabel(CS, inline=True, fontsize=10)

    for a in ax:
        a.axis("off")

    plt.show()
    plt.close()

