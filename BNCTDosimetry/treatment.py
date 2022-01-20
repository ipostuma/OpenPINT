import nibabel as nib
from .dose.Model_db.models import sum_doses
import os
import numpy as np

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
        self.healthy  = get_nifty_from_dict(HOM_nifty_path_list)
        # ORGAN AT RISK
        self.OAR  = get_nifty_from_dict(OAR_nifty_path_list)

    def get_high_dose_point_OAR(self):
        dep_dose = sum_doses(self.dose["B10"].get_fdata(),
                             self.dose["N14"].get_fdata(),
                             self.dose["n"].get_fdata(),
                             self.dose["g"].get_fdata(),
                             30)
        dep_dose_OAR = np.zeros(dep_dose.shape)
        dep_dose_OAR[self.OAR.get_fdata()==1]=dep_dose[self.OAR.get_fdata()==1]
        point = np.where(dep_dose_OAR == np.amax(dep_dose_OAR))
        return point
