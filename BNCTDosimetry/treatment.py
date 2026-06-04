# Copyright 2022 Istituto Nazionale di Fisica Nucleare
#
# SPDX-License-Identifier: EUPL-1.2

import nibabel as nib
from skimage.transform import resize
from BNCTDosimetry.dose.Model_db.models import (
    BED,
    Disoe_ht_single,
    Dw,
    TCP,
    isoE,
    sum_doses,
)
from BNCTDosimetry.dose.Model_db.params import isoE as isoE_params
from BNCTDosimetry.dose.Model_db.params import tcp as tcp_params
from BNCTDosimetry.dose.Model_db.params import weighted as weighted_params
from BNCTDosimetry.dose.io.utils import get_dvh
import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from BNCTDosimetry.data_model import PlanConfig, ROIType

dose_components = ["B10", "N14", "n", "g"]

weighted_param_keys = ("rbe_boro", "rbe_thn", "rbe_fastn", "rbe_g")

def resolve_weighted_params(weighting):
    if isinstance(weighting, str):
        if weighting not in weighted_params:
            raise ValueError(
                "Unknown weighted-dose parameter set '{}'. Available sets: {}".format(
                    weighting,
                    list(weighted_params.keys())
                )
            )
        weighting = weighted_params[weighting]

    if isinstance(weighting, dict):
        missing = [k for k in weighted_param_keys if k not in weighting]
        if missing:
            raise ValueError(
                "Weighted-dose parameter dict is missing keys: {}".format(missing)
            )
        return tuple(weighting[k] for k in weighted_param_keys)

    try:
        weighting = tuple(weighting)
    except TypeError as exc:
        raise TypeError(
            "Weighted-dose parameters must be a preset name, a dict, or a 4-value sequence."
        ) from exc

    if len(weighting) != 4:
        raise ValueError(
            "Weighted-dose parameter sequences must contain 4 values: "
            "[rbe_boro, rbe_thn, rbe_fastn, rbe_g]."
        )

    return weighting

def get_nifty_from_list(nib_path_list):
    names = { os.path.basename(n).split(".nii")[0]:n for n in nib_path_list}
    return { k:nib.load(v) for k,v in names.items()}

def get_nifty_from_dict(nib_path_dict):
    return { k:nib.load(v) for k,v in nib_path_dict.items()}

def get_mask_dict(input_dict):
    nib_dict = {os.path.basename(v).split(".nii")[0] : nib.load(v) for k,v in input_dict["path"].items()}
    return nib_dict

def get_boron_dict(input_dict):
    boron_dict = { os.path.basename(v).split(".nii")[0] : input_dict["boron"][k] for k,v in input_dict["path"].items()}
    return boron_dict

def get_OAR_masknboron_dict(input_dict):
    limit_dose_dict = { os.path.basename(v).split(".nii")[0] : {'max':input_dict["max_dose"][k],"mean":input_dict["mean_dose"][k]} for k,v in input_dict["path"].items()}
    return get_mask_dict(input_dict), get_boron_dict(input_dict), limit_dose_dict

def get_BNCTdose_dict(input_dict):
    dose = { k:nib.load(v) for k,v in input_dict.items()}
    return dose

def get_Hadrondose_dict(input_dict,img,verbose=False):
    dose = { k:nib.load(v) for k,v in input_dict["path"].items() }
    fractions = { k:v for k,v in input_dict["fractions"].items() }
    for k,v in dose.items():
        if v.shape != img.shape:
            print("dose ",k," needs to be resampled")
            if verbose:
                print("old shape: ",dose[k].shape)
                print("dose min: ",dose[k].get_fdata().min())
                print("dose mean: ",dose[k].get_fdata().mean())
                print("dose max: ",dose[k].get_fdata().max())
                plt.hist(dose[k].get_fdata().ravel())
                plt.show()
                plt.close()
            dose[k] = nib.Nifti1Image(
                resize(v.get_fdata(),
                    img.shape,
                    mode='constant',
                    cval=0,
                    anti_aliasing=True,
                    preserve_range=True,
                    order=3), 
                img.affine, 
                img.header
                )
            if verbose:
                print("new shape: ",dose[k].shape)
                print("dose min: ",dose[k].get_fdata().min())
                print("dose mean: ",dose[k].get_fdata().mean())
                print("dose max: ",dose[k].get_fdata().max())
                plt.hist(dose[k].get_fdata().ravel())
                plt.show()
                plt.close()
    return dose,fractions

class Plan:
    def __init__(self, config: PlanConfig):
        self.config = config
        # CT
        self.img = nib.load(config.ct_path)
        self.VoxelVol = (
            self.img.header["pixdim"][1]
            * self.img.header["pixdim"][2]
            * self.img.header["pixdim"][3]
            * 1e-3
        )

        # Build mask dicts by ROI type (nibabel images)
        self.GTV = self._build_mask_dict("GTV")
        self.CTV = self._build_mask_dict("CTV")
        self.PTV = self._build_mask_dict("PTV")
        self.HOM = self._build_mask_dict("HOM")
        self.OAR = self._build_mask_dict("OAR")  # useful also for BNCT

    def _build_mask_dict(self, roi_type: ROIType):
        d = {}
        for name, s in self.config.structures_by_type(roi_type).items():
            d[name] = nib.load(s.mask_path)
        return d
    
    @classmethod
    def from_excel(cls, excel_path: str, plan_id: str = "EXCEL_PLAN"):
        cfg = PlanConfig.from_excel(plan_id=plan_id, excel_path=excel_path)
        return cls(cfg)

class Combination(Plan):
    def __init__(self, bnct_cfg: PlanConfig, hadron_cfg: PlanConfig, c12_treatment: str, alphabeta: float):
        super().__init__(bnct_cfg)   # share CT and structures from BNCT config
        self.BNCT_plan = BNCT(bnct_cfg)
        self.C12_plan  = Hadron(hadron_cfg, alphabeta=alphabeta)
        self.c12_treatment = c12_treatment
        self.BNCT_plan.set_irradiation_time()
        self.dose = BED(
            self.BNCT_plan.get_isoeffective_dose(n=1) + self.C12_plan.dose_BED[c12_treatment],
            2,
            alphabeta
        )

    def get_t_dose_dict(self, verbose=False):
        dose_dict = {}
        for k,v in self.PTV.items():
            dose_dict[k] = self.dose[v.get_fdata() == 1]
            if verbose:
                print("IsoE max in {:<20} is {:1.4f} GyIsoe".format(k,dose_dict[k].max()))
        for k,v in self.GTV.items():
            dose_dict[k] = self.dose[v.get_fdata() == 1]
            if verbose:
                print("IsoE max in {:<20} is {:1.4f} GyIsoe".format(k,dose_dict[k].max()))
        return dose_dict

    def get_TCP(self, RB_param = None, PTV=True, GTV=True, plot=False):
        if RB_param is None:
            print("Warning: for TCP calculation the default parameters are HN_Rwigema_Gonzalez")
            RB_param = "HN_Rwigema_Gonzalez"
        if RB_param not in list(tcp_params.keys()):
            print("Error: radiobiological parameters are not in the DB")
            print("       add the parameters in params.py file, or use one of these:")
            print(list(tcp_params.keys()))
            return 1
        tcp_dict = {}
        if PTV:
            for k,v in self.PTV.items():
                tcp_dict[k] = TCP(self.dose[v.get_fdata()==1],
                                self.VoxelVol,
                                **tcp_params[RB_param])
        if GTV:
            for k,v in self.GTV.items():
                tcp_dict[k] = TCP(self.dose[v.get_fdata()==1],
                                self.VoxelVol,
                                **tcp_params[RB_param])
        if plot:
            plot_dose(self.dose,
                    self.img.get_fdata(),
                    self.PTV)
        return tcp_dict

    def get_HT_dict(self):
        BNCT_HT_dict = self.BNCT_plan.get_isoeffective_HT_dict()
        C12_dict = self.C12_plan.get_BED_dose_dict()

        HT_dict = {}

        for k,v in BNCT_HT_dict.items():
            HT_dict[k] = np.maximum(
                v,
                C12_dict[self.c12_treatment][k])

        return HT_dict

    def get_HT_dvh(self):
        dvh_dict = {}
        for k,v in self.HOM.items():
            print("computing dvh in mask ",k)
            dvh_dict[k] = get_dvh(
                    self.dose[v.get_fdata()==1], 
                    vol=self.VoxelVol, 
                    print_vol = False)
        return dvh_dict


class Hadron(Plan):
    def __init__(self, config: PlanConfig, alphabeta: float = 2.0):
        super().__init__(config)
        if config.hadron is None:
            raise ValueError("PlanConfig.hadron must be provided for hadron treatment.")

        img = self.img
        # Re-use your existing helper to handle resampling
        dose_dict, frac_dict = get_Hadrondose_dict(
            {"path": config.hadron.doses, "fractions": config.hadron.fractions},
            img
        )
        self.dose = dose_dict
        self.fractions = frac_dict
        self.dose_BED = {
            name: BED(dose.get_fdata(), self.fractions[name], alphabeta)
            for name, dose in self.dose.items()
        }
        self.main_course = config.hadron.main_course

    @classmethod
    def from_excel(cls, excel_path: str, plan_id: str = "EXCEL_HADRON", alphabeta: float = 2.0):
        cfg = PlanConfig.from_excel(plan_id=plan_id, excel_path=excel_path)
        return cls(cfg, alphabeta=alphabeta)

    def get_BED_dose_dict(self,verbose=False):
        dose_dict = {}
        for k1,v1 in self.dose_BED.items():
            dose_dict[k1] = {}
            for k2,v2 in self.HOM.items():
                mask = v2.get_fdata()
                dose_dict[k1][k2] = v1[mask == 1]
                if verbose:
                    print(k1,": IsoE max in {:<20} is {:1.4f} GyIsoe".format(k2,dose_dict[k1][k2].max()))
            for k2,v2 in self.PTV.items():
                mask = v2.get_fdata()
                dose_dict[k1][k2] = v1[mask == 1]
                if verbose:
                    print(k1,": IsoE max in {:<20} is {:1.4f} GyIsoe".format(k2,dose_dict[k1][k2].max()))
            for k2,v2 in self.GTV.items():
                mask = v2.get_fdata()
                dose_dict[k1][k2] = v1[mask == 1]
                if verbose:
                    print(k1,": IsoE max in {:<20} is {:1.4f} GyIsoe".format(k2,dose_dict[k1][k2].max()))
        return dose_dict

    def get_TCP(self, RB_param = None, PTV=True, GTV=True, plot=False):
        if RB_param is None:
            print("Warning: for TCP calculation the default parameters are HN_Rwigema_Gonzalez")
            RB_param = "HN_Rwigema_Gonzalez"
        if RB_param not in list(tcp_params.keys()):
            print("Error: radiobiological parameters are not in the DB")
            print("       add the parameters in params.py file, or use one of these:")
            print(list(tcp_params.keys()))
            return 1
        if self.main_course not in list(self.dose_BED.keys()):
            print("Error: missing full treatment dose")
            print("       please check the xcel file ")
            return 1
        tcp_dict = {}
        main_t = self.main_course
        if PTV:
            for k,v in self.PTV.items():
                tcp_dict[k] = TCP(self.dose_BED[main_t][v.get_fdata()==1],
                                self.VoxelVol,
                                **tcp_params[RB_param])
        if GTV:
            for k,v in self.GTV.items():
                tcp_dict[k] = TCP(self.dose_BED[main_t][v.get_fdata()==1],
                                self.VoxelVol,
                                **tcp_params[RB_param])
        if plot:
            plot_dose(self.dose_BED[main_t],
                    self.img.get_fdata(),
                    self.PTV)
        return tcp_dict
    
    def get_HT_dvh(self):
        dvh_dict = {}
        for k1,v1 in self.dose_BED.items():
            dvh_dict[k1] = {}
            for k2,v2 in self.HOM.items():
                print("computing dvh ",k1," in mask ",k2)
                dvh_dict[k1][k2] = get_dvh(
                        v1[v2.get_fdata()==1], 
                        vol=self.VoxelVol, 
                        print_vol = False)
        return dvh_dict

class BNCT(Plan):
    def __init__(self, config: PlanConfig):
        super().__init__(config)

        # BNCT dose components
        if config.bnct is None:
            raise ValueError("PlanConfig.bnct must be provided for BNCT treatments.")
        self.dose = {
            name: nib.load(path)
            for name, path in config.bnct.components.items()
        }
        # You expect keys: "B10","N14","n","g"
        # but the data model allows extension if needed.

        # Boron for each ROI type
        self.GTV_boron = {
            name: s.boron_conc for name, s in config.gtvs.items()
        }
        self.CTV_boron = {
            name: s.boron_conc for name, s in config.ctvs.items()
        }
        self.PTV_boron = {
            name: s.boron_conc for name, s in config.ptvs.items()
        }
        self.HOM_boron = {
            name: s.boron_conc for name, s in config.homs.items()
        }
        self.OAR_boron = {
            name: s.boron_conc for name, s in config.oars.items()
        }

        # OAR dose limits: build exactly what your methods expect:
        self.limit_dose_OAR = {}
        for name, s in config.oars.items():
            max_d = None
            mean_d = None
            for c in s.constraints:
                if c.kind == "Dmax":
                    max_d = c.value
                elif c.kind == "Dmean":
                    mean_d = c.value
            self.limit_dose_OAR[name] = {"max": max_d, "mean": mean_d}

        # Then your existing attributes
        self.point_dose_max_OAR = None
        self.point_dose_limit_OAR = None
        self.point_dose_rate_OAR = None
        self.dose_rate_mean_OAR = None
        self.irradiation_time = None
        self.dose_isoE = None

    @classmethod
    def from_excel(cls, excel_path: str, plan_id: str = "EXCEL_BNCT"):
        cfg = PlanConfig.from_excel(plan_id=plan_id, excel_path=excel_path)
        return cls(cfg)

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
        for k,v in self.OAR.items():
            print("OAR[\"{}\"].shape : ({}, {}, {})".format(k,*v.shape))

    def get_dep_dose(self,boron_conc):
        dep_dose = sum_doses(self.dose["B10"].get_fdata(),
                             self.dose["N14"].get_fdata(),
                             self.dose["n"].get_fdata(),
                             self.dose["g"].get_fdata(),
                             boron_conc)
        return dep_dose

    def get_eq_dose(self,boron_conc,RBE_BNng):
        RBE_BNng = resolve_weighted_params(RBE_BNng)
        eq_dose = Dw(self.dose["B10"].get_fdata(),
                      self.dose["N14"].get_fdata(),
                      self.dose["n"].get_fdata(),
                      self.dose["g"].get_fdata(), 
                      boron_conc, 
                      1, 
                      rbe_boro = RBE_BNng[0], 
                      rbe_thn = RBE_BNng[1], 
                      rbe_fastn = RBE_BNng[2], 
                      rbe_g = RBE_BNng[3])
        return eq_dose

    def get_dose_rate_OAR_dep(self):
        self.point_dose_max_OAR = {}
        self.point_dose_rate_OAR = {}
        for k,v in self.OAR.items():
            dep_dose = self.get_dep_dose(self.OAR_boron[k])
            dump = dep_dose.copy()
            dump[v.get_fdata()==0] = 0
            self.point_dose_max_OAR[k] = np.where((dump == np.amax(dump)))
            self.point_dose_rate_OAR[k] = dep_dose[self.point_dose_max_OAR[k]][0]
        return self.point_dose_rate_OAR

    def set_irradiation_time_dep(self):
        self.irradiation_time = {}
        if self.point_dose_rate_OAR is None:
            self.get_dose_rate_OAR_dep()
        for k,v in self.point_dose_rate_OAR.items():
            self.irradiation_time[k] = self.dose_max_OAR[k] / v

    def get_dose_rate_OAR_eq(self,RBE_BNng):
        # GTV mask
        gtv = np.zeros((1))
        for k,v in self.GTV.items():
            gtv = v.get_fdata()
        # dictionary containing the OAR point where the dose i max
        self.point_dose_max_OAR = {}
        # dictionary containing the OAR dose rate in the maximum point 
        self.point_dose_rate_OAR = {}
        # dictionary containing the OAR mean dose rate
        self.dose_rate_mean_OAR = {}
        for k,v in self.OAR.items():
            dep_dose = self.get_eq_dose(self.OAR_boron[k],RBE_BNng)
            dump = dep_dose.copy()
            dump[v.get_fdata()==0] = 0
            dump[gtv==1] = 0
            self.point_dose_max_OAR[k] = np.where((dump == np.amax(dump)))
            self.point_dose_rate_OAR[k] = dep_dose[self.point_dose_max_OAR[k]][0]
            dump = dep_dose.copy()
            where = ((v.get_fdata()>=1) & (gtv==0))
            dump = dump[where]
            self.dose_rate_mean_OAR[k] = np.percentile(dump,50)
        return self.point_dose_rate_OAR

    def set_irradiation_time_eq_max(self,RBE_BNng):
        if self.point_dose_rate_OAR is None:
            self.get_dose_rate_OAR_eq(RBE_BNng)
        for k,v in self.point_dose_rate_OAR.items():
            dump = self.limit_dose_OAR[k]['max'] / v
            print(k,'max ','{:1.4f}'.format(dump),'min, rate','{:1.4f}'.format(v),'Gy/min, limit',self.limit_dose_OAR[k]['max'],'Gy')
            if self.irradiation_time is None:
                self.irradiation_time = dump
            elif self.irradiation_time > dump:
                self.irradiation_time = dump

    def set_irradiation_time_eq_mean(self,RBE_BNng):
        if self.point_dose_rate_OAR is None:
            self.get_dose_rate_OAR_eq(RBE_BNng)
        for k,v in self.dose_rate_mean_OAR.items():
            dump = self.limit_dose_OAR[k]['mean'] / v
            print(k,'mean','{:1.4f}'.format(dump),'min, rate','{:1.4f}'.format(v),'Gy/min, limit',self.limit_dose_OAR[k]['mean'],'Gy')
            if self.irradiation_time is None:
                self.irradiation_time = dump
            elif self.irradiation_time > dump:
                self.irradiation_time = dump

    def set_irradiation_time_eq(self,RBE_BNng):
        self.set_irradiation_time_eq_mean(RBE_BNng)
        self.set_irradiation_time_eq_max(RBE_BNng)

    def get_dose_eq_GTV(self,k_GTV,RBE_BNng):
        if self.irradiation_time is None:
            print("Error: set irradiation time first")
            return 0
        RBE_BNng = resolve_weighted_params(RBE_BNng)
        dose10B =  self.dose["B10"].get_fdata()[self.GTV[k_GTV].get_fdata()==1]
        dose14N =  self.dose["N14"].get_fdata()[self.GTV[k_GTV].get_fdata()==1]
        dosen   =  self.dose["n"].get_fdata()[self.GTV[k_GTV].get_fdata()==1]
        doseg   =  self.dose["g"].get_fdata()[self.GTV[k_GTV].get_fdata()==1]
        print(dose10B)
        print(dose14N)
        print(dosen)
        print(doseg)
        return Dw(  dose10B,
                    dose14N,
                    dosen,
                    doseg, 
                    self.GTV_boron[k_GTV], 
                    self.irradiation_time, 
                    rbe_boro = RBE_BNng[0], 
                    rbe_thn = RBE_BNng[1], 
                    rbe_fastn = RBE_BNng[2], 
                    rbe_g = RBE_BNng[3])
        
    
    def get_irradiation_time(self,RB_params="lip_mucosa"):
        if self.irradiation_time is None:
            print("Error: set irradiation time first")
            return 0
        irr_time = 1e9
        oar_name = ""
        oar_point = None
        for k,v in self.irradiation_time.items():
            if v < irr_time:
                oar_name = k
                irr_time = v
                oar_point = self.point_dose_max_OAR[k]
        dose_isoe = isoE(self.dose["B10"].get_fdata()[oar_point],
                         self.dose["N14"].get_fdata()[oar_point],
                         self.dose["n"].get_fdata()[oar_point],
                         self.dose["g"].get_fdata()[oar_point],
                         self.OAR_boron[oar_name],
                         irr_time,
                         **isoE_params[RB_params])
        return irr_time, oar_name, oar_point, dose_isoe[0]

    def set_isoeffective_dose(self, b_conc, n, RB_param, irr_time=0, verbose=False):
        """
        b_conc is the mean boron concentration in the tumor
        n number of treatment sessions
        RB_param is a string which recals the parameters to be used to copute the IsoE dose
        """
        if irr_time == 0:
            if verbose:
                print("WARNING: time has to be calculated")
            irr_time, _, _, _ =self.get_irradiation_time()
        if RB_param not in list(isoE_params.keys()):
            print("Error: radiobiological parameters are not in the DB")
            print("       add the parameters in params.py file, or use one of these:")
            print(list(isoE_params.keys()))
            return 1
        
        # this if statements prevents redefining dose_isoE 
        # if self.dose_isoE is None:
        if verbose:
            print("Calculating IsoE Dose: with {} ppm of 10B, for {:1.4f} minutes, with {} parameters.".format(b_conc, irr_time*n, RB_param))
        self.dose_isoE = isoE(self.dose["B10"].get_fdata(),
                                self.dose["N14"].get_fdata(),
                                self.dose["n"].get_fdata(),
                                self.dose["g"].get_fdata(),
                                b_conc,
                                irr_time*n,
                                **isoE_params[RB_param])

    def get_isoeffective_dose(self, b_conc=None, n=None, RB_param=None, irr_time=0,verbose=False):
        if b_conc is  None:
            b_conc=52.5
            if verbose:
                print("Warning: Isoeffective boron concentration was automatically set to 52.5")
        if n is None:
            n=2
            if verbose:
                print("Warning: treatment sessiones are set to 2 for isoefective dose calculations")
        if RB_param is None:
            RB_param = "invivo_HN"
            if verbose:
                print("Warning: invivo_HN radiobiological parameters are set for isoeffective dose calculations.")
        self.set_isoeffective_dose(b_conc,n,RB_param, irr_time, verbose=verbose)
        return self.dose_isoE

    def get_isoeffective_dose_dict_for(self,gtv_name, verbose=False):
        dose_dict = {}
        if self.dose_isoE is None:
            if verbose:
                print("WARNING: No dose defined")
            self.get_isoeffective_dose()
        k = gtv_name
        v = self.GTV[k]
        mask = v.get_fdata()
        dose_dict[k] = self.dose_isoE[mask == 1]
        if verbose:
            print("{:<20} GyIsoE: {:1.4f}, {:1.4f}, {:1.4f}\n\n".format(k,np.percentile(dose_dict[k],2), dose_dict[k].mean(), np.percentile(dose_dict[k],98)))
        return dose_dict

    def get_isoeffective_dose_dict(self,verbose=False):
        dose_dict = {}
        if self.dose_isoE is None:
            if verbose:
                print("WARNING: No dose defined")
            self.get_isoeffective_dose()
        for k,v in self.PTV.items():
            mask = v.get_fdata()
            dose_dict[k] = self.dose_isoE[mask == 1]
            if verbose:
                print("IsoE in {:<20} is {:1.4f}, {:1.4f}, {:1.4f}".format(k,np.percentile(dose_dict[k],2), dose_dict[k].mean(), np.percentile(dose_dict[k],98)))
        for k,v in self.GTV.items():
            mask = v.get_fdata()
            dose_dict[k] = self.dose_isoE[mask == 1]
            if verbose:
                print("{:<20} GyIsoE: {:1.4f}, {:1.4f}, {:1.4f}\n\n".format(k,np.percentile(dose_dict[k],2), dose_dict[k].mean(), np.percentile(dose_dict[k],98)))
        return dose_dict
    
    def get_isoeffective_HT_dict(self,verbose=False,n=1,irr_time=0):
        ht_isoe_dict = {}
        if irr_time == 0:
            print("Irradiation time set at: {:1.4f}".format(self.irradiation_time))
            irr_time = self.irradiation_time
        for k,v in self.HOM.items():
            mask = v.get_fdata()
            ht_isoe_dict[k]=Disoe_ht_single(
                self.dose["B10"].get_fdata()[mask==1]*self.HOM_boron[k]*irr_time*n,
                self.dose["N14"].get_fdata()[mask==1]*irr_time*n,
                self.dose["n"].get_fdata()[mask==1]*irr_time*n,
                self.dose["g"].get_fdata()[mask==1]*irr_time*n
            )
            if verbose:
                print("Computing isoeffective HT dose for: {:>25}\nmax DisoE : {:>10.4f}".format(k,ht_isoe_dict[k].max()))
        return ht_isoe_dict
    
    def get_eq_HT_dict(self,RBE_BNng,verbose=False,n=1,irr_time=0):
        ht_eq_dict = {}
        if irr_time == 0:
            print("Irradiation time set at: {:1.4f}".format(self.irradiation_time))
            irr_time = self.irradiation_time
        for k,v in self.HOM.items():
            b_conc = self.HOM_boron[k]
            dep_dose = self.get_eq_dose(b_conc,RBE_BNng)
            mask = v.get_fdata().astype(np.int8)
            print(k)
            print("mask",mask.shape)
            print("min",mask.min(),"\nmax",mask.max())
            print("DepDose",dep_dose.shape)
            print("min",dep_dose.min(),"\nmax",dep_dose.max())
            print("")
            ht_eq_dict[k] = irr_time*dep_dose[mask==1]
            if verbose:
                print("Computing isoeffective HT dose for: {:>25}\nmin DisoE : {:>10.4f}".format(k,np.percentile(ht_eq_dict[k],2)))
                print("Computing isoeffective HT dose for: {:>25}\nmean DisoE : {:>10.4f}".format(k,np.percentile(ht_eq_dict[k],50)))
                print("Computing isoeffective HT dose for: {:>25}\nmax DisoE : {:>10.4f}".format(k,np.percentile(ht_eq_dict[k],98)))
        return ht_eq_dict

    def get_TCP(self, RB_param = None, PTV=True, GTV=True, plot=False):
        if RB_param is None:
            print("Warning: for TCP calculation the default parameters are HN_Rwigema_Gonzalez")
            RB_param = "HN_Rwigema_Gonzalez"
        if RB_param not in list(tcp_params.keys()):
            print("Error: radiobiological parameters are not in the DB")
            print("       add the parameters in params.py file, or use one of these:")
            print(list(tcp_params.keys()))
            return 1
        if self.dose_isoE is None:
            print("Error: no isoeffective dose was computed")
            self.get_isoeffective_dose()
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
        if plot:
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
