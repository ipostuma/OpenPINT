# Copyright 2022 Istituto Nazionale di Fisica Nucleare
#
# SPDX-License-Identifier: EUPL-1.2

isoE = {
    "invivo_HN" : { #Modelo in vivo paper PMB 2017-Reanalysis 2020
        "alpha_r" : 0.02957, "beta_r" : 0.02957 / 10,
        "alphaboro" : 0.331, "beta_boro" : 0.0000124,
        "alphanth" : 0.342, "beta_nth" : 0.0000122,
        "tof" : 34.6320, "tos" : 1.2121e+03, 
        "pf_g" : 0.53, "ps_g" : 0.47, "pf_bnct" : 0.2,"ps_bnct" : 0.8, "time" : 30 },
    "invitro_GBM_simeone" : { #Modelo in vitro tesi di Erica Simeone
        "alpha_r" : 0.28909, "beta_r" : 0.007924,
        "alphaboro" : 2.91145, "beta_boro" : 0,
        "alphanth" : 0.32607, "beta_nth" : 0.76548,
        "tof" : 92.42, "tos" : 1238, 
        "pf_g" : 0.77, "ps_g" : 0.23, "pf_bnct" : 0.2,"ps_bnct" : 0.8, "time" : 30 },
    "invitro_GBM" : { # GBM - Barbara      
         "alpha_r" : 0.1731, "beta_r" : 0.0203,         
         "alphaboro" : 3.5835, "beta_boro" : 6.378e-33,
         "alphanth" : 0.6148, "beta_nth" : 0.4746,
         "tof" : 91.42, "tos" : 1238, 
         "pf_g" : 0.77, "ps_g" : 0.23, "pf_bnct" : 0.2, "ps_bnct" : 0.8},
    "invitro_GBS" : { # GBS - Coderre-Sarita 
         "alpha_r" : 0.2008, "beta_r" : 0.0078,         
         "alphaboro" : 0.9091, "beta_boro" : 0.0019,
         "alphanth" : 0.4972, "beta_nth" : 0.088,
         "tof" : 60 , "tos" : 60, 
         "pf_g" : 0.5, "ps_g" : 0.5, "pf_bnct" : 0.5,"ps_bnct" : 0.5 },
    "lip_mucosa" : {
        "alpha_r" : 0.02957, "beta_r" : 0.02957 / 10,
        "alphaboro" : 0.331, "beta_boro" : 0.0000124,
        "alphanth" : 0.342, "beta_nth" : 0.0000122,
        "tof" : 27 / 0.693, "tos" : 150 / 0.693, 
        "pf_g" : 0.53, "ps_g" : 0.47, "pf_bnct" : 0.2,"ps_bnct" : 0.8, "time" : 30 },
    "invitro_PV_e" : {
        "alpha_r" : 0.54, "beta_r" : 0.005,
        "alphaboro" : 2.49, "beta_boro" : 0,  
        "alphanth" : 2.38, "beta_nth" : 0,  
        "tof" : 34.6320, "tos" : 1.2121e+03, 
        "pf_g" : 0.53, "ps_g" : 0.47, "pf_bnct" : 0.2, "ps_bnct":0.8, "time":30}, 
    "invitro_PV_k": {
        "alpha_r" : 0.54, "beta_r" : 0.005, # alpha_r ,beta_r
        "alphaboro" : 2.2, "beta_boro" : 0, # alphaboro, beta_boro
        "alphanth" : 1.6, "beta_nth" : 0, # alphanth, beta_nth
        "tof" : 34.6320, "tos" : 1.2121e+03, # tof, tos
        "pf_g" :0.53, "ps_g" : 0.47, "pf_bnct" : 0.2,"ps_bnct":0.8,"time":30},
    "Dstar_isoe_brain": {       # https://doi.org/10.1016/j.apradiso.2019.109018
        "Wf" : 17.3,      # fast weighting factor for normal brain (from Table 2 paper)
        "Wt" : 17.3,      # thermal weighting factor for normal brain (from Table 2 paper)
        "Wb" : 10.45,     # boron weighting factor for normal brain (from Table 2 paper)
        "ab" : 3          # for normal brain   (paper, RICONTROLLARE)
    }
}

weighted = {
    "coderre_tumor": {
        "rbe_boro": 3.8,     # BPA, 9L gliosarcoma tumor control (Coderre 1993)
        "rbe_thn": 3.2,      # 14N(n,p) component
        "rbe_fastn": 3.2,    # inferred: current code separates fast n from N14, source reports a single neutron RBE
        "rbe_g": 1.0         # reference photons
    },
    "coderre_healthy_tissue": {
        "rbe_boro": 1.3,     # BPA, human brain/CNS tolerance (Coderre 2004)
        "rbe_thn": 3.2,      # 14N(n,p) component used in the same clinical convention
        "rbe_fastn": 3.2,    # inferred for the separated fast-neutron dose term used in this codebase
        "rbe_g": 1.0
    },
    # Tissue weighting presets compiled in Postuma et al., Biology 2021, 10(3), 174, Table 3
    # https://doi.org/10.3390/biology10030174
    # The tissue-to-paper mapping below is inferred from the table-level references:
    # - brain, skin, kidney, bladder, tumor: Coderre et al., Technol. Cancer Res. Treat. 2003
    #   https://doi.org/10.1177/153303460300200502
    # - liver: Suzuki et al., Cancer Sci. 2000
    #   https://doi.org/10.1111/j.1349-7006.2000.tb00885.x
    # - lung: Kiger et al., Radiat. Res. 2008
    #   https://doi.org/10.1667/RR1266.1
    # Table 3 reports one neutron weighting factor (RBE_n) per tissue. In this
    # codebase N14 and fast-neutron terms are stored separately, so the same
    # RBE_n value is applied to both "rbe_thn" and "rbe_fastn".
    # Coderre et al. 2003 review values
    "biology2021_brain": {
        "rbe_boro": 1.3,
        "rbe_thn": 3.2,
        "rbe_fastn": 3.2,
        "rbe_g": 1.0,
        "boron_conc": 15.0
    },
    "biology2021_skin": {
        "rbe_boro": 2.5,
        "rbe_thn": 2.5,
        "rbe_fastn": 2.5,
        "rbe_g": 1.0,
        "boron_conc": 22.5
    },
    # Suzuki et al. 2000 liver values
    "biology2021_liver": {
        "rbe_boro": 4.2,
        "rbe_thn": 3.2,
        "rbe_fastn": 3.2,
        "rbe_g": 1.0,
        "boron_conc": 15.0
    },
    # Kiger et al. 2008 lung values
    "biology2021_lung": {
        "rbe_boro": 1.3,
        "rbe_thn": 3.2,
        "rbe_fastn": 3.2,
        "rbe_g": 1.0,
        "boron_conc": 15.0
    },
    # Coderre et al. 2003 review values
    "biology2021_kidney": {
        "rbe_boro": 1.3,
        "rbe_thn": 3.2,
        "rbe_fastn": 3.2,
        "rbe_g": 1.0,
        "boron_conc": 75.0
    },
    "biology2021_bladder": {
        "rbe_boro": 1.3,
        "rbe_thn": 3.2,
        "rbe_fastn": 3.2,
        "rbe_g": 1.0,
        "boron_conc": 15.0
    },
    "biology2021_tumor": {
        "rbe_boro": 5.3,
        "rbe_thn": 2.2,
        "rbe_fastn": 2.2,
        "rbe_g": 1.0,
        "boron_conc": 52.5
    }
}

tcp  = {
    "Mandy_2017" : {
        "Ar" : 0.02957,
        "Br" : 0.002957,
        "c1" : 22.59,
        "c2" : 0.3345
    },
    "HN_Rwigema_Gonzalez": {
        "Ar" : 0.0218,
        "Br" : 0.00218,
        "c1" : 2.435,
        "c2" : 0.120
    }
}
