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