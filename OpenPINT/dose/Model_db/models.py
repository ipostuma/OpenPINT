# Copyright 2022 Istituto Nazionale di Fisica Nucleare
#
# SPDX-License-Identifier: EUPL-1.2

import numpy as np
from math import erf

#
# B10  = 15  # Boron 10 Concentration ppm
# tir  = 60  # Irradiation Time in minutes
# TBR  = 3.5 # TumorBoronRatio
# vol  = 1 # VoxelVolume cm3
# MBR  = 2 # boronMucosaRatio
# MBD  = 0.002  # MucosaBoronDose Gy/min/ppm
# MND  = 0.0054 # MucosaNitrogenDose Gy/min
# MSD  = 0.0013 # MucosaScatteringDose Gy/min
# MGD  = 0.024  # MucosaGammaDose Gy/min
#
# B10Tumor  = B10 * TBR
# B10Mucosa = B10 * MBR
#
#
# Dose matrix composed like this
# DB in Gy/min/ppm, boron dose per ppm
# DN in Gy/min, thermal neutron dose
# Dn in Gy/min, fast neutron dose
# Dg in Gy/min, photon dose
#

def D(DB, DN, Dn, Dg, B10Tumor, tir):
    # Computed weighted dose as
    # Dw = BD * CBE * 10Bconc + DN * RBEn + Dn * RBEn + Dg * RBEg
    return (DB*B10Tumor + DN + Dn + Dg) * tir

def Dw(DB, DN, Dn, Dg, B10Tumor, tir, rbe_boro = 3.8, rbe_thn = 3.2, rbe_fastn = 3.2, rbe_g = 1):
    # Computed weighted dose as
    # Dw = BD * CBE * 10Bconc + DN * RBEn + Dn * RBEn + Dg * RBEg
    return (DB*rbe_boro*B10Tumor + DN*rbe_thn + Dn*rbe_fastn + Dg*rbe_g) * tir

# Isoeffective dose model wuth synergistic effect
# This function derives from the paper by S.J. Gonzalez and G.S. Cruz ->
# the implementation is inspired by https://github.com/lucasprovenzano/lucasprovenzano.github.io/blob/master/exptable.js
# but the line "Dosis_Tcuad = Dosis_Tcuad * tir * tir" was modified from the original implementation "Dosis_Tcuad = Math.pow(Dosis_Tcuad * tir,2);"
# where the dose is wrongly squares and already squared dose.
def isoE(DB, 
         DN, 
         Dn, 
         Dg, 
         B10Tumor,
         tir=1,
         alpha_r = 0.02957,
         beta_r = 0.002957,
         alphaboro = 0.34039,
         beta_boro = 1.16e-4 * 1.16e-4,
         alphanth = 0.3603,
         beta_nth = 7.22e-5 * 7.22e-5,
         tof = 24 / 0.693,tos = 14 * 60 / 0.693, # Schmid 2010,HeLa cells data
         pf_g = 0.53, ps_g = 0.47, pf_bnct = 0.2,ps_bnct = 0.8, # Schmid (low LET), Schmid (high LET) proportions
         time = 30 # Time: photon irradiation reference time
         ):

    
    alphabeta_r = alpha_r / beta_r

    alphanfast = alphanth
    beta_nfast = beta_nth

    xf = tof / time
    xs = tos / time

    Gf = 2 * xf * (1 - xf * (1 - np.exp(-1 / xf)))
    Gs = 2 * xs * (1 - xs * (1 - np.exp(-1 / xs)))

    # contribution of each component
    p_g = 1
    p_bnct = 0
    Gr = Gs - (p_g * pf_g + p_bnct * pf_bnct) * (Gs - Gf)

    xf = tof / tir
    xs = tos / tir

    Gf = 2 * xf * (1 - xf * (1 - np.exp(-1 / xf)))
    Gs = 2 * xs * (1 - xs * (1 - np.exp(-1 / xs)))

    G_11 = pf_bnct * Gf + ps_bnct * Gs
    G_22 = G_11
    G_33 = pf_g * Gf + ps_g * Gs

    Dt =  B10Tumor * DB + DN + Dn + Dg

    p_bnctB = np.zeros(Dt.shape)
    p_bnctN = np.zeros(Dt.shape)
    p_g     = np.zeros(Dt.shape)

    p_bnctB[Dt>0] = B10Tumor * DB[Dt>0] / Dt[Dt>0]
    p_bnctN[Dt>0] = (DN[Dt>0] + Dn[Dt>0]) / Dt[Dt>0]
    p_g[Dt>0]     = Dg[Dt>0] / Dt[Dt>0] 

    G_12 = Gs - (p_bnctB * pf_bnct + p_bnctN * pf_bnct) * (Gs - Gf)
    G_23 = Gs - (p_bnctN * pf_bnct + p_g * pf_g) * (Gs - Gf)
    G_31 = Gs - (p_g * pf_g + p_bnctB * pf_bnct) * (Gs - Gf)

    Dosis_Tlineal = alphaboro * B10Tumor * DB # 10B
    Dosis_Tlineal = Dosis_Tlineal + (alphanth * DN) # Thermal
    Dosis_Tlineal = Dosis_Tlineal + (alphanfast * Dn) # Fast
    Dosis_Tlineal = Dosis_Tlineal + (alpha_r * Dg) # gamma
    Dosis_Tlineal = Dosis_Tlineal * tir

    Dosis_Tcuad = G_11 * beta_boro * np.square(B10Tumor * DB)
    Dosis_Tcuad = Dosis_Tcuad + G_22 * beta_nth * np.square(DN)
    Dosis_Tcuad = Dosis_Tcuad + G_22 * beta_nfast * np.square(Dn)
    Dosis_Tcuad = Dosis_Tcuad + G_33 * beta_r * np.square(Dg)
    Dosis_Tcuad = Dosis_Tcuad + (2 * G_12 * np.power(beta_boro * beta_nth,0.5) * (B10Tumor * DB) * (DN))
    Dosis_Tcuad = Dosis_Tcuad + (2 * G_12 * np.power(beta_boro * beta_nfast,0.5) * (B10Tumor * DB) * (Dn))
    Dosis_Tcuad = Dosis_Tcuad + (2 * G_31 * np.power(beta_boro * beta_r,0.5) * (B10Tumor * DB) * (Dg))
    Dosis_Tcuad = Dosis_Tcuad + (2 * G_11 * np.power(beta_nth * beta_nfast,0.5) * (DN) * (Dn))
    Dosis_Tcuad = Dosis_Tcuad + (2 * G_23 * np.power(beta_nth * beta_r,0.5) * (DN) * (Dg))
    Dosis_Tcuad = Dosis_Tcuad + (2 * G_23 * np.power(beta_nfast * beta_r,0.5) * (Dn) * (Dg))
    Dosis_Tcuad = Dosis_Tcuad * tir * tir

    return 0.5 * (alphabeta_r / Gr) * (np.power(1 + (4 * Gr / alpha_r / alphabeta_r) * (Dosis_Tlineal + Dosis_Tcuad),0.5) - 1)

def TCP(isoE,
        vol,
        Ar = 0.02957,
        Br = 0.002957,
        c1 = 22.59,
        c2 = 0.3345,
        tof = 24 / 0.693,
        tos = 14 * 60 / 0.693,
        pf_g = 0.53,
        ps_g = 0.47,
        pf_bnct = 0.2,
        ps_bnct = 0.8,
        time = 30): # reference irradiation time with photons
    
    isoE = isoE.astype(np.float64).ravel()
    #print(np.percentile(isoE,2))
    #print(np.percentile(isoE,50))
    #print(np.percentile(isoE,98))

    xf = tof / time
    xs = tos / time

    Gf = 2 * xf * (1 - xf * (1 - np.exp(-1. / xf)))
    Gs = 2 * xs * (1 - xs * (1 - np.exp(-1. / xs)))

    p_g = 1
    p_bnct = 0

    Gr = Gs - (p_g * pf_g + p_bnct * pf_bnct) * (Gs - Gf)
    S = np.float_power(np.exp( (-Ar*isoE) - (Gr*Br*isoE*isoE)), 1/c2)
    tcp_isoe = np.exp(-c1*np.float_power(np.sum(S)*vol,c2))

    return tcp_isoe

def NTCP(b, 
         n, 
         g, 
         B10Mucosa, 
         tir,
         param = [ 2.468388470867692, 0.000100508105922, 3.090888558919538, 0.000091579941911],
         TD50g = 39.8,
         mg = 0.17,
         a = 0.35,ab = 10, #Strigari.
         tof = 27 / 0.693, tos = 150 / 0.693, # Datos Stuben 1997, mouse lip mucosa
         pf_g = 0.8,ps_g = 0.2,pf_bnct = 0.2,ps_bnct = 0.8, # Stuben (low LET), Schmid (high LET) proportions
         time = 30 # Time: photon irradiation reference time
         ):

    Dtot = (b * B10Mucosa + n + g) * tir
    fb = (b * B10Mucosa * tir) / Dtot
    fn = (n * tir) / Dtot
    fg = (g * tir) / Dtot
    
    xf = tof / time
    xs = tos / time
    Gf = 2 * xf * (1 - xf * (1 - np.exp(-1 / xf)))
    Gs = 2 * xs * (1 - xs * (1 - np.exp(-1 / xs)))

    # contribution of each component
    p_gr = 1
    p_bnctr = 0
    # i = gamma low let
    # j = bnct high let
    Gr = Gs - (p_gr * pf_g + p_bnctr * pf_bnct) * (Gs - Gf)
    # Gij 
    # contribution of each component
    p_bnctB = fb
    p_bnctN = fn
    p_g = fg
    # 3 = gamma low let
    # 2 = neutorn bnct high let
    # 1 = boro high let

    # Gii
    G_11 = pf_bnct * Gf + ps_bnct * Gs
    G_22 = G_11
    G_33 = pf_g * Gf + ps_g * Gs

    G_12 = Gs - (p_bnctB * pf_bnct + p_bnctN * pf_bnct) * (Gs - Gf)
    G_23 = Gs - (p_bnctN * pf_bnct + p_g * pf_g) * (Gs - Gf)
    G_31 = Gs - (p_g * pf_g + p_bnctB * pf_bnct) * (Gs - Gf)

    A = G_11 * np.power(fb,2) * np.power(param[3],4)
    A += G_22 * np.power(fn,2) * np.power(param[1],4)
    A += G_33 * np.power(fg,2) * (a / 10)
    A += 2 * G_12 * fb * fn * np.power(param[3] * param[1],2)
    A += 2 * G_23 * fn * fg * np.power(np.power(param[1],4) * (a / 10),0.5)
    A += 2 * G_31 * fg * fb * np.power(np.power((a / 10) * param[3],4),0.5)

    Dsf = 0.5 * (ab / Gr) *  (np.power(1 + (4 * Gr / ab / a) * ((fb * param[2] + fn * param[0] + fg * a) * Dtot + A * np.power(Dtot,2)),0.5) - 1)

    Dloca = Dsf * (ab + Dsf) / (ab + 2)
    s = (Dloca - TD50g) / (mg * TD50g)

    ntcp_isoe = 1 / 2 * (1 + erf(s))

    return ntcp_isoe

def UTCP(ntcp, tcp):
    return tcp * (1 - ntcp)

def foms(dose):
    return np.amax(dose), np.amin(dose), np.mean(dose)

def sum_doses(b,N,n,g,b_conc):
    return b_conc*b+n+g+N

def BED(Din,Fin,ab):
    a = 1 
    b = ab
    c = -Din*(ab+Din/Fin)
    return (np.sqrt(b*b-4*a*c)-ab)/(2*a)

# -------------------------------------------
# Normal Tissue IsoEffective dose calculation
# -------------------------------------------
#
# ref. from Pedrosa et al., 
# "A simple approximation for the evaluation of 
# the photon iso-effective dose in Boron Neutron 
# Capture Therapy based on dose-independent 
# weighting factors"
# 
# https://doi.org/10.1016/j.apradiso.2019.109018
#

def Dstar(B10,N14,n,g,Wf,Wt,Wb,ab):
    return Wf*n+Wt*N14+(g+g**2/ab)+Wb*B10

def Disoe_ht_single(B10,N14,n,g,
    Wf = 17.3,      # fast weighting factor for normal brain (from Table 2 paper)
    Wt = 17.3,      # thermal weighting factor for normal brain (from Table 2 paper)
    Wb = 10.45,     # boron weighting factor for normal brain (from Table 2 paper)
    ab = 3):        # for normal brain   (paper, RICONTROLLARE)
    d = Dstar(B10,N14,n,g,Wf,Wt,Wb,ab)
    return (ab/2*(-1+(1+4*d/ab)**(1/2)))

#
# isoeffective dose to a fractionated treatment 
#
def Disoe_ht_fraction(B10,N14,n,g,
    Wf = 17.3,      # fast weighting factor for normal brain (from Table 2 paper)
    Wt = 17.3,      # thermal weighting factor for normal brain (from Table 2 paper)
    Wb = 10.45,     # boron weighting factor for normal brain (from Table 2 paper)
    ab = 3):        # for normal brain   (paper, RICONTROLLARE)
    d = Dstar(B10,N14,n,g,Wf,Wt,Wb,ab)
    dp = 2
    n = d / (dp * (1+dp/ab))
    return n*dp

# -------------------------------------------
#
# WARNING
# 
#
# The healthy tissue (ht) model has to be 
# checked please refer to the publication 
# for further details.
#
# This will be improved in the near future
#
# -------------------------------------------
