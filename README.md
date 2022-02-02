# BNCT-Dosimetry

A python package for BNCT dosimetric evaluations.

## To do list

All these functions are defined in jupyter notebooks. Anyhow, to allow a systematic use it is mandatory to create and appropriate python environmemt

function that:

* import file with dose
* find dose limiting point for BNCT + hadrontherapy
* function that evaluate ntcp from mask + isoeffective dose

scripts that:

* evaluate BNCT treatment:
   * evaluate ntcp
   * plot DVH
   * save data to excel file
   * function that plots tumor dose in PTV and normal dose in the other tissues
* evaluate combination of BNCT and Hadrontherapy
   * see points above
   * evaluate limiting organ dose considering hadrotherapy dose