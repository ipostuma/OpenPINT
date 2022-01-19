# BNCT-Dosimetry

A python package for BNCT dosimetric evaluations.

## To do list

All these functions are defined in jupyter notebooks. Anyhow, to allow a systematic use it is mandatory to create and appropriate python environmemt

function that:

* find dose limiting point for BNCT
* find dose limiting point for BNCT + hadrontherapy
* function that evaluates tcp from mask + isoeffective dose matrix
* function that evaluate ntcp from mask + isoeffective dose

scripts that:

* evaluate BNCT treatment:
   * find treatment time
   * define limiting point
   * evaluate ntcp and tcp
   * plot DVH
   * save data to excel file
* evaluate combination of BNCT and Hadrontherapy
   * see points above
   * evaluate limiting organ dose considering hadrotherapy dose