# BNCT-Dosimetry

A python package for BNCT dosimetric evaluations.

## Working python environment

```
conda create -n bnct_dos python=3.9
conda activate bnct_dos
conda install scikit-image numpy matplotlib pandas
conda install -c conda-forge nibabel
```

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
* License
   * substitute current license with [EUPL](https://joinup.ec.europa.eu/collection/eupl/introduction-eupl-licence) by adding [SPDX](https://spdx.dev/ids/) at the beginning of each source file.
   * Implement the [copywight](https://www.openaccessrepository.it/record/21240#.YlPwUy8RqJ8) on each source file (for ex `Copyright 2015 Istituto Nazionale di Fisica Nucleare`)
   * add the repository to [INFN openaccessrepository](https://www.openaccessrepository.it/record/21240#.YlPwUy8RqJ8). This will generate a DOI code which can be cited !
