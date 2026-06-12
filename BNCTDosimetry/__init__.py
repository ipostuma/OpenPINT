"""Compatibility namespace for the former BNCTDosimetry package name.

New code should import from OpenPINT. This wrapper can be removed after
downstream users have migrated.
"""

from importlib import import_module
import sys
from warnings import warn

import OpenPINT as _openpint
from OpenPINT import *  # noqa: F401,F403

warn(
    "BNCTDosimetry is deprecated; import OpenPINT instead.",
    DeprecationWarning,
    stacklevel=2,
)

# Keep legacy submodule imports bound to the canonical OpenPINT module objects.
for _module_name in (
    "data_model",
    "treatment",
    "dose",
    "dose.bnct",
    "dose.hadron",
    "dose.io",
    "dose.io.mask",
    "dose.io.read_mcnp_mesh",
    "dose.io.read_phits_mesh",
    "dose.io.utils",
    "dose.Model_db.models",
    "dose.Model_db.params",
    "mcgenerator",
    "mcgenerator.bbox",
    "mcgenerator.geometry",
    "mcgenerator.io",
    "mcgenerator.masks",
    "mcgenerator.mcnp",
    "mcgenerator.nifti",
    "mcgenerator.patient_positioning",
    "mcgenerator.plotting",
    "mcgenerator.resize",
    "mcgenerator.synthetic_patient",
    "mcgenerator.transforms",
):
    sys.modules[f"{__name__}.{_module_name}"] = import_module(
        f"OpenPINT.{_module_name}"
    )

__all__ = _openpint.__all__
__path__ = _openpint.__path__
