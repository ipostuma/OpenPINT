"""
Data model definitions for BNCT treatment planning.

This module provides simple, explicit Python dataclasses that describe the
configuration of a BNCT (and combined BNCT + hadron) treatment plan.

Goals
-----
- Replace implicit, Excel-based configuration with a clear Python API.
- Keep backward compatibility with the current Excel format via
  `PlanConfig.from_excel(...)`.
- Provide a natural entry point for Jupyter users and for a future GUI:
  the GUI and notebooks both instantiate `PlanConfig` and pass it to the
  physics / dosimetry layer (BNCT, Hadron, Combination classes).

Typical usage
-------------
In a Jupyter notebook, a user can define a plan as:

    from BNCTDosimetry.data_model import (
        PlanConfig, StructureConfig, OARConstraint,
        BNCTDoseConfig, HadronDoseConfig,
    )

    plan_cfg = PlanConfig(
        plan_id="BNCT_001",
        ct_path="data/BNCT_001/ct.nii.gz",
        structures=[
            StructureConfig(
                name="GTV",
                roi_type="GTV",
                mask_path="data/BNCT_001/seg_GTV.nii.gz",
                boron_conc=30.0,
            ),
            StructureConfig(
                name="Brainstem",
                roi_type="OAR",
                mask_path="data/BNCT_001/seg_brainstem.nii.gz",
                boron_conc=8.0,
                constraints=[
                    OARConstraint(kind="Dmax", value=12.0, unit="Gy-Eq"),
                    OARConstraint(kind="Dmean", value=8.0, unit="Gy-Eq"),
                ],
            ),
        ],
        bnct=BNCTDoseConfig(
            components={
                "B10": "data/BNCT_001/dose_B10.nii.gz",
                "N14": "data/BNCT_001/dose_N14.nii.gz",
                "n":   "data/BNCT_001/dose_n.nii.gz",
                "g":   "data/BNCT_001/dose_g.nii.gz",
            }
        ),
    )

This `plan_cfg` can then be passed to BNCT/Hadron/Combination objects
instead of an Excel path.

Backward compatibility
----------------------
The existing Excel-based workflow is supported via:

    PlanConfig.from_excel(plan_id, excel_path)

which interprets your current sheets:

- 'ct'    : column 'path' → CT NIfTI
- 'GTV'   : columns 'path', 'boron'
- 'CTV'   : columns 'path', 'boron'
- 'PTV'   : columns 'path', 'boron'
- 'HOM'   : columns 'path', 'boron'
- 'OAR'   : columns 'path', 'boron', 'max_dose', 'mean_dose'
- 'bnct'  : index = component name ('B10','N14','n','g'), column 'path'
- 'dose'  : index = course name ('full', 'boost', ...), columns 'path', 'fractions'

If some sheets are not present, the corresponding parts of the configuration
are simply left as None (for bnct/hadron) or omitted (for missing ROI types).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Any

import pandas as pd


# ---------------------------------------------------------------------------
# Basic types
# ---------------------------------------------------------------------------

ROIType = Literal["GTV", "CTV", "PTV", "HOM", "OAR"]
"""
Type of Region of Interest (ROI).

- "GTV": Gross Tumour Volume
- "CTV": Clinical Target Volume
- "PTV": Planning Target Volume
- "HOM": Healthy Organ Mask (non-limiting normal tissue)
- "OAR": Organ At Risk (with explicit dose constraints)
"""

ConstraintKind = Literal["Dmax", "Dmean"]
"""
Kind of dose constraint applicable to an OAR.

- "Dmax": Maximum dose to the OAR (point-based or near-maximum).
- "Dmean": Mean dose to the OAR (volume-averaged or 50% volume, depending on convention).

Further kinds (e.g., "D50", "Vx") can be added later if needed.
"""


# ---------------------------------------------------------------------------
# Core dataclasses
# ---------------------------------------------------------------------------

@dataclass
class OARConstraint:
    """
    Dose constraint for an Organ At Risk (OAR).

    Parameters
    ----------
    kind :
        The type of constraint. Currently supported:
        - "Dmax"  : Maximum dose constraint.
        - "Dmean" : Mean dose constraint.

    value :
        Numeric threshold value for the constraint, expressed in the given unit.

    unit :
        Physical unit of the constraint value. Typical examples:
        - "Gy"    : Physical absorbed dose.
        - "Gy-Eq" : RBE-weighted / isoeffective dose.
    """
    kind: ConstraintKind
    value: float
    unit: str = "Gy"


@dataclass
class StructureConfig:
    """
    Configuration for a single anatomical or target structure.

    This dataclass abstracts what is currently encoded across the
    'GTV', 'CTV', 'PTV', 'HOM', and 'OAR' Excel sheets.

    Parameters
    ----------
    name :
        Name of the structure. In the legacy Excel workflow this is
        derived from the NIfTI filename:

            name = basename(mask_path).split(".nii")[0]

        but here it can be any identifier, as long as it is consistent
        across the plan.

    roi_type :
        Type of structure, one of 'GTV', 'CTV', 'PTV', 'HOM', 'OAR'.

    mask_path :
        File system path to the binary NIfTI mask defining the structure.

    boron_conc :
        Mean 10B concentration associated with this structure. Units are
        not enforced at this layer; a typical choice is ppm or µg/g.

    constraints :
        List of dose constraints applicable to this structure. Only meaningful
        for OARs (roi_type == 'OAR'), but the field is generic.
    """
    name: str
    roi_type: ROIType
    mask_path: str
    boron_conc: float = 0.0
    constraints: List[OARConstraint] = field(default_factory=list)


@dataclass
class BNCTDoseConfig:
    """
    Configuration of BNCT dose component files.

    This corresponds to the 'bnct' Excel sheet, where each row identifies
    a BNCT dose component and its NIfTI file path.

    Parameters
    ----------
    components :
        Mapping from component name to NIfTI file path.

        By convention in the current implementation, the keys are:
        - "B10" : Dose component from 10B(n,alpha)7Li reaction.
        - "N14" : Dose component from 14N(n,p)14C reaction.
        - "n"   : Dose component from fast / epithermal neutrons.
        - "g"   : Dose component from photons (gammas).

        However, the interface allows for additional components if
        needed by future models.
    """
    components: Dict[str, str]


@dataclass
class HadronDoseConfig:
    """
    Configuration of hadron (e.g. C-12) dose distributions and fractionation.

    This corresponds to the 'dose' Excel sheet, where each row identifies
    a dose course (e.g. 'full', 'boost') with an associated NIfTI dose file
    and number of fractions.

    Parameters
    ----------
    doses :
        Mapping from course name (e.g. 'full', 'boost') to NIfTI file path.

    fractions :
        Mapping from course name to the number of fractions used in that
        course. The keys must match those in `doses`.

    main_course :
        Name of the course to be used as the default / main one for TCP
        and summary evaluations. In the legacy workflow this is effectively
        'full', but it is configurable here.
    """
    doses: Dict[str, str]
    fractions: Dict[str, int]
    main_course: str = "full"


@dataclass
class PlanConfig:
    """
    High-level configuration for a BNCT (and optionally hadron) treatment plan.

    This dataclass is the central entry point that aggregates:

    - CT image path.
    - List of structures (GTV/CTV/PTV/HOM/OAR) with boron concentrations
      and optional OAR constraints.
    - BNCT dose component paths.
    - Optional hadron dose distributions and fractionation schedule.

    Parameters
    ----------
    plan_id :
        Identifier for this plan / case. Used for logging, reporting, and for
        distinguishing between different plans in the same dataset.

    ct_path :
        File system path to the NIfTI CT image.

    structures :
        List of `StructureConfig` instances describing all anatomical and
        target structures relevant for this plan.

    bnct :
        Optional `BNCTDoseConfig` describing the BNCT dose components.
        If None, BNCT-specific operations will not be available.

    hadron :
        Optional `HadronDoseConfig` describing hadron dose components and
        fractionation. If None, hadron-specific operations will not be
        available.

    notes :
        Free-form text field for additional documentation or comments
        associated with this plan (e.g., clinical context, case notes).
    """
    plan_id: str
    ct_path: str
    structures: List[StructureConfig]
    bnct: Optional[BNCTDoseConfig] = None
    hadron: Optional[HadronDoseConfig] = None
    notes: str = ""

    # ------------------------------------------------------------------
    # Convenience helpers on structures
    # ------------------------------------------------------------------

    def structures_by_type(self, roi_type: ROIType) -> Dict[str, StructureConfig]:
        """
        Return a mapping of structure name → StructureConfig for the
        given ROI type.

        Parameters
        ----------
        roi_type :
            One of 'GTV', 'CTV', 'PTV', 'HOM', 'OAR'.

        Returns
        -------
        dict
            Dictionary mapping structure names to `StructureConfig`.
        """
        return {s.name: s for s in self.structures if s.roi_type == roi_type}

    @property
    def gtvs(self) -> Dict[str, StructureConfig]:
        """Dictionary of GTV structures (name → StructureConfig)."""
        return self.structures_by_type("GTV")

    @property
    def ctvs(self) -> Dict[str, StructureConfig]:
        """Dictionary of CTV structures (name → StructureConfig)."""
        return self.structures_by_type("CTV")

    @property
    def ptvs(self) -> Dict[str, StructureConfig]:
        """Dictionary of PTV structures (name → StructureConfig)."""
        return self.structures_by_type("PTV")

    @property
    def homs(self) -> Dict[str, StructureConfig]:
        """Dictionary of HOM (healthy organ mask) structures."""
        return self.structures_by_type("HOM")

    @property
    def oars(self) -> Dict[str, StructureConfig]:
        """Dictionary of OAR (organ at risk) structures."""
        return self.structures_by_type("OAR")

    # ------------------------------------------------------------------
    # (Optional) dictionary serialisation helpers
    # ------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """
        Serialise this configuration to a nested dictionary.

        This is useful for exporting to JSON/YAML or for logging entire
        plan configurations.

        Note
        ----
        File paths are kept as strings; no validation or existence checks
        are performed at this layer.
        """
        def _structure_to_dict(s: StructureConfig) -> Dict[str, Any]:
            return {
                "name": s.name,
                "roi_type": s.roi_type,
                "mask_path": s.mask_path,
                "boron_conc": s.boron_conc,
                "constraints": [
                    {"kind": c.kind, "value": c.value, "unit": c.unit}
                    for c in s.constraints
                ],
            }

        d: Dict[str, Any] = {
            "plan_id": self.plan_id,
            "ct_path": self.ct_path,
            "structures": [_structure_to_dict(s) for s in self.structures],
            "notes": self.notes,
        }

        if self.bnct is not None:
            d["bnct"] = {"components": dict(self.bnct.components)}

        if self.hadron is not None:
            d["hadron"] = {
                "doses": dict(self.hadron.doses),
                "fractions": dict(self.hadron.fractions),
                "main_course": self.hadron.main_course,
            }

        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PlanConfig":
        """
        Construct a `PlanConfig` from a nested dictionary.

        The expected structure is compatible with the output of `to_dict`.
        This method is particularly useful if a plan configuration has been
        loaded from JSON or YAML.

        Parameters
        ----------
        data :
            Nested dictionary describing the plan configuration.

        Returns
        -------
        PlanConfig
        """
        structures: List[StructureConfig] = []
        for s in data.get("structures", []):
            constraints: List[OARConstraint] = [
                OARConstraint(
                    kind=c["kind"],
                    value=float(c["value"]),
                    unit=c.get("unit", "Gy"),
                )
                for c in s.get("constraints", [])
            ]
            structures.append(
                StructureConfig(
                    name=s["name"],
                    roi_type=s["roi_type"],
                    mask_path=s["mask_path"],
                    boron_conc=float(s.get("boron_conc", 0.0)),
                    constraints=constraints,
                )
            )

        bnct_cfg: Optional[BNCTDoseConfig] = None
        if "bnct" in data and data["bnct"] is not None:
            bnct_cfg = BNCTDoseConfig(components=dict(data["bnct"]["components"]))

        hadron_cfg: Optional[HadronDoseConfig] = None
        if "hadron" in data and data["hadron"] is not None:
            h = data["hadron"]
            hadron_cfg = HadronDoseConfig(
                doses=dict(h["doses"]),
                fractions={k: int(v) for k, v in h["fractions"].items()},
                main_course=h.get("main_course", "full"),
            )

        return cls(
            plan_id=data["plan_id"],
            ct_path=data["ct_path"],
            structures=structures,
            bnct=bnct_cfg,
            hadron=hadron_cfg,
            notes=data.get("notes", ""),
        )

    # ------------------------------------------------------------------
    # Backward-compatible Excel loader
    # ------------------------------------------------------------------

    @classmethod
    def from_excel(cls, plan_id: str, excel_path: str) -> "PlanConfig":
        """
        Construct a `PlanConfig` from an Excel file in the legacy format.

        The Excel workbook is expected to follow the structure used in the
        original `treatment.py` implementation, namely:

        Sheet 'ct'
            - Column 'path' : single row, CT NIfTI path.

        Sheet 'GTV', 'CTV', 'PTV', 'HOM'
            - Column 'path'  : NIfTI mask path.
            - Column 'boron' : mean boron concentration for that structure.

        Sheet 'OAR'
            - Column 'path'     : NIfTI mask path.
            - Column 'boron'    : mean boron concentration.
            - Column 'max_dose' : maximum tolerated dose for this OAR.
            - Column 'mean_dose': mean tolerated dose (or 50% volume dose).

        Sheet 'bnct'
            - Index: component name (e.g. 'B10', 'N14', 'n', 'g').
            - Column 'path': NIfTI dose file path.

        Sheet 'dose'
            - Index: hadron course name (e.g. 'full', 'boost').
            - Column 'path'     : NIfTI dose file path.
            - Column 'fractions': number of fractions for that course.

        Parameters
        ----------
        plan_id :
            Identifier to associate with the resulting PlanConfig.

        excel_path :
            Path to the Excel workbook defining the plan.

        Returns
        -------
        PlanConfig

        Notes
        -----
        - If 'bnct' sheet is missing, `bnct` will be set to None.
        - If 'dose' sheet is missing, `hadron` will be set to None.
        - If some structure sheets are missing, those ROI types will
          simply be empty.
        """
        # --- CT image ---
        df_ct = pd.read_excel(excel_path, sheet_name="ct")
        try:
            ct_path = df_ct["path"].tolist()[0]
        except KeyError as exc:
            raise KeyError(
                f"Sheet 'ct' in Excel file '{excel_path}' must contain a 'path' column."
            ) from exc

        structures: List[StructureConfig] = []

        def _add_structures(sheet: str, roi_type: ROIType) -> None:
            """Internal helper to extend the `structures` list from a sheet."""
            try:
                df = pd.read_excel(excel_path, sheet_name=sheet)
            except ValueError:
                # Sheet not found: silently skip.
                return

            if "path" not in df.columns:
                # No paths → nothing to do.
                return

            for _, row in df.iterrows():
                path = row["path"]
                if not isinstance(path, str) or not path:
                    continue  # skip invalid entries

                name = os.path.basename(path).split(".nii")[0]

                boron = float(row["boron"]) if "boron" in df.columns and not pd.isna(row.get("boron")) else 0.0

                constraints: List[OARConstraint] = []
                if roi_type == "OAR":
                    # Map 'max_dose' → Dmax, 'mean_dose' → Dmean, if present.
                    if "max_dose" in df.columns and not pd.isna(row.get("max_dose")):
                        constraints.append(
                            OARConstraint(
                                kind="Dmax",
                                value=float(row["max_dose"]),
                                unit="Gy",  # or "Gy-Eq" depending on your interpretation
                            )
                        )
                    if "mean_dose" in df.columns and not pd.isna(row.get("mean_dose")):
                        constraints.append(
                            OARConstraint(
                                kind="Dmean",
                                value=float(row["mean_dose"]),
                                unit="Gy",  # or "Gy-Eq"
                            )
                        )

                structures.append(
                    StructureConfig(
                        name=name,
                        roi_type=roi_type,
                        mask_path=path,
                        boron_conc=boron,
                        constraints=constraints,
                    )
                )

        # Populate structures for all expected ROI types.
        for sheet, roi_type in [
            ("GTV", "GTV"),
            ("CTV", "CTV"),
            ("PTV", "PTV"),
            ("HOM", "HOM"),
            ("OAR", "OAR"),
        ]:
            _add_structures(sheet, roi_type)

        # --- BNCT dose components (optional) ---
        bnct_cfg: Optional[BNCTDoseConfig] = None
        try:
            df_bnct = pd.read_excel(excel_path, sheet_name="bnct", index_col=0)
            if "path" in df_bnct.columns:
                components: Dict[str, str] = {
                    str(idx): str(path)
                    for idx, path in df_bnct["path"].items()
                    if isinstance(path, str) and path
                }
                if components:
                    bnct_cfg = BNCTDoseConfig(components=components)
        except ValueError:
            # Sheet 'bnct' not present: leave bnct_cfg as None.
            pass

        # --- Hadron dose configuration (optional) ---
        hadron_cfg: Optional[HadronDoseConfig] = None
        try:
            df_hadron = pd.read_excel(excel_path, sheet_name="dose", index_col=0)
            # We expect at least 'path' and 'fractions' columns.
            if "path" in df_hadron.columns and "fractions" in df_hadron.columns:
                doses: Dict[str, str] = {}
                fractions: Dict[str, int] = {}
                for idx, row in df_hadron.iterrows():
                    course_name = str(idx)
                    path = row["path"]
                    if not isinstance(path, str) or not path:
                        continue
                    doses[course_name] = path
                    fractions[course_name] = int(row["fractions"])
                if doses:
                    # Default main course: first index or the 'full' one if available.
                    main_course = "full" if "full" in doses else next(iter(doses))
                    hadron_cfg = HadronDoseConfig(
                        doses=doses,
                        fractions=fractions,
                        main_course=main_course,
                    )
        except ValueError:
            # Sheet 'dose' not present: leave hadron_cfg as None.
            pass

        return cls(
            plan_id=plan_id,
            ct_path=ct_path,
            structures=structures,
            bnct=bnct_cfg,
            hadron=hadron_cfg,
        )