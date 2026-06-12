import unittest


class PackageNamespaceTests(unittest.TestCase):
    def test_openpint_is_the_primary_namespace(self):
        from OpenPINT import SyntheticPatientGenerator
        from OpenPINT.mcgenerator.synthetic_patient import (
            SyntheticPatientGenerator as ModuleGenerator,
        )

        self.assertIs(SyntheticPatientGenerator, ModuleGenerator)

    def test_legacy_namespace_remains_importable(self):
        with self.assertWarns(DeprecationWarning):
            from BNCTDosimetry import SyntheticPatientGenerator

        from BNCTDosimetry.mcgenerator.geometry import meshgrid as LegacyMeshgrid
        from OpenPINT import SyntheticPatientGenerator as OpenPINTGenerator
        from OpenPINT.mcgenerator.geometry import meshgrid as OpenPINTMeshgrid

        self.assertIs(SyntheticPatientGenerator, OpenPINTGenerator)
        self.assertIs(LegacyMeshgrid, OpenPINTMeshgrid)


if __name__ == "__main__":
    unittest.main()
