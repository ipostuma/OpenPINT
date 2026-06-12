# Changelog

All notable changes to this project will be documented in this file. The format is inspired by [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]
### Added
- Comprehensive README with installation, usage examples, and roadmap.
- `CONTRIBUTING.md`, `CHANGELOG.md`, and `CODE_OF_CONDUCT.md` templates.
- Dependency manifest (`requirements.txt`) and third-party notice summary.
- Python package configuration in `pyproject.toml` for standard and editable
  pip installations.
- SPDX/EUPL headers across all Python modules and CLI scripts.

### Changed
- Sanitised repository to remove latent licensing risks and documented next steps for release readiness.
- Rebranded the project as OpenPINT and renamed the primary Python package from
  `BNCTDosimetry` to `OpenPINT`.
- Added a deprecated `BNCTDosimetry` compatibility namespace for downstream
  code while imports migrate to `OpenPINT`.

Add new release sections above this line as versions are tagged.
