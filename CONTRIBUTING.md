# Contributing to BNCT-Dosimetry

Thank you for your interest in improving BNCT-Dosimetry! This document explains how to propose changes, report issues, and get a development environment running.

## Ways to Contribute
- **Bug reports**: Use the issue tracker and include steps to reproduce, expected behaviour, and environment details.
- **Enhancements**: Before investing significant effort, open an issue first so we can agree on the scope.
- **Documentation**: Tutorials, clarifications, and examples are always welcome.

## Development Setup
1. Fork the repository and create a feature branch.
2. Install Python 3.9+ and the project dependencies:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   python3 -m pip install --upgrade pip
   python3 -m pip install -r requirements.txt
   ```
3. For local package imports, add the repository root to `PYTHONPATH` or install in editable mode:
   ```bash
   python3 -m pip install -e .
   ```
   (Add a `pyproject.toml` or `setup.cfg` if packaging is introduced.)

## Coding Guidelines
- Follow [PEP 8](https://peps.python.org/pep-0008/) and add concise comments only when the intent is not obvious from the code.
- Use descriptive names for variables and functions, mirroring the terminology used in the BNCT domain.
- Keep functions focused and add unit tests or sample scripts where feasible. If testing is not possible, explain the manual verification performed in the pull request.

## Testing
Automated tests are not yet part of the repository. When submitting changes:
- Exercise the relevant CLI scripts with representative input files.
- Provide logs, screenshots, or computed metrics that demonstrate correctness.
- If you add tests, name them clearly and document how to run them.

## Commit and Pull Request Checklist
- Update documentation (`README.md`, docstrings, CLI help) to reflect user-facing changes.
- Run `python -m compileall` or equivalent to catch syntax errors if you cannot execute the full workflow.
- Ensure every source file retains the EUPL header (`SPDX-License-Identifier: EUPL-1.2`).
- Squash fixup commits before opening or merging the pull request.

## Licensing
By contributing, you agree that your changes are licensed under the European Union Public Licence v1.2 (EUPL-1.2). Include the SPDX header in newly created files.

If you have questions or need clarification, open an issue—we’re happy to help!
