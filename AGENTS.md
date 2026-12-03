# Community notebooks

- Each notebook is one self-contained Python module at `<domain>/<slug>.py`.
- Keep notebook-specific definitions, validation, examples and UI layout inside that module. Declare its dependencies in its inline script header.
- Do not add notebook-specific helper modules, test files, fixtures, smoke scripts, CI jobs or other sidecar files.
- Files outside notebook modules must serve the entire repository: its catalog, ownership/contribution policy, or generic structural checks.
- Repository CI may check layout, metadata and catalog structure without importing or executing notebooks or installing their scientific dependencies.
- Keep verification within the notebook's own entry points. Record review evidence in its pull request rather than adding external notebook-specific tooling.
