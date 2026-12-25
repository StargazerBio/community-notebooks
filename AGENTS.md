# Community notebooks

- Each notebook is one self-contained Python module at `<domain>/<slug>.py`. What its setup block and script header must declare is in `README.md` under Layout.
- Keep notebook-specific definitions, validation, examples and UI layout inside that module. Declare its dependencies in its inline script header.
- Do not add notebook-specific helper modules, test files, fixtures, smoke scripts, CI jobs or other sidecar files.
- Files outside notebook modules must serve the entire repository: its catalog, ownership/contribution policy, generic structural checks, or the README and its illustrations in `media/`.
- A notebook's primary run is one parent workflow; its cells collect inputs and render stored outputs. It imports only public `stargazer` APIs. The conventions for tasks and workflows are the stargazer repo's (`AGENTS.md` and the `tasks-and-workflows` skill in `StargazerBio/stargazer`).
- Repository CI may check layout, metadata and catalog structure without importing or executing notebooks or installing their scientific dependencies. Run its check before pushing: `uv run --no-project --with "pyyaml>=6,<7" python ci/check_layout.py`.

## Skills

- Skills for this repository go in `.agents/skills/<name>/SKILL.md`. It has none of its own yet; a skill here must serve every notebook, never a single one.
- The ones used here are the stargazer repo's, in `.agents/skills/` of `StargazerBio/stargazer`: `tasks-and-workflows` for a notebook's tasks and workflows, and `verify-stargazer` for running it.

## Verifying a notebook

- Keep verification within the notebook's own entry points. Record review evidence in its pull request rather than adding external notebook-specific tooling.
- A notebook's header installs the SDK from `/stargazer`, which only the Stargazer image has, so run it there (`README.md`, Running a notebook), not in a bare environment.
- Run against an isolated, local asset store, not the user's own. The stargazer repo's `verify-stargazer` skill has the settings, the headless export and the cleanup.
- Find out where a notebook's runs go before starting one. Some entry points submit to a cluster: `python variant-recalibration/crop-gmm.py <task> '<json>'` always does. Work on a cluster needs the user's go-ahead.
- A clean exit is not proof. A cell can stop early for want of inputs and the export still succeeds, so say which outputs were actually produced.
