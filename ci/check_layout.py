"""Check the repo's layout: every notebook and the catalog are well formed.

Each notebook is `<domain>/<slug>.py`. Its setup block declares its dashboard
tile as plain strings (`main_name`, `main_description`), and the
`[tool.stargazer]` table in its script header lists its `owners`. Its
`main_name` is short enough for a dashboard to open it. Every
catalog entry names an existing notebook at a full commit, and no tracked file
sits beside the notebooks. Prints one line per problem and exits 1 if there are any.
"""

import ast
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import yaml

SLUG = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
# A dashboard names a notebook's app `nb-<slug>-<mode>` after its `main_name`,
# slugged, and Flyte refuses an app name over 30 characters, so a dashboard
# refuses a slug over this (the infra repo's `NOTEBOOK_SLUG_MAX`).
NAME_SLUG_MAX = 30 - len("nb--edit")
COMMIT = re.compile(r"^[0-9a-f]{40}$")
# PEP 723's reference regex for an inline script metadata block.
SCRIPT_BLOCK = re.compile(
    r"(?m)^# /// (?P<type>[a-zA-Z0-9-]+)$\s(?P<content>(^#(| .*)$\s)+)^# ///$"
)


def notebooks() -> list[Path]:
    """Every notebook in the repo: a `.py` one level down, outside `ci/`."""
    return sorted(p for p in Path().glob("*/*.py") if p.parts[0] != "ci")


def stargazer_table(notebook: Path) -> dict:
    """The `[tool.stargazer]` table in the notebook's script header, or {}."""
    for match in SCRIPT_BLOCK.finditer(notebook.read_text()):
        if match["type"] != "script":
            continue
        toml = "".join(
            line[2:] if line.startswith("# ") else line[1:]
            for line in match["content"].splitlines(keepends=True)
        )
        return tomllib.loads(toml).get("tool", {}).get("stargazer", {})
    return {}


def setup_strings(notebook: Path) -> dict[str, str]:
    """The plain-string assignments in the notebook's `with app.setup:` block."""
    tree = ast.parse(notebook.read_text())
    found = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.With):
            continue
        if ast.unparse(node.items[0].context_expr) != "app.setup":
            continue
        for stmt in node.body:
            if (
                isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
                and isinstance(stmt.value, ast.Constant)
                and isinstance(stmt.value.value, str)
            ):
                found[stmt.targets[0].id] = stmt.value.value
    return found


def name_slug(name: str) -> str:
    """`name` as a dashboard slugs it: lowercase `[a-z0-9-]`, dashes collapsed."""
    return re.sub(r"-+", "-", re.sub(r"[^a-z0-9-]", "-", name.lower())).strip("-")


def notebook_problems(notebook: Path) -> list[str]:
    """What's wrong with one `<domain>/<slug>.py` notebook."""
    problems = []
    for part in (notebook.parent.name, notebook.stem):
        if not SLUG.match(part):
            problems.append(f"{notebook}: {part!r} isn't lowercase kebab-case")
    try:
        meta = stargazer_table(notebook)
    except tomllib.TOMLDecodeError as e:
        return [*problems, f"{notebook}: script header isn't valid TOML: {e}"]
    # A dashboard decides who may write by membership in this list, which on a
    # bare string would match any part of it.
    owners = meta.get("owners")
    if (
        not isinstance(owners, list)
        or not owners
        or not all(isinstance(o, str) and o.strip() for o in owners)
    ):
        problems.append(
            f"{notebook}: [tool.stargazer] owners must be a list of names, "
            'such as ["maintainers"]'
        )
    strings = setup_strings(notebook)
    for name in ("main_name", "main_description"):
        if not strings.get(name):
            problems.append(f"{notebook}: setup block declares no {name}")
    if len(name_slug(strings.get("main_name", ""))) > NAME_SLUG_MAX:
        problems.append(
            f"{notebook}: main_name {strings['main_name']!r} is too long for a "
            f"dashboard to open; keep it to {NAME_SLUG_MAX} characters"
        )
    return problems


def catalog_problems(catalog: Path) -> list[str]:
    """What's wrong with the catalog."""
    entries = (yaml.safe_load(catalog.read_text()) or {}).get("notebooks") or []
    problems = []
    for entry in entries:
        path, commit = entry.get("path", ""), entry.get("commit", "")
        if Path(path) not in notebooks():
            problems.append(f"{catalog}: {path!r} isn't a notebook")
        if not COMMIT.match(commit):
            problems.append(f"{catalog}: {path!r} needs a full commit SHA")
    return problems


def stray_problems(tracked: list[str]) -> list[str]:
    """Tracked files that are neither a notebook nor the repo's own.

    The repo's own are dotfiles, `ci/`, `media/` and files at the root that
    aren't Python.
    """
    problems = []
    for name in tracked:
        path = Path(name)
        top = path.parts[0]
        if top.startswith(".") or (len(path.parts) > 1 and top in {"ci", "media"}):
            continue
        if len(path.parts) == (2 if path.suffix == ".py" else 1):
            continue
        problems.append(f"{name}: a notebook is one file, <domain>/<slug>.py")
    return problems


def main() -> int:
    """Check every notebook and the catalog; print the problems, return the exit code."""
    problems = []
    for notebook in notebooks():
        problems += notebook_problems(notebook)
    listing = subprocess.run(
        ["git", "ls-files", "-z"], capture_output=True, text=True, check=True
    )
    problems += stray_problems(listing.stdout.split("\0")[:-1])
    problems += catalog_problems(Path("catalog.yaml"))
    for problem in problems:
        print(problem)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
