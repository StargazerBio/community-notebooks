"""Exercise the notebook parent with Flyte's real bounded map and tiny tasks."""

import ast
from functools import partial
from pathlib import Path
import unittest

import flyte

ROOT = Path(__file__).resolve().parents[1]
env = flyte.TaskEnvironment(name="notebook-composition-check")
CALLS = []


@env.task
async def prepare(raw: str, max_pct_mt: float, n_top_genes: int) -> str:
    """Stand in for scientific work while recording the parent's actual inputs."""
    CALLS.append((raw, max_pct_mt, n_top_genes))
    if raw == "bad":
        raise ValueError("Invalid sample")
    return "reduced-" + raw


@env.task
async def annotate(reduced: str, resolution: float) -> str:
    """Return a literal result that identifies the preceding stage and settings."""
    return f"{reduced}-markers-{resolution}"


def parent():
    """Import the real workflow body without the notebook's scientific packages."""
    path = ROOT / "scrna/clustering-pipeline.py"
    tree = ast.parse(path.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.AsyncFunctionDef) and n.name == "clustering_pipeline")
    node.decorator_list = []
    module = ast.fix_missing_locations(ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), node], type_ignores=[]))
    namespace = {"flyte": flyte, "partial": partial, "preprocess": prepare, "cluster_and_annotate": annotate}
    exec(compile(module, str(path), "exec"), namespace)  # noqa: S102 — trusted notebook source
    return namespace["clustering_pipeline"]


class WorkflowTests(unittest.IsolatedAsyncioTestCase):
    async def test_parent_connects_both_stages_and_preserves_sample_order(self):
        CALLS.clear()
        self.assertEqual(await parent()(["A", "B"], 20.0, 2000, 0.7), ["reduced-A-markers-0.7", "reduced-B-markers-0.7"])
        self.assertEqual(sorted(CALLS), [("A", 20.0, 2000), ("B", 20.0, 2000)])

    async def test_child_failure_propagates_instead_of_becoming_an_output(self):
        with self.assertRaisesRegex(ValueError, "Invalid sample"):
            await parent()(["bad"], 20.0, 2000, 0.7)


if __name__ == "__main__":
    unittest.main()
