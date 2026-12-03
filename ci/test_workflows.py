"""Check parent workflow boundaries and typed asset dependency chains offline."""
import ast
import asyncio
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

ROOT = Path(__file__).resolve().parents[1]


def workflow(path, name, namespace):
    """Load the actual parent body while replacing only its remote child calls."""
    tree = ast.parse((ROOT / path).read_text())
    node = next(n for n in tree.body if isinstance(n, ast.AsyncFunctionDef) and n.name == name)
    node.decorator_list = []
    module = ast.fix_missing_locations(ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), node], type_ignores=[]))
    scope = {"asyncio": asyncio, **namespace}
    exec(compile(module, str(ROOT / path), "exec"), scope)
    return scope[name]


class ParentWorkflowTests(unittest.IsolatedAsyncioTestCase):
    async def test_callus_parent_owns_both_settings_for_each_library(self):
        raw = [SimpleNamespace(sample_id="A"), SimpleNamespace(sample_id="B")]
        prepare = AsyncMock(side_effect=raw)
        cluster = AsyncMock(side_effect=["A-paper", "A-default", "B-paper", "B-default"])
        parent = workflow("scrna/cx3cr1-fracture-callus.py", "analyze_callus", {"LIBRARIES":{"A":1,"B":2}, "QC_SETTINGS":{"paper":1,"default":2}, "prepare_callus_library":prepare,"cluster_callus_library":cluster})
        result = await parent(["A", "B"])
        self.assertEqual(result, {"raw":raw,"clustered":["A-paper","A-default","B-paper","B-default"]})
        self.assertEqual([call.kwargs for call in cluster.await_args_list], [{"raw":asset,"setting":setting} for asset in raw for setting in ["paper","default"]])

    async def test_sle_parent_completes_automatic_abc_analysis(self):
        children = {
            "DEFAULT_CELL_CAP": 100,
            "prepare_bcell_inputs": AsyncMock(return_value=["raw"]),
            "assemble_bcell_cohort": AsyncMock(return_value="cohort"),
            "map_bcells": AsyncMock(return_value="global"),
            "suggest_abc_clusters": AsyncMock(return_value=["2"]),
            "refine_abc": AsyncMock(return_value={"abc_input":["selected"],"abc":["mapped"]}),
        }
        parent = workflow("scrna/sle-age-associated-b-cells.py", "analyze_bcells", children)
        result = await parent(cell_cap=17)
        self.assertEqual(result,{"raw":["raw"],"cohort":["cohort"],"global":["global"],"abc_input":["selected"],"abc":["mapped"]})
        children["assemble_bcell_cohort"].assert_awaited_once_with(raw_assets=["raw"],cell_cap=17)
        children["refine_abc"].assert_awaited_once_with(mapped="global",cluster_ids=["2"])

    async def test_clustering_parent_connects_preprocessing_to_markers(self):
        prepare = AsyncMock(side_effect=["reduced-A","reduced-B"])
        cluster = AsyncMock(side_effect=["markers-A","markers-B"])
        parent = workflow("scrna/clustering-pipeline.py","clustering_pipeline",{"preprocess":prepare,"cluster_and_annotate":cluster})
        self.assertEqual(await parent(["A","B"],20,2000,0.7),["markers-A","markers-B"])
        self.assertEqual([call.kwargs for call in cluster.await_args_list],[{"reduced":"reduced-A","resolution":0.7},{"reduced":"reduced-B","resolution":0.7}])


if __name__ == "__main__":
    unittest.main()
