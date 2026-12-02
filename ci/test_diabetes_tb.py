# /// script
# requires-python = ">=3.14"
# dependencies = [
#   "stargazer-bio>=2026.11.30", "marimo>=0.25.1,<0.26", "scanpy>=1.12,<1.13",
#   "igraph>=1,<2",
# ]
# ///
"""Offline input/QC/identity checks: uv run --script ci/test_diabetes_tb.py."""

import gzip
import hashlib
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.io import mmwrite

NOTEBOOK = Path(__file__).resolve().parents[1] / "scrna/diabetes-tuberculosis.py"
spec = importlib.util.spec_from_file_location("diabetes_tb_test", NOTEBOOK)
notebook = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = notebook
spec.loader.exec_module(notebook)


class DiabetesTBTests(unittest.TestCase):
    def test_numeric_qc_strict_boundaries(self):
        genes = np.array([1000, 1001, 7000, 6999, 1001, 1001, 1001, 1001])
        totals = np.array([2000, 1501, 2000, 19999, 1500, 20000, 2000, 2000])
        mt = np.array([0, 0, 0, 4.99, 0, 0, 5, 5.01])
        np.testing.assert_array_equal(
            notebook.numeric_qc_mask(genes, totals, mt),
            [False, True, False, True, False, False, False, False],
        )

    def test_hashtags_zero_tie_singleton_and_ambiguity(self):
        result = notebook.hashtag_diagnostics(
            np.array(
                [
                    [0, 0, 0, 0],
                    [20, 20, 0, 0],
                    [30, 10, 0, 0],
                    [1, 0, 9, 0],
                    [0, 0, 0, 10],
                    [20, 10, 0, 0],
                ]
            )
        )
        self.assertEqual(
            result.putative_tag.tolist(),
            ["unassigned", "unassigned", "S1", "S3", "S4", "S1"],
        )
        self.assertEqual(
            result.hto_diagnostic_pass.tolist(),
            [False, False, True, False, True, False],
        )
        self.assertEqual(result.hto_total.tolist(), [0, 40, 40, 10, 10, 30])
        with self.assertRaises(ValueError):
            notebook.hashtag_diagnostics(np.array([[1, -1, 0, 0]]))

    def test_hash_selection_does_not_depend_on_input_order(self):
        names = np.array(["A:cell1", "A:cell2", "B:cell1", "B:cell2"])
        selected = names[notebook.bounded_indices(names, 2, 42)].tolist()
        shuffled = names[[3, 1, 0, 2]]
        self.assertEqual(
            selected, shuffled[notebook.bounded_indices(shuffled, 2, 42)].tolist()
        )
        self.assertEqual(len(selected), 2)
        self.assertEqual(
            names[notebook.bounded_indices(names, 10, 42)].tolist(), sorted(names)
        )
        with self.assertRaises(ValueError):
            notebook.bounded_indices(["same", "same"], 1, 42)

    def test_sparse_multimodal_identity_and_rna_only_qc(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prefix = "GSM8587221_S1_"
            features = "g1\tmt-Co1\tGene Expression\ng2\tCd3d\tGene Expression\ng3\tCd3d\tGene Expression\n"
            features += "".join(f"S{i}\tS{i}\tAntibody Capture\n" for i in range(1, 5))
            with gzip.open(root / f"{prefix}features.tsv.gz", "wt") as out:
                out.write(features)
            with gzip.open(root / f"{prefix}barcodes.tsv.gz", "wt") as out:
                out.write("cellA\ncellB\n")
            # Features x cells: huge HTO count must not enter RNA QC totals.
            matrix = sparse.coo_matrix(
                np.array([[1, 0], [2, 3], [0, 1], [10000, 0], [0, 30], [0, 0], [0, 0]])
            )
            with gzip.open(root / f"{prefix}matrix.mtx.gz", "wb") as out:
                mmwrite(out, matrix)
            result = notebook.read_library(root, "GSM8587221")
            self.assertTrue(sparse.issparse(result.X))
            self.assertEqual(result.shape, (2, 3))
            self.assertEqual(result.var.gene_id.tolist(), ["g1", "g2", "g3"])
            self.assertEqual(result.var_names.tolist(), ["mt-Co1", "Cd3d", "Cd3d-1"])
            self.assertEqual(
                result.obs_names.tolist(), ["GSM8587221:cellA", "GSM8587221:cellB"]
            )
            self.assertEqual(result.obs.condition.tolist(), ["TB", "TB"])
            self.assertEqual(result.obs.total_counts.tolist(), [3, 4])
            np.testing.assert_allclose(result.obs.pct_counts_mt, [100 / 3, 0])
            self.assertEqual(
                result.obsm["hto_counts"].tolist(), [[10000, 0, 0, 0], [0, 30, 0, 0]]
            )

    def test_condition_denominators_and_tcell_detection_gate(self):
        counts = sparse.csr_matrix(
            np.array(
                [
                    [1, 1, 0, 2, 0],
                    [1, 0, 0, 0, 0],
                    [1, 1, 1, 0, 0],
                    [0, 0, 0, 5, 0],
                    [1, 1, 0, 2, 0],
                    [1, 0, 1, 0, 1],
                ],
                dtype=np.float32,
            )
        )
        mapped = notebook.ad.AnnData(counts.copy())
        mapped.layers["counts"] = counts.copy()
        mapped.X.data = np.log1p(mapped.X.data)
        mapped.var_names = ["Cd3d", "Cd3e", "Trac", "Ifng", "Rorc"]
        mapped.var["gene_id"] = ["g1", "g2", "g3", "g4", "g5"]
        mapped.obs["condition"] = ["TB"] * 3 + ["Diabetes-TB"] * 3
        mapped.obs["library"] = ["GSM8587221"] * 3 + ["GSM8587224"] * 3
        mapped.obs["leiden"] = notebook.pd.Categorical(["0", "0", "1", "0", "1", "1"])
        mapped.obs["putative_tag"] = "S1"
        mapped.obs["hto_diagnostic_pass"] = True
        mapped.obs["original_barcode"] = [f"b{i}" for i in range(6)]
        for column in [
            "total_counts",
            "n_genes_by_counts",
            "pct_counts_mt",
            "hto_total",
            "hto_max",
            "hto_second",
            "hto_ratio",
            "hto_tied",
        ]:
            mapped.obs[column] = 0
        notebook.sc.tl.rank_genes_groups(mapped, "leiden", method="wilcoxon")
        fractions, expression, coverage, markers, labels = notebook.summarize_tb(mapped)
        self.assertEqual(fractions.condition_total.tolist(), [3, 3, 3, 3])
        np.testing.assert_allclose(
            fractions.groupby("condition")["fraction"].sum(), [1, 1]
        )
        self.assertEqual(
            labels.T_cell_candidate.tolist(), [True, False, True, False, True, True]
        )
        gated = expression[
            (expression.scope == "T-cell candidate gate") & (expression.gene == "Ifng")
        ]
        self.assertEqual(gated.cells.tolist(), [2, 2])
        self.assertEqual(gated.fraction_detected.tolist(), [0.5, 0.5])
        np.testing.assert_allclose(
            gated.mean_log_expression, [np.log(3) / 2, np.log(3) / 2]
        )
        self.assertTrue(set(markers.gene_id) <= {"g1", "g2", "g3", "g4", "g5"})
        self.assertIn(
            "Il17a",
            coverage.loc[coverage.panel == "Th17-associated", "missing"].iloc[0],
        )

    def test_download_checksum_rejects_changed_bytes_and_repairs_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, target = root / "source", root / "cached"
            source.write_bytes(b"abc")
            target.write_bytes(b"bad")
            digest = hashlib.sha256(b"abc").hexdigest()
            notebook.download_input(source.as_uri(), target, 3, digest)
            self.assertEqual(target.read_bytes(), b"abc")
            source.write_bytes(b"xyz")
            target.unlink()
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                notebook.download_input(source.as_uri(), target, 3, digest)
            self.assertFalse(target.exists())
            self.assertFalse(target.with_suffix(".part").exists())


if __name__ == "__main__":
    unittest.main()
