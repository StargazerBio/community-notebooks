"""Focused checks using the SLE ABC notebook's declared dependencies."""

import importlib.util
import io
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

import anndata
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmwrite

NOTEBOOK = Path(__file__).resolve().parents[1] / "scrna/sle-age-associated-b-cells.py"
spec = importlib.util.spec_from_file_location("sle_abc_notebook_test", NOTEBOOK)
notebook = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = notebook
spec.loader.exec_module(notebook)


class SleAbcTests(unittest.TestCase):
    def test_duplicate_symbols_sum_umis_and_preserve_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "genes.tsv").write_text("id1\tMS4A1\nid2\tMS4A1\nid3\tTBX21\n")
            (root / "barcodes.tsv").write_text("a\nb\n")
            mmwrite(root / "matrix.mtx", sparse.coo_matrix([[1, 0], [2, 4], [0, 5]]))
            result = notebook.read_counts(root, "GSM4972213")
            self.assertEqual(result.var_names.tolist(), ["MS4A1", "TBX21"])
            np.testing.assert_array_equal(result.X.toarray(), [[3, 0], [4, 5]])
            self.assertEqual(result.var.iloc[0]["gene_ids_GSM4972213"], "id1;id2")
            self.assertEqual(
                result.obs_names.tolist(), ["GSM4972213:a", "GSM4972213:b"]
            )

    def test_qc_uses_strict_paper_bounds(self):
        counts = sparse.lil_matrix((6, 5002), dtype=np.float32)
        counts[0, :201] = 1
        counts[1, :200] = 1
        counts[2, :5000] = 1
        counts[3, :200] = 1
        counts[3, 200] = 9800
        counts[4, :199] = 4
        counts[4, 199] = 84
        counts[4, 5000] = 120
        counts[5, :199] = 5
        counts[5, 199] = 4
        counts[5, 5001] = 1
        ad = anndata.AnnData(counts.tocsr())
        ad.var_names = [f"G{i}" for i in range(5000)] + ["MT-CO1", "HBB"]
        self.assertEqual(
            notebook.paper_qc_mask(ad).tolist(),
            [True, False, False, False, False, False],
        )

    def test_cell_selection_is_independent_of_row_order(self):
        names = np.array([f"donor:cell-{i}" for i in range(50)])
        selected = set(names[notebook.capped_indices(names, 7, 17)])
        reverse = names[::-1]
        self.assertEqual(
            selected, set(reverse[notebook.capped_indices(reverse, 7, 17)])
        )
        self.assertEqual(len(selected), 7)
        self.assertEqual(len(notebook.capped_indices(names, 100, 17)), 50)
        with self.assertRaises(ValueError):
            notebook.capped_indices(names, 0, 17)

    def test_abc_gate_holds_out_all_three_subtype_markers(self):
        genes = (
            notebook.B_GENES
            + notebook.ABC_GENES
            + [g for gs in notebook.COUNTER_GENES.values() for g in gs]
            + notebook.SUBTYPE_GENES
        )
        data = np.zeros((30, len(genes)), dtype=np.float32)
        data[:20, :5] = 2
        data[10:20, 5:10] = 4
        data[20:, 10:19] = 4
        data[20:, 5:10] = 4
        ad = anndata.AnnData(
            sparse.csr_matrix(data),
            obs=pd.DataFrame({"leiden": ["0"] * 10 + ["1"] * 10 + ["2"] * 10}),
        )
        ad.var_names = genes
        initial = notebook.abc_cluster_evidence(ad)
        self.assertEqual(initial.loc[initial.abc_candidate, "cluster"].tolist(), ["1"])
        changed_counts = ad.X.tolil()
        changed_counts[:, -3:] = 10000
        ad.X = changed_counts.tocsr()
        changed = notebook.abc_cluster_evidence(ad)
        pd.testing.assert_frame_equal(initial, changed)

    def test_second_pass_starts_from_counts_and_preserves_cell_identity(self):
        counts = sparse.csr_matrix(np.tile([5, 10], (60, 1)), dtype=np.float32)
        source = anndata.AnnData(counts * 0.1)
        source.layers["counts"] = counts
        source.obs["leiden"] = ["0"] * 50 + ["1"] * 10
        source.obs["donor"] = "HC1"
        source.obsm["X_umap"] = np.zeros((60, 2))
        source.var["highly_variable"] = True
        subset = notebook.abc_count_subset(source, ["0"])
        np.testing.assert_array_equal(subset.X.toarray(), np.tile([5, 10], (50, 1)))
        self.assertEqual(subset.obs_names.tolist(), source.obs_names[:50].tolist())
        self.assertEqual(subset.obs.global_leiden.unique().tolist(), ["0"])
        self.assertEqual(subset.obs.donor.unique().tolist(), ["HC1"])
        self.assertNotIn("leiden", subset.obs)
        self.assertNotIn("X_umap", subset.obsm)
        self.assertNotIn("highly_variable", subset.var)
        with self.assertRaises(ValueError):
            notebook.abc_count_subset(source, ["1"])

    def test_tar_paths_cannot_escape_destination(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / "input.tar.gz"
            with tarfile.open(archive, "w:gz") as handle:
                for name in (
                    "../genes.tsv",
                    "/barcodes.tsv",
                    "nested/matrix.mtx",
                    "../unrelated.txt",
                ):
                    content = b"sample"
                    member = tarfile.TarInfo(name)
                    member.size = len(content)
                    handle.addfile(member, io.BytesIO(content))
            destination = root / "safe"
            notebook.unpack_10x(archive, destination)
            self.assertEqual(
                sorted(p.name for p in destination.iterdir()),
                ["barcodes.tsv", "genes.tsv", "matrix.mtx"],
            )
            self.assertFalse((root / "genes.tsv").exists())
            self.assertFalse((root / "unrelated.txt").exists())


if __name__ == "__main__":
    unittest.main()
