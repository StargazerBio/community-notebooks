"""Run with the Cx3cr1 notebook's dependencies: python ci/test_callus.py."""

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import anndata
import numpy as np
from scipy import sparse

NOTEBOOK = Path(__file__).resolve().parents[1] / "scrna/cx3cr1-fracture-callus.py"
spec = importlib.util.spec_from_file_location("callus_notebook_test", NOTEBOOK)
notebook = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = notebook
spec.loader.exec_module(notebook)


class CallusTests(unittest.TestCase):
    def test_threshold_boundaries_and_overlapping_failures(self):
        counts = sparse.lil_matrix((6, 6001), dtype=np.float32)
        counts[0, :200] = 5
        counts[1, :199] = 5
        counts[2, :198] = 4
        counts[2, 198] = 108
        counts[2, 5999] = 100
        counts[3, :198] = 4
        counts[3, 198] = 158
        counts[3, 6000] = 50
        counts[4, :] = 1
        ad = anndata.AnnData(counts.tocsr())
        ad.var_names = [f"Gene{i}" for i in range(5999)] + ["mt-Co1", "Hbb-bs"]
        before = ad.X.copy()
        result = notebook.audit_callus_counts(ad)
        self.assertEqual(result["fail_min_200_genes"], 2)
        self.assertEqual(result["fail_min_1000_umi"], 2)
        self.assertEqual(result["above_6000_genes"], 1)
        self.assertEqual(result["fail_mt_lt_10"], 1)
        self.assertEqual(result["fail_hb_lt_5"], 1)
        self.assertEqual(result["pass_supported_raw_thresholds"], 3)
        self.assertEqual(result["pass_all_unambiguous_raw_thresholds"], 1)
        self.assertEqual((ad.X != before).nnz, 0)

    def test_atomic_download_hash_and_failure_cleanup(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            source.write_bytes(b"abc")
            destination = root / "download.gz"
            digest = notebook.download_geo_file(source.as_uri(), destination)
            self.assertEqual(destination.read_bytes(), b"abc")
            self.assertEqual(
                digest,
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            )
            missing_destination = root / "failed.gz"
            with self.assertRaises(OSError):
                notebook.download_geo_file(
                    (root / "absent").as_uri(), missing_destination
                )
            self.assertFalse(missing_destination.exists())
            self.assertFalse((root / "failed.gz.part").exists())


if __name__ == "__main__":
    unittest.main()
