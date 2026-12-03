"""Offline checks for the tepary notebook's selection, QC and command orchestration.

Run with `python -m unittest discover -s ci -p 'test_*.py'`. Extract the functions
without notebook/task decorators so these checks need no cluster or SDK install.
"""

import ast
import asyncio
import csv
import gzip
import io
import json
import math
import re
import tempfile
import unittest
from pathlib import Path
from statistics import NormalDist
from types import SimpleNamespace
from unittest.mock import AsyncMock

NOTEBOOK = Path(__file__).resolve().parents[1] / "germline/tepary-bean-resequencing.py"


def functions(*names):
    tree = ast.parse(NOTEBOOK.read_text())
    nodes = [
        n
        for n in tree.body
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in names
    ]
    for node in nodes:
        node.decorator_list = []
    future = ast.ImportFrom(
        module="__future__", names=[ast.alias(name="annotations")], level=0
    )
    module = ast.fix_missing_locations(
        ast.Module(body=[future, *nodes], type_ignores=[])
    )
    namespace = {
        "csv": csv,
        "io": io,
        "re": re,
        "gzip": gzip,
        "json": json,
        "asyncio": asyncio,
        "math": math,
        "NormalDist": NormalDist,
        "Path": Path,
    }
    exec(compile(module, str(NOTEBOOK), "exec"), namespace)  # noqa: S102 — trusted repository source
    return namespace


def ena_row(index, sample=None):
    rid = f"SRR{index:08d}"
    return {
        "run_accession": rid,
        "sample_accession": sample or f"SAMN{index}",
        "fastq_ftp": ";".join(
            f"ftp.sra.ebi.ac.uk/vol1/{rid}_{m}.fastq.gz" for m in (1, 2)
        ),
        "fastq_md5": ";".join(["a" * 32, "b" * 32]),
        "fastq_bytes": "100;200",
        "germplasm": "unknown",
    }


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.select = functions("select_runs")["select_runs"]
        self.rows = [ena_row(i) for i in range(1, 25)]

    def test_stratification_is_deterministic_and_preserves_source_rows(self):
        labels = "run_accession,germplasm\n" + "\n".join(
            f"{r['run_accession']},{('wild', 'cultivated', 'breeding')[i // 8]}"
            for i, r in enumerate(self.rows)
        )
        chosen = self.select(list(reversed(self.rows)), "stratified", [], labels)
        self.assertEqual(len(chosen), 24)
        self.assertEqual(
            [r["germplasm"] for r in chosen],
            ["wild"] * 8 + ["cultivated"] * 8 + ["breeding"] * 8,
        )
        self.assertTrue(all(r["germplasm"] == "unknown" for r in self.rows))

    def test_stratification_does_not_invent_labels(self):
        with self.assertRaisesRegex(ValueError, "eight distinct wild"):
            self.select(self.rows, "stratified", [], "")

    def test_duplicate_biosamples_are_not_independent_accessions(self):
        rows = [ena_row(1, "SAMN1"), ena_row(2, "SAMN1")]
        with self.assertRaisesRegex(ValueError, "lane merging"):
            self.select(rows, "manual", [r["run_accession"] for r in rows], "")

    def test_malformed_or_unpaired_files_are_rejected(self):
        for field, value in [
            ("fastq_md5", "bad;bad"),
            ("fastq_bytes", "0;200"),
            ("fastq_ftp", self.rows[0]["fastq_ftp"].split(";")[0]),
            ("fastq_ftp", self.rows[0]["fastq_ftp"].replace("_2.", "_1.")),
        ]:
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                row = dict(self.rows[0], **{field: value})
                self.select([row], "manual", [row["run_accession"]], "")

    def test_smoke_and_manual_require_real_runs(self):
        chosen = self.select(self.rows, "smoke", [], "")
        self.assertEqual([r["run_accession"] for r in chosen], ["SRR00000001"])
        with self.assertRaises(ValueError):
            self.select(self.rows, "manual", ["SRR_not_real"], "")

    def test_duplicate_or_unknown_labels_fail(self):
        for labels in [
            "run_accession,germplasm\nSRR00000001,wild\nSRR00000001,breeding",
            "run_accession,germplasm\nSRR00000001,guessed",
            "run_accession,germplasm\nSRR99999999,wild",
        ]:
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                self.select(self.rows, "manual", ["SRR00000001"], labels)


class QCTests(unittest.TestCase):
    def test_missing_and_partial_genotypes_are_not_called_reference(self):
        summarize = functions("summarize_snps")["summarize_snps"]
        content = (
            "##fileformat=VCFv4.2\n"
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tA\tB\n"
            "Chr08\t1\t.\tA\tG\t50\tPASS\t.\tGT:DP\t0/0:10\t./.:.\n"
            "Chr08\t2\t.\tA\tC\t50\tPASS\t.\tDP:GT\t6:0|1\t4:0/.\n"
            "Chr08\t3\t.\tC\tT\t50\tPASS\t.\tGT:DP\t1/1:.\t0/1:8\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.vcf.gz"
            with gzip.open(path, "wt") as target:
                target.write(content)
            result = summarize(path)
            self.assertEqual(result["sites"], 3)
            self.assertEqual(result["ts_tv"], 2)
            a, b = result["samples"]
            self.assertEqual(
                (a["called_sites"], a["nonref_sites"], a["mean_DP_called_SNPs"]),
                (3, 2, 8),
            )
            self.assertEqual((b["called_sites"], b["nonref_sites"]), (1, 1))
            self.assertAlmostEqual(b["missing_fraction"], 2 / 3)
            path.write_bytes(gzip.compress(content.split("Chr08")[0].encode()))
            empty = summarize(path)
            self.assertIsNone(empty["ts_tv"])
            self.assertIsNone(empty["samples"][0]["missing_fraction"])

    def test_filter_presets_preserve_signed_discrepancy(self):
        filters = functions("snp_filters")["snp_filters"]
        source, supplied = dict(filters("source")), dict(filters("supplied-summary"))
        self.assertEqual(source["lowMQRankSum"], "MQRankSum < -12.5")
        self.assertEqual(source["lowReadPosRankSum"], "ReadPosRankSum < -8.0")
        self.assertEqual(source["highSOR"], "SOR > 3.0")
        self.assertEqual(supplied["lowMQRankSum"], "MQRankSum < 12.5")
        self.assertNotIn("highSOR", supplied)


class CommandTests(unittest.IsolatedAsyncioTestCase):
    async def test_joint_call_then_independent_tags_then_pass_selection(self):
        ns = functions("finish_tepary_cohort", "snp_filters")
        commands = []
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            path = output / "sample.g.vcf.gz"
            (output / "sample-qc.json").write_text(
                json.dumps(
                    {
                        "run_accession": "SRR1",
                        "post_dedup_flagstat": {
                            "QC-passed reads": {"total": 10, "mapped": 8}
                        },
                    }
                )
            )

            async def run(command):
                commands.append(list(map(str, command)))
                return "", ""

            async def store_variants(*args):
                return SimpleNamespace(cid="variants-cid", source_samples=["SRR1"])

            async def store_report(*args, **kwargs):
                return None

            async def versions(*args, **kwargs):
                return SimpleNamespace(
                    communicate=AsyncMock(return_value=(b"version", b""))
                )

            ns.update(
                temp_dir=lambda: output,
                run=run,
                store_variants=store_variants,
                store_report=store_report,
                summarize_snps=lambda p: {"samples": [{"run_accession": "SRR1"}]},
                SOURCE_COMMIT="sha",
                REFERENCE_URL="url",
                REFERENCE_MD5="md5",
                ENA_URL="ena",
                hashlib=__import__("hashlib"),
                __file__=str(NOTEBOOK),
                asyncio=SimpleNamespace(
                    create_subprocess_exec=versions, subprocess=asyncio.subprocess
                ),
            )
            ref = SimpleNamespace(
                fetch=AsyncMock(return_value=output / "ref.fa"), cid="ref"
            )
            gvcf = SimpleNamespace(
                fetch=AsyncMock(return_value=path), cid="gvcf", sample_id="SRR1"
            )
            await ns["finish_tepary_cohort"](
                ref, [gvcf], [], "test", "Chr08", "source", True
            )
            tools = [
                c[3] if c[:2] == ["gatk", "--java-options"] else c[1] for c in commands
            ]
            self.assertEqual(
                tools,
                [
                    "CombineGVCFs",
                    "GenotypeGVCFs",
                    "SelectVariants",
                    "VariantFiltration",
                    "view",
                    "index",
                ],
            )
            filtering = next(c for c in commands if "VariantFiltration" in c)
            self.assertEqual(filtering.count("--filter-expression"), 6)
            final = next(c for c in commands if c[:2] == ["bcftools", "view"])
            self.assertIn("PASS", final)
            self.assertIn("MAF>=0.05 && F_MISSING<=0.3", final)
            provenance = json.loads((output / "provenance.json").read_text())
            self.assertFalse(provenance["bqsr"])
            self.assertFalse(provenance["vqsr"])


class PhenotypeTests(unittest.TestCase):
    def setUp(self):
        self.ns = functions(
            "finite_phenotype",
            "inverse_normal",
            "prepare_gwas_phenotypes",
            "association_threshold",
            "merge_lead_loci",
            "overlapping_genes",
        )
        self.manifest = [
            {
                "trait": "growth.Cntrl",
                "treatment": "control",
                "transform": "rank_inverse_normal",
            },
            {"trait": "growth.Drght", "treatment": "drought", "transform": "identity"},
        ]
        self.mapping = [
            {"accession": f"00{i}", "sample_id": f"S{i}", "germplasm": "wild"}
            for i in range(1, 5)
        ]
        self.rows = [
            {"Accession": "001", "growth.Cntrl": "1", "growth.Drght": "2"},
            {"Accession": "002", "growth.Cntrl": "2", "growth.Drght": "NA"},
            {"Accession": "003", "growth.Cntrl": "2", "growth.Drght": "4"},
            {"Accession": "004", "growth.Cntrl": "999", "growth.Drght": "999"},
        ]

    def test_trait_missingness_and_genotype_order(self):
        prepared = self.ns["prepare_gwas_phenotypes"](
            self.rows, self.mapping, self.manifest, ["S3", "S1", "S2"], "wide", 2
        )
        control, drought = prepared["traits"]
        self.assertEqual(control["samples"], ["S3", "S1", "S2"])
        self.assertEqual(control["values"][0], control["values"][2])
        self.assertLess(control["values"][1], 0)
        self.assertEqual(drought["samples"], ["S3", "S1"])
        self.assertEqual(drought["values"], [4, 2])
        self.assertEqual(prepared["phenotype_accessions_without_genotype"], ["004"])
        self.assertEqual(control["values"], self.ns["inverse_normal"]([2, 1, 2]))

    def test_long_replicates_average_before_normalization(self):
        rows = [
            {
                "accession": "001",
                "trait": "growth.Cntrl",
                "treatment": "control",
                "replicate": str(i),
                "value": str(v),
            }
            for i, v in enumerate([1, 3])
        ]
        prepared = self.ns["prepare_gwas_phenotypes"](
            rows, self.mapping, self.manifest, ["S1"], "long", 2
        )
        self.assertEqual(prepared["traits"][0]["raw"], [2])
        self.assertEqual(prepared["traits"][0]["values"], [0])
        self.assertEqual(prepared["traits"][0]["replicates"], [2])
        with self.assertRaisesRegex(ValueError, "unique accession"):
            self.ns["prepare_gwas_phenotypes"](
                rows + rows, self.mapping, self.manifest, ["S1"], "long", 2
            )

    def test_ambiguous_mapping_and_missing_columns_rejected(self):
        for mapping, rows in [
            (self.mapping + self.mapping[:1], self.rows),
            (self.mapping, [{"Accession": "001"}]),
            (self.mapping, self.rows + self.rows[:1]),
        ]:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.ns["prepare_gwas_phenotypes"](
                    rows, mapping, self.manifest, ["S1"], "wide", 2
                )

    def test_bad_values_and_manifest_count_rejected(self):
        for value in ["inf", "-inf", "not_a_number"]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.ns["finite_phenotype"](value)
        with self.assertRaisesRegex(ValueError, "104"):
            self.ns["prepare_gwas_phenotypes"](
                self.rows, self.mapping, self.manifest, ["S1"], "wide"
            )

    def test_rank_symmetry_ties_and_constant_trait(self):
        normalized = self.ns["inverse_normal"]([1, 2, 3])
        self.assertAlmostEqual(normalized[0], -normalized[2])
        self.assertEqual(normalized[1], 0)
        self.assertEqual(self.ns["inverse_normal"]([2, 2, 2]), [0, 0, 0])

    def test_multiple_testing_and_lead_selection(self):
        threshold = self.ns["association_threshold"]
        self.assertEqual(
            threshold(0.05, 100, 104, "per-trait-bonferroni", 1e-8), 0.0005
        )
        self.assertEqual(
            threshold(0.05, 100, 104, "study-bonferroni", 1e-8), 0.05 / 10400
        )
        self.assertEqual(threshold(0.05, 100, 104, "fixed", 1e-8), 1e-8)
        rows = [
            {"variant": str(i), "chromosome": chrom, "position": pos, "p_gemma": p}
            for i, (chrom, pos, p) in enumerate(
                [
                    ("8", 100, 1e-8),
                    ("8", 150, 1e-9),
                    ("1", 100, 1e-7),
                    ("8", 1000, 1e-6),
                ]
            )
        ]
        self.assertEqual(
            [r["variant"] for r in self.ns["merge_lead_loci"](rows, 100)],
            ["1", "2", "3"],
        )

    def test_gene_intersection_is_inclusive_and_distinguishes_empty(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "genes.gff3"
            path.write_text(
                "Chr08\ttest\tgene\t100\t200\t.\t+\t.\tID=gene1;Name=Test\nChr08\ttest\texon\t50\t70\t.\t+\t.\tID=exon1\n"
            )
            self.assertEqual(
                self.ns["overlapping_genes"](path, "8", 200, 200)[0]["gene"], "gene1"
            )
            self.assertEqual(self.ns["overlapping_genes"](path, "8", 201, 220), [])


class LDTests(unittest.TestCase):
    def test_structure_removal_reduces_ancestry_ld(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("Install numpy to run LD checks")
        rng = np.random.default_rng(731)
        ancestry = np.repeat([0.0, 1.0, 2.0], 40)
        pcs = np.column_stack([ancestry, rng.normal(size=(120, 4))])
        # Two markers share ancestry but have independent within-group variation.
        lead = np.clip(ancestry + rng.choice([-0.2, 0, 0.2], size=120), 0, 2)
        other = np.clip(ancestry + rng.choice([-0.2, 0, 0.2], size=120), 0, 2)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "locus.traw"
            path.write_text(
                "CHR SNP CM POS COUNTED ALT "
                + " ".join(f"S{i}" for i in range(120))
                + "\n"
                + "8 lead 0 100 A G "
                + " ".join(map(str, lead))
                + "\n"
                + "8 ancestry 0 100000 A G "
                + " ".join(map(str, other))
                + "\n"
            )
            rows, intervals = functions("lead_ld")["lead_ld"](path, "lead", pcs, 0.6)
            self.assertGreater(rows[1]["raw_r2"], 0.6)
            self.assertLess(rows[1]["adjusted_r2"], 0.6)
            self.assertEqual(intervals["raw"]["span_bp"], 99900)
            self.assertEqual(intervals["adjusted"]["span_bp"], 0)


if __name__ == "__main__":
    unittest.main()
