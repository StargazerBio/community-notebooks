"""Run the real PLINK/GEMMA/EMMAX path on small, explicitly synthetic inputs.

Requires the notebook's numeric libraries plus bcftools, PLINK 1.9 and GEMMA
on PATH, Linux x86-64, and network access for the pinned official EMMAX binary.
No SDK, cloud account, reference download or study data are used. For example:
`python ci/smoke_tepary_gwas.py /tmp/tepary-gwas-smoke`.
"""

import ast
import asyncio
import hashlib
import json
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np
from test_tepary import NOTEBOOK, functions


async def main(destination: Path):
    destination.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(8217)
    samples = [f"S{i:03d}" for i in range(60)]
    vcf = destination / "synthetic.vcf"
    causal = None
    with vcf.open("w") as target:
        target.write(
            '##fileformat=VCFv4.2\n##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
        )
        for chrom in range(1, 12):
            target.write(f"##contig=<ID=Chr{chrom:02d},length=10000000>\n")
        target.write(
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t"
            + "\t".join(samples)
            + "\n"
        )
        for chrom in range(1, 12):
            for marker in range(300):
                genotypes = rng.binomial(2, rng.uniform(0.15, 0.45), len(samples))
                if chrom == 8 and marker == 100:
                    causal = genotypes.copy()
                calls = [
                    "0/0" if g == 0 else "0/1" if g == 1 else "1/1" for g in genotypes
                ]
                target.write(
                    f"Chr{chrom:02d}\t{1000 + marker * 1000}\t.\tA\tC\t60\tPASS\t.\tGT\t"
                    + "\t".join(calls)
                    + "\n"
                )
    phenotypes = destination / "synthetic-phenotypes.csv"
    phenotypes.write_text(
        "Accession,growth.Cntrl,growth.Drght\n"
        + "".join(
            f"A{i:03d},{rng.normal():.8g},{float(causal[i]) * 8 + rng.normal(scale=0.3):.8g}\n"
            if i < 45
            else f"A{i:03d},{rng.normal():.8g},NA\n"
            for i in range(len(samples))
        )
    )
    mapping = destination / "synthetic-map.csv"
    mapping.write_text(
        "accession,sample_id,germplasm\n"
        + "".join(
            f"A{i:03d},{s},{('wild', 'cultivated', 'breeding')[i % 3]}\n"
            for i, s in enumerate(samples)
        )
    )
    manifest = destination / "synthetic-traits.csv"
    manifest.write_text(
        "trait,treatment,measurement,day,transform\ngrowth.Cntrl,control,growth,14,rank_inverse_normal\ngrowth.Drght,drought,growth,14,rank_inverse_normal\n"
    )
    gff = destination / "synthetic.gff3"
    gff.write_text(
        "##gff-version 3\nChr08\tsynthetic\tgene\t100000\t102000\t.\t+\t.\tID=SYNTHETIC_GENE\n"
    )
    tree = ast.parse(NOTEBOOK.read_text())
    names = [
        n.name
        for n in tree.body
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    ns = functions(*names)
    ns.update(
        hashlib=hashlib,
        json=json,
        shutil=shutil,
        tarfile=tarfile,
        urllib=__import__("urllib"),
        BUILD="Frijol_Bayo.gnm1.QH8L",
        SOURCE_COMMIT="synthetic-tool-smoke",
        __file__=str(NOTEBOOK),
    )
    artifacts = destination / "artifacts"
    artifacts.mkdir(exist_ok=True)

    class LocalAsset:
        def __init__(self, path, **kwargs):
            self.path = Path(path)
            self.cid = hashlib.sha256(self.path.read_bytes()).hexdigest()
            self.__dict__.update(kwargs)

        async def fetch(self):
            return self.path

    async def store_report(path, kind, **metadata):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        stored = artifacts / digest / path.name
        stored.parent.mkdir(exist_ok=True)
        shutil.copyfile(path, stored)
        return LocalAsset(stored)

    async def run(command):
        print("RUN", command[0], flush=True)
        process = await asyncio.create_subprocess_exec(
            *map(str, command),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await process.communicate()
        if process.returncode:
            raise RuntimeError(
                f"Command {command} failed:\n{stdout.decode()}\n{stderr.decode()}"
            )
        return stdout.decode(), stderr.decode()

    ns.update(
        store_report=store_report,
        run=run,
        temp_dir=lambda: Path(tempfile.mkdtemp(dir=destination)),
    )
    result = await ns["tepary_gwas"](
        variants=LocalAsset(vcf, build=ns["BUILD"]),
        phenotypes=LocalAsset(phenotypes),
        sample_map=LocalAsset(mapping),
        trait_manifest=LocalAsset(manifest),
        gff=LocalAsset(gff),
        expected_traits=2,
        threshold_method="fixed",
        fixed_p=1e-5,
        ld_window=500000,
        min_samples=20,
    )
    with tarfile.open(result.path) as archive:
        summary = json.load(archive.extractfile("analysis/summary.json"))
        loci = json.load(archive.extractfile("analysis/loci.json"))
    assert summary["actual"]["traits_tested"] == 2
    assert summary["actual"]["min_trait_n"] == 45
    assert summary["actual"]["max_trait_n"] == 60
    assert any(l["chromosome"] == "8" and l["trait"] == "growth.Drght" for l in loci), (
        loci
    )
    print(
        "PASS: synthetic real-tool GWAS, two traits (N=60/45), chromosome 8 signal, LD and GFF reports."
    )
    print("Synthetic output:", result.path)


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1]).resolve()))
