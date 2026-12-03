# /// script
# requires-python = ">=3.14"
# dependencies = ["flyte", "marimo", "stargazer-bio", "numpy", "scipy", "pandas", "matplotlib"]
#
# [tool.pixi.workspace]
# channels = ["conda-forge", "bioconda"]
# platforms = ["linux-64"]
#
# [tool.pixi.dependencies]
# python = "3.14.*"
# gatk4 = "==4.2.5.0"
# bwa = "==0.7.19"
# samtools = "1.21.*"
# sambamba = "1.0.*"
# bcftools = "1.21.*"
# fastp = "==0.23.4"
# plink = "1.90b6.21.*"
# gemma = "0.98.5.*"
#
# [tool.pixi.pypi-dependencies]
# stargazer-bio = { path = "/stargazer" }
#
# [tool.stargazer]
# owners = ["maintainers"]
# ///
"""### Tepary bean resequencing: a raw-read callset workflow without truth sets.

Resequencing, phenotype preparation, structure, GEMMA/EMMAX association and
structure-adjusted locus analysis for doi:10.64898/2026.11.24.768977.
Unavailable study data are explicit inputs; no study results are fabricated.
"""

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")

with app.setup:
    import asyncio
    import csv
    import gzip
    import hashlib
    import io
    import json
    import math
    import re
    import shutil
    import tarfile
    import urllib.parse
    import urllib.request
    from pathlib import Path
    from statistics import NormalDist

    import flyte
    import marimo as mo
    from stargazer import R1, R2, Alignment, Reference, Variants
    from stargazer.assets import (
        AlignerIndex,
        AlignmentIndex,
        Asset,
        ReferenceIndex,
        SequenceDict,
        VariantsIndex,
    )
    from stargazer.config import STARGAZER_ENV_VARS, STARGAZER_SECRETS
    from stargazer.images import notebook_image
    from stargazer.notebooks import notebook_env
    from stargazer.notebooks.ui import dispatch, run_location
    from stargazer.utils import run, temp_dir

    main_name = "Tepary resequencing"
    main_description = "Tepary resequencing through phenotype preparation, GEMMA/EMMAX GWAS and structure-adjusted loci."
    main_env = notebook_env.clone_with(
        name="notebook", resources=flyte.Resources(cpu=2, memory="4Gi")
    )
    tepary_env = flyte.TaskEnvironment(
        name="tepary",
        image=notebook_image(__file__, "stargazer-tepary"),
        resources=flyte.Resources(cpu=4, memory="24Gi", disk="100Gi"),
        env_vars=STARGAZER_ENV_VARS,
        secrets=STARGAZER_SECRETS,
    )
    gwas_env = tepary_env.clone_with(
        name="tepary-gwas",
        resources=flyte.Resources(cpu=4, memory="48Gi", disk="500Gi"),
    )
    BUILD = "Frijol_Bayo.gnm1.QH8L"
    REFERENCE_URL = (
        "https://data.legumeinfo.org/Phaseolus/acutifolius/genomes/"
        "Frijol_Bayo.gnm1.QH8L/phaac.Frijol_Bayo.gnm1.QH8L.genome_main.fna.gz"
    )
    REFERENCE_MD5 = "7bf20c71a9e97bf0410ffc007ea54743"
    SOURCE_COMMIT = "10d04d88f0ef5249d7d356127ba2dca558defcce"
    ENA_URL = (
        "https://www.ebi.ac.uk/ena/portal/api/filereport?"
        + urllib.parse.urlencode(
            {
                "accession": "PRJNA1119990",
                "result": "read_run",
                "format": "tsv",
                "fields": "run_accession,sample_accession,sample_alias,scientific_name,library_strategy,library_layout,fastq_ftp,fastq_md5,fastq_bytes",
            }
        )
    )
    # Orchestration waits for child tasks; it must leave their CPU and memory available.
    workflow_env = flyte.TaskEnvironment(
        name="tepary-workflow",
        image=tepary_env.image,
        resources=flyte.Resources(cpu=0.25, memory="512Mi"),
        env_vars=STARGAZER_ENV_VARS,
        secrets=STARGAZER_SECRETS,
        depends_on=[tepary_env],
    )



@app.function
def fetch_run_metadata() -> list[dict[str, str]]:
    """Read only ENA metadata; opening the notebook never downloads reads."""
    with urllib.request.urlopen(ENA_URL, timeout=60) as response:
        rows = list(
            csv.DictReader(io.StringIO(response.read().decode()), delimiter="\t")
        )
    return sorted(
        (
            r
            for r in rows
            if r["library_strategy"] == "WGS"
            and r["library_layout"] == "PAIRED"
            and r["scientific_name"] == "Phaseolus acutifolius"
        ),
        key=lambda r: r["run_accession"],
    )


@app.function
def select_runs(
    rows: list[dict[str, str]],
    mode: str,
    selected: list[str],
    labels_csv: str,
) -> list[dict[str, str]]:
    """Validate paired ENA files and choose distinct biological accessions.

    A curated CSV may map run_accession to wild/cultivated/breeding. Never
    infer germplasm class from sequencing order or a sample alias.
    """
    labels = {}
    if labels_csv.strip():
        for row in csv.DictReader(io.StringIO(labels_csv.strip())):
            rid, group = row.get("run_accession", ""), row.get("germplasm", "")
            if rid in labels or group not in {
                "wild",
                "cultivated",
                "breeding",
                "weedy",
            }:
                raise ValueError(
                    "Labels need unique run_accession and a valid germplasm class."
                )
            labels[rid] = group
    by_id = {r["run_accession"]: r for r in rows}
    if set(labels) - by_id.keys():
        raise ValueError("Labels contain runs outside the ENA panel.")
    if mode == "stratified":
        selected = []
        used = set()
        for group in ("wild", "cultivated", "breeding"):
            candidates = sorted(r for r in labels if labels[r] == group)
            group_runs = []
            for rid in candidates:
                sample = by_id[rid]["sample_accession"]
                if sample and sample not in used:
                    used.add(sample)
                    group_runs.append(rid)
                if len(group_runs) == 8:
                    break
            if len(group_runs) != 8:
                raise ValueError(
                    f"Supply labels for at least eight distinct {group} accessions."
                )
            selected.extend(group_runs)
    elif mode == "smoke":
        selected = sorted(selected or list(by_id))[:1]
    elif mode != "manual":
        raise ValueError("Choose smoke, manual or stratified mode.")
    if (
        not selected
        or len(selected) != len(set(selected))
        or set(selected) - by_id.keys()
    ):
        raise ValueError("Select unique runs from the ENA table.")
    chosen, samples = [], set()
    for rid in selected:
        row = dict(by_id[rid])
        sample = row["sample_accession"]
        if not sample or sample in samples:
            raise ValueError(
                "Select one run per BioSample; multi-run accessions require lane merging first."
            )
        samples.add(sample)
        files = row["fastq_ftp"].split(";")
        md5s = row["fastq_md5"].split(";")
        sizes = row["fastq_bytes"].split(";")
        if not (len(files) == len(md5s) == len(sizes) == 2):
            raise ValueError(f"{rid}: need exactly two ENA FASTQs, MD5s and sizes.")
        for mate, (url, digest, size) in enumerate(zip(files, md5s, sizes), 1):
            if (
                not url.startswith("ftp.sra.ebi.ac.uk/")
                or not url.endswith(f"_{mate}.fastq.gz")
                or not re.fullmatch(r"[0-9a-f]{32}", digest)
                or int(size) <= 0
            ):
                raise ValueError(f"{rid}: invalid ENA paired-file metadata.")
        row["germplasm"] = labels.get(rid, "unknown")
        chosen.append(row)
    return chosen


@app.function
def snp_filters(preset: str) -> list[tuple[str, str]]:
    """Failure expressions, with source discrepancies kept visible."""
    if preset == "source":
        return [
            ("lowQD", "QD < 2.0"),
            ("highFS", "FS > 60.0"),
            ("lowMQ", "MQ < 40.0"),
            ("highSOR", "SOR > 3.0"),
            ("lowMQRankSum", "MQRankSum < -12.5"),
            ("lowReadPosRankSum", "ReadPosRankSum < -8.0"),
        ]
    if preset == "supplied-summary":
        return [
            ("lowQD", "QD < 2.0"),
            ("highFS", "FS > 60.0"),
            ("lowMQ", "MQ < 40.0"),
            ("lowMQRankSum", "MQRankSum < 12.5"),
            ("lowReadPosRankSum", "ReadPosRankSum < 8.0"),
        ]
    raise ValueError("Unknown hard-filter preset.")


@app.function
def download_checked(url: str, destination: Path, md5: str) -> None:
    """Stream to disk, checking the complete compressed file before use."""
    digest = hashlib.md5()
    try:
        with (
            urllib.request.urlopen(url, timeout=120) as source,
            destination.open("wb") as target,
        ):
            while block := source.read(1024 * 1024):
                digest.update(block)
                target.write(block)
        if digest.hexdigest() != md5:
            raise ValueError(f"MD5 mismatch for {url}")
    except Exception:
        destination.unlink(missing_ok=True)
        raise


@app.function
async def command_to_file(command: list[str], output: Path) -> None:
    """Stream large SAM output rather than retaining it in notebook memory."""
    with (
        output.open("wb") as target,
        output.with_suffix(".stderr").open("wb") as errors,
    ):
        process = await asyncio.create_subprocess_exec(
            *map(str, command), stdout=target, stderr=errors
        )
        code = await process.wait()
    if code:
        raise RuntimeError(
            f"{command[0]} failed ({code}): {output.with_suffix('.stderr').read_text()[-4000:]}"
        )


@app.function
async def store_report(path: Path, kind: str, **metadata: str) -> Asset:
    """Persist a report with graph links without introducing a new SDK type."""
    return await Asset.store(path, keyvalues={"asset": kind, **metadata})


@app.function
@tepary_env.task
async def prepare_tepary_reference() -> Reference:
    """Stage the checked mirror, retaining .fai, dictionary and BWA companions."""
    output = temp_dir()
    compressed = output / "reference.fa.gz"
    await asyncio.to_thread(download_checked, REFERENCE_URL, compressed, REFERENCE_MD5)
    fasta = output / "Frijol_Bayo.fa"
    with gzip.open(compressed, "rb") as source, fasta.open("wb") as target:
        shutil.copyfileobj(source, target)
    ref = await Reference.store(fasta, build=BUILD)
    await run(["samtools", "faidx", fasta])
    await run(
        [
            "gatk",
            "CreateSequenceDictionary",
            "-R",
            fasta,
            "-O",
            fasta.with_suffix(".dict"),
        ]
    )
    await run(["bwa", "index", fasta])
    await ReferenceIndex.store(
        Path(str(fasta) + ".fai"), build=BUILD, tool="samtools", companion_of=ref.cid
    )
    await SequenceDict.store(
        fasta.with_suffix(".dict"), build=BUILD, tool="gatk", companion_of=ref.cid
    )
    for extension in (".amb", ".ann", ".bwt", ".pac", ".sa"):
        await AlignerIndex.store(
            Path(str(fasta) + extension),
            build=BUILD,
            aligner="bwa",
            companion_of=ref.cid,
        )
    return ref


@app.function
async def store_variants(
    path: Path,
    ref: Reference,
    sample: str,
    caller: str,
    sources: list[str],
    samples: list[str],
    kind: str = "vcf",
) -> Variants:
    """Store a compressed VCF and its tabix companion together."""
    vcf = await Variants.store(
        path,
        sample_id=sample,
        build=ref.build,
        caller=caller,
        variant_type=kind,
        source_cids=sources,
        source_samples=samples,
    )
    await VariantsIndex.store(
        Path(str(path) + ".tbi"), sample_id=sample, companion_of=vcf.cid
    )
    return vcf


@app.function
@tepary_env.task
async def call_tepary_sample(
    ref: Reference, row: dict[str, str], interval: str
) -> Variants:
    """Checked raw reads → fastp → BWA-MEM → sambamba dedup → diploid GVCF.

    Entire run downloads and full-reference alignment also happen in smoke
    mode; only HaplotypeCaller is restricted. No BQSR is performed.
    """
    output = temp_dir()
    rid = row["run_accession"]
    ref_path = await ref.fetch()
    raw_paths = [output / f"{rid}_{mate}.fastq.gz" for mate in (1, 2)]
    for url, md5, path in zip(
        row["fastq_ftp"].split(";"), row["fastq_md5"].split(";"), raw_paths
    ):
        await asyncio.to_thread(download_checked, "https://" + url, path, md5)
    raw1 = await R1.store(
        raw_paths[0],
        sample_id=rid,
        sequencing_platform="ILLUMINA",
        keyvalues={"bioproject": "PRJNA1119990", "biosample": row["sample_accession"]},
    )
    raw2 = await R2.store(
        raw_paths[1], sample_id=rid, mate_cid=raw1.cid, sequencing_platform="ILLUMINA"
    )
    clean = [output / f"clean_{mate}.fastq.gz" for mate in (1, 2)]
    await run(
        [
            "fastp",
            "--in1",
            raw_paths[0],
            "--in2",
            raw_paths[1],
            "--out1",
            clean[0],
            "--out2",
            clean[1],
            "--thread",
            4,
            "--json",
            output / "fastp.json",
            "--html",
            output / "fastp.html",
        ]
    )
    sam = output / "aligned.sam"
    await command_to_file(
        [
            "bwa",
            "mem",
            "-M",
            "-t",
            "4",
            "-R",
            rf"@RG\tID:{rid}\tSM:{rid}\tPL:ILLUMINA",
            ref_path,
            *clean,
        ],
        sam,
    )
    sorted_bam, dedup_bam = output / "sorted.bam", output / "dedup.bam"
    await run(["samtools", "sort", "-@", 4, "-m", "2G", "-o", sorted_bam, sam])
    sam.unlink()
    await run(["sambamba", "markdup", "-t", 4, "-r", sorted_bam, dedup_bam])
    await run(["samtools", "index", dedup_bam])
    alignment = await Alignment.store(
        dedup_bam,
        sample_id=rid,
        sorted="coordinate",
        duplicates_marked=True,
        bqsr_applied=False,
        tool="sambamba",
        reference_cid=ref.cid,
        source_cid=raw1.cid,
    )
    await AlignmentIndex.store(
        Path(str(dedup_bam) + ".bai"), sample_id=rid, companion_of=alignment.cid
    )
    gvcf_path = output / f"{rid}.g.vcf.gz"
    region_args = ["-L", interval] if interval else []
    await run(
        [
            "gatk",
            "--java-options",
            "-Xmx16g",
            "HaplotypeCaller",
            "-R",
            ref_path,
            "-I",
            dedup_bam,
            "-O",
            gvcf_path,
            "-ERC",
            "GVCF",
            "--sample-ploidy",
            2,
            "--max-alternate-alleles",
            6,
            "--max-genotype-count",
            1024,
            "--native-pair-hmm-threads",
            4,
            *region_args,
        ]
    )
    gvcf = await store_variants(
        gvcf_path, ref, rid, "tepary_haplotype_caller", [alignment.cid], [rid], "gvcf"
    )
    flags, _ = await run(["samtools", "flagstat", "-O", "json", dedup_bam])
    coverage, _ = await run(["samtools", "coverage", dedup_bam])
    coverage_rows = list(csv.DictReader(io.StringIO(coverage), delimiter="\t"))
    length = sum(int(r["endpos"]) - int(r["startpos"]) + 1 for r in coverage_rows)
    depth = sum(
        (int(r["endpos"]) - int(r["startpos"]) + 1) * float(r["meandepth"])
        for r in coverage_rows
    )
    fastp_qc = json.loads((output / "fastp.json").read_text())["summary"]
    qc = {
        "run_accession": rid,
        "biosample": row["sample_accession"],
        "germplasm": row["germplasm"],
        "raw_read1_cid": raw1.cid,
        "raw_read2_cid": raw2.cid,
        "alignment_cid": alignment.cid,
        "gvcf_cid": gvcf.cid,
        "reads_before": fastp_qc["before_filtering"]["total_reads"],
        "reads_after": fastp_qc["after_filtering"]["total_reads"],
        "post_dedup_flagstat": json.loads(flags),
        "mean_depth_full_reference": depth / length if length else None,
    }
    qc_path = output / "sample-qc.json"
    qc_path.write_text(json.dumps(qc, indent=2))
    await store_report(
        qc_path, "tepary_sample_qc", companion_of=gvcf.cid, sample_id=rid
    )
    await store_report(
        output / "fastp.json", "tepary_fastp_qc", companion_of=gvcf.cid, sample_id=rid
    )
    (output / "coverage.tsv").write_text(coverage)
    await store_report(
        output / "coverage.tsv", "tepary_coverage", companion_of=gvcf.cid, sample_id=rid
    )
    return gvcf


@app.function
def summarize_snps(path: Path) -> dict:
    """Stream final biallelic SNPs; missing genotypes never count as reference."""
    opener = gzip.open if path.suffix == ".gz" else open
    transitions, transversions, sites = 0, 0, 0
    samples, called, nonref, depth_sum, depth_n = [], [], [], [], []
    with opener(path, "rt") as source:
        for line in source:
            if line.startswith("##"):
                continue
            fields = line.rstrip().split("\t")
            if line.startswith("#CHROM"):
                samples = fields[9:]
                called, nonref, depth_sum, depth_n = (
                    [0] * len(samples) for _ in range(4)
                )
                continue
            if not line.strip():
                continue
            sites += 1
            pair = fields[3].upper() + fields[4].upper()
            if pair in {"AG", "GA", "CT", "TC"}:
                transitions += 1
            else:
                transversions += 1
            keys = fields[8].split(":")
            for i, value in enumerate(fields[9:]):
                fmt = dict(zip(keys, value.split(":")))
                alleles = re.split(r"[/|]", fmt.get("GT", "."))
                if "." in alleles:
                    continue
                called[i] += 1
                nonref[i] += any(a != "0" for a in alleles)
                if fmt.get("DP", ".") != ".":
                    depth_sum[i] += int(fmt["DP"])
                    depth_n[i] += 1
    return {
        "sites": sites,
        "transitions": transitions,
        "transversions": transversions,
        "ts_tv": transitions / transversions if transversions else None,
        "samples": [
            {
                "run_accession": s,
                "called_sites": called[i],
                "nonref_sites": nonref[i],
                "missing_fraction": 1 - called[i] / sites if sites else None,
                "mean_DP_called_SNPs": depth_sum[i] / depth_n[i]
                if depth_n[i]
                else None,
            }
            for i, s in enumerate(samples)
        ],
    }


@app.function
@tepary_env.task
async def finish_tepary_cohort(
    ref: Reference,
    gvcfs: list[Variants],
    rows: list[dict[str, str]],
    cohort_id: str,
    interval: str,
    preset: str,
    population_filters: bool,
) -> Variants:
    """Joint genotype, retain PASS biallelic SNPs, and persist auditable QC."""
    output = temp_dir()
    ref_path = await ref.fetch()
    paths = [await g.fetch() for g in gvcfs]
    combined, raw = output / "combined.g.vcf.gz", output / "joint.vcf.gz"
    await run(
        [
            "gatk",
            "--java-options",
            "-Xmx16g",
            "CombineGVCFs",
            "-R",
            ref_path,
            *[arg for p in paths for arg in ("-V", p)],
            "-O",
            combined,
        ]
    )
    await run(
        [
            "gatk",
            "--java-options",
            "-Xmx16g",
            "GenotypeGVCFs",
            "-R",
            ref_path,
            "-V",
            combined,
            "-O",
            raw,
        ]
    )
    joint = await store_variants(
        raw,
        ref,
        cohort_id,
        "tepary_joint_genotyping",
        [g.cid for g in gvcfs],
        [g.sample_id for g in gvcfs],
    )
    snps, tagged, final = (
        output / "snps.vcf.gz",
        output / "tagged.vcf.gz",
        output / f"{cohort_id}.snps.vcf.gz",
    )
    await run(
        [
            "gatk",
            "SelectVariants",
            "-R",
            ref_path,
            "-V",
            raw,
            "--select-type-to-include",
            "SNP",
            "--restrict-alleles-to",
            "BIALLELIC",
            "-O",
            snps,
        ]
    )
    expressions = snp_filters(preset)
    await run(
        [
            "gatk",
            "VariantFiltration",
            "-R",
            ref_path,
            "-V",
            snps,
            "-O",
            tagged,
            *[
                arg
                for name, expr in expressions
                for arg in ("--filter-name", name, "--filter-expression", expr)
            ],
        ]
    )
    population_args = (
        ["-i", "MAF>=0.05 && F_MISSING<=0.3"] if population_filters else []
    )
    await run(
        [
            "bcftools",
            "view",
            "-f",
            "PASS",
            "-m2",
            "-M2",
            "-v",
            "snps",
            *population_args,
            "-Oz",
            "-o",
            final,
            tagged,
        ]
    )
    await run(["bcftools", "index", "-t", final])
    result = await store_variants(
        final,
        ref,
        cohort_id,
        "tepary_hard_filter",
        [joint.cid],
        [g.sample_id for g in gvcfs],
    )
    tagged_asset = await store_variants(
        tagged, ref, cohort_id, "tepary_filter_tags", [joint.cid], result.source_samples
    )
    summary = summarize_snps(final)
    qc_rows = []
    for gvcf, gpath in zip(gvcfs, paths):
        row = json.loads((gpath.parent / "sample-qc.json").read_text())
        stats = next(
            s for s in summary["samples"] if s["run_accession"] == gvcf.sample_id
        )
        flags = row.pop("post_dedup_flagstat")["QC-passed reads"]
        row.update(stats)
        row["post_dedup_reads"] = flags["total"]
        row["post_dedup_mapped_reads"] = flags["mapped"]
        qc_rows.append(row)
    qc_file = output / "per-sample-qc.tsv"
    with qc_file.open("w", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(qc_rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(qc_rows)
    await store_report(qc_file, "tepary_cohort_qc", companion_of=result.cid)
    versions = {}
    for tool, args in {
        "gatk": ["--version"],
        "bwa": [],
        "samtools": ["--version"],
        "sambamba": ["--version"],
        "bcftools": ["--version"],
        "fastp": ["--version"],
    }.items():
        process = await asyncio.create_subprocess_exec(
            tool, *args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
        )
        stdout, stderr = await process.communicate()
        versions[tool] = (stdout + stderr).decode(errors="replace")[:6000]
    provenance = {
        "paper": "https://doi.org/10.64898/2026.11.24.768977",
        "source_commit": SOURCE_COMMIT,
        "reference_url": REFERENCE_URL,
        "reference_md5": REFERENCE_MD5,
        "reference_cid": ref.cid,
        "ena_metadata_url": ENA_URL,
        "runs": rows,
        "interval": interval or "whole reference",
        "bqsr": False,
        "vqsr": False,
        "filters": expressions,
        "filter_preset": preset,
        "population_filters": population_filters,
        "tool_versions": versions,
        "joint_vcf_cid": joint.cid,
        "tagged_vcf_cid": tagged_asset.cid,
        "final_vcf_cid": result.cid,
        "notebook_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "summary": summary,
        "adaptations": [
            "BWA 0.7.19 replaces paper 0.7.17 (old Bioconda zlib conflicts with Python 3.14)",
            "fastp defaults, not batch-specific upstream trimming/dedup parameters",
            "sambamba duplicate removal; upstream also documents Picard marking and unique-mapping alternatives",
            "independent filter tags; missing annotations follow GATK defaults (not a failure)",
        ],
    }
    provenance_path = output / "provenance.json"
    provenance_path.write_text(json.dumps(provenance, indent=2))
    await store_report(provenance_path, "tepary_provenance", companion_of=result.cid)
    return result


@app.function
@workflow_env.task
async def tepary_resequencing(
    rows: list[dict[str, str]],
    mode: str,
    interval: str,
    cohort_id: str,
    preset: str = "source",
    population_filters: bool = False,
) -> Variants:
    """Run at most two samples concurrently, then joint genotype this exact panel."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", cohort_id):
        raise ValueError(
            "Use a cohort ID of 1–64 letters, digits, underscores or hyphens."
        )
    snp_filters(preset)
    if mode not in {"smoke", "manual", "stratified"}:
        raise ValueError("Choose smoke, manual or stratified mode.")
    if mode == "stratified" and (
        len(rows) != 24
        or any(
            sum(r.get("germplasm") == group for r in rows) != 8
            for group in ("wild", "cultivated", "breeding")
        )
    ):
        raise ValueError(
            "Stratified mode requires eight wild, cultivated and breeding accessions each."
        )
    rows = select_runs(
        rows,
        "manual",
        [r["run_accession"] for r in rows],
        "\n".join(
            ["run_accession,germplasm"]
            + [
                f"{r['run_accession']},{r['germplasm']}"
                for r in rows
                if r.get("germplasm") != "unknown"
            ]
        ),
    )
    if mode == "smoke" and (len(rows) != 1 or not interval):
        raise ValueError("Smoke mode needs one run and an explicit reference interval.")
    ref = await prepare_tepary_reference()
    if interval:
        ref_path = await ref.fetch()
        contigs = {
            f[0]: int(f[1])
            for line in Path(str(ref_path) + ".fai").read_text().splitlines()
            if (f := line.split("\t"))
        }
        match = re.fullmatch(r"([^:]+)(?::([0-9]+)-([0-9]+))?", interval)
        if not match or match[1] not in contigs:
            raise ValueError(
                "Interval must use a contig in this reference, e.g. Chr08:1-1000000."
            )
        if match[2] and not 1 <= int(match[2]) <= int(match[3]) <= contigs[match[1]]:
            raise ValueError(
                "Interval coordinates must lie within the reference contig."
            )
    gvcfs = []
    for start in range(0, len(rows), 2):
        gvcfs.extend(
            await asyncio.gather(
                *[
                    call_tepary_sample(ref=ref, row=r, interval=interval)
                    for r in rows[start : start + 2]
                ]
            )
        )
    return await finish_tepary_cohort(
        ref=ref,
        gvcfs=gvcfs,
        rows=rows,
        cohort_id=cohort_id,
        interval=interval,
        preset=preset,
        population_filters=population_filters,
    )


@app.function
def read_csv_records(path: Path) -> list[dict[str, str]]:
    """Read an explicit CSV/TSV schema, preserving accession IDs as strings."""
    with path.open(newline="", encoding="utf-8-sig") as source:
        return list(
            csv.DictReader(source, delimiter="\t" if path.suffix == ".tsv" else ",")
        )


@app.function
def finite_phenotype(value: str) -> float | None:
    """Missing values remain missing; malformed or infinite values are errors."""
    if str(value).strip().lower() in {"", "na", "nan", ".", "none"}:
        return None
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(
            "Phenotypes must be finite numbers or explicit missing values."
        )
    return number


@app.function
def inverse_normal(values: list[float], offset: float = 0.5) -> list[float]:
    """Average tied ranks, then Φ⁻¹((rank-offset)/(n+1-2*offset))."""
    if not 0 <= offset < 1 or not values or not all(math.isfinite(x) for x in values):
        raise ValueError("Need finite values and a rank offset in [0,1).")
    order = sorted(range(len(values)), key=values.__getitem__)
    transformed = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        rank = (start + 1 + end) / 2
        score = NormalDist().inv_cdf((rank - offset) / (len(values) + 1 - 2 * offset))
        for index in order[start:end]:
            transformed[index] = score
        start = end
    return transformed


@app.function
def prepare_gwas_phenotypes(
    phenotype_rows: list[dict[str, str]],
    mapping: list[dict[str, str]],
    manifest: list[dict[str, str]],
    genotype_ids: list[str],
    layout: str,
    expected_traits: int = 104,
    offset: float = 0.5,
) -> dict:
    """Validate schemas, average biological replicates if supplied, align traits.

    Wide input: Accession + columns named by manifest.trait. Long input:
    accession,trait,treatment,replicate,value (optional batch). Each long
    trait ID includes treatment/day, as declared in the explicit manifest.
    Rank normalization is performed after matching genotyped accessions.
    """
    if not manifest or expected_traits and len(manifest) != expected_traits:
        raise ValueError(
            f"Trait manifest needs {expected_traits or 'one or more'} entries."
        )
    traits = [r.get("trait", "") for r in manifest]
    if len(set(traits)) != len(traits) or any(not t or t.strip() != t for t in traits):
        raise ValueError(
            "Manifest trait IDs must be unique nonempty strings without surrounding whitespace."
        )
    for row in manifest:
        if row.get("treatment") not in {"control", "drought"} or row.get(
            "transform"
        ) not in {"rank_inverse_normal", "identity"}:
            raise ValueError(
                "Each trait needs control/drought treatment and rank_inverse_normal/identity transform."
            )
    if not mapping or any(
        not r.get("accession")
        or not r.get("sample_id")
        or r.get("germplasm")
        not in {"wild", "weedy", "cultivated", "breeding", "unknown"}
        for r in mapping
    ):
        raise ValueError(
            "Mapping requires accession,sample_id,germplasm; unknown is an explicit class."
        )
    if len({r["accession"] for r in mapping}) != len(mapping) or len(
        {r["sample_id"] for r in mapping}
    ) != len(mapping):
        raise ValueError(
            "Accession mapping must be one-to-one; merge sequencing lanes before association."
        )
    by_accession = {r["accession"]: r for r in mapping}
    by_sample = {r["sample_id"]: r for r in mapping}
    if (
        len(set(genotype_ids)) != len(genotype_ids)
        or set(genotype_ids) - by_sample.keys()
    ):
        raise ValueError("Every genotype sample needs a unique mapping entry.")
    if not phenotype_rows or layout not in {"wide", "long"}:
        raise ValueError("Supply nonempty wide or long phenotype data.")
    measurements, seen, accessions = {}, set(), set()
    manifest_by_id = {r["trait"]: r for r in manifest}
    for row in phenotype_rows:
        accession = row.get("Accession" if layout == "wide" else "accession", "")
        if accession not in by_accession:
            raise ValueError(f"Phenotype accession {accession!r} has no mapping entry.")
        accessions.add(accession)
        if layout == "wide":
            if accession in seen or set(traits) - row.keys():
                raise ValueError(
                    "Wide input requires one row per Accession and every manifest trait column."
                )
            seen.add(accession)
            pairs = [(trait, row[trait]) for trait in traits]
        else:
            trait = row.get("trait", "")
            if (
                trait not in manifest_by_id
                or row.get("treatment") != manifest_by_id[trait]["treatment"]
            ):
                raise ValueError(
                    "Long phenotype trait/treatment must match the manifest."
                )
            key = (accession, trait, row.get("batch", ""), row.get("replicate", ""))
            if not key[-1] or key in seen or "value" not in row:
                raise ValueError(
                    "Long data require unique accession/trait/batch/replicate and a value column."
                )
            seen.add(key)
            pairs = [(trait, row["value"])]
        for trait, value in pairs:
            number = finite_phenotype(value)
            if number is not None:
                measurements.setdefault((accession, trait), []).append(number)
    prepared = []
    for spec in manifest:
        trait = spec["trait"]
        samples, raw, replicate_counts = [], [], []
        for sample in genotype_ids:
            values = measurements.get((by_sample[sample]["accession"], trait), [])
            if values:
                samples.append(sample)
                raw.append(sum(values) / len(values))
                replicate_counts.append(len(values))
        normalized = (
            inverse_normal(raw, offset)
            if raw and spec["transform"] == "rank_inverse_normal"
            else raw
        )
        prepared.append(
            {
                "spec": spec,
                "samples": samples,
                "raw": raw,
                "values": normalized,
                "replicates": replicate_counts,
            }
        )
    return {
        "traits": prepared,
        "mapping": by_sample,
        "phenotype_accessions_without_genotype": sorted(
            accessions - {by_sample[s]["accession"] for s in genotype_ids}
        ),
        "genotypes_without_any_phenotype": [
            s for s in genotype_ids if by_sample[s]["accession"] not in accessions
        ],
    }


@app.function
def write_tsv(path: Path, rows: list[dict], fields: list[str]) -> None:
    """Write headers even when no associations or genes were found."""
    with path.open("w", newline="") as target:
        writer = csv.DictWriter(
            target, fieldnames=fields, delimiter="\t", extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(rows)


@app.function
def association_threshold(
    alpha: float, markers: int, traits: int, method: str, fixed: float
) -> float:
    """Explicit multiple-testing policy; never substitute the reported hit count."""
    if not 0 < alpha < 1 or markers < 1 or traits < 1:
        raise ValueError("Need positive marker/trait counts and alpha in (0,1).")
    if method == "fixed":
        if not 0 < fixed < 1:
            raise ValueError("Fixed significance cutoff must lie in (0,1).")
        return fixed
    if method not in {"per-trait-bonferroni", "study-bonferroni"}:
        raise ValueError("Unknown significance policy.")
    return alpha / (markers * (traits if method == "study-bonferroni" else 1))


@app.function
def merge_lead_loci(hits: list[dict], distance: int) -> list[dict]:
    """Greedy within-trait lead selection by P, a configurable grouping heuristic."""
    leads = []
    for row in sorted(hits, key=lambda r: (r["p_gemma"], r["position"], r["variant"])):
        if not any(
            r["chromosome"] == row["chromosome"]
            and abs(r["position"] - row["position"]) <= distance
            for r in leads
        ):
            leads.append(row)
    return leads


@app.function
def lead_ld(
    dosage_path: Path, lead_id: str, pcs, cutoff: float
) -> tuple[list[dict], dict]:
    """Lead-to-marker LD before/after projecting out intercept and five PCs.

    Mean-impute missing genotypes solely for LD. The interval is the span
    of markers above r² cutoff inside the requested window, not a causal
    interval or an all-pairs haplotype block.
    """
    import numpy as np

    def dosage(row):
        return np.array([np.nan if x == "NA" else float(x) for x in row.split()[6:]])

    with dosage_path.open() as source:
        source.readline()
        lead = next(
            (dosage(line) for line in source if line.split()[1] == lead_id), None
        )
    if lead is None:
        raise ValueError(f"Lead {lead_id} absent from LD genotypes.")
    design = np.column_stack([np.ones(len(lead)), pcs])
    if (
        not np.isfinite(design).all()
        or np.linalg.matrix_rank(design) != design.shape[1]
    ):
        raise ValueError("LD PC design must be finite and full rank.")
    basis, _ = np.linalg.qr(design, mode="reduced")

    def impute(x):
        if not np.isfinite(x).any():
            return None
        return np.where(np.isnan(x), np.nanmean(x), x)

    def residual(x):
        return x - basis @ (basis.T @ x)

    def r2(x, y):
        x, y = x - x.mean(), y - y.mean()
        denominator = float(x @ x * (y @ y))
        return (
            None
            if denominator < 1e-18
            else float(np.clip((x @ y) ** 2 / denominator, 0, 1))
        )

    lead = impute(lead)
    if lead is None:
        raise ValueError("Lead has no observed genotypes.")
    lead_residual = residual(lead)
    rows = []
    with dosage_path.open() as source:
        source.readline()
        for line in source:
            fields = line.split()
            x = impute(dosage(line))
            raw = r2(lead, x) if x is not None else None
            adjusted = r2(lead_residual, residual(x)) if x is not None else None
            rows.append(
                {
                    "variant": fields[1],
                    "chromosome": fields[0],
                    "position": int(fields[3]),
                    "raw_r2": raw,
                    "adjusted_r2": adjusted,
                }
            )
    intervals = {}
    for name, field in (("raw", "raw_r2"), ("adjusted", "adjusted_r2")):
        positions = [
            r["position"] for r in rows if r[field] is not None and r[field] >= cutoff
        ]
        intervals[name] = (
            {
                "start": min(positions),
                "end": max(positions),
                "span_bp": max(positions) - min(positions),
                "markers": len(positions),
            }
            if positions
            else None
        )
    return rows, intervals


@app.function
def overlapping_genes(
    gff_path: Path, chromosome: str, start: int, end: int
) -> list[dict]:
    """Intersect a 1-based inclusive GFF3 gene interval with adjusted lead LD."""
    genes = []
    opener = gzip.open if gff_path.suffix == ".gz" else open
    with opener(gff_path, "rt") as source:
        for line in source:
            if line.startswith("#"):
                continue
            f = line.rstrip().split("\t")
            if len(f) != 9 or f[2] != "gene":
                continue
            chrom = re.sub(r"^Chr0*", "", f[0])
            if chrom == chromosome and int(f[3]) <= end and int(f[4]) >= start:
                attributes = dict(
                    item.split("=", 1) for item in f[8].split(";") if "=" in item
                )
                genes.append(
                    {
                        "gene": attributes.get("ID", ""),
                        "name": attributes.get("Name", ""),
                        "chromosome": chromosome,
                        "start": int(f[3]),
                        "end": int(f[4]),
                    }
                )
    return genes


@app.function
def plot_associations(table, output: Path, threshold: float, title: str) -> dict:
    """Genome-binned Manhattan + QQ plots, with all P values used for diagnostics."""
    import matplotlib
    import numpy as np
    from scipy.stats import chi2

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    valid = table[
        table.p_gemma.notna() & (table.p_gemma >= 0) & (table.p_gemma <= 1)
    ].copy()
    if valid.empty:
        raise ValueError("GEMMA produced no valid P values.")
    valid["p_gemma"] = valid.p_gemma.clip(lower=np.nextafter(0.0, 1.0))
    valid["chrom_number"] = valid.chromosome.astype(int)
    valid["position_bin"] = valid.position // 10_000
    reduced = valid.loc[
        valid.groupby(["chrom_number", "position_bin"]).p_gemma.idxmin()
    ]
    figure, axes = plt.subplots(1, 2, figsize=(13, 4), layout="constrained")
    offset, ticks, labels = 0, [], []
    for chromosome, group in reduced.groupby("chrom_number", sort=True):
        axes[0].scatter(
            group.position + offset,
            -np.log10(group.p_gemma),
            s=3,
            color=("#2a788e" if chromosome % 2 else "#414487"),
        )
        length = int(valid.loc[valid.chrom_number == chromosome, "position"].max())
        ticks.append(offset + length / 2)
        labels.append(str(chromosome))
        offset += length
    axes[0].axhline(-math.log10(threshold), color="#c44e52", linestyle="--")
    axes[0].set(
        xticks=ticks,
        xticklabels=labels,
        xlabel="Chromosome",
        ylabel="−log10(P)",
        title="10 kb bins: minimum P",
    )
    observed = np.sort(valid.p_gemma.to_numpy())
    indices = np.unique(
        np.linspace(0, len(observed) - 1, min(50_000, len(observed))).astype(int)
    )
    expected = (indices + 0.5) / len(observed)
    axes[1].scatter(-np.log10(expected), -np.log10(observed[indices]), s=3)
    maximum = max(-np.log10(expected).max(), -np.log10(observed[indices]).max())
    axes[1].plot([0, maximum], [0, maximum], color="gray")
    axes[1].set(xlabel="Expected −log10(P)", ylabel="Observed −log10(P)", title="QQ")
    figure.suptitle(title)
    figure.savefig(output, dpi=160)
    plt.close(figure)
    return {
        "tested_markers": len(valid),
        "lambda_gc": float(np.median(chi2.isf(observed, 1)) / chi2.ppf(0.5, 1)),
    }


@app.function
async def archive_report(
    directory: Path, filename: str, kind: str, **metadata: str
) -> Asset:
    """Archive only intentional deliverables, not TPED and other intermediates."""
    archive_path = directory.parent / filename
    with tarfile.open(archive_path, "w:gz") as target:
        target.add(directory, arcname=directory.name)
    artifact = await store_report(archive_path, kind, **metadata)
    archive_path.unlink()
    return artifact


@app.function
async def prepare_emmax_binary(directory: Path) -> Path:
    """Stage the official Linux x86-64 release with a pinned SHA-256.

    EMMAX has no current Bioconda package. Extract exactly the executable,
    preserving neither archive paths nor bundled kinship utilities.
    """
    url = "https://csg.sph.umich.edu/kang/emmax/download/emmax-intel-binary-20120210.tar.gz"
    expected = "e2a582851ba1be908757d4ef436e98ad76664a0c55e00d13e55fa35fe2ba54dd"
    archive_path = directory / "emmax-release.tar.gz"

    def download():
        digest = hashlib.sha256()
        with (
            urllib.request.urlopen(url, timeout=120) as source,
            archive_path.open("wb") as target,
        ):
            while block := source.read(1024 * 1024):
                digest.update(block)
                target.write(block)
        if digest.hexdigest() != expected:
            raise ValueError("EMMAX release checksum mismatch.")

    await asyncio.to_thread(download)
    binary = directory / "emmax-intel64"
    with tarfile.open(archive_path) as archive:
        member = archive.getmember("emmax-intel64")
        if not member.isfile():
            raise ValueError("EMMAX executable is not a regular archive member.")
        with archive.extractfile(member) as source, binary.open("wb") as target:
            shutil.copyfileobj(source, target)
    binary.chmod(0o755)
    return binary


@app.function
async def run_gwas_trait(
    panel: Path,
    kinship,
    pca,
    trait: dict,
    panel_samples: list[str],
    output: Path,
    options: dict,
    trait_count: int,
    genes_path: Path | None,
) -> dict:
    """Matched-sample GEMMA and EMMAX tests; save complete results plus locus LD."""
    import numpy as np
    import pandas as pd

    work = output / "work"
    deliver = output / "results"
    work.mkdir()
    deliver.mkdir()
    spec = trait["spec"]
    sample_indices = [panel_samples.index(s) for s in trait["samples"]]
    keep = work / "keep.txt"
    keep.write_text("".join(f"{s}\t{s}\n" for s in trait["samples"]))
    subset = work / "trait"
    common = [
        "--allow-extra-chr",
        "--chr-set",
        11,
        "--keep-allele-order",
        "--threads",
        4,
    ]
    await run(
        [
            "plink",
            "--bfile",
            panel,
            "--keep",
            keep,
            "--maf",
            options["maf"],
            "--geno",
            options["geno"],
            "--make-bed",
            "--out",
            subset,
            *common,
        ]
    )
    fam = [line.split() for line in subset.with_suffix(".fam").read_text().splitlines()]
    actual_order = [f[1] for f in fam]
    if actual_order != trait["samples"] or any(f[0] != f[1] for f in fam):
        raise ValueError(
            "Trait PLINK sample order differs from validated phenotype/kinship order."
        )
    local_k = kinship[np.ix_(sample_indices, sample_indices)]
    np.savetxt(deliver / "kinship.txt", local_k, fmt="%.12g")
    covariates = np.column_stack(
        [np.ones(len(sample_indices)), pca[sample_indices, : options["gwas_pcs"]]]
    )
    if np.linalg.matrix_rank(covariates) != covariates.shape[1]:
        raise ValueError(f"Singular covariate matrix for {spec['trait']}.")
    np.savetxt(deliver / "covariates.txt", covariates, fmt="%.12g")
    np.savetxt(deliver / "phenotype.txt", trait["values"], fmt="%.12g")
    write_tsv(
        deliver / "sample-order.tsv",
        [
            {"FID": s, "IID": s, "raw": x, "normalized": y, "replicates": n}
            for s, x, y, n in zip(
                trait["samples"], trait["raw"], trait["values"], trait["replicates"]
            )
        ],
        ["FID", "IID", "raw", "normalized", "replicates"],
    )
    await run(
        [
            "gemma",
            "-bfile",
            subset,
            "-p",
            deliver / "phenotype.txt",
            "-k",
            deliver / "kinship.txt",
            "-c",
            deliver / "covariates.txt",
            "-lmm",
            4,
            "-maf",
            options["maf"],
            "-miss",
            options["geno"],
            "-outdir",
            deliver,
            "-o",
            "gemma",
        ]
    )
    await run(
        [
            "plink",
            "--bfile",
            subset,
            "--recode",
            "12",
            "transpose",
            "--output-missing-genotype",
            "0",
            "--out",
            work / "emmax",
            *common,
        ]
    )
    tfam = [line.split()[1] for line in (work / "emmax.tfam").read_text().splitlines()]
    if tfam != actual_order:
        raise ValueError("EMMAX TFAM order differs from GEMMA FAM order.")
    (deliver / "emmax.phenotype").write_text(
        "".join(f"{s}\t{s}\t{y:.12g}\n" for s, y in zip(actual_order, trait["values"]))
    )
    (deliver / "emmax.covariates").write_text(
        "".join(
            f"{s}\t{s}\t" + "\t".join(f"{x:.12g}" for x in row) + "\n"
            for s, row in zip(actual_order, covariates)
        )
    )
    await run(
        [
            options["emmax_binary"],
            "-v",
            "-d",
            10,
            "-t",
            work / "emmax",
            "-p",
            deliver / "emmax.phenotype",
            "-k",
            deliver / "kinship.txt",
            "-c",
            deliver / "emmax.covariates",
            "-o",
            deliver / "emmax",
        ]
    )
    gemma = pd.read_csv(
        deliver / "gemma.assoc.txt", sep=r"\s+", dtype={"rs": str, "chr": str}
    )
    gemma = gemma.rename(
        columns={
            "rs": "variant",
            "chr": "chromosome",
            "ps": "position",
            "p_wald": "p_gemma",
        }
    )
    required = {"variant", "chromosome", "position", "p_gemma", "allele1", "allele0"}
    if required - set(gemma.columns) or gemma.variant.duplicated().any():
        raise ValueError("Unexpected GEMMA association schema or duplicate markers.")
    if not gemma.p_gemma.between(0, 1).all():
        raise ValueError(
            "GEMMA contains nonfinite/out-of-range P values; inspect its log."
        )
    emmax = pd.read_csv(deliver / "emmax.ps", sep=r"\s+", header=None)
    if emmax.shape[1] != 4:
        raise ValueError("Expected EMMAX SNP, beta, SE, P output.")
    emmax.columns = ["variant", "beta_emmax", "se_emmax", "p_emmax"]
    emmax["variant"] = emmax.variant.astype(str)
    if emmax.variant.duplicated().any() or not emmax.p_emmax.between(0, 1).all():
        raise ValueError("Invalid EMMAX association results.")
    table = gemma.merge(emmax, on="variant", how="left", validate="one_to_one")
    threshold = association_threshold(
        options["alpha"],
        len(table),
        trait_count,
        options["threshold_method"],
        options["fixed_p"],
    )
    table["gemma_significant"] = table.p_gemma <= threshold
    table["emmax_significant"] = table.p_emmax <= threshold
    # EMMAX is a method check on the same panel, not independent replication.
    hits = table.loc[table.gemma_significant].to_dict("records")
    leads = merge_lead_loci(hits, options["locus_gap"])
    table.to_csv(
        deliver / "association.tsv.gz", sep="\t", index=False, compression="gzip"
    )
    diagnostics = plot_associations(
        table, deliver / "manhattan-qq.png", threshold, spec["trait"]
    )
    finite_pair = table.p_emmax.notna() & (table.p_gemma > 0) & (table.p_emmax > 0)
    diagnostics["emmax_matched_markers"] = int(table.p_emmax.notna().sum())
    diagnostics["p_spearman"] = (
        float(
            table.loc[finite_pair, ["p_gemma", "p_emmax"]]
            .corr(method="spearman")
            .iloc[0, 1]
        )
        if finite_pair.sum() > 1
        else None
    )
    loci = []
    for index, lead in enumerate(leads):
        chrom, position = lead["chromosome"], int(lead["position"])
        ld_prefix = work / f"ld-{index}"
        start, end = (
            max(1, position - options["ld_window"]),
            position + options["ld_window"],
        )
        await run(
            [
                "plink",
                "--bfile",
                subset,
                "--chr",
                chrom,
                "--from-bp",
                start,
                "--to-bp",
                end,
                "--recode",
                "A-transpose",
                "--out",
                ld_prefix,
                *common,
            ]
        )
        # TRAW's genotype columns are FID_IID, and must retain this trait's order.
        traw = ld_prefix.with_suffix(".traw")
        with traw.open() as source:
            if source.readline().split()[6:] != [f"{s}_{s}" for s in actual_order]:
                raise ValueError("LD dosage sample order does not match PC order.")
        ld_rows, intervals = lead_ld(
            traw, lead["variant"], pca[sample_indices, :5], options["ld_r2"]
        )
        write_tsv(
            deliver / f"locus-{index}-ld.tsv",
            ld_rows,
            ["variant", "chromosome", "position", "raw_r2", "adjusted_r2"],
        )
        adjusted = intervals["adjusted"]
        genes = (
            overlapping_genes(genes_path, chrom, adjusted["start"], adjusted["end"])
            if genes_path and adjusted
            else []
        )
        loci.append(
            {
                "trait": spec["trait"],
                "treatment": spec["treatment"],
                "lead": lead["variant"],
                "chromosome": chrom,
                "position": position,
                "p_gemma": lead["p_gemma"],
                "p_emmax": lead["p_emmax"] if math.isfinite(lead["p_emmax"]) else None,
                "search_window": [start, end],
                "intervals": intervals,
                "annotation_available": genes_path is not None,
                "overlapping_genes": genes,
            }
        )
        traw.unlink()
    (deliver / "loci.json").write_text(json.dumps(loci, indent=2))
    diagnostics.update(
        {
            "trait": spec["trait"],
            "treatment": spec["treatment"],
            "n": len(actual_order),
            "threshold": threshold,
            "significant_snps": len(hits),
            "loci": len(loci),
            "cross_method_significant": int(
                (table.gemma_significant & table.emmax_significant).sum()
            ),
        }
    )
    (deliver / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2))
    for source in (deliver / "gemma.assoc.txt", deliver / "emmax.ps"):
        with (
            source.open("rb") as raw,
            gzip.open(Path(str(source) + ".gz"), "wb") as target,
        ):
            shutil.copyfileobj(raw, target)
        source.unlink()
    artifact = await archive_report(
        deliver, output.name + ".tar.gz", "tepary_trait_gwas", trait=spec["trait"]
    )
    shutil.rmtree(output)
    return {
        "diagnostics": diagnostics,
        "loci": loci,
        "artifact_cid": artifact.cid,
        "significant_positions": sorted(
            {f"{h['chromosome']}:{h['position']}" for h in hits}
        ),
    }


@app.function
@gwas_env.task
async def tepary_gwas(
    variants: Variants,
    phenotypes: Asset,
    sample_map: Asset,
    trait_manifest: Asset,
    gff: Asset | None = None,
    layout: str = "wide",
    expected_traits: int = 104,
    min_samples: int = 20,
    gwas_pcs: int = 0,
    rank_offset: float = 0.5,
    threshold_method: str = "per-trait-bonferroni",
    fixed_p: float = 5e-8,
    alpha: float = 0.05,
    maf: float = 0.05,
    geno: float = 0.3,
    locus_gap: int = 250_000,
    ld_window: int = 7_000_000,
    ld_r2: float = 0.6,
) -> Asset:
    """Whole-panel structure → trait-specific LMM tests → adjusted LD and genes.

    Input VCF must cover the intended panel/genome. An author VCF or this
    notebook's callset can be used without rerunning resequencing. Assets
    stage input files before dispatch, so paths also work on cluster pods.
    """
    import matplotlib
    import numpy as np
    import pandas as pd

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if variants.build != BUILD:
        raise ValueError(f"GWAS/reference annotation expects {BUILD}.")
    if not 0 <= gwas_pcs <= 5 or min_samples < max(8, gwas_pcs + 4):
        raise ValueError(
            "Use 0–5 GWAS PCs and at least max(8, PC count + 4) samples per trait."
        )
    if (
        not 0 < maf < 0.5
        or not 0 <= geno < 1
        or not 0 < ld_r2 <= 1
        or locus_gap < 0
        or ld_window < 1
    ):
        raise ValueError("Invalid MAF/missingness/LD/window parameters.")
    association_threshold(alpha, 1, expected_traits or 1, threshold_method, fixed_p)
    root = temp_dir()
    deliver = root / "analysis"
    deliver.mkdir()
    work = root / "work"
    work.mkdir()
    vcf_path, pheno_path, map_path, manifest_path = await asyncio.gather(
        variants.fetch(), phenotypes.fetch(), sample_map.fetch(), trait_manifest.fetch()
    )
    genes_path = await gff.fetch() if gff else None
    sample_text, _ = await run(["bcftools", "query", "-l", vcf_path])
    original_ids = sample_text.splitlines()
    manifest = read_csv_records(manifest_path)
    mapping = read_csv_records(map_path)
    prepared = prepare_gwas_phenotypes(
        read_csv_records(pheno_path),
        mapping,
        manifest,
        original_ids,
        layout,
        expected_traits,
        rank_offset,
    )
    # Rename only explicit chromosome aliases, then restrict to the eleven
    # nuclear chromosomes. Scaffolds remain in the input VCF for provenance.
    rename = work / "chromosomes.tsv"
    rename.write_text("".join(f"Chr{i:02d}\t{i}\nChr{i}\t{i}\n" for i in range(1, 12)))
    converted = work / "identified.vcf.gz"
    await run(
        [
            "bcftools",
            "annotate",
            "--rename-chrs",
            rename,
            "--set-id",
            "%CHROM:%POS:%REF:%FIRST_ALT",
            "-Oz",
            "-o",
            converted,
            vcf_path,
        ]
    )
    panel = deliver / "panel"
    common = [
        "--allow-extra-chr",
        "--chr-set",
        11,
        "--keep-allele-order",
        "--threads",
        4,
    ]
    await run(
        [
            "plink",
            "--vcf",
            converted,
            "--double-id",
            "--chr",
            "1-11",
            "--snps-only",
            "just-acgt",
            "--biallelic-only",
            "strict",
            "--vcf-filter",
            "--maf",
            maf,
            "--geno",
            geno,
            "--make-bed",
            "--out",
            panel,
            *common,
        ]
    )
    converted.unlink()
    samples = [
        line.split()[1] for line in panel.with_suffix(".fam").read_text().splitlines()
    ]
    if len(samples) < 8 or set(samples) != set(original_ids):
        raise ValueError(
            "At least eight samples required; PLINK import must retain all input sample IDs."
        )
    bim = pd.read_csv(panel.with_suffix(".bim"), sep=r"\s+", header=None)
    if bim.empty or bim[1].duplicated().any():
        raise ValueError("No usable SNPs or duplicate normalized variant IDs.")
    # The explicit phenotype vector includes every sample when GEMMA makes K;
    # .fam's missing phenotype field must not silently remove individuals.
    all_pheno = deliver / "kinship-phenotype.txt"
    np.savetxt(all_pheno, np.zeros(len(samples)))
    await run(
        [
            "gemma",
            "-bfile",
            panel,
            "-p",
            all_pheno,
            "-gk",
            1,
            "-maf",
            maf,
            "-miss",
            geno,
            "-outdir",
            deliver,
            "-o",
            "structure",
        ]
    )
    kinship = np.loadtxt(deliver / "structure.cXX.txt")
    if (
        kinship.shape != (len(samples), len(samples))
        or not np.isfinite(kinship).all()
        or not np.allclose(kinship, kinship.T)
    ):
        raise ValueError(
            "GEMMA kinship must be finite, symmetric and match FAM sample order."
        )
    await run(
        [
            "plink",
            "--bfile",
            panel,
            "--indep-pairwise",
            50,
            5,
            0.2,
            "--out",
            deliver / "structure",
            *common,
        ]
    )
    await run(
        [
            "plink",
            "--bfile",
            panel,
            "--extract",
            deliver / "structure.prune.in",
            "--pca",
            5,
            "--out",
            deliver / "structure",
            *common,
        ]
    )
    eigen = pd.read_csv(
        deliver / "structure.eigenvec", sep=r"\s+", header=None, dtype={0: str, 1: str}
    )
    if list(eigen[1]) != samples or eigen.shape[1] != 7:
        raise ValueError("PCA sample order/PC count does not match the genotype panel.")
    pca = eigen.iloc[:, 2:].to_numpy(dtype=float)
    mapping_by_sample = prepared["mapping"]
    structure_rows = [
        {
            "sample_id": s,
            "accession": mapping_by_sample[s]["accession"],
            "germplasm": mapping_by_sample[s]["germplasm"],
            **{f"PC{i + 1}": float(pca[j, i]) for i in range(5)},
        }
        for j, s in enumerate(samples)
    ]
    write_tsv(
        deliver / "structure.tsv",
        structure_rows,
        ["sample_id", "accession", "germplasm", *[f"PC{i + 1}" for i in range(5)]],
    )
    figure, axis = plt.subplots(figsize=(6, 5), layout="constrained")
    structure_df = pd.DataFrame(structure_rows)
    for group, frame in structure_df.groupby("germplasm"):
        axis.scatter(frame.PC1, frame.PC2, label=group, s=16)
    axis.set(xlabel="PC1", ylabel="PC2", title="LD-pruned panel structure")
    axis.legend()
    figure.savefig(deliver / "structure.png", dpi=160)
    plt.close(figure)
    # Re-align the prepared phenotypes if PLINK sorted sample IDs on import.
    prepared = prepare_gwas_phenotypes(
        read_csv_records(pheno_path),
        mapping,
        manifest,
        samples,
        layout,
        expected_traits,
        rank_offset,
    )
    normalized_rows = []
    for trait in prepared["traits"]:
        for s, raw, value, count in zip(
            trait["samples"], trait["raw"], trait["values"], trait["replicates"]
        ):
            normalized_rows.append(
                {
                    "sample_id": s,
                    "accession": mapping_by_sample[s]["accession"],
                    "germplasm": mapping_by_sample[s]["germplasm"],
                    "trait": trait["spec"]["trait"],
                    "treatment": trait["spec"]["treatment"],
                    "raw": raw,
                    "normalized": value,
                    "replicates": count,
                }
            )
    write_tsv(
        deliver / "phenotypes.tsv",
        normalized_rows,
        [
            "sample_id",
            "accession",
            "germplasm",
            "trait",
            "treatment",
            "raw",
            "normalized",
            "replicates",
        ],
    )
    pheno_df = pd.DataFrame(normalized_rows)
    if pheno_df.empty:
        raise ValueError("No nonmissing phenotype values matched the genotype panel.")
    pheno_df.groupby(["trait", "treatment", "germplasm"]).raw.agg(
        ["count", "mean", "std"]
    ).to_csv(deliver / "germplasm-trait-summary.tsv", sep="\t")
    correlation = pheno_df.pivot(
        index="sample_id", columns="trait", values="normalized"
    ).corr(min_periods=min_samples)
    correlation.to_csv(deliver / "phenotype-correlations.tsv", sep="\t")
    figure, axis = plt.subplots(figsize=(8, 7), layout="constrained")
    image = axis.imshow(correlation, vmin=-1, vmax=1, cmap="coolwarm")
    axis.set(
        title="Trait correlations (pairwise available observations)",
        xlabel="Manifest traits",
        ylabel="Manifest traits",
    )
    figure.colorbar(image, ax=axis)
    figure.savefig(deliver / "phenotype-correlations.png", dpi=160)
    plt.close(figure)
    emmax_binary = await prepare_emmax_binary(work)
    options = {
        "emmax_binary": str(emmax_binary),
        "gwas_pcs": gwas_pcs,
        "maf": maf,
        "geno": geno,
        "threshold_method": threshold_method,
        "fixed_p": fixed_p,
        "alpha": alpha,
        "locus_gap": locus_gap,
        "ld_window": ld_window,
        "ld_r2": ld_r2,
    }
    results, skipped = [], []
    for index, trait in enumerate(prepared["traits"]):
        n = len(trait["samples"])
        if n < min_samples or len(set(trait["values"])) < 2:
            skipped.append(
                {
                    "trait": trait["spec"]["trait"],
                    "n": n,
                    "reason": "below minimum N"
                    if n < min_samples
                    else "constant phenotype",
                }
            )
            continue
        trait_output = root / f"trait-{index:03d}"
        trait_output.mkdir()
        results.append(
            await run_gwas_trait(
                panel,
                kinship,
                pca,
                trait,
                samples,
                trait_output,
                options,
                len(manifest),
                genes_path,
            )
        )
    if not results:
        raise ValueError(
            "No testable traits. Check missingness, sample mapping and minimum N."
        )
    diagnostics = [
        r["diagnostics"] | {"artifact_cid": r["artifact_cid"]} for r in results
    ]
    write_tsv(deliver / "trait-diagnostics.tsv", diagnostics, list(diagnostics[0]))
    write_tsv(deliver / "skipped-traits.tsv", skipped, ["trait", "n", "reason"])
    all_loci = [locus for r in results for locus in r["loci"]]
    (deliver / "loci.json").write_text(json.dumps(all_loci, indent=2))
    write_tsv(
        deliver / "lead-loci.tsv",
        [
            {
                k: v
                for k, v in locus.items()
                if k not in {"intervals", "overlapping_genes"}
            }
            | {
                "raw_span_bp": locus["intervals"]["raw"]["span_bp"]
                if locus["intervals"]["raw"]
                else None,
                "adjusted_span_bp": locus["intervals"]["adjusted"]["span_bp"]
                if locus["intervals"]["adjusted"]
                else None,
                "genes": ";".join(g["gene"] for g in locus["overlapping_genes"]),
            }
            for locus in all_loci
        ],
        [
            "trait",
            "treatment",
            "lead",
            "chromosome",
            "position",
            "p_gemma",
            "p_emmax",
            "raw_span_bp",
            "adjusted_span_bp",
            "annotation_available",
            "genes",
        ],
    )
    actual = {
        "genotyped_samples": len(samples),
        "traits_in_manifest": len(manifest),
        "traits_tested": len(results),
        "min_trait_n": min(r["diagnostics"]["n"] for r in results),
        "max_trait_n": max(r["diagnostics"]["n"] for r in results),
        "unique_significant_positions": len(
            {p for r in results for p in r["significant_positions"]}
        ),
        "trait_snp_associations": sum(
            r["diagnostics"]["significant_snps"] for r in results
        ),
    }
    summary = {
        "actual": actual,
        "paper_context_not_acceptance_targets": {
            "sequenced": 363,
            "phenotyped": 282,
            "traits": 104,
            "trait_n_range": [226, 252],
            "significant_snps": 113,
            "positions": 46,
            "drought_loci": 3,
            "control_loci": 6,
        },
        "trait_artifacts": [
            {"trait": r["diagnostics"]["trait"], "cid": r["artifact_cid"]}
            for r in results
        ],
        "missingness_audit": {
            k: v for k, v in prepared.items() if k not in {"mapping", "traits"}
        },
    }
    (deliver / "summary.json").write_text(json.dumps(summary, indent=2))
    for file, name in (
        (pheno_path, "input-phenotypes" + pheno_path.suffix),
        (map_path, "input-sample-map" + map_path.suffix),
        (manifest_path, "input-traits" + manifest_path.suffix),
    ):
        shutil.copyfile(file, deliver / name)
    tool_versions = {}
    for executable, arguments in (
        ("plink", ["--version"]),
        ("gemma", ["-h"]),
        ("bcftools", ["--version"]),
        (str(emmax_binary), ["-?"]),
    ):
        process = await asyncio.create_subprocess_exec(
            executable,
            *arguments,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await process.communicate()
        tool_versions[Path(executable).name] = (stdout + stderr).decode(
            errors="replace"
        )[:3000]
    provenance = {
        "tool_versions": tool_versions,
        "paper": "https://doi.org/10.64898/2026.11.24.768977",
        "source_commit": SOURCE_COMMIT,
        "inputs": {
            "variants": variants.cid,
            "phenotypes": phenotypes.cid,
            "sample_map": sample_map.cid,
            "manifest": trait_manifest.cid,
            "gff": gff.cid if gff else None,
        },
        "emmax_release": {
            "url": "https://csg.sph.umich.edu/kang/emmax/download/emmax-intel-binary-20120210.tar.gz",
            "sha256": "e2a582851ba1be908757d4ef436e98ad76664a0c55e00d13e55fa35fe2ba54dd",
        },
        "options": options
        | {
            "rank_offset": rank_offset,
            "min_samples": min_samples,
            "layout": layout,
            "expected_traits": expected_traits,
        },
        "notebook_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "method_notes": [
            "No HWE filter: this structured/selfing panel is not a random-mating human cohort.",
            "MAF and missingness filtered within the full panel and again within each trait subset.",
            "Centered kinship uses full-panel SNPs; trait tests use its matching principal submatrix.",
            "PCA uses PLINK 50-SNP windows, step 5, r2 0.2; these are implementation defaults.",
            "EMMAX reuses GEMMA centered K and identical samples/covariates; method concordance is not independent replication.",
            "Default rank offset 0.5, thresholds and locus windows are configurable assumptions, not verified paper settings.",
            "Lead LD spans are window-limited, mean-imputed, trait-sample-matched and adjusted for five PCs.",
            "No maximum lead count: every significant lead from the grouping heuristic is processed.",
            "Gene intersections use GFF coordinates only; no gene, functional effect or causal claim is forced.",
        ],
    }
    (deliver / "provenance.json").write_text(json.dumps(provenance, indent=2))
    # The output bundle contains panel BED/BIM/FAM, structure, phenotypes,
    # diagnostics and links to each trait's complete, separately stored results.
    artifact = await archive_report(
        deliver,
        "tepary-gwas-analysis.tar.gz",
        "tepary_gwas_analysis",
        variants_cid=variants.cid,
    )
    for name in (
        "summary.json",
        "provenance.json",
        "trait-diagnostics.tsv",
        "lead-loci.tsv",
        "structure.png",
        "phenotype-correlations.png",
    ):
        await store_report(
            deliver / name, "tepary_gwas_report", companion_of=artifact.cid
        )
    return artifact


@app.cell
def _():
    mo.md("""
    # Tepary bean resequencing without a truth set

    Rerunnable resequencing and GWAS workflow for *Whole-genome resequencing and indoor
    phenotyping resolve the genetic architecture of drought stress response in
    tepary bean* ([preprint, CC-BY 4.0](https://doi.org/10.64898/2026.11.24.768977)).
    The supplied study summary reports 363 accessions and 6,912,813 biallelic SNPs.
    A subset or regional run cannot reproduce that count or the drought GWAS.

    **Methods correction:** the [authors' code](https://github.com/Leon-Yu0320/Tepary-Genomic-Studies/blob/10d04d88f0ef5249d7d356127ba2dca558defcce/README.md)
    explicitly uses GVCFs → CombineGVCFs → GenotypeGVCFs. Its SNP filters include
    **SOR > 3, MQRankSum < −12.5, ReadPosRankSum < −8**. The supplied summary
    omits SOR and gives positive rank-sum thresholds; both configurations are
    available below. The preprint full text could not be fetched during implementation.

    fastp → BWA-MEM 0.7.19 → coordinate sort → sambamba duplicate removal →
    GATK 4.2.5.0 diploid HaplotypeCaller → joint genotyping → hard-filtered SNPs.
    **BQSR and VQSR are absent:** no species truth resources are assumed.
    BWA 0.7.19 replaces paper version 0.7.17 because the latter’s Bioconda
    zlib pin conflicts with Python 3.14. This is an upstream reproduction with
    documented adaptations: fastp defaults,
    sambamba duplicate removal, and separate filter tags rather than a compound
    expression. The GWAS section below continues from an existing callset and
    supplied phenotypes through association, replication and locus analysis.
    Raw-image segmentation and VEP consequence prediction remain separate inputs/tools.

    [ENA panel](https://www.ebi.ac.uk/ena/browser/view/PRJNA1119990) reads are
    checked against ENA MD5s. The [LegumeInfo reference](https://data.legumeinfo.org/Phaseolus/acutifolius/genomes/Frijol_Bayo.gnm1.QH8L/)
    is checked against its published MD5. No GFF is needed for calling; annotation
    uses the optional matching GFF for gene intersections below; VEP consequence
    prediction requires a separate VEP setup. The promised
    [Dryad deposit](https://doi.org/10.5061/dryad.9w0vt4bwb) is not required.
    """)


@app.cell
def _():
    metadata_button = mo.ui.run_button(label="Load ENA run metadata")
    mo.vstack(
        [
            mo.md(
                "## Choose the panel\nLoad metadata first; reference and FASTQ downloads start only when you run."
            ),
            metadata_button,
        ]
    )
    return (metadata_button,)


@app.cell
async def _(metadata_button):
    mo.stop(not metadata_button.value, mo.md("Load ENA metadata to configure a run."))
    ena_rows = await asyncio.to_thread(fetch_run_metadata)
    mo.ui.table(ena_rows, selection=None, page_size=10)
    return (ena_rows,)


@app.cell
def _(ena_rows):
    mode = mo.ui.dropdown(
        options={
            "One-run interval smoke test": "smoke",
            "Manual panel": "manual",
            "24 accessions: 8 wild / 8 cultivated / 8 breeding": "stratified",
        },
        value="One-run interval smoke test",
        label="Mode",
    )
    runs = mo.ui.multiselect(
        options=[r["run_accession"] for r in ena_rows],
        value=[ena_rows[0]["run_accession"]] if ena_rows else [],
        label="Runs (manual / smoke)",
    )
    labels = mo.ui.text_area(
        value="run_accession,germplasm\n",
        label="Curated germplasm CSV (required for stratified mode)",
    )
    interval_input = mo.ui.text(
        value="Chr08:1-1000000", label="Calling interval (blank = whole reference)"
    )
    cohort_input = mo.ui.text(value="tepary-smoke", label="Unique cohort ID")
    filter_picker = mo.ui.dropdown(
        options={
            "Authors' code: signed cutoffs + SOR": "source",
            "Supplied summary: positive cutoffs, no SOR": "supplied-summary",
        },
        value="Authors' code: signed cutoffs + SOR",
        label="Hard filters",
    )
    population = mo.ui.checkbox(
        value=False,
        label="Also apply upstream population filters: MAF ≥ 0.05, call rate ≥ 0.7",
    )
    where = run_location()
    mo.vstack(
        [
            mode,
            runs,
            labels,
            interval_input,
            cohort_input,
            filter_picker,
            population,
            where,
            mo.md(
                "Use a Linux x86-64 environment from this notebook's header, or choose the cluster. "
                "The 24-accession selection uses sorted run IDs within curated groups, one run per BioSample. "
                "Weedy accessions are available in manual mode. Multi-run samples need merging before use."
            ),
        ]
    )
    return (
        cohort_input,
        filter_picker,
        interval_input,
        labels,
        mode,
        population,
        runs,
        where,
    )


@app.cell
def _(ena_rows, labels, mode, runs):
    try:
        plan = select_runs(ena_rows, mode.value, list(runs.value), labels.value)
        plan_error = ""
    except ValueError as error:
        plan, plan_error = [], str(error)
    _bytes = sum(sum(map(int, r["fastq_bytes"].split(";"))) for r in plan)
    launch = mo.ui.run_button(label="Run resequencing")
    mo.vstack(
        [
            mo.md(
                plan_error
                if plan_error
                else f"**{len(plan)} accessions**, **{_bytes / 1e9:.2f} GB compressed FASTQs**. "
                "Smoke mode still downloads complete paired runs and aligns to the full reference; "
                "the interval reduces calling work only. No runtime estimate is asserted. "
                "Use a new cohort ID for a different panel or configuration."
            ),
            mo.ui.table(plan, selection=None),
            launch,
        ]
    )
    return launch, plan, plan_error


@app.cell
async def _(
    cohort_input,
    filter_picker,
    interval_input,
    launch,
    mode,
    plan,
    plan_error,
    population,
    where,
):
    mo.stop(bool(plan_error) or not plan, mo.md(plan_error or "Choose runs."))
    mo.stop(not launch.value, mo.md("Review the panel and press **Run resequencing**."))
    with mo.status.spinner(title="Resequencing the selected tepary panel..."):
        result = await dispatch(
            where,
            tepary_resequencing,
            rows=plan,
            mode=mode.value,
            interval=interval_input.value.strip(),
            cohort_id=cohort_input.value,
            preset=filter_picker.value,
            population_filters=population.value,
        )
    return (result,)


@app.cell
async def _(result):
    _vcf_path = Path(await result.fetch())
    _provenance = json.loads((_vcf_path.parent / "provenance.json").read_text())
    _qc = list(
        csv.DictReader((_vcf_path.parent / "per-sample-qc.tsv").open(), delimiter="\t")
    )
    _summary = _provenance["summary"]
    mo.vstack(
        [
            mo.md(
                f"## Callset and QC\n**{_summary['sites']:,} PASS biallelic SNPs**, "
                f"Ts/Tv **{_summary['ts_tv']}** across **{len(result.source_samples)}** samples. "
                f"Interval: `{_provenance['interval']}`. Final VCF CID: `{result.cid}`. "
                "Ts/Tv and depth are diagnostics, not a calibrated accuracy estimate. "
                "Mean DP at called SNPs is distinct from full-reference alignment depth."
            ),
            mo.ui.table(_qc, selection=None),
            mo.download(
                (_vcf_path.parent / "per-sample-qc.tsv").read_bytes(),
                filename="per-sample-qc.tsv",
                label="Download QC",
            ),
            mo.download(
                (_vcf_path.parent / "provenance.json").read_bytes(),
                filename="provenance.json",
                label="Download provenance",
            ),
            mo.md(
                "The graph retains raw reads, deduplicated BAMs, GVCFs, unfiltered joint VCF, tagged SNPs, "
                "PASS SNPs, and companion indices/reports. Fetch the final Variants asset by CID for the full VCF. "
                "The provenance links exact inputs, versions and the notebook hash.\n\n"
                "To compare with an eventual author callset, use the same reference, sample set, intervals and filters; "
                "normalize both VCFs before genotype concordance. Chr8:1–1,000,000 is a smoke interval, "
                "not a claimed domestication locus. Exact lead coordinates and a public comparison VCF are required "
                "before locus validation. Structure-adjusted LD, rank-normalized phenotypes and trait-specific "
                "sample counts are handled in the GWAS section below."
            ),
        ]
    )


@app.cell
def _():
    mo.md("""
    # Phenotypes → drought GWAS → candidate loci

    This section runs independently of the resequencing controls. Supply an
    existing Frijol Bayo VCF (the authors' processed VCF or this notebook's
    genome-wide callset), phenotype CSV/TSV, accession mapping and trait manifest.
    Files are uploaded as graph assets before cluster dispatch. The unpublished
    Dryad data are inputs, never silently replaced with simulated observations.

    **Wide phenotype file:** `Accession` plus the exact columns in the manifest
    (e.g. the authors' `TeparyBean.GWASready.csv`). One accession per row.
    **Long alternative:** `accession,trait,treatment,replicate,value`, optional
    `batch`. Supply curated measurements: one trait ID per measurement/day/treatment;
    biological replicates are averaged per accession and trait. Raw image
    segmentation, sensor calibration and experimental outlier decisions must
    already have been applied using the authors' phenotyping pipeline.

    **Mapping:** `accession,sample_id,germplasm`. Sample IDs must exactly match
    VCF columns; accession IDs exactly match the phenotype table. Germplasm is
    `wild`, `weedy`, `cultivated`, `breeding` or explicitly `unknown`.
    **Manifest:** `trait,treatment,measurement,day,transform`, one row per trait,
    normally 104 rows. Treatment is `control`/`drought`; transform is
    `rank_inverse_normal` or `identity` for inputs already normalized. Metadata
    columns are descriptive; they are never inferred from the trait name.

    Processing: per-trait missingness and sample matching → replicate means if
    needed → average-rank inverse-normal transform → MAF/call-rate filters →
    LD-pruned PCA + centered GEMMA kinship → trait-specific GEMMA LMM and EMMAX
    → Manhattan/QQ, inflation and concordance diagnostics → raw and five-PC-adjusted
    lead LD → optional GFF3 gene intersections. Control/drought measurements stay
    separate; no growth-reduction ratio replaces them.

    The full paper's exact rank formula, association covariates, multiple-testing
    policy and locus definition remain unverified. The explicit defaults below
    are analysis choices, not claims of exact numerical reproduction. EMMAX on
    the same individuals checks the method; it is not an independent cohort.

    Tool interfaces follow the [GEMMA manual](https://github.com/genetics-statistics/GEMMA/blob/master/doc/manual.pdf),
    [EMMAX guide](https://genome.sph.umich.edu/wiki/EMMAX) and
    [PLINK documentation](https://www.cog-genomics.org/plink/1.9/).
    Phenotype inputs follow the authors’ [processing script](https://github.com/aparnahorti/BTI_Tepary_Bean_Phenotyping_Pipeline/blob/main/Statistical_analysis_of_processed_images.rmd).
    """)


@app.cell
def _():
    refresh_gwas_inputs = mo.ui.run_button(label="Refresh graph callsets")
    mo.vstack([refresh_gwas_inputs])
    return (refresh_gwas_inputs,)


@app.cell
async def _(refresh_gwas_inputs):
    _ = refresh_gwas_inputs.value
    _available = await Variants.find_all(build=BUILD)
    gwas_vcf_options = {
        f"{v.sample_id} · {v.caller} · {v.cid[:16]}": v.cid
        for v in _available
        if v.variant_type == "vcf"
    }
    gwas_graph_vcfs = {v.cid: v for v in _available}
    gwas_picker = mo.ui.dropdown(
        options=gwas_vcf_options, label="Existing graph VCF (or supply a path below)"
    )
    gwas_vcf_path = mo.ui.text(
        label="VCF path in this notebook's workspace (optional override)"
    )
    gwas_pheno_path = mo.ui.text(label="Phenotype CSV/TSV path")
    gwas_map_path = mo.ui.text(label="Accession mapping CSV/TSV path")
    gwas_manifest_path = mo.ui.text(label="Trait manifest CSV/TSV path")
    gwas_gff_path = mo.ui.text(label="Matching Frijol Bayo GFF3[.gz] path (optional)")
    gwas_layout = mo.ui.dropdown(
        options=["wide", "long"], value="wide", label="Phenotype layout"
    )
    gwas_trait_count = mo.ui.number(
        start=0,
        stop=10000,
        value=104,
        label="Expected manifest traits (0 = custom count)",
    )
    gwas_min_n = mo.ui.number(
        start=8, stop=10000, value=20, label="Minimum complete samples per trait"
    )
    gwas_pc_count = mo.ui.number(
        start=0, stop=5, value=0, label="GWAS fixed-effect PCs (LD always adjusts five)"
    )
    gwas_rank_offset = mo.ui.number(
        start=0, stop=0.99, step=0.01, value=0.5, label="Inverse-normal rank offset"
    )
    gwas_policy = mo.ui.dropdown(
        options=["per-trait-bonferroni", "study-bonferroni", "fixed"],
        value="per-trait-bonferroni",
        label="Significance policy",
    )
    gwas_alpha = mo.ui.number(
        start=0.000001, stop=0.99, value=0.05, label="Family-wise alpha"
    )
    gwas_fixed_p = mo.ui.text(
        value="5e-8", label="P cutoff (used only for fixed policy)"
    )
    gwas_maf = mo.ui.number(start=0.001, stop=0.49, value=0.05, label="Minimum MAF")
    gwas_missing = mo.ui.number(
        start=0, stop=0.99, value=0.3, label="Maximum SNP missing fraction"
    )
    gwas_gap = mo.ui.number(
        start=0, stop=100000000, value=250000, label="Lead grouping distance (bp)"
    )
    gwas_window = mo.ui.number(
        start=1,
        stop=100000000,
        value=7000000,
        label="LD search radius around each lead (bp)",
    )
    gwas_r2 = mo.ui.number(start=0.01, stop=1, value=0.6, label="LD r² threshold")
    gwas_where = run_location()
    gwas_scope = mo.ui.checkbox(
        label="I have checked that this VCF covers the intended panel and genomic scope"
    )
    gwas_launch = mo.ui.run_button(label="Run full phenotype and GWAS analysis")
    mo.vstack(
        [
            mo.md(
                "## GWAS inputs and settings\nA one-sample resequencing smoke test cannot support this stage. "
                "Whole-panel runs test every manifest trait with sufficient data and every marker surviving filtering. "
                "No cap is imposed on traits, tested markers or significant loci. "
                "Traits run sequentially. The cluster task reserves 4 CPUs, 48 GiB memory and 500 GiB temporary disk; "
                "local execution needs equivalent available resources for a full study."
            ),
            gwas_picker,
            gwas_vcf_path,
            gwas_pheno_path,
            gwas_map_path,
            gwas_manifest_path,
            gwas_gff_path,
            mo.hstack([gwas_layout, gwas_trait_count]),
            mo.hstack([gwas_min_n, gwas_pc_count, gwas_rank_offset]),
            mo.hstack([gwas_policy, gwas_alpha, gwas_fixed_p]),
            mo.hstack([gwas_maf, gwas_missing]),
            mo.hstack([gwas_gap, gwas_window, gwas_r2]),
            mo.download(
                b"Accession,REPLACE_WITH_MANIFEST_TRAIT_COLUMNS\n",
                filename="wide-phenotypes-schema.csv",
                label="Wide schema",
            ),
            mo.download(
                b"accession,trait,treatment,replicate,value,batch\n",
                filename="long-phenotypes-schema.csv",
                label="Long schema",
            ),
            mo.download(
                b"accession,sample_id,germplasm\n",
                filename="sample-map-schema.csv",
                label="Mapping schema",
            ),
            mo.download(
                b"trait,treatment,measurement,day,transform\n",
                filename="trait-manifest-schema.csv",
                label="Manifest schema",
            ),
            gwas_where,
            gwas_scope,
            gwas_launch,
        ]
    )
    return (
        gwas_alpha,
        gwas_fixed_p,
        gwas_gap,
        gwas_gff_path,
        gwas_graph_vcfs,
        gwas_launch,
        gwas_layout,
        gwas_maf,
        gwas_manifest_path,
        gwas_map_path,
        gwas_min_n,
        gwas_missing,
        gwas_pc_count,
        gwas_pheno_path,
        gwas_picker,
        gwas_policy,
        gwas_r2,
        gwas_rank_offset,
        gwas_scope,
        gwas_trait_count,
        gwas_vcf_path,
        gwas_where,
        gwas_window,
    )


@app.cell
async def _(
    gwas_alpha,
    gwas_fixed_p,
    gwas_gap,
    gwas_gff_path,
    gwas_graph_vcfs,
    gwas_launch,
    gwas_layout,
    gwas_maf,
    gwas_manifest_path,
    gwas_map_path,
    gwas_min_n,
    gwas_missing,
    gwas_pc_count,
    gwas_pheno_path,
    gwas_picker,
    gwas_policy,
    gwas_r2,
    gwas_rank_offset,
    gwas_scope,
    gwas_trait_count,
    gwas_vcf_path,
    gwas_where,
    gwas_window,
):
    mo.stop(
        not gwas_launch.value,
        mo.md("Supply the study files and review the GWAS settings before running."),
    )
    mo.stop(
        not gwas_scope.value,
        mo.md("Confirm the VCF's intended panel and genomic scope."),
    )
    _paths = [
        Path(p.value.strip()).expanduser()
        for p in (gwas_pheno_path, gwas_map_path, gwas_manifest_path)
    ]
    mo.stop(
        not all(p.is_file() for p in _paths),
        mo.md("Phenotype, mapping and manifest paths must name existing files."),
    )
    _override = gwas_vcf_path.value.strip()
    mo.stop(
        not _override and not gwas_picker.value,
        mo.md("Choose a graph VCF or supply an existing VCF path."),
    )
    _gff_path = (
        Path(gwas_gff_path.value.strip()).expanduser()
        if gwas_gff_path.value.strip()
        else None
    )
    mo.stop(
        _gff_path is not None and not _gff_path.is_file(),
        mo.md("GFF path does not exist."),
    )
    if _override:
        _vcf_file = Path(_override).expanduser()
        mo.stop(not _vcf_file.is_file(), mo.md("VCF path does not exist."))
        _vcf_asset = await Variants.store(
            _vcf_file, build=BUILD, variant_type="vcf", caller="supplied_tepary_panel"
        )
    else:
        _vcf_asset = gwas_graph_vcfs[gwas_picker.value]
    _pheno, _mapping, _manifest = [
        await store_report(p, kind)
        for p, kind in zip(
            _paths,
            (
                "tepary_input_phenotypes",
                "tepary_input_sample_map",
                "tepary_input_trait_manifest",
            ),
        )
    ]
    _gff = await store_report(_gff_path, "tepary_input_gff") if _gff_path else None
    with mo.status.spinner(
        title="Preparing phenotypes, structure and full GEMMA/EMMAX analysis..."
    ):
        gwas_result = await dispatch(
            gwas_where,
            tepary_gwas,
            variants=_vcf_asset,
            phenotypes=_pheno,
            sample_map=_mapping,
            trait_manifest=_manifest,
            gff=_gff,
            layout=gwas_layout.value,
            expected_traits=int(gwas_trait_count.value),
            min_samples=int(gwas_min_n.value),
            gwas_pcs=int(gwas_pc_count.value),
            rank_offset=float(gwas_rank_offset.value),
            threshold_method=gwas_policy.value,
            fixed_p=float(gwas_fixed_p.value),
            alpha=float(gwas_alpha.value),
            maf=float(gwas_maf.value),
            geno=float(gwas_missing.value),
            locus_gap=int(gwas_gap.value),
            ld_window=int(gwas_window.value),
            ld_r2=float(gwas_r2.value),
        )
    return (gwas_result,)


@app.cell
async def _(gwas_result):
    _bundle_path = await gwas_result.fetch()
    _summary_path = _bundle_path.parent / "summary.json"
    _gwas_summary = json.loads(_summary_path.read_text())
    _diagnostics_path = _bundle_path.parent / "trait-diagnostics.tsv"
    _leads_path = _bundle_path.parent / "lead-loci.tsv"
    mo.vstack(
        [
            mo.md(
                f"## GWAS results\nAnalysis bundle CID: `{gwas_result.cid}`. "
                f"Tested **{_gwas_summary['actual']['traits_tested']} traits**, with "
                f"**{_gwas_summary['actual']['min_trait_n']}–{_gwas_summary['actual']['max_trait_n']}** samples per trait. "
                "The bundle contains the filtered PLINK panel, matched phenotypes, PCA/kinship, provenance, "
                "missingness audit and links to all trait result archives. Each trait archive holds complete "
                "GEMMA/EMMAX statistics, exact sample/covariate files, Manhattan/QQ plots and locus LD/gene reports. "
                "Reported paper counts are context, never automatic acceptance thresholds."
            ),
            mo.ui.table(read_csv_records(_diagnostics_path), selection=None),
            mo.ui.table(read_csv_records(_leads_path), selection=None),
            mo.image(src=str(_bundle_path.parent / "structure.png")),
            mo.image(src=str(_bundle_path.parent / "phenotype-correlations.png")),
            mo.download(
                _diagnostics_path.read_bytes(),
                filename="trait-diagnostics.tsv",
                label="Download trait diagnostics",
            ),
            mo.download(
                _leads_path.read_bytes(),
                filename="lead-loci.tsv",
                label="Download lead loci",
            ),
            mo.download(
                _summary_path.read_bytes(),
                filename="gwas-summary.json",
                label="Download artifact links and missingness audit",
            ),
            mo.md(
                "LD bounds are lead-to-marker spans within the chosen search radius. A zero-width or empty "
                "adjusted span is possible when structure explains the signal. No annotation is distinguished "
                "from an annotated interval with zero overlapping genes. Use the raw and adjusted spans for "
                "each locus separately, including chromosome 8; neither is a causal confidence interval."
            ),
        ]
    )


if __name__ == "__main__":
    app.run()
