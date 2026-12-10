# /// script
# requires-python = ">=3.14"
# dependencies = [
#   "flyte",
#   "marimo",
#   "stargazer-bio",
#   "matplotlib==3.11.2",
# ]
#
# [tool.pixi.workspace]
# channels = ["conda-forge", "bioconda"]
# platforms = ["linux-64"]
#
# [tool.pixi.dependencies]
# python = "3.14.*"
# gatk4 = "==4.2.5.0"
# bwa = "==0.7.19"
# samtools = "==1.21"
# sambamba = "==1.0.1"
# bcftools = "==1.21"
# fastp = "==0.23.4"
#
# [tool.pixi.pypi-dependencies]
# stargazer-bio = { path = "/stargazer" }
#
# [tool.stargazer]
# owners = ["maintainers"]
# ///
"""### Tepary bean resequencing: raw reads to a hard-filtered SNP callset.

An independent reanalysis of the public resequencing data behind
doi:10.64898/2026.11.24.768977. One accession goes through fastp, BWA-MEM,
duplicate removal and GATK HaplotypeCaller on a 1 Mb interval of Chr08, then
is joint-genotyped and hard-filtered with the authors' published SNP filter.
"""

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")

with app.setup:
    import asyncio
    import csv
    import gzip
    import io
    import json
    import re
    import shutil
    from pathlib import Path

    import flyte
    import marimo as mo
    from stargazer import R1, R2, Reference, Variants, assemble
    from stargazer.assets import (
        AlignerIndex,
        Asset,
        ReferenceIndex,
        SequenceDict,
        VariantsIndex,
    )
    from stargazer.config import STARGAZER_ENV_VARS, STARGAZER_SECRETS, logger
    from stargazer.images import notebook_image
    from stargazer.notebooks import notebook_env
    from stargazer.notebooks.ui import dispatch, run_location
    from stargazer.utils import run, temp_dir
    from stargazer.utils.fetch import RemoteFile, fetch_remote

    main_name = "Tepary resequencing"
    main_description = (
        "Tepary bean reads to a hard-filtered SNP callset on a Chr08 interval."
    )
    main_env = notebook_env.clone_with(
        name="notebook", resources=flyte.Resources(cpu=2, memory="4Gi")
    )
    # One image, built from this notebook's header, and one environment per
    # resource class, so the orchestrating parent stays small while its
    # children are sized to the work they do.
    tepary_env = flyte.TaskEnvironment(
        name="tepary",
        image=notebook_image(__file__, "stargazer-tepary"),
        resources=flyte.Resources(cpu=2, memory="4Gi", disk="30Gi"),
        env_vars=STARGAZER_ENV_VARS,
        secrets=STARGAZER_SECRETS,
    )
    sample_env = tepary_env.clone_with(
        name="tepary-sample",
        resources=flyte.Resources(cpu=4, memory="20Gi", disk="100Gi"),
    )
    cohort_env = tepary_env.clone_with(
        name="tepary-cohort",
        resources=flyte.Resources(cpu=4, memory="24Gi", disk="30Gi"),
    )
    pipeline_env = tepary_env.clone_with(
        name="tepary-pipeline",
        resources=flyte.Resources(cpu=1, memory="1Gi", disk="5Gi"),
        depends_on=[tepary_env, sample_env, cohort_env],
    )

    BUILD = "Frijol_Bayo.gnm1.QH8L"
    INTERVAL = "Chr08:1-1000000"
    SOURCE_COMMIT = "10d04d88f0ef5249d7d356127ba2dca558defcce"
    # LegumeInfo's host answers a default Python User-Agent with a 403.
    HEADERS = {"User-Agent": "stargazer-community-notebooks/tepary-bean-resequencing"}
    REFERENCE = RemoteFile(
        url="https://data.legumeinfo.org/Phaseolus/acutifolius/genomes/"
        "Frijol_Bayo.gnm1.QH8L/phaac.Frijol_Bayo.gnm1.QH8L.genome_main.fna.gz",
        size=154919489,
        sha256="6bb4808ff0a331dccb055ab6aaf5f8c70f250f4d2509c54d9452281db9a07372",
        md5="7bf20c71a9e97bf0410ffc007ea54743",
    )
    # The first paired WGS run of PRJNA1119990 in accession order, with the
    # sizes and MD5s ENA's file report lists for its two mates.
    RUN_ID = "SRR29696465"
    READS = [
        RemoteFile(
            url=f"https://ftp.sra.ebi.ac.uk/vol1/fastq/SRR296/065/{RUN_ID}/{RUN_ID}_{mate}.fastq.gz",
            size=size,
            md5=md5,
        )
        for mate, size, md5 in (
            (1, 1467107086, "b7247262f409c1214e13c7c51f1a4455"),
            (2, 1500029899, "b0fb98d29d894f666027573d6b0e1972"),
        )
    ]
    # The authors' code (commit above), which the default filter follows. The
    # paper's methods print different cutoffs; see the fidelity note below.
    SNP_FILTERS = [
        ("lowQD", "QD < 2.0"),
        ("highFS", "FS > 60.0"),
        ("lowMQ", "MQ < 40.0"),
        ("highSOR", "SOR > 3.0"),
        ("lowMQRankSum", "MQRankSum < -12.5"),
        ("lowReadPosRankSum", "ReadPosRankSum < -8.0"),
    ]


@app.function
async def command_to_file(command: list[str], output: Path) -> None:
    """Run `command` with its stdout streamed to `output`, so BWA's SAM never sits in memory.

    Raises with the tail of the tool's stderr when it exits non-zero.
    """
    stderr = output.with_suffix(".stderr")
    with output.open("wb") as target, stderr.open("wb") as errors:
        process = await asyncio.create_subprocess_exec(
            *map(str, command), stdout=target, stderr=errors
        )
        code = await process.wait()
    if code:
        raise RuntimeError(
            f"{command[0]} failed ({code}): {stderr.read_text()[-4000:]}"
        )


@app.function
def resolve_interval(ref_path: Path, interval: str) -> str:
    """Name a calling interval's contig in full, as the reference spells it.

    LegumeInfo prefixes every contig with the assembly (`phaac.Frijol_Bayo.gnm1.Chr08`),
    so `Chr08:1-1000000` resolves to the one contig that ends in `Chr08`, read
    from the .fai that `Reference.fetch()` places beside the FASTA. Coordinates
    must lie inside that contig.
    """
    contigs = {
        f[0]: int(f[1])
        for line in Path(str(ref_path) + ".fai").read_text().splitlines()
        if (f := line.split("\t"))
    }
    match = re.fullmatch(r"([^:]+):([0-9]+)-([0-9]+)", interval)
    names = [n for n in contigs if match and n.endswith("." + match[1])]
    if len(names) != 1 or not 1 <= int(match[2]) <= int(match[3]) <= contigs[names[0]]:
        raise ValueError(
            f"{interval} is not an interval of one contig of this reference"
        )
    return f"{names[0]}:{match[2]}-{match[3]}"


@app.function
async def store_variants(
    path: Path, ref: Reference, caller: str, sources: list[str], kind: str = "vcf"
) -> Variants:
    """Store a compressed VCF and its tabix index as one Variants asset."""
    vcf = await Variants.store(
        path,
        sample_id=RUN_ID,
        build=ref.build,
        caller=caller,
        variant_type=kind,
        source_cids=sources,
        source_samples=[RUN_ID],
    )
    await VariantsIndex.store(
        Path(str(path) + ".tbi"), sample_id=RUN_ID, companion_of=vcf.cid
    )
    return vcf


@app.function
@tepary_env.task(cache="disable")
async def prepare_tepary_reference() -> Reference:
    """Resolve the Frijol Bayo reference from the asset store, building it only if absent.

    Looks up a Reference of this build whose `source_md5` is the LegumeInfo
    file's published MD5 and reuses it when its seven companions (the .fai,
    the GATK dictionary and the five BWA index files) are all stored.
    Otherwise `fetch_remote` downloads the FASTA, checking its pinned size,
    SHA-256 and MD5; samtools, GATK and BWA index it; and the FASTA and every
    companion are stored as assets. Its cache is disabled because it resolves
    by name from the store, which its (empty) inputs don't capture. It runs
    in `tepary_env`: the reference is about 0.5 GB (peak 1.5 GiB indexing it).
    """
    stored = await Reference.find(required=False, build=BUILD, source_md5=REFERENCE.md5)
    if stored and len(await assemble(companion_of=stored.cid)) == 7:
        logger.info(f"Reference {stored.cid} found in the asset store; not downloading")
        return stored
    output = temp_dir()
    fetched = await fetch_remote(REFERENCE, output, headers=HEADERS)
    fasta = output / "Frijol_Bayo.fa"
    with gzip.open(fetched.path, "rb") as source, fasta.open("wb") as target:
        shutil.copyfileobj(source, target)
    ref = await Reference.store(
        fasta, build=BUILD, keyvalues={"source_md5": REFERENCE.md5}
    )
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
async def resolve_reads(output: Path) -> tuple[R1, list[Path], str]:
    """Return the run's first-mate asset, both FASTQ paths and where they came from.

    Looks both mates up in the asset store by run and ENA MD5 first. Only when
    either is missing does it download both with `fetch_remote` (size and MD5
    checked) and store them as R1/R2 assets, so later runs find them. The
    source, `asset store` or `ENA download`, is recorded in the sample's QC.
    """
    found = [
        await kind.find(required=False, sample_id=RUN_ID, ena_md5=file.md5)
        for kind, file in zip((R1, R2), READS)
    ]
    if all(found):
        return found[0], [await asset.fetch() for asset in found], "asset store"
    paths = [(await fetch_remote(file, output)).path for file in READS]
    raw1 = await R1.store(
        paths[0],
        sample_id=RUN_ID,
        sequencing_platform="ILLUMINA",
        keyvalues={"bioproject": "PRJNA1119990", "ena_md5": READS[0].md5},
    )
    await R2.store(
        paths[1],
        sample_id=RUN_ID,
        mate_cid=raw1.cid,
        sequencing_platform="ILLUMINA",
        keyvalues={"ena_md5": READS[1].md5},
    )
    return raw1, paths, "ENA download"


@app.function
@sample_env.task(cache="auto")
async def call_tepary_sample(ref: Reference, interval: str) -> Variants:
    """The accession's reads → fastp → BWA-MEM → duplicate removal → diploid GVCF.

    fastp trims at its defaults; BWA-MEM aligns to the whole reference even
    though `interval` limits calling, so reads from elsewhere in the genome
    cannot pile onto the window; samtools sorts; sambamba removes duplicates;
    GATK HaplotypeCaller (ploidy 2, GVCF mode, `--max-alternate-alleles 6`)
    calls inside `interval` only. There is no BQSR, because no tepary truth
    set exists. It stores the GVCF with a QC report (reads kept, mapped
    fraction after duplicate removal, mean depth) as its companion, and
    returns the GVCF. Its output is fixed by its inputs, so Flyte's cache is
    on. It runs in `sample_env`: 4 CPUs for the threaded tools, and memory for
    samtools' sort buffers and a 16 GB GATK heap (peak 11.9 GiB).
    """
    output = temp_dir()
    ref_path = await ref.fetch()
    interval = resolve_interval(ref_path, interval)
    raw1, raw_paths, reads_source = await resolve_reads(output)
    clean = [output / f"clean_{mate}.fastq.gz" for mate in (1, 2)]
    await run(
        ["fastp", "--in1", raw_paths[0], "--in2", raw_paths[1]]
        + ["--out1", clean[0], "--out2", clean[1], "--thread", 4]
        + ["--json", output / "fastp.json", "--html", output / "fastp.html"]
    )
    sam = output / "aligned.sam"
    read_group = rf"@RG\tID:{RUN_ID}\tSM:{RUN_ID}\tPL:ILLUMINA"
    await command_to_file(
        ["bwa", "mem", "-M", "-t", "4", "-R", read_group, ref_path, *clean], sam
    )
    sorted_bam, dedup_bam = output / "sorted.bam", output / "dedup.bam"
    await run(["samtools", "sort", "-@", 4, "-m", "2G", "-o", sorted_bam, sam])
    sam.unlink()
    await run(["sambamba", "markdup", "-t", 4, "-r", sorted_bam, dedup_bam])
    await run(["samtools", "index", dedup_bam])
    gvcf_path = output / f"{RUN_ID}.g.vcf.gz"
    await run(
        ["gatk", "--java-options", "-Xmx16g", "HaplotypeCaller", "-R", ref_path]
        + ["-I", dedup_bam, "-O", gvcf_path, "-ERC", "GVCF", "--sample-ploidy", 2]
        + ["--max-alternate-alleles", 6, "--max-genotype-count", 1024]
        + ["--native-pair-hmm-threads", 4, "-L", interval]
    )
    gvcf = await store_variants(
        gvcf_path, ref, "tepary_haplotype_caller", [raw1.cid], "gvcf"
    )
    flags, _ = await run(["samtools", "flagstat", "-O", "json", dedup_bam])
    coverage, _ = await run(["samtools", "coverage", dedup_bam])
    contigs = list(csv.DictReader(io.StringIO(coverage), delimiter="\t"))
    bases = sum(int(c["endpos"]) - int(c["startpos"]) + 1 for c in contigs)
    depth = sum(
        (int(c["endpos"]) - int(c["startpos"]) + 1) * float(c["meandepth"])
        for c in contigs
    )
    kept = json.loads(flags)["QC-passed reads"]
    fastp = json.loads((output / "fastp.json").read_text())["summary"]
    qc = {
        "reads_source": reads_source,
        "reads_before": fastp["before_filtering"]["total_reads"],
        "reads_after": fastp["after_filtering"]["total_reads"],
        "post_dedup_reads": kept["total"],
        "post_dedup_mapped_reads": kept["mapped"],
        "mean_depth_full_reference": depth / bases,
    }
    (output / "sample-qc.json").write_text(json.dumps(qc, indent=2))
    await Asset.store(
        output / "sample-qc.json",
        keyvalues={"asset": "tepary_sample_qc", "companion_of": gvcf.cid},
    )
    return gvcf


@app.function
def summarize_snps(path: Path) -> dict:
    """Count the PASS biallelic SNPs in a VCF and their transitions and transversions."""
    transitions, transversions = 0, 0
    with gzip.open(path, "rt") as source:
        for line in source:
            if line.startswith("#"):
                continue
            fields = line.split("\t")
            if fields[3].upper() + fields[4].upper() in {"AG", "GA", "CT", "TC"}:
                transitions += 1
            else:
                transversions += 1
    return {
        "sites": transitions + transversions,
        "ts_tv": round(transitions / transversions, 2),
    }


@app.function
@cohort_env.task(cache="auto")
async def finish_tepary_cohort(ref: Reference, gvcf: Variants) -> Variants:
    """Joint-genotype the GVCF, hard-filter SNPs, and store the callset with its summary.

    CombineGVCFs then GenotypeGVCFs (the authors' route) make the joint VCF;
    SelectVariants keeps biallelic SNPs; VariantFiltration tags each failure
    under the authors' filter (`SNP_FILTERS`); `bcftools view -f PASS` keeps
    the passing sites. No VQSR is run. It stores the final PASS VCF with a
    `summary.json` companion (site count, Ts/Tv, the sample's QC, the filter
    and the input CIDs) and returns the VCF. Its output is fixed by its
    inputs, so Flyte's cache is on. It runs in `cohort_env`: genotyping needs
    a 16 GB GATK heap.
    """
    output = temp_dir()
    ref_path = await ref.fetch()
    gvcf_path = await gvcf.fetch()
    java = ["gatk", "--java-options", "-Xmx16g"]
    combined, joint = output / "combined.g.vcf.gz", output / "joint.vcf.gz"
    await run([*java, "CombineGVCFs", "-R", ref_path, "-V", gvcf_path, "-O", combined])
    await run([*java, "GenotypeGVCFs", "-R", ref_path, "-V", combined, "-O", joint])
    snps, tagged = output / "snps.vcf.gz", output / "tagged.vcf.gz"
    final = output / f"{RUN_ID}.snps.vcf.gz"
    await run(
        ["gatk", "SelectVariants", "-R", ref_path, "-V", joint]
        + ["--select-type-to-include", "SNP", "--restrict-alleles-to", "BIALLELIC"]
        + ["-O", snps]
    )
    await run(
        ["gatk", "VariantFiltration", "-R", ref_path, "-V", snps, "-O", tagged]
        + [
            arg
            for name, expr in SNP_FILTERS
            for arg in ("--filter-name", name, "--filter-expression", expr)
        ]
    )
    await run(
        ["bcftools", "view", "-f", "PASS", "-m2", "-M2", "-v", "snps"]
        + ["-Oz", "-o", final, tagged]
    )
    await run(["bcftools", "index", "-t", final])
    result = await store_variants(final, ref, "tepary_hard_filter", [gvcf.cid])
    summary = summarize_snps(final) | {
        "run_accession": RUN_ID,
        "interval": INTERVAL,
        "filters": SNP_FILTERS,
        "reference_cid": ref.cid,
        "gvcf_cid": gvcf.cid,
        "final_vcf_cid": result.cid,
        "sample_qc": json.loads((gvcf_path.parent / "sample-qc.json").read_text()),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    await Asset.store(
        output / "summary.json",
        keyvalues={"asset": "tepary_summary", "companion_of": result.cid},
    )
    return result


@app.function
@pipeline_env.task(cache="disable")
async def tepary_resequencing() -> Variants:
    """The workflow: reference, then the accession's GVCF, then the filtered callset.

    This is the one task a notebook cell submits; it is a plain async task
    that awaits the others, so Flyte runs each as its own action, in order:
    `prepare_tepary_reference`, `call_tepary_sample` and `finish_tepary_cohort`.
    There is one accession, so nothing fans out. It holds no data itself, so
    it runs in `pipeline_env` with 1 CPU and 1 GiB, leaving the project's
    resources to its children. Its cache is disabled: it resolves the
    reference from the asset store by name, which its own (empty) inputs don't
    capture, while the children it calls are cached on theirs.
    """
    ref = await prepare_tepary_reference()
    gvcf = await call_tepary_sample(ref=ref, interval=INTERVAL)
    return await finish_tepary_cohort(ref=ref, gvcf=gvcf)


@app.cell
def _():
    launch = mo.ui.run_button(label="Run resequencing")
    where = run_location()
    mo.vstack(
        [
            mo.md(f"""
    # Tepary bean resequencing

    An independent reanalysis of the public resequencing data in *Whole-genome
    resequencing and indoor phenotyping resolve the genetic architecture of
    drought stress response in tepary bean*
    ([preprint, CC-BY 4.0](https://doi.org/10.64898/2026.11.24.768977)). The
    study sequenced 363 accessions and reports 6.9 million SNPs. This notebook
    reproduces the variant-calling half on one accession, `{RUN_ID}`, over
    `{INTERVAL}`: from raw reads to the hard-filtered biallelic SNPs there.

    **How it is organized.** The setup at the top of the file holds the
    imports, the tool versions pinned in the script header (the same header
    builds the task image) and the task environments. The pinned inputs are
    the [LegumeInfo reference](https://data.legumeinfo.org/Phaseolus/acutifolius/genomes/Frijol_Bayo.gnm1.QH8L/)
    and the run's two FASTQs from
    [ENA](https://www.ebi.ac.uk/ena/browser/view/PRJNA1119990), each checked
    against its published size and hash when it is downloaded, and only
    downloaded when the asset store does not already hold it. The button below
    submits `tepary_resequencing` through `dispatch()`; it resolves the
    reference, calls the sample, then joint-genotypes and filters. Re-running
    the cell attaches to the run already started for the same code instead of
    starting another. BWA aligns to the whole reference, so the interval limits
    calling only, and the reads are downloaded in full (about 3 GB).

    **Methods.** fastp, BWA-MEM, sambamba duplicate removal, GATK 4.2.5.0
    diploid HaplotypeCaller (GVCF), CombineGVCFs, GenotypeGVCFs, then the
    authors'
    [published SNP filter](https://github.com/Leon-Yu0320/Tepary-Genomic-Studies/blob/{SOURCE_COMMIT}/README.md).
    There is no BQSR or VQSR, because no tepary truth resources exist.

    **Fidelity.** The filter printed in the paper's methods (p. 5) is
    `QD < 2.0 || FS > 60.0 || MQ < 40.0 || MQRankSum < 12.5 || ReadPosRankSum
    < 8.0`. The authors' code instead adds `SOR > 3` and writes the rank-sum
    cutoffs as -12.5 and -8. Rank-sum annotations centre near zero, so the
    printed positive cutoffs would reject nearly every site that carries them
    (inferred from where those annotations centre, not run here); the signs
    may have been lost in typesetting, which the paper does not say. The
    notebook runs the authors' code, which is what their pipeline ran.
    Other deviations that could move the count: BWA 0.7.19 for the paper's
    0.7.17, fastp at its defaults, and sambamba duplicate removal without the
    paper's mapping-quality filter.

    **Outside this notebook:** the phenotypes (Dryad), population structure,
    GEMMA/EMMAX association and the paper's per-locus analysis.
    """),
            where,
            launch,
        ]
    )
    return launch, where


@app.cell
async def _(launch, where):
    mo.stop(not launch.value, mo.md("Press **Run resequencing**."))
    # `dispatch` submits the run (or, on this machine, runs it), keyed on the
    # task, this file's code and its inputs: re-running the cell attaches to it
    # or recovers it instead of submitting another.
    with mo.status.spinner(title="Resequencing the accession..."):
        result = await dispatch(where, tepary_resequencing)
    mo.md(f"Run finished: final PASS-SNP VCF `{result.cid}`.")
    return (result,)


@app.cell
async def _(result):
    import matplotlib.pyplot as plt

    _vcf = Path(await result.fetch())
    _summary = json.loads((_vcf.parent / "summary.json").read_text())
    _qc = _summary["sample_qc"]
    with gzip.open(_vcf, "rt") as _source:
        _positions = [
            int(line.split("\t")[1]) for line in _source if not line.startswith("#")
        ]
    _mapped = _qc["post_dedup_mapped_reads"] / _qc["post_dedup_reads"]
    _fig, _ax = plt.subplots(figsize=(8, 2.5))
    _ax.hist(_positions, bins=range(0, 1_000_001, 50_000), color="#3b6ea5")
    _ax.set(
        xlabel="Chr08 position (bp)",
        ylabel="SNPs per 50 kb",
        title=RUN_ID,
        xlim=(0, 1e6),
    )
    _fig.tight_layout()
    mo.vstack(
        [
            mo.md(
                f"## Result\n**{_summary['sites']:,} PASS biallelic SNPs** in "
                f"`{_summary['interval']}`, Ts/Tv **{_summary['ts_tv']}**, with "
                f"**{_mapped:.1%}** of post-duplicate reads mapped. Final VCF CID "
                f"`{result.cid}`; reads came from the {_qc['reads_source']}. The plot "
                "shows where the SNPs fall along the interval; a Ts/Tv near 2 is "
                "typical of real SNPs and a much lower one points to false calls. "
                "These are diagnostics, not an accuracy estimate."
            ),
            _fig,
            mo.md("## Comparison with the paper"),
            mo.ui.table(
                [
                    {
                        "quantity": "Biallelic SNPs",
                        "paper": "6,912,813 across 363 accessions (p. 15, Table S3)",
                        "this notebook": f"{_summary['sites']:,} in 1 Mb of one accession",
                        "reading": "Not comparable: one accession carries only its own "
                        "differences from the reference, while the paper's count is the "
                        "union over 363, and 1 Mb is not a genome-wide mean.",
                    },
                    {
                        "quantity": "Mean sequencing depth",
                        "paper": "6.59 to 12.69x per accession (p. 15, Table S2)",
                        "this notebook": f"{_qc['mean_depth_full_reference']:.1f}x",
                        "reading": "Same quantity, taken here over the whole reference "
                        "after duplicate removal; one accession cannot reproduce a range.",
                    },
                ],
                selection=None,
            ),
        ]
    )


@app.cell
def _():
    import importlib.metadata as _md
    import os as _os

    mo.md(f"""
    ## Attribution and scope

    **Paper reanalysed.** Srinivasan, A.; Yu, L.; Nichols, R.; Miller, E.; Voss, A.;
    Nelson, A. D. L.; Pauli, D.; Porch, T.; Julkowska, M. M. *Whole-genome
    resequencing and indoor phenotyping resolve the genetic architecture of drought
    stress response in tepary bean.* bioRxiv (version 1, posted 2026-11-26).
    [doi:10.64898/2026.11.24.768977](https://doi.org/10.64898/2026.11.24.768977),
    licensed CC-BY 4.0. Methods: the paper's Materials and methods (PDF pp. 5 and
    11-14) and the authors' code,
    [Tepary-Genomic-Studies](https://github.com/Leon-Yu0320/Tepary-Genomic-Studies/tree/{SOURCE_COMMIT})
    at commit `{SOURCE_COMMIT[:7]}`.

    **Data.** Reads: ENA/NCBI SRA run {RUN_ID} of BioProject
    [PRJNA1119990](https://www.ebi.ac.uk/ena/browser/view/PRJNA1119990), public
    INSDC data. Reference: *P. acutifolius* Frijol Bayo `{BUILD}` from
    [LegumeInfo](https://data.legumeinfo.org/Phaseolus/acutifolius/genomes/Frijol_Bayo.gnm1.QH8L/),
    a copy of the JGI Phytozome assembly (the paper names the reference G40001; same
    assembly by provenance, files not compared byte for byte; cite Moghaddam et al.
    2021, *Nat. Commun.*
    [10.1038/s41467-021-22858-x](https://doi.org/10.1038/s41467-021-22858-x)).
    The reference's SHA-256 is `{REFERENCE.sha256}`.

    **This is an independent reanalysis, not endorsed by the authors.** It runs one
    accession on `{INTERVAL}`, without BQSR or VQSR, so it does not reproduce the
    paper's callset or any genome-wide result.

    **Versions.** Stargazer SDK `{_md.version("stargazer-bio")}`, notebook image
    `{_os.environ.get("STARGAZER_NOTEBOOK_IMAGE", "not a hosted pod")}`; the tools of
    the task image are pinned in the script header (GATK 4.2.5.0, BWA 0.7.19,
    samtools 1.21, sambamba 1.0.1, bcftools 1.21, fastp 0.23.4).
    """)


if __name__ == "__main__":
    app.run()
