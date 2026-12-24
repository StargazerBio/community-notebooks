# /// script
# requires-python = ">=3.14"
# dependencies = [
#   "flyte",
#   "marimo",
#   "stargazer-bio>=2026.12.10",
# ]
#
# [tool.pixi.workspace]
# channels = ["conda-forge", "bioconda"]
# platforms = ["linux-64"]
#
# [tool.pixi.dependencies]
# python = "3.14.*"
# samtools = "==1.21"
# bcftools = "==1.21"
#
# [tool.pixi.pypi-dependencies]
# stargazer-bio = { path = "/stargazer" }
#
# [tool.stargazer]
# owners = ["maintainers"]
# ///
"""### Bangladeshi rice: the Rc pericarp-colour alleles, called from raw reads.

An independent reanalysis of the public data behind
doi:10.64898/2026.12.08.772315. Three cultivars, one per Rc allele class, go
from DDBJ reads through BWA-MEM2 and GATK to a hard-filtered callset over a
1 Mb window around Rc, and their genotypes at the two Rc variants are read
beside the paper's classes and the authors' own VCF.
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
    import shutil
    import zipfile
    from pathlib import Path
    from typing import NamedTuple
    from urllib.parse import urlparse

    import aiofiles
    import aiohttp
    import flyte
    import marimo as mo

    from stargazer import (
        R1,
        R2,
        Alignment,
        AlignmentIndex,
        Reference,
        Variants,
        VariantsIndex,
    )
    from stargazer.config import STARGAZER_ENV_VARS, STARGAZER_SECRETS, logger
    from stargazer.images import notebook_image
    from stargazer.notebooks import notebook_env
    from stargazer.notebooks.ui import dispatch, run_location
    from stargazer.tasks import (
        bwa_mem2_index,
        bwa_mem2_mem,
        create_sequence_dictionary,
        haplotype_caller,
        joint_call_gvcfs,
        samtools_faidx,
        sort_sam,
    )
    from stargazer.tasks.gatk.env import gatk_env
    from stargazer.utils import run, temp_dir
    from stargazer.utils.fetch import RemoteFile, fetch_remote

    main_name = "Rice Rc alleles"
    main_description = "Three Bangladeshi rice cultivars called at the Rc locus."
    main_env = notebook_env.clone_with(
        name="notebook", resources=flyte.Resources(cpu=2, memory="4Gi")
    )
    # One image from this notebook's header for the notebook-defined tasks
    # (samtools and bcftools); the SDK tasks it calls run on the SDK's own
    # GATK image. One environment per resource class, so the orchestrating
    # parent stays small while the children are sized to their work.
    rice_env = flyte.TaskEnvironment(
        name="rice-rc",
        image=notebook_image(__file__, "stargazer-rice-rc"),
        resources=flyte.Resources(cpu=2, memory="2Gi", disk="20Gi"),
        env_vars=STARGAZER_ENV_VARS,
        secrets=STARGAZER_SECRETS,
    )
    reads_env = rice_env.clone_with(
        name="rice-rc-reads",
        resources=flyte.Resources(cpu=2, memory="4Gi", disk="40Gi"),
    )
    window_env = rice_env.clone_with(
        name="rice-rc-window",
        resources=flyte.Resources(cpu=2, memory="2Gi", disk="60Gi"),
    )
    pipeline_env = rice_env.clone_with(
        name="rice-rc-pipeline",
        resources=flyte.Resources(cpu=1, memory="1Gi", disk="5Gi"),
        depends_on=[rice_env, reads_env, window_env, gatk_env],
    )
    # Resources for the SDK tasks, set at each call: their defaults (1 to 6 GiB,
    # no disk) fit the SDK's demo data, not a whole rice genome's reads. Memory
    # here and above is sized from each step's peak anonymous memory on these
    # inputs (BG058, the most reads): index 8.9 GiB, alignment 3.9, sort 3.1,
    # HaplotypeCaller 2.7, window cut 1.3, joint calling and comparison 0.9.
    # GATK's Java heap is a quarter of the limit, so sort (1.2 GiB live heap)
    # and HaplotypeCaller (0.9) keep more headroom than the rest.
    INDEX_RESOURCES = flyte.Resources(cpu=2, memory="12Gi", disk="20Gi")
    ALIGN_RESOURCES = flyte.Resources(cpu=4, memory="6Gi", disk="60Gi")
    SORT_RESOURCES = flyte.Resources(cpu=2, memory="8Gi", disk="60Gi")
    CALL_RESOURCES = flyte.Resources(cpu=2, memory="6Gi", disk="20Gi")
    JOINT_RESOURCES = flyte.Resources(cpu=2, memory="2Gi", disk="20Gi")

    BUILD = "IRGSP-1.0"
    CHROM = "7"
    WINDOW = f"{CHROM}:5500000-6500000"
    C470FS = 6068071  # 14-bp deletion, the Rc (rc) frameshift
    C451STAR = 6068017  # nonsense, the rare Rc-s allele
    REFERENCE = RemoteFile(
        url="https://ftp.ebi.ac.uk/ensemblgenomes/pub/release-63/plants/fasta/"
        "oryza_sativa/dna/Oryza_sativa.IRGSP-1.0.dna.toplevel.fa.gz",
        size=114731629,
        sha256="abe7b2ecd9eb545f106886063c79a7b39a764e4394a36688da4621c3a00158b2",
        md5="3e9902a7a5cb77ba2bb934a0064a675d",
    )
    ZENODO = "https://zenodo.org/records/24962314/files"
    TABLES = RemoteFile(
        f"{ZENODO}/data_phenotypes_tables.zip?download=1",
        size=459595,
        md5="4a8aedd455b229e0c922281ba0c1f126",
    )
    GENOTYPES = RemoteFile(
        f"{ZENODO}/genotypes_VCF_260425.zip?download=1",
        size=92841775,
        md5="0e4252fa40c0e5ef657cf07bb1805b99",
    )

    class Cultivar(NamedTuple):
        """One accession: Table S1's ID and name, its DDBJ run and its two mates."""

        iid: str
        name: str
        run: str
        reads: tuple[RemoteFile, RemoteFile]

    def mates(acc: str, *files: tuple[int, str]) -> tuple[RemoteFile, RemoteFile]:
        """The run's two FASTQs on ENA's mirror of DDBJ, with ENA's sizes and MD5s."""
        return tuple(
            RemoteFile(
                f"https://ftp.sra.ebi.ac.uk/vol1/fastq/{acc[:6]}/00{acc[-1]}/{acc}/{acc}_{n}.fastq.gz",
                size=size,
                md5=md5,
            )
            for n, (size, md5) in enumerate(files, 1)
        )

    # The smallest complete run of each Rc class of the paper's Table S4, among
    # the accessions it names for the first two (BRRI dhan84 or BINA dhan20;
    # BRRI dhan80 or BRRI dhan50). ID, name and run from Table S1 and ENA's run
    # titles, then each mate's size and MD5 from ENA. Total FASTQ is 20.2 GB.
    CULTIVARS = {
        row[0]: Cultivar(
            *row[:3], mates(row[2], (int(row[3]), row[4]), (int(row[5]), row[6]))
        )
        for row in (
            line.split("|")
            for line in (
                "BG001|BRRI dhan84|DRR1080024|3555011781|5f34fa4178c36e76825312df467949ab|3714452900|e83c66362d72773ce0c8b3dee086286d",
                "BG058|BRRI dhan80|DRR1080080|2793058388|5c542a9baf11dcec7f27e379013edb9b|2763709339|6ce47211afd3541fe3ec9ed46fe94309",
                "BG002|BRRI dhan28|DRR1080025|3578609063|1bd8ce650fd56d0f7d7637e6e353a7aa|3746467958|47960bec280f0c03ed18b821dee1f65d",
            )
        )
    }
    # The paper's hard filters (p. 7), as bcftools expressions that mark a
    # failing site; a site missing the annotation is not marked, as in GATK.
    SNP_FILTERS = [
        ("lowQD", "QD<2.0"),
        ("highFS", "FS>60.0"),
        ("lowMQ", "MQ<20.0"),
        ("lowMQRankSum", "MQRankSum<-12.5"),
        ("lowReadPosRankSum", "ReadPosRankSum<-8.0"),
    ]
    INDEL_FILTERS = [
        ("lowQD", "QD<2.0"),
        ("highFS", "FS>200.0"),
        ("lowReadPosRankSum", "ReadPosRankSum<-20.0"),
    ]


@app.function
async def fetch_in_parts(file: RemoteFile, directory: Path, parts: int = 4) -> Path:
    """Download `file` in 64 MB ranges, `parts` at a time, then verify it with `fetch_remote`.

    ENA serves one connection at well under 1 MB/s, so a single stream of a
    3.5 GB FASTQ outlasts `fetch_remote`'s one-hour limit and, when the server
    drops it, starts again from nothing. Ranged requests to the same URL run
    side by side and each is retried on its own. The file is written in place;
    `fetch_remote` then checks its pinned size and MD5 and returns it without
    a request, or downloads it whole if the check fails.
    """
    dest = directory / Path(urlparse(file.url).path).name
    directory.mkdir(parents=True, exist_ok=True)
    with dest.open("wb") as f:
        f.truncate(file.size)
    slots = asyncio.Semaphore(parts)

    async def part(start: int) -> None:
        """Fetch bytes `start` to `start + 64 MB` into `dest`, retrying a dropped connection."""
        end = min(start + 2**26, file.size) - 1
        async with slots:
            for attempt in range(10):
                try:
                    async with (
                        aiohttp.ClientSession(
                            timeout=aiohttp.ClientTimeout(
                                total=600, sock_connect=30, sock_read=60
                            )
                        ) as session,
                        session.get(
                            file.url, headers={"Range": f"bytes={start}-{end}"}
                        ) as response,
                        aiofiles.open(dest, "r+b") as out,
                    ):
                        response.raise_for_status()
                        await out.seek(start)
                        async for chunk in response.content.iter_chunked(2**20):
                            await out.write(chunk)
                    return
                except aiohttp.ClientError, TimeoutError:
                    if attempt == 9:
                        raise
                    await asyncio.sleep(30 * (attempt + 1))

    await asyncio.gather(*(part(start) for start in range(0, file.size, 2**26)))
    return (await fetch_remote(file, directory)).path


@app.function
def parse_vcf(text: str) -> tuple[dict, list[str]]:
    """Read VCF text into `{(pos, ref, alt): record}` for one contig, and its sample names.

    A record holds `qual`, `filter` and, per sample, `gt` (alleles as indices,
    `/` separated), `dp` and `gq`. Header lines are skipped.
    """
    records, samples = {}, []
    for line in text.splitlines():
        if line.startswith("#CHROM"):
            samples = line.split("\t")[9:]
        if line.startswith("#"):
            continue
        f = line.split("\t")
        keys = f[8].split(":")
        calls = {}
        for sample, value in zip(samples, f[9:], strict=True):
            call = dict(zip(keys, value.split(":")))
            calls[sample] = {
                "gt": call["GT"].replace("|", "/"),
                "dp": int(call["DP"]) if call.get("DP", ".") != "." else 0,
                "gq": int(call["GQ"]) if call.get("GQ", ".") != "." else 0,
            }
        records[(int(f[1]), f[3], f[4])] = {
            "qual": float(f[5]) if f[5] != "." else 0.0,
            "filter": f[6],
            "calls": calls,
        }
    return records, samples


@app.function
def gwas_genotype(call: dict) -> str:
    """The paper's GWAS genotype rule (p. 7): heterozygous, GQ < 20 or DP < 9 become missing."""
    alleles = call["gt"].split("/")
    if "." in alleles or alleles[0] != alleles[-1] or call["gq"] < 20 or call["dp"] < 9:
        return "./."
    return call["gt"]


@app.function
def rc_state(records: dict, pos: int, sample: str, insertion: bool) -> dict:
    """What `sample`'s call at `pos` says about one Rc variant.

    `insertion` marks the C470fs site, whose reference allele is the 14-bp
    deletion (Nipponbare is a white-pericarp rc) and whose ALT is the intact
    14-bp insertion; the other site is a SNV whose ALT is the nonsense allele.
    Returns the genotype, its DP, GQ and filter, and `state`: `variant` when the
    call is homozygous for the ALT allele, `reference` when for the reference,
    otherwise `unresolved`; `none` when the cohort has no record at `pos`.
    """
    for (p, ref, alt), record in records.items():
        if p != pos or "," in alt or (len(alt) - len(ref) == 14) != insertion:
            continue
        call = record["calls"][sample]
        state = {"1/1": "variant", "0/0": "reference"}.get(call["gt"], "unresolved")
        return call | {"state": state, "filter": record["filter"]}
    return {"gt": "no record", "dp": 0, "gq": 0, "state": "none", "filter": ""}


@app.function
def rc_class(c470fs: str, c451star: str) -> str:
    """The Rc class two homozygous states stand for, named as the paper does (p. 14)."""
    return {
        ("variant", "reference"): "Rc",
        ("reference", "reference"): "rc",
        ("variant", "variant"): "Rc-s",
    }.get((c470fs, c451star), "unresolved")


@app.function
@rice_env.task(cache="disable")
async def resolve_rice_reference() -> Reference:
    """Resolve the IRGSP-1.0 reference from the asset store, downloading it only if absent.

    Looks up a Reference of build `IRGSP-1.0` whose `source_md5` is the pinned
    Ensembl Plants file's MD5 (release 63, assembly GCA_001433935.1, the
    chromosomes 1 to 12, Mt, Pt and the unplaced scaffolds, named as the
    authors' VCF names them) and reuses it. Otherwise `fetch_remote` downloads
    it, checking the pinned size, SHA-256 and MD5, and the decompressed FASTA
    is stored as an asset. Indexes are made by the SDK tasks that follow. The
    cache is disabled because the result is resolved by name from the store,
    which the empty inputs don't capture.
    """
    stored = await Reference.find(required=False, build=BUILD, source_md5=REFERENCE.md5)
    if stored:
        logger.info(f"Reference {stored.cid} found in the asset store; not downloading")
        return stored
    output = temp_dir()
    fetched = await fetch_remote(REFERENCE, output)
    fasta = output / f"{BUILD}.fa"
    with gzip.open(fetched.path, "rb") as source, fasta.open("wb") as target:
        shutil.copyfileobj(source, target)
    return await Reference.store(
        fasta, build=BUILD, keyvalues={"source_md5": REFERENCE.md5}
    )


@app.function
@reads_env.task(cache="disable")
async def resolve_reads(iid: str) -> tuple[R1, R2]:
    """Return a cultivar's paired FASTQs as R1/R2 assets, downloading them only if absent.

    Looks both mates up in the asset store by sample ID and the run's ENA MD5.
    When either is missing, both are downloaded (`fetch_in_parts`, size and MD5
    checked) from ENA's mirror of DDBJ run `DRR…` and stored whole: no read is
    dropped or subsampled. `sample_id` is the accession ID (`BG001`), which
    becomes the read group's sample and the column name in the authors' VCF.
    The cache is disabled because it resolves from the store by name.
    """
    cultivar = CULTIVARS[iid]
    found = [
        await kind.find(required=False, sample_id=iid, ena_md5=file.md5)
        for kind, file in zip((R1, R2), cultivar.reads, strict=True)
    ]
    if all(found):
        logger.info(f"{cultivar.run} reads found in the asset store; not downloading")
        return found[0], found[1]
    output = temp_dir()
    paths = await asyncio.gather(
        *(fetch_in_parts(file, output) for file in cultivar.reads)
    )
    r1 = await R1.store(
        paths[0],
        sample_id=iid,
        sequencing_platform="DNBSEQ",
        keyvalues={"run": cultivar.run, "ena_md5": cultivar.reads[0].md5},
    )
    r2 = await R2.store(
        paths[1],
        sample_id=iid,
        mate_cid=r1.cid,
        sequencing_platform="DNBSEQ",
        keyvalues={"run": cultivar.run, "ena_md5": cultivar.reads[1].md5},
    )
    return r1, r2


@app.function
@window_env.task(cache="auto")
async def window_alignment(alignment: Alignment, window: str) -> tuple[Alignment, dict]:
    """Cut a whole-genome sorted BAM down to `window`, and measure the alignment.

    The reads were aligned to the whole reference (cutting reads before
    alignment would pile reads from paralogous sequence onto the window), so
    this only limits what HaplotypeCaller sees: the SDK task has no interval
    argument, and calling a whole genome is hours of work for one locus.
    `samtools view` writes the reads overlapping `window`, indexed and stored
    as a new Alignment. The returned QC is read from the full BAM: reads,
    mapped fraction (`samtools flagstat`) and the mean depth in `window`
    (`samtools coverage`). Its output is fixed by its inputs, so Flyte's
    cache is on. It runs in `window_env`: it fetches and scans a BAM of about
    10 GB.
    """
    bam = await alignment.fetch()
    output = temp_dir()
    cut = output / f"{alignment.sample_id}_window.bam"
    await run(["samtools", "view", "-b", "-o", cut, bam, window])
    await run(["samtools", "index", cut])
    flags, _ = await run(["samtools", "flagstat", "-O", "json", bam])
    coverage, _ = await run(["samtools", "coverage", "-r", window, bam])
    reads = json.loads(flags)["QC-passed reads"]
    row = next(csv.DictReader(io.StringIO(coverage), delimiter="\t"))
    qc = {
        "reads": reads["total"],
        "mapped_fraction": reads["mapped"] / reads["total"],
        "window_mean_depth": float(row["meandepth"]),
    }
    stored = await Alignment.store(
        cut,
        sample_id=alignment.sample_id,
        sorted="coordinate",
        tool="samtools_view_window",
        reference_cid=alignment.reference_cid,
        source_cid=alignment.cid,
        companions={AlignmentIndex: Path(str(cut) + ".bai")},
    )
    return stored, qc


@app.function
@rice_env.task(cache="auto")
async def hard_filter(joint: Variants) -> Variants:
    """Mark the joint VCF's failing sites with the paper's SNP and INDEL hard filters.

    As the paper does (p. 7), SNPs and INDELs are separated and filtered
    independently, then merged: `SNP_FILTERS` and `INDEL_FILTERS` hold the
    cutoffs. The paper used GATK SelectVariants and VariantFiltration;
    `bcftools view -v` and `bcftools filter -m +` apply the same expressions,
    each failing site carrying the name of every filter it fails and every
    other site `PASS`. Failing sites stay in the VCF, tagged, so a reader can
    see why a site was dropped; the callset is the `PASS` records. No VQSR
    or BQSR is used, since there is no rice truth set (the paper used none).
    Its output is fixed by its inputs, so Flyte's cache is on.
    """
    vcf = await joint.fetch()
    output = temp_dir()
    parts = []
    for kind, view, filters in (
        ("snp", "snps", SNP_FILTERS),
        ("indel", "indels", INDEL_FILTERS),
    ):
        current = output / f"{kind}.vcf.gz"
        await run(["bcftools", "view", "-v", view, "-Oz", "-o", current, vcf])
        for name, expression in filters:
            marked = output / f"{kind}.{name}.vcf.gz"
            await run(["bcftools", "filter", "-m", "+", "-s", name, "-e", expression]
                      + ["-Oz", "-o", marked, current])  # fmt: skip
            current = marked
        await run(["bcftools", "index", "-t", current])
        parts.append(current)
    final = output / "rice-rc.hardfiltered.vcf.gz"
    await run(["bcftools", "concat", "-a", "-Oz", "-o", final, *parts])
    await run(["bcftools", "index", "-t", final])
    return await Variants.store(
        final,
        sample_id=joint.sample_id,
        caller="bcftools_hard_filter",
        variant_type="vcf",
        build=joint.build,
        source_samples=joint.source_samples,
        source_cids=[joint.cid],
        companions={VariantsIndex: Path(str(final) + ".tbi")},
    )


@app.function
@rice_env.task(cache="disable")
async def read_rc_and_compare(filtered: Variants, ref: Reference) -> dict:
    """Read each cultivar's Rc genotypes and compare the callset with the authors' VCF.

    Rc readout: each cultivar's call at C470fs and C451* (any filter it
    failed is kept), the class those two homozygous states stand for, and the
    paper's class from its Table S4. Concordance: the authors' VCFs
    (`genotypes_VCF_260425.zip`) hold the paper's GWAS genotypes of 181
    accessions: QUAL >= 30, biallelic, MAF >= 0.05, missingness <= 0.1, and
    heterozygous, GQ < 20 and DP < 9 calls set missing. Ours are the PASS,
    biallelic, QUAL >= 30 records of `filtered`, left-aligned to the
    reference, under the same genotype masks. Per cultivar, `compared` is the
    authors' sites in the window where it has a genotype and one of the three
    carries ALT (a site no one carries is absent from a joint callset by
    construction); `found` those that are PASS here; `identical` those found
    with the same genotype; `masked` those found but missing here under the
    masks. Its two downloads are checked against pinned sizes and MD5s, and its
    cache is off because it reads the store's reference.
    """
    output = temp_dir()
    ref_path = await ref.fetch()
    tables = zipfile.ZipFile((await fetch_remote(TABLES, output)).path)
    with tables.open("data/Tables/Table_S4.csv") as f:
        paper = {
            row["IID"]: row["Rc_Functional_Allele"]
            for row in csv.DictReader(io.TextIOWrapper(f))
        }
    genotypes = zipfile.ZipFile((await fetch_remote(GENOTYPES, output)).path)
    genotypes.extractall(output / "authors")
    iids = list(CULTIVARS)
    authors = {}
    for kind in ("snp", "indel"):
        text, _ = await run(
            ["bcftools", "view", "-r", WINDOW, "-s", ",".join(iids)]
            + [output / "authors" / f"All_{kind}_gwas_260425.vcf.gz"]
        )
        authors |= parse_vcf(text)[0]
    text, _ = await run(["bcftools", "norm", "-f", ref_path, await filtered.fetch()])
    ours = parse_vcf(text)[0]
    passing = {
        key: rec
        for key, rec in ours.items()
        if rec["filter"] == "PASS" and "," not in key[2] and rec["qual"] >= 30
    }
    rows, concordance = [], []
    for iid in iids:
        states = [
            rc_state(ours, pos, iid, insertion)
            for pos, insertion in ((C470FS, True), (C451STAR, False))
        ]
        called = rc_class(states[0]["state"], states[1]["state"])
        rows.append(
            {
                "cultivar": CULTIVARS[iid].name,
                "run": CULTIVARS[iid].run,
                "C470fs": states[0],
                "C451*": states[1],
                "called_class": called,
                "paper_class": paper[iid],
            }
        )
        compared = found = identical = masked = 0
        for key, record in authors.items():
            theirs = record["calls"][iid]["gt"]
            carried = any("1" in record["calls"][i]["gt"] for i in iids)
            if theirs == "./." or not carried:
                continue
            compared += 1
            if key in passing:
                found += 1
                mine = gwas_genotype(passing[key]["calls"][iid])
                masked += mine == "./."
                identical += mine == theirs
        concordance.append(
            {
                "cultivar": CULTIVARS[iid].name,
                "compared": compared,
                "found": found,
                "identical": identical,
                "masked": masked,
            }
        )
    return {
        "rc": rows,
        "concordance": concordance,
        "pass_sites": len(passing),
        "authors_sites": len(authors),
        "c451star_in_authors": any(key[0] == C451STAR for key in authors),
    }


@app.function
@pipeline_env.task(cache="disable")
async def rice_rc_reproduction() -> dict:
    """The workflow: reference, three cultivars through to GVCFs, then the joint callset.

    This is the one task a notebook cell submits; it is a plain async task that
    awaits the others, so each runs as its own action. In order: the reference
    is resolved and indexed (samtools faidx, GATK dictionary and BWA-MEM2
    index, all SDK tasks); the three cultivars then run side by side, each
    `resolve_reads`, `bwa_mem2_mem`, `sort_sam`, `window_alignment` and
    `haplotype_caller`; `joint_call_gvcfs` genotypes the three over the
    window; `hard_filter` applies the paper's filters; and
    `read_rc_and_compare` reads the Rc genotypes and the concordance. The SDK
    tasks are used as they are, with resources set at each call. There is no
    MarkDuplicates, since the paper's pipeline had none. It holds no data, so
    it runs in `pipeline_env` with 1 CPU and 1 GiB. Its cache is disabled:
    it resolves inputs from the store by name, while the children it calls
    are cached on theirs.
    """
    ref = await resolve_rice_reference()
    await asyncio.gather(
        samtools_faidx.override(cache="auto")(ref),
        create_sequence_dictionary.override(cache="auto")(ref),
        bwa_mem2_index.override(resources=INDEX_RESOURCES, cache="auto")(ref),
    )

    async def call(iid: str) -> tuple[Variants, dict]:
        """One cultivar's reads to the GVCF of the window, and its alignment QC."""
        r1, r2 = await resolve_reads(iid)
        aligned = await bwa_mem2_mem.override(resources=ALIGN_RESOURCES, cache="auto")(
            ref=ref, r1=r1, r2=r2
        )
        aligned = await sort_sam.override(resources=SORT_RESOURCES, cache="auto")(
            alignment=aligned
        )
        window, qc = await window_alignment(aligned, WINDOW)
        gvcf = await haplotype_caller.override(resources=CALL_RESOURCES, cache="auto")(
            alignment=window, ref=ref
        )
        return gvcf, qc

    calls = await asyncio.gather(*(call(iid) for iid in CULTIVARS))
    joint = await joint_call_gvcfs.override(resources=JOINT_RESOURCES, cache="auto")(
        gvcfs=[gvcf for gvcf, _ in calls],
        ref=ref,
        intervals=[WINDOW],
        cohort_id="rice-rc",
    )
    filtered = await hard_filter(joint)
    report = await read_rc_and_compare(filtered, ref)
    report["alignment_qc"] = dict(zip(CULTIVARS, (qc for _, qc in calls), strict=True))
    report["cids"] = {
        "reference": ref.cid,
        "joint": joint.cid,
        "filtered": filtered.cid,
    }
    return report


@app.cell
def _():
    # A headless render of a finished run: marimo export html ... -- --run-name <run>
    launch = mo.ui.run_button(label="Run Rc reproduction")
    headless_run = bool(mo.cli_args().get("run-name"))
    where = run_location()
    mo.vstack(
        [
            mo.md(f"""
    # Rice Rc alleles from raw reads

    An independent reanalysis of the public data in *High-depth whole-genome
    sequencing of 181 Bangladeshi rice (Oryza sativa) cultivars*
    ([preprint, CC BY 4.0](https://doi.org/10.64898/2026.12.08.772315)). The
    authors call variants in 181 cultivars and validate the panel on grain
    colour, recovering **Rc**, whose 14-bp frameshift deletion C470fs
    (Chr7:{C470FS:,}) makes pericarps white: 159 cultivars carry it, 20 carry
    the intact functional allele (red), and 2 carry the nonsense allele C451\\*
    (Chr7:{C451STAR:,}), called Rc-s (p. 14). This notebook calls three
    cultivars, one per class, from their raw reads, and reads each one's
    genotypes at both sites.

    **How it is organized.** The setup at the top of the file holds the
    imports, the task environments and every pinned input, each with its size
    and MD5: the
    [Ensembl Plants IRGSP-1.0 FASTA](https://ftp.ebi.ac.uk/ensemblgenomes/pub/release-63/plants/fasta/oryza_sativa/dna/),
    six FASTQs of DDBJ BioProject
    [PRJDB42629](https://www.ebi.ac.uk/ena/browser/view/PRJDB42629) (20 GB,
    read from ENA's mirror), kept in the asset store and downloaded only if it
    lacks them, and two files of the authors'
    [Zenodo record](https://doi.org/10.5281/zenodo.24962314). The button
    submits `rice_rc_reproduction` through `dispatch()`; re-running the cell
    attaches to the run already started for the same code. It indexes the
    reference, runs the three cultivars side by side through Stargazer's own
    BWA-MEM2, sort and HaplotypeCaller tasks, cuts each BAM to Chr7:5.5 to
    6.5 Mb *after* aligning to the whole genome, joint-genotypes them, applies
    the paper's hard filters, and compares.

    **Deviations that can move a call.** BWA-MEM2 2.3 replaces strobealign;
    GATK 4.6.2.0 (the SDK image) replaces 4.5.0.0; fastp trimming is not run;
    the read group is the aligner task's default; joint calling covers three
    cultivars rather than 181, which can shift annotations such as QD and
    MQRankSum; and the filters are applied with bcftools. The paper's pipeline
    has no duplicate marking, so none is run. Table 2 measures how far these
    move the genotypes.

    **Outside this notebook:** the other 178 cultivars, GWAS, population
    structure, LD, GW5, GS3, BH4 and the image phenotyping.
    """),
            where,
            launch,
        ]
    )
    return headless_run, launch, where


@app.cell
async def _(headless_run, launch, where):
    mo.stop(not (launch.value or headless_run), mo.md("Press **Run Rc reproduction**."))
    # `dispatch` submits the run (or, on this machine, runs it), keyed on the
    # task, this file's code and its inputs: re-running the cell attaches to it
    # or recovers it instead of submitting another.
    with mo.status.spinner(title="Calling the three cultivars..."):
        report = await dispatch(where, rice_rc_reproduction)
    return (report,)


@app.cell
def _(report):
    def _show(state: dict) -> str:
        shown = f"{state['gt']} (DP {state['dp']}, GQ {state['gq']})"
        return shown + (
            f", {state['filter']}" if state["filter"] not in ("", "PASS") else ""
        )

    _depth = report["alignment_qc"]
    mo.vstack(
        [
            mo.md("""
    ## Result

    **Table 1: Rc genotypes called from reads.** Genotypes are in IRGSP-1.0's
    orientation: `0/0` at C470fs is the 14-bp deletion (Nipponbare is
    rc, white), `1/1` the intact insertion; `1/1` at C451\\* is the nonsense
    allele. A call is shown with its depth and quality, and the filter it
    failed if any. The class follows from the two homozygous states and is
    set beside the paper's.
    """),
            mo.ui.table(
                [
                    {
                        "cultivar": row["cultivar"],
                        "run": row["run"],
                        "depth in window": f"{_depth[iid]['window_mean_depth']:.1f}x",
                        f"C470fs (Chr7:{C470FS:,})": _show(row["C470fs"]),
                        f"C451* (Chr7:{C451STAR:,})": _show(row["C451*"]),
                        "called class": row["called_class"],
                        "paper's class (Table S4)": row["paper_class"],
                    }
                    for iid, row in zip(CULTIVARS, report["rc"], strict=True)
                ],
                selection=None,
            ),
            mo.md(f"""
    **Table 2: agreement with the authors' VCF over `{WINDOW}`.** `compared`
    counts the authors' sites where the cultivar's genotype is present and one
    of the three carries the ALT allele; `found` how many are PASS sites here;
    `identical` how many of those carry the same genotype; `masked` how many
    are missing here under the paper's GQ, DP and heterozygous rules. The
    authors' file keeps only sites with MAF >= 0.05 across 181 cultivars
    (**{"present" if report["c451star_in_authors"] else "absent"}** at C451\\*,
    which 2 of 181 carry), so it can't check the rarest allele. This run has
    {report["pass_sites"]:,} PASS sites; the authors have
    {report["authors_sites"]:,} in the window.
    """),
            mo.ui.table(report["concordance"], selection=None),
        ]
    )


@app.cell
def _():
    import importlib.metadata as _md
    import os as _os

    mo.md(f"""
    ## Attribution and scope

    **Paper reanalysed.** Kamiya, T. et al. *High-depth whole-genome sequencing of
    181 Bangladeshi rice (Oryza sativa) cultivars: a genomic resource for association
    mapping, validated with grain color and shape.* bioRxiv (version 1, posted
    2026-12-09).
    [doi:10.64898/2026.12.08.772315](https://doi.org/10.64898/2026.12.08.772315),
    licensed CC BY 4.0. Methods: its Materials and methods (PDF pp. 6 to 7) and
    results (p. 14).

    **Data.** Reads: DDBJ BioProject PRJDB42629, runs {", ".join(c.run for c in CULTIVARS.values())}
    (released 2026-08-05), downloaded from ENA's mirror of the public INSDC record.
    Genotypes and Table S4: Zenodo
    [10.5281/zenodo.24962314](https://doi.org/10.5281/zenodo.24962314), CC BY 4.0. Reference:
    *O. sativa* IRGSP-1.0 (GCA_001433935.1) from Ensembl Plants release 63; its
    SHA-256 is `{REFERENCE.sha256}`. The authors' code is in the same record and was not
    needed.

    **This is an independent reanalysis, not endorsed by the authors.** It calls three
    cultivars over one 1 Mb window at their full read depth, so it reproduces
    neither the panel's callset nor any genome-wide result.

    **Versions.** Stargazer SDK `{_md.version("stargazer-bio")}`, notebook image
    `{_os.environ.get("STARGAZER_NOTEBOOK_IMAGE", "not a hosted pod")}`. Notebook tasks:
    [samtools](https://www.htslib.org) 1.21 and bcftools 1.21. SDK tasks, on the SDK
    image: [GATK](https://gatk.broadinstitute.org) 4.6.2.0,
    [BWA-MEM2](https://github.com/bwa-mem2/bwa-mem2) 2.3 and samtools 1.25.

    **License.** This notebook's code is MIT licensed; the paper and the data keep
    their own terms.
    """)


if __name__ == "__main__":
    app.run()
