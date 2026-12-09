# /// script
# requires-python = ">=3.14"
# dependencies = [
#   "stargazer-bio>=2026.11.30", "marimo", "flyte==2.15.1",
#   "scanpy==1.12.6", "anndata==0.13.5", "numpy==2.5.5",
#   "pandas==3.1.2", "scipy==1.18.1", "matplotlib==3.11.2",
#   "igraph==1.0.0",
# ]
#
# [tool.pixi.dependencies]
# python = "3.14.*"
#
# [tool.pixi.pypi-dependencies]
# stargazer-bio = { path = "/stargazer" }
#
# [tool.stargazer]
# owners = ["maintainers"]
# ///
"""Bounded descriptive reanalysis of GSE280089 TB and diabetes-TB lung cells."""

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")

with app.setup:
    import asyncio
    import hashlib
    import importlib.metadata
    import io
    import json
    import os
    import resource
    import zipfile
    from pathlib import Path

    import anndata as ad
    import flyte
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import scanpy as sc
    from scipy import sparse
    from stargazer import AnnData
    from stargazer.config import STARGAZER_ENV_VARS, STARGAZER_SECRETS, logger
    from stargazer.images import notebook_image
    from stargazer.notebooks.ui import dispatch, run_location
    from stargazer.tasks.scrna import (
        cluster,
        find_markers,
        normalize,
        reduce_dimensions,
        select_features,
    )
    from stargazer.tasks.scrna.env import scrna_env
    from stargazer.utils import temp_dir

    main_name = "Diabetes TB lung"
    main_description = (
        "TB versus diabetes-TB: real lung counts, clusters and immune-state summaries."
    )
    # Task environments, one per role. Every pod imports this notebook from the
    # image built from the header above; the SDK's scRNA tasks the analysis
    # calls run on their own `scrna_env`, which `depends_on` deploys with them.
    # Memory is each task's measured peak resident set on the default subset
    # (library 915 MiB, cohort 1,511 MiB) with headroom; CPU counts aren't
    # measured. The map and run tasks only wait on other pods.
    tb_image = notebook_image(__file__, "stargazer-diabetes-tb")
    tb_library_env = flyte.TaskEnvironment(
        name="diabetes-tb-library",
        image=tb_image,
        resources=flyte.Resources(cpu=2, memory="2Gi"),
        env_vars=STARGAZER_ENV_VARS,
        secrets=STARGAZER_SECRETS,
    )
    tb_cohort_env = flyte.TaskEnvironment(
        name="diabetes-tb-cohort",
        image=tb_image,
        resources=flyte.Resources(cpu=2, memory="3Gi"),
        env_vars=STARGAZER_ENV_VARS,
        secrets=STARGAZER_SECRETS,
    )
    tb_map_env = flyte.TaskEnvironment(
        name="diabetes-tb-map",
        image=tb_image,
        resources=flyte.Resources(cpu=1, memory="1Gi"),
        env_vars=STARGAZER_ENV_VARS,
        secrets=STARGAZER_SECRETS,
        depends_on=[scrna_env],
    )
    tb_run_env = flyte.TaskEnvironment(
        name="diabetes-tb-run",
        image=tb_image,
        resources=flyte.Resources(cpu=1, memory="1Gi"),
        env_vars=STARGAZER_ENV_VARS,
        secrets=STARGAZER_SECRETS,
        depends_on=[tb_library_env, tb_cohort_env, tb_map_env],
    )
    LIBRARIES = {
        "GSM8587221": {"prefix": "S1", "condition": "TB"},
        "GSM8587224": {"prefix": "S4", "condition": "Diabetes-TB"},
    }
    # SHA256 of the complete compressed GEO files, measured on 2026-12-02.
    INPUTS = {
        "GSM8587221": {
            "barcodes.tsv.gz": (
                38045,
                "34c162aa7c67e7fefdb3762f2a4e2cd67888889cb9aeaf45ebacd61265b51f56",
            ),
            "features.tsv.gz": (
                161734,
                "3f93fe9d3e979f171b9c91ebcb6509622392160a2e879e7fdff1f9aa653d9fa6",
            ),
            "matrix.mtx.gz": (
                52823801,
                "ad2dfd0e05bfc6c9ac04b9480ee16598fbd86687f7199c8f905f8ffc39fa7959",
            ),
        },
        "GSM8587224": {
            "barcodes.tsv.gz": (
                35634,
                "620c7af376a6fad11d48d93f80749bbb12a021352ecabc1a2991d6f1ee2b2838",
            ),
            "features.tsv.gz": (
                161734,
                "ec4c05aec420322be02dd0fc9c33e29e171450cc886196bec0016e6d61a82856",
            ),
            "matrix.mtx.gz": (
                52745755,
                "b541a9120412238443fafdaaa1614bd32de678f1ae30e9857e82e902004abf3f",
            ),
        },
    }
    DEFAULT_CELL_CAP = 8000
    SEED = 20261201
    PANELS = {
        "T-cell identity": ["Cd3d", "Cd3e", "Trac"],
        "Myeloid identity": ["Lyz2", "Tyrobp", "Csf1r", "Adgre1"],
        "NK-associated": ["Ncr1", "Nkg7", "Klrd1"],
        "B-cell identity": ["Ms4a1", "Cd79a", "Cd79b"],
        "Th1-associated": ["Tbx21", "Ifng", "Cxcr3"],
        "Th17-associated": ["Rorc", "Il17a", "Il17f", "Ccr6"],
        "IL16 expression": ["Il16"],
    }
    DEVIATIONS = [
        {
            "step": "Scope",
            "detail": "Two pooled TB/diabetes-TB libraries, at most 8,000 post-QC cells each; healthy/diabetes-only groups, FASTQ alignment and experiments excluded.",
        },
        {
            "step": "Methods evidence",
            "detail": "The v4 paper's methods (p. 17), GEO processing metadata and the authors' Figure 5 and 6.R scripts. The scripts were inspected and independently implemented here.",
        },
        {
            "step": "Replicates",
            "detail": "Four hashtag channels retained. The paper assigns replicate identity with 'custom functions' and states no rule (p. 18); the authors' script takes the maximum channel. Maximum-signal, ratio and count rules here are heuristic diagnostics; no validated mouse identities or replicate-level significance claimed.",
        },
        {
            "step": "QC and doublets",
            "detail": "Strict author-script numeric filters on original RNA counts: the script keeps genes > 1000 and < 7000, counts > 1500 and < 20000, mitochondrial fraction < 5%, where the paper's text gives 1000-7000, 1500-20000 and \u2264 5 (p. 17). Neither the paper nor the script describes doublet removal; none is applied here. Hashtag ambiguity is reported and retained.",
        },
        {
            "step": "Gene filtering",
            "detail": "Genes expressed in fewer than three selected cohort cells removed after cell QC/subsetting; this extra filter is recorded.",
        },
        {
            "step": "Normalization",
            "detail": "SDK Scanpy normalize_total default median-count target on the pooled cohort, then log1p, instead of Seurat per-library LogNormalize with scale factor 10,000 and ScaleData with maximum value 10 (p. 17).",
        },
        {
            "step": "Integration",
            "detail": "No Seurat anchor integration (FindIntegrationAnchors and IntegrateData, p. 17) or gene scaling. Library-aware HVG selection is not batch correction; joint UMAP/clusters may reflect technical effects.",
        },
        {
            "step": "Clustering",
            "detail": "2,000 HVGs, 30 PCs, 15 neighbors, Scanpy igraph Leiden resolution 0.75 and two iterations; author Seurat clustering is not identical. One clustering level only: the paper annotates three major types with ScType, then subsets the lymphoid and myeloid cells and reclusters them (p. 17).",
        },
        {
            "step": "Biology",
            "detail": "Markers, descriptive fractions and expression only; no validated annotation, CellChat, SCENIC, GSEA, causal IL16 signaling claim or mouse-level differential test.",
        },
    ]


@app.function
def download_input(url: str, destination: Path, size: int, sha256: str) -> None:
    """Cache a pinned file atomically; reject truncation or changed source bytes."""
    import shutil
    import urllib.request

    def valid(path):
        if not path.is_file() or path.stat().st_size != size:
            return False
        with path.open("rb") as handle:
            return hashlib.file_digest(handle, "sha256").hexdigest() == sha256

    destination.parent.mkdir(parents=True, exist_ok=True)
    if valid(destination):
        return
    partial = destination.with_suffix(destination.suffix + ".part")
    try:
        with (
            urllib.request.urlopen(url, timeout=180) as response,
            partial.open("wb") as out,
        ):
            shutil.copyfileobj(response, out)
        if not valid(partial):
            raise ValueError(f"GEO size/checksum mismatch: {url}")
        partial.replace(destination)
    finally:
        partial.unlink(missing_ok=True)


@app.function
def hashtag_diagnostics(counts: np.ndarray) -> pd.DataFrame:
    """Audit four tag counts without claiming biological singlet identities."""
    counts = np.asarray(counts)
    if (
        counts.ndim != 2
        or counts.shape[1] != 4
        or np.any(counts < 0)
        or not np.isfinite(counts).all()
    ):
        raise ValueError("Expected finite nonnegative counts for four hashtag channels")
    order = np.sort(counts, axis=1)
    largest, second = order[:, -1], order[:, -2]
    total = counts.sum(axis=1)
    ties = (counts == largest[:, None]).sum(axis=1) > 1
    ratio = largest / np.maximum(second, 1)
    # Diagnostic choice, not the authors' max.col or a validated demultiplexer.
    confident = (largest >= 10) & (ratio >= 3) & ~ties
    tag = np.array([f"S{i + 1}" for i in counts.argmax(axis=1)], dtype=object)
    tag[(total == 0) | ties] = "unassigned"
    return pd.DataFrame(
        {
            "hto_total": total,
            "hto_max": largest,
            "hto_second": second,
            "hto_ratio": ratio,
            "hto_tied": ties,
            "putative_tag": tag,
            "hto_diagnostic_pass": confident,
        }
    )


@app.function
def read_library(directory: Path, accession: str):
    """Read sparse 10x RNA and HTO, preserving feature and barcode identities."""
    import gzip

    from scipy.io import mmread

    meta = LIBRARIES[accession]
    prefix = f"{accession}_{meta['prefix']}_"
    features = pd.read_csv(
        directory / f"{prefix}features.tsv.gz", sep="\t", header=None, dtype=str
    )
    barcodes = pd.read_csv(
        directory / f"{prefix}barcodes.tsv.gz", sep="\t", header=None, dtype=str
    )[0]
    with gzip.open(directory / f"{prefix}matrix.mtx.gz", "rb") as handle:
        matrix = sparse.csr_matrix(
            mmread(handle, spmatrix=True), dtype=np.float32
        ).T.tocsr()
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    if matrix.shape != (len(barcodes), len(features)) or len(features.columns) != 3:
        raise ValueError("Matrix/barcode/feature dimensions disagree")
    if barcodes.duplicated().any() or features[0].duplicated().any():
        raise ValueError("Duplicate barcode or original feature identifier")
    if (
        not np.isfinite(matrix.data).all()
        or np.any(matrix.data < 0)
        or np.any(matrix.data != np.floor(matrix.data))
    ):
        raise ValueError("Expected nonnegative integer counts")
    rna = features[2].eq("Gene Expression").to_numpy()
    hto = features[2].eq("Antibody Capture").to_numpy()
    if features.loc[hto, 0].tolist() != ["S1", "S2", "S3", "S4"]:
        raise ValueError("Expected HTO rows S1-S4 in order")
    result = ad.AnnData(matrix[:, rna].copy())
    result.var["gene_id"] = features.loc[rna, 0].to_numpy()
    result.var["gene_symbol"] = features.loc[rna, 1].to_numpy()
    result.var_names = pd.Index(result.var.gene_symbol, name="feature")
    result.var_names_make_unique()
    result.obs_names = pd.Index(accession + ":" + barcodes, name="cell_id")
    result.obs["original_barcode"] = barcodes.to_numpy()
    result.obs["library"] = accession
    result.obs["condition"] = meta["condition"]
    result.obsm["hto_counts"] = matrix[:, hto].toarray()  # only four columns
    result.uns["hto_features"] = ["S1", "S2", "S3", "S4"]
    diagnostics = hashtag_diagnostics(result.obsm["hto_counts"])
    for key in diagnostics:
        result.obs[key] = diagnostics[key].to_numpy()
    result = annotate_qc(result)
    return result


@app.function
def annotate_qc(counts):
    """Measure original RNA-only counts and the authors' strict inequalities."""
    counts.obs["total_counts"] = np.asarray(counts.X.sum(axis=1)).ravel()
    counts.obs["n_genes_by_counts"] = np.asarray((counts.X > 0).sum(axis=1)).ravel()
    mt = counts.var.gene_symbol.str.startswith("mt-").to_numpy()
    if not mt.any():
        raise ValueError("No mouse mitochondrial symbols in the RNA feature annotation")
    counts.obs["pct_counts_mt"] = (
        np.asarray(counts.X[:, mt].sum(axis=1)).ravel()
        / np.maximum(counts.obs.total_counts.to_numpy(), 1)
        * 100
    )
    counts.obs["paper_numeric_qc_pass"] = numeric_qc_mask(
        counts.obs.n_genes_by_counts.to_numpy(),
        counts.obs.total_counts.to_numpy(),
        counts.obs.pct_counts_mt.to_numpy(),
    )
    return counts


@app.function
def numeric_qc_mask(genes, totals, pct_mt):
    """Strict limits from the author scripts; boundary equality fails."""
    return (
        (genes > 1000)
        & (genes < 7000)
        & (totals > 1500)
        & (totals < 20000)
        & (pct_mt < 5)
    )


@app.function
def bounded_indices(cell_ids, cap: int, seed: int) -> np.ndarray:
    """Order-invariant hash sampling; stable for a named cell, library and seed."""
    if cap < 1:
        raise ValueError("Cell cap must be positive")
    names = list(map(str, cell_ids))
    if len(set(names)) != len(names):
        raise ValueError("Cell identities must be unique")
    ranked = sorted(
        range(len(names)),
        key=lambda i: (
            hashlib.sha256(f"{seed}:{names[i]}".encode()).digest(),
            names[i],
        ),
    )[:cap]
    return np.asarray(sorted(ranked, key=lambda i: names[i]), dtype=int)


@app.function
def peak_memory_mib() -> int:
    """This process's peak resident memory in MiB (Linux reports KiB)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024


@app.function
@tb_library_env.task(cache="disable")
async def prepare_tb_library(accession: str) -> AnnData:
    """Resolve one library's raw RNA-plus-hashtag counts as a stored AnnData.

    Looks the library up in the asset store by sample ID (`stage="raw"`,
    mouse) and returns it untouched when present, so nothing is downloaded. Only
    a missing library is fetched from GEO (three pinned files, checked by size
    and SHA256), parsed with its original feature IDs and barcodes, audited for
    the four hashtag channels, flagged against the authors' numeric QC limits
    and stored as a new `AnnData` asset. Cache is disabled because the output
    depends on what the store holds, not only on the accession. Runs on
    `tb_library_env` (2 CPU, 2 GiB; measured peak 915 MiB): the Matrix Market
    file is decompressed and parsed in memory.
    """
    if accession not in LIBRARIES:
        raise ValueError(f"Not a selected TB/diabetes-TB library: {accession}")
    stored = await AnnData.find(
        required=False, sample_id=accession, stage="raw", organism="mouse"
    )
    if stored is not None:
        logger.info(f"{accession}: found in the asset store {stored.cid}, no download")
        return stored
    logger.info(f"{accession}: not in the asset store, downloading from GEO")
    directory = Path(os.environ["STARGAZER_LOCAL"]) / "geo" / "GSE280089"
    provenance = []
    for suffix, (size, digest) in INPUTS[accession].items():
        name = f"{accession}_{LIBRARIES[accession]['prefix']}_{suffix}"
        url = f"https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM8587nnn/{accession}/suppl/{name}"
        download_input(url, directory / name, size, digest)
        provenance.append({"url": url, "sha256": digest, "bytes": size})
    counts = read_library(directory, accession)
    counts.uns["input_provenance_json"] = json.dumps(provenance)
    counts.uns["reference"] = (
        "Chromium_Mouse_Transcriptome_Probe_Set_v1.0.1_mm10-2020-A.csv"
    )
    out = temp_dir() / f"{accession}.h5ad"
    counts.write_h5ad(out, compression="gzip")
    stored = await AnnData.store(
        out,
        sample_id=accession,
        organism="mouse",
        stage="raw",
        n_obs=counts.n_obs,
        n_vars=counts.n_vars,
    )
    logger.info(
        f"{accession}: stored {stored.cid}, peak memory {peak_memory_mib()} MiB"
    )
    return stored


@app.function
@tb_cohort_env.task(cache="auto")
async def prepare_tb_cohort(
    raw_assets: list[AnnData], cell_cap: int = DEFAULT_CELL_CAP
) -> AnnData:
    """Select post-QC cells per library, merge them and keep the input audit.

    Takes the two raw library assets, keeps cells passing the authors' strict
    numeric QC, then at most `cell_cap` per library by an order-invariant hash
    of seed and cell name, and drops genes seen in fewer than three selected
    cells. QC retention, hashtag audit counts, the input CIDs and the
    deviations ride along in the cohort's `study_manifest_json`; the cohort is
    stored as a `qc_filtered` `AnnData`. Cached: its output is fixed by the
    asset inputs and `cell_cap`. Runs on `tb_cohort_env` (2 CPU, 3 GiB; measured
    peak 1,511 MiB): both full raw libraries are held in memory at once.
    """
    if len(raw_assets) != 2 or {a.sample_id for a in raw_assets} != set(LIBRARIES):
        raise ValueError("Both exact TB and diabetes-TB libraries are required")
    selected = []
    inputs = []
    qc_rows = []
    hto_rows = []
    reference_genes = None
    for asset in sorted(raw_assets, key=lambda a: a.sample_id):
        counts = sc.read_h5ad(await asset.fetch())
        genes = counts.var[["gene_id", "gene_symbol"]]
        if reference_genes is not None and not genes.equals(reference_genes):
            raise ValueError("RNA feature identities differ between libraries")
        reference_genes = genes.copy()
        retained = counts[counts.obs.paper_numeric_qc_pass].copy()
        subset = retained[bounded_indices(retained.obs_names, cell_cap, SEED)].copy()
        if subset.n_obs < 50:
            raise ValueError(
                f"Too few post-QC cells for {asset.sample_id}: {subset.n_obs}"
            )
        qc_rows.append(
            {
                "library": asset.sample_id,
                "condition": LIBRARIES[asset.sample_id]["condition"],
                "input_cells": counts.n_obs,
                "post_numeric_qc": retained.n_obs,
                "selected_cells": subset.n_obs,
                "input_genes": counts.n_vars,
            }
        )
        for stage, frame in [
            ("input", counts.obs),
            ("post_numeric_qc", retained.obs),
            ("selected", subset.obs),
        ]:
            for (tag, passed), number in (
                frame.groupby(["putative_tag", "hto_diagnostic_pass"], observed=True)
                .size()
                .items()
            ):
                hto_rows.append(
                    {
                        "library": asset.sample_id,
                        "stage": stage,
                        "putative_tag": tag,
                        "diagnostic_pass": bool(passed),
                        "cells": int(number),
                    }
                )
        inputs.append(
            {
                "library": asset.sample_id,
                "cid": asset.cid,
                "files": json.loads(counts.uns["input_provenance_json"]),
                "reference": counts.uns["reference"],
            }
        )
        selected.append(subset)
    cohort = ad.concat(selected, merge="same", uns_merge="same")
    sc.pp.filter_genes(cohort, min_cells=3)
    cohort.uns["study_manifest_json"] = json.dumps(
        {
            "paper": "10.1101/2024.10.24.619799",
            "version": 4,
            "geo": "GSE280089",
            "inputs": inputs,
            "seed": SEED,
            "cell_cap_per_library": cell_cap,
            "selection": "SHA256(seed:library:original_barcode), after strict RNA numeric QC",
            "numeric_qc": {
                "genes_gt": 1000,
                "genes_lt": 7000,
                "counts_gt": 1500,
                "counts_lt": 20000,
                "mt_pct_lt": 5,
            },
            "gene_min_cells": 3,
            "hto_rule": "diagnostic only: max>=10, max/max(second,1)>=3, no maximum tie; retains failures",
            "statistical_unit": "pooled library; no validated mouse assignment",
            "deviations": DEVIATIONS,
            "qc": qc_rows,
            "hashtag_audit": hto_rows,
        }
    )
    out = temp_dir() / "diabetes-tb-cohort.h5ad"
    cohort.write_h5ad(out, compression="gzip")
    stored = await AnnData.store(
        out,
        sample_id="GSE280089-TB-DMTB",
        organism="mouse",
        stage="qc_filtered",
        n_obs=cohort.n_obs,
        n_vars=cohort.n_vars,
    )
    logger.info(f"cohort: stored {stored.cid}, peak memory {peak_memory_mib()} MiB")
    return stored


@app.function
@tb_map_env.task(cache="auto")
async def map_tb_cohort(cohort: AnnData) -> AnnData:
    """Normalize, select genes, embed, cluster and rank markers with the SDK.

    Calls the public scRNA tasks in order on the cohort: `normalize`
    (Scanpy default target, then log1p), `select_features` (2,000 variable
    genes, chosen within each library), `reduce_dimensions` (30 PCs, 15
    neighbors, UMAP), `cluster` (Leiden, resolution 0.75) and `find_markers`.
    Each runs as its own task on `scrna_env`, so this one only waits and needs
    little memory (`tb_map_env`, 1 CPU, 1 GiB). Cached: its output is fixed by
    the cohort asset.
    """
    normalized = await normalize(adata=cohort)
    featured = await select_features(
        adata=normalized, n_top_genes=2000, batch_key="library"
    )
    reduced = await reduce_dimensions(adata=featured, n_pcs=30, n_neighbors=15)
    clustered = await cluster(adata=reduced, resolution=0.75)
    markers = await find_markers(adata=clustered)
    logger.info(f"map: peak memory {peak_memory_mib()} MiB")
    return markers


@app.function
@tb_run_env.task(cache="disable")
async def analyze_tb(cell_cap: int = DEFAULT_CELL_CAP) -> AnnData:
    """The whole analysis as one run: libraries, cohort, then the cluster map.

    The parent workflow the notebook submits. Both libraries resolve in
    parallel (`prepare_tb_library`: store first, GEO only for a missing one),
    `prepare_tb_cohort` selects the cells, and `map_tb_cohort` builds the
    embedding, clusters and markers, returned as the result asset. The
    intermediate assets stay in the store and are listed in the result's
    manifest. Cache is disabled: the libraries resolve from the store by name,
    so its inputs don't capture what it will do; its cacheable children skip
    work whose inputs haven't changed. Runs on `tb_run_env` (1 CPU, 1 GiB),
    small so the children's pods fit beside it.
    """
    raw_assets = await asyncio.gather(
        *(prepare_tb_library(accession=accession) for accession in LIBRARIES)
    )
    cohort = await prepare_tb_cohort(raw_assets=list(raw_assets), cell_cap=cell_cap)
    mapped = await map_tb_cohort(cohort=cohort)
    logger.info(f"run: peak memory {peak_memory_mib()} MiB")
    return mapped


@app.function
def summarize_tb(mapped):
    """Return explicit denominators and gene coverage, never condition p-values."""
    labels = mapped.obs[
        [
            "library",
            "condition",
            "leiden",
            "putative_tag",
            "hto_diagnostic_pass",
            "original_barcode",
            "total_counts",
            "n_genes_by_counts",
            "pct_counts_mt",
            "hto_total",
            "hto_max",
            "hto_second",
            "hto_ratio",
            "hto_tied",
        ]
    ].copy()
    # An exploratory two-of-three detection gate, not a validated T-cell label.
    t_genes = [g for g in PANELS["T-cell identity"] if g in mapped.var_names]
    t_gate = (
        np.asarray(
            (mapped.layers["counts"][:, mapped.var_names.get_indexer(t_genes)] > 0).sum(
                axis=1
            )
        ).ravel()
        >= 2
    )
    labels["T_cell_candidate"] = t_gate
    fractions = (
        labels.groupby(["condition", "leiden"], observed=True)
        .size()
        .rename("cells")
        .reset_index()
    )
    denominators = labels.groupby("condition", observed=True).size()
    fractions["condition_total"] = fractions.condition.map(denominators).astype(int)
    fractions["fraction"] = fractions.cells / fractions.condition_total
    rows, coverage = [], []
    for panel, genes in PANELS.items():
        present = [g for g in genes if g in mapped.var_names]
        coverage.append(
            {
                "panel": panel,
                "requested": ",".join(genes),
                "present": ",".join(present),
                "missing": ",".join(g for g in genes if g not in present),
            }
        )
        for condition in LIBRARIES.values():
            for scope in ["all selected cells", "T-cell candidate gate"]:
                mask = mapped.obs.condition.eq(condition["condition"]).to_numpy()
                if scope == "T-cell candidate gate":
                    mask = mask & t_gate
                n = int(mask.sum())
                for gene in present:
                    j = mapped.var_names.get_loc(gene)
                    rows.append(
                        {
                            "condition": condition["condition"],
                            "scope": scope,
                            "panel": panel,
                            "gene": gene,
                            "cells": n,
                            "mean_log_expression": float(mapped.X[mask, j].mean())
                            if n
                            else np.nan,
                            "fraction_detected": float(
                                (mapped.layers["counts"][mask, j] > 0).mean()
                            )
                            if n
                            else np.nan,
                        }
                    )
    markers = sc.get.rank_genes_groups_df(mapped, group=None)
    markers = markers.groupby("group", observed=True, sort=False).head(20).copy()
    markers["gene_id"] = markers.names.map(mapped.var.gene_id)
    return fractions, pd.DataFrame(rows), pd.DataFrame(coverage), markers, labels


@app.cell
def _():
    mo.md("""
    # Diabetes, tuberculosis and lung immune states

    A bounded, descriptive reanalysis of [Chaudhary et al.](https://doi.org/10.1101/2024.10.24.619799)
    (bioRxiv v4), using public [GSE280089](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE280089)
    counts. Male C57BL/6 lung CD3+/CD11c+ cells were sampled 21 days after
    infection. This notebook compares **TB with diabetes-TB**, leaving the
    healthy and diabetes-only arms outside its scope.

    It looks each library up in the asset store first and downloads only a
    missing one: **105,966,703 bytes (~106 MB)** in six pinned files for both.
    It keeps at most **8,000 cells per library after numeric QC**. The whole
    analysis is one run (`analyze_tb`): the two libraries resolve in parallel,
    then cohort selection, then the SDK's normalization, graph, clustering and
    markers. Counts use the mouse mm10-2020-A Flex probe annotation; no FASTQ or
    reference download is needed. GEO released these inputs on 31 October 2026.

    Methods here follow the v4 paper's methods, GEO and the authors' [public analysis scripts](https://github.com/ChaudharyShweta/DM-TB-scRNA-seq).
    This independently
    written notebook is MIT licensed; paper and source data retain their own terms.

    **Interpretation:** the libraries pool mice. Hashtag labels below are diagnostics,
    not validated mouse identities. Cluster proportions describe retained cells in
    these two pools; they do not estimate mouse-level effects. UMAP is unintegrated.
    """)


@app.cell
def _(mo):
    # Where runs go: "On the cluster" submits the analysis as a Flyte run.
    where = run_location()
    small_subset = mo.ui.checkbox(
        label="Small subset end-to-end check (200 cells per library)"
    )
    run_button = mo.ui.run_button(label="Download and analyze TB versus diabetes-TB")
    # Explicit opt-in for a reproducible headless run: marimo export html ... -- --run
    headless_run = mo.cli_args().get("run") in ("", True)
    mo.vstack(
        [
            where,
            small_subset,
            mo.md(
                "The small check uses the same downloads (~106 MB), analysis, plots and export on 400 real cells. It does not validate the larger analysis."
            ),
            run_button,
            mo.md(
                "Outputs include QC, hashtag diagnostics, UMAPs, markers, immune-state expression and a downloadable results archive."
            ),
        ]
    )
    return headless_run, run_button, small_subset, where


@app.cell
async def _(headless_run, mo, run_button, small_subset, where):
    """Submit the analysis and wait for its result asset.

    `analyze_tb` is the one Flyte task this notebook submits; it calls the
    library, cohort and mapping tasks itself. `dispatch()` keys the run on the
    task, this notebook's code and `cell_cap`, so re-running this cell on the
    cluster attaches to the run in flight or finished, and recovers a failed
    one, instead of submitting another.
    """
    mo.stop(
        not (run_button.value or headless_run),
        mo.md(
            "Press **Download and analyze** to start this bounded real-data analysis."
        ),
    )
    small_check = bool(
        small_subset.value or mo.cli_args().get("small-check") in ("", True)
    )
    with mo.status.spinner(title="Resolving libraries, selecting cells and mapping"):
        mapped_asset = await dispatch(
            where,
            analyze_tb,
            cell_cap=200 if small_check else DEFAULT_CELL_CAP,
        )
    return mapped_asset, small_check


@app.cell
async def _(mapped_asset, mo):
    mapped = sc.read_h5ad(await mapped_asset.fetch())
    study_manifest = json.loads(mapped.uns["study_manifest_json"])
    fractions, expression, coverage, markers, cell_labels = summarize_tb(mapped)
    qc_table = pd.DataFrame(study_manifest["qc"])
    hashtag_table = pd.DataFrame(study_manifest["hashtag_audit"])
    runtime_versions = {
        p: importlib.metadata.version(p)
        for p in [
            "stargazer-bio",
            "flyte",
            "scanpy",
            "anndata",
            "numpy",
            "pandas",
            "scipy",
            "igraph",
            "marimo",
        ]
    }
    mo.vstack(
        [
            mo.md(
                f"## Results\n\n**{mapped.n_obs:,} cells**, **{mapped.n_vars:,} genes**, **{mapped.obs.leiden.nunique()} clusters**. Raw counts are preserved in the counts layer. No condition-level significance tests are run."
            ),
            mo.ui.table(qc_table, selection=None),
            mo.md(
                "### Hashtag audit\n\nA diagnostic pass requires maximum count ≥10, a unique maximum and ≥3-fold separation from the second tag. These are chosen audit thresholds, not validated demultiplexing. Failures remain in the analysis. S1-S4 tag labels must not be confused with S1/S4 library prefixes."
            ),
            mo.ui.table(hashtag_table, selection=None),
            mo.md("### Stored analysis assets"),
            mo.ui.table(
                [
                    *(
                        {"stage": f"raw counts {item['library']}", "cid": item["cid"]}
                        for item in study_manifest["inputs"]
                    ),
                    {"stage": "clusters and markers", "cid": mapped_asset.cid},
                ],
                selection=None,
            ),
        ]
    )
    return (
        cell_labels,
        coverage,
        expression,
        fractions,
        hashtag_table,
        mapped,
        markers,
        qc_table,
        runtime_versions,
        study_manifest,
    )


@app.cell
async def _(mapped, small_check, study_manifest):
    # Opt-in E2E check: real input -> every analysis stage -> rendered export below.
    # Headless: marimo export html diabetes-tuberculosis.py -o check.html -- --run --small-check
    e2e_checked = False
    if small_check:
        assert mapped.n_obs == 400, "Expected 200 real post-QC cells per library"
        assert mapped.obs.library.value_counts().to_dict() == {
            key: 200 for key in LIBRARIES
        }
        assert sparse.issparse(mapped.X) and sparse.issparse(mapped.layers["counts"])
        assert np.isfinite(mapped.obsm["X_umap"]).all()
        assert mapped.obsm["X_pca"].shape == (400, 30)
        assert mapped.obs.leiden.nunique() > 1
        assert "rank_genes_groups" in mapped.uns
        assert mapped.var.gene_id.is_unique
        for _library in LIBRARIES:
            _asset = await AnnData.find(sample_id=_library, stage="raw")
            assert _asset.cid == next(
                item["cid"]
                for item in study_manifest["inputs"]
                if item["library"] == _library
            )
            _raw = sc.read_h5ad(await _asset.fetch())
            _cells = mapped.obs_names[mapped.obs.library == _library]
            _source = _raw[_cells, mapped.var_names]
            assert _source.obs.paper_numeric_qc_pass.all()
            assert (_source.X != mapped[_cells].layers["counts"]).nnz == 0
            assert (
                mapped[_cells].obs.condition.eq(LIBRARIES[_library]["condition"]).all()
            )
        e2e_checked = True
    return (e2e_checked,)


@app.cell
def _(mapped, mo):
    umap_figure, _axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for _axis, _color in zip(
        _axes, ["condition", "leiden", "putative_tag"], strict=True
    ):
        sc.pl.umap(mapped, color=_color, ax=_axis, show=False, frameon=False)
    umap_figure.tight_layout()
    mo.vstack(
        [
            mo.md(
                "## Unintegrated cell map\n\nCondition separation can reflect biology, library effects, or the analysis choices. Cluster numbers are exploratory."
            ),
            umap_figure,
        ]
    )
    return (umap_figure,)


@app.cell
def _(coverage, expression, fractions, markers, mo):
    state_figure, _axes = plt.subplots(1, 2, figsize=(12, 5))
    for _axis, _panel in zip(_axes, ["Th1-associated", "Th17-associated"], strict=True):
        _values = expression[
            (expression.panel == _panel) & (expression.scope == "T-cell candidate gate")
        ]
        if len(_values):
            _table = _values.pivot(
                index="gene", columns="condition", values="fraction_detected"
            )
            _table.plot.bar(ax=_axis, ylim=(0, 1), rot=45)
        _axis.set_title(_panel)
        _axis.set_ylabel("Fraction detected within T-cell candidate gate")
    state_figure.tight_layout()
    mo.vstack(
        [
            mo.md(
                "## Immune-state evidence\n\nThe T-cell candidate gate detects at least two of Cd3d, Cd3e and Trac in original counts. It is not a validated subtype annotation. Gene panels are descriptive, and incomplete detection in a targeted Flex assay does not establish absence of a cell state. Il16 expression does not establish IL-16 signaling. Fractions use all selected cells in each condition as the cluster denominator; state-expression fractions use the stated gate."
            ),
            state_figure,
            mo.ui.table(fractions, selection=None),
            mo.ui.table(expression, selection=None),
            mo.md("### Panel coverage and exploratory cluster markers"),
            mo.ui.table(coverage, selection=None),
            mo.ui.table(markers, selection=None),
            mo.md(
                "Marker p-values are cell-level cluster-ranking statistics, not mouse-level treatment evidence. Top markers are shown per cluster; inspect counter-lineage markers before assigning identities."
            ),
            mo.ui.table(DEVIATIONS, selection=None),
        ]
    )
    return (state_figure,)


@app.cell
def _(expression, mo, study_manifest):
    """Set this analysis beside what the paper reports.

    The paper's values come from the bioRxiv v4 text and figures (page numbers
    are the preprint's printed ones: the page whose text reports a value, or,
    where stated, the page of the figure itself), the GEO series record
    (design) and the authors' public scripts (clustering parameters). Each direction below is the
    descriptive difference in this notebook's two pooled libraries (TB minus
    diabetes-TB, fraction of T-cell candidate cells detecting the genes), with
    no test behind it. Cell numbers marked "about" were read from the bar
    lengths of Fig. 5E, which has no printed values.
    """

    def _detected(panel, gene=None):
        _rows = expression[
            (expression.panel == panel)
            & (expression.scope == "T-cell candidate gate")
            & ((expression.gene == gene) if gene else True)
        ]
        _mean = _rows.groupby("condition").fraction_detected.mean()
        return _mean.get("TB", np.nan), _mean.get("Diabetes-TB", np.nan)

    def _row(claim, source, panel, gene=None, higher_in_dmtb=None):
        _tb, _dmtb = _detected(panel, gene)
        _delta = _dmtb - _tb
        if higher_in_dmtb is None:
            _verdict = "no matching paper value"
        elif np.isnan(_delta):
            _verdict = "not measurable here"
        elif (_delta > 0) == higher_in_dmtb:
            _verdict = "same direction"
        else:
            _verdict = "opposite direction"
        return {
            "paper reports (diabetes-TB vs TB)": claim,
            "source": source,
            "TB": round(_tb, 3),
            "Diabetes-TB": round(_dmtb, 3),
            "this notebook": _verdict,
        }

    _comparison = pd.DataFrame(
        [
            _row(
                "Fewer Th1 cells: about 523 of 5,747 TB cells and 268 of 5,888 DM-TB cells",
                "v4 abstract (p. 2); text (p. 8); Fig. 5E bars (p. 33)",
                "Th1-associated",
                higher_in_dmtb=False,
            ),
            _row(
                "Reduced type-II interferon: lower CellChat IFN-II signaling (a lower circulating IFN-γ rise is also reported, without a stated test)",
                "v4 abstract (p. 2); Fig. 6D-E (p. 10); Fig. 2G (p. 4), discussion (p. 11)",
                "Th1-associated",
                gene="Ifng",
                higher_in_dmtb=False,
            ),
            _row(
                "Elevated Th17: about 48 of 5,747 TB cells and 157 of 5,888 DM-TB cells",
                "v4 title (p. 1); text (p. 8); Fig. 5E bars (p. 33)",
                "Th17-associated",
                higher_in_dmtb=True,
            ),
            _row(
                "No Il17a transcript result (serum IL-17A is described as elevated in DM and DM-TB on p. 4 and in TB and DM-TB on p. 5; no TB versus DM-TB statement)",
                "Fig. 2G (pp. 4-5)",
                "Th17-associated",
                gene="Il17a",
            ),
            _row(
                "Increased IL-16 signaling",
                "v4 abstract (p. 2); Fig. 6D (p. 10)",
                "IL16 expression",
                higher_in_dmtb=True,
            ),
        ]
    )
    _limits = study_manifest["numeric_qc"]
    # p. 8 text: post-QC cells, in the order the text names the groups.
    _paper_cells = {"TB": 5747, "Diabetes-TB": 5888}
    _run_cells = {r["condition"]: r["post_numeric_qc"] for r in study_manifest["qc"]}
    _cells_reading = (
        "the same counts" if _run_cells == _paper_cells else "not the same counts"
    )
    # Fig. 5E: eight T-cell subtypes summed (read from bar lengths, about).
    _paper_t = {"TB": 3570, "Diabetes-TB": 4270}
    _gate_cells = (
        expression[expression.scope == "T-cell candidate gate"]
        .groupby("condition")
        .cells.max()
    )
    mo.vstack(
        [
            mo.md(
                f"""
                ## Comparison with the paper

                **Directions.** The columns are the mean fraction of T-cell
                candidate cells detecting the panel's genes in each pooled
                library. They describe two pools, not mice, and carry no test;
                a matching direction is consistent with the paper's claim,
                not a reproduction of it. The paper's Th1 and Th17 populations
                come from its own annotation and integration, which this
                notebook does not repeat. The paper's Th1 cells are
                Cd4+ Tbx21+ Ifng+ and its Th17 cells Cd4+ Rorc+ Il17ra+ Il23r+
                (p. 5; Fig. 5D shows Tbx21, Ifng, Rorc and Il23r); the panels
                here share Tbx21, Ifng and Rorc, add Cxcr3, Il17a, Il17f and
                Ccr6, and do not measure Il17ra or Il23r. Il16 expression is not
                CellChat signaling. The paper's IFN-II reduction is CellChat
                signaling (Fig. 6D-E, p. 10), and its other interferon-γ
                result is the serum protein (Fig. 2G); neither is Ifng
                transcript detection in lung T-cell candidates. The paper
                reports no Il17a transcript result, so that row has nothing to
                agree or differ with.

                **Design.** The GEO series record describes four conditions with
                four hashtag-pooled biological replicates each (measured, GEO);
                the paper says the same for each study group (p. 18). This
                notebook reads two of the pooled libraries (TB and diabetes-TB),
                with the hashtag channels audited but not resolved into mice.
                The paper assigns replicate identity with custom functions
                and states no rule (p. 18), so there is no hashtag number to
                compare.

                **Cells.** After QC the paper reports 5,747 TB and 5,888
                DM-TB cells (p. 8 text, citing Fig. 5A and Supplementary Fig. S3;
                Fig. 5A itself is the experiment schematic). The "Cells in each
                dataset" bars of Fig. 5E sum to about the same totals, near
                5,740 and 5,880 read from the bars. This run's QC, with the
                same limits, kept {_run_cells.get("TB", 0):,} and
                {_run_cells.get("Diabetes-TB", 0):,}: {_cells_reading}. Counts
                that match say the QC agrees; they don't say the same cells
                were kept. The selected counts in the QC table are after the
                per-library cap.

                **T-lineage cells.** The eight T subtypes of Fig. 5E sum to
                about {_paper_t["TB"]:,} TB and {_paper_t["Diabetes-TB"]:,}
                DM-TB cells; this notebook's gate (at least two of Cd3d, Cd3e
                and Trac detected) holds {_gate_cells.get("TB", 0):,} and
                {_gate_cells.get("Diabetes-TB", 0):,}. The gate and the paper's
                annotation are different definitions, and the paper's NKT
                Cd160+ group (Cd3d+ in its diabetes comparison, p. 5; about 54
                TB and 179 DM-TB cells in Fig. 5E) is outside those eight, so
                this is context, not a test of agreement.

                **Settings.** The paper's methods give cell filters of
                1000-7000 genes, 1500-20000 counts and mitochondrial fraction
                ≤ 5% (p. 17), without saying whether the ends are
                included. The author scripts apply them as strict
                inequalities, {_limits["genes_gt"]} < genes < {_limits["genes_lt"]},
                {_limits["counts_gt"]} < counts < {_limits["counts_lt"]} and
                mitochondrial fraction < {_limits["mt_pct_lt"]}%, which is what
                this notebook applies, so its mitochondrial limit is the
                script's and not the text's ≤ 5. The paper's methods do not
                give the 2,000 variable genes, 30 PCs or clustering resolution
                0.75; those are the script's (measured, script text). It
                normalizes with scale factor 10,000, integrates with anchors
                and reclusters the lymphoid and myeloid cells after ScType
                annotation (p. 17). This notebook applies the same cell limits
                and values; it differs in normalization, integration,
                clustering levels, and has no doublet step, which neither the
                paper nor the script describes (deviations table above).

                **Not compared.** The paper's 15 annotated cell types (p. 8;
                Fig. 5E labels 16, including an NK Pro group, and the text
                lists NK Cd160+ cells among the myeloid subtypes), the M1
                macrophage count (about 1,085 TB and 660 DM-TB in Fig. 5E),
                the differential expression (1,631 genes in M1 macrophages,
                728 in CD4+ CTLs; p. 8), pseudobulk DESeq2 (p. 18, which says the counts
                are summed "for each study group" although the samples are
                the four replicates per group), SCENIC, CellChat
                and GSEA results, and its serum, flow, bacterial-load and
                histology data (Figs. 1, 2 and 7). This notebook runs none of
                them: its clusters are unannotated Leiden clusters, and the
                paper reports no Seurat cluster count to set beside them.
                """
            ),
            mo.ui.table(_comparison, selection=None),
        ]
    )
    return


@app.cell
def _(
    cell_labels,
    coverage,
    expression,
    fractions,
    hashtag_table,
    e2e_checked,
    mapped_asset,
    markers,
    mo,
    qc_table,
    runtime_versions,
    state_figure,
    study_manifest,
    umap_figure,
):
    export_manifest = {
        "run_kind": "small subset E2E check" if e2e_checked else "analysis",
        **study_manifest,
        "output_cid": mapped_asset.cid,
        "runtime_versions": runtime_versions,
        "analysis": {
            "hvg": 2000,
            "hvg_batch_key": "library",
            "pcs": 30,
            "neighbors": 15,
            "leiden_resolution": 0.75,
            "integration": "none",
            "scanpy_default_random_state": 0,
        },
        "task_versions": "Notebook tasks run on an image built from this notebook's header; the SDK's scRNA tasks on the SDK's scrna image. runtime_versions lists the notebook kernel's packages.",
    }
    _buffer = io.BytesIO()
    with zipfile.ZipFile(_buffer, "w", compression=zipfile.ZIP_DEFLATED) as _zip:
        for _name, _table in {
            "qc": qc_table,
            "hashtag-audit": hashtag_table,
            "cluster-fractions": fractions,
            "gene-expression": expression,
            "panel-coverage": coverage,
            "markers": markers,
            "deviations": pd.DataFrame(DEVIATIONS),
        }.items():
            _zip.writestr(f"{_name}.csv", _table.to_csv(index=False))
        _zip.writestr("cell-labels.csv", cell_labels.to_csv(index=True))
        _zip.writestr("manifest.json", json.dumps(export_manifest, indent=2))
        for _name, _figure in [("umap", umap_figure), ("immune-states", state_figure)]:
            _image = io.BytesIO()
            _figure.savefig(_image, format="png", dpi=150, bbox_inches="tight")
            _zip.writestr(f"{_name}.png", _image.getvalue())
    export_bytes = _buffer.getvalue()
    if e2e_checked:
        with zipfile.ZipFile(io.BytesIO(export_bytes)) as _check_zip:
            assert _check_zip.testzip() is None
            _export_labels = pd.read_csv(
                io.BytesIO(_check_zip.read("cell-labels.csv")), index_col=0
            )
            assert _export_labels.index.tolist() == cell_labels.index.tolist()
            _export_fractions = pd.read_csv(
                io.BytesIO(_check_zip.read("cluster-fractions.csv"))
            )
            assert _export_fractions.groupby("condition").cells.sum().to_dict() == {
                "TB": 200,
                "Diabetes-TB": 200,
            }
            np.testing.assert_allclose(
                _export_fractions.groupby("condition").fraction.sum(), [1, 1]
            )
            assert (
                json.loads(_check_zip.read("manifest.json"))["output_cid"]
                == mapped_asset.cid
            )
            assert _check_zip.read("umap.png").startswith(b"\x89PNG")
            assert _check_zip.read("immune-states.png").startswith(b"\x89PNG")
    # Explicit CLI export destination; interactive users use the download below.
    _output_directory = mo.cli_args().get("output-dir")
    if _output_directory:
        _destination = Path(str(_output_directory)).expanduser()
        _destination.mkdir(parents=True, exist_ok=True)
        (_destination / "gse280089-tb-diabetes-tb.zip").write_bytes(export_bytes)
    mo.vstack(
        [
            mo.md(
                (
                    "**Small subset end-to-end check passed:** 400 real cells, original counts verified, analysis and export complete.\n\n"
                    if e2e_checked
                    else ""
                )
                + "## Export\n\nDownload the result tables, cell labels, plots and provenance. The final AnnData remains stored under the output CID above."
            ),
            mo.download(
                export_bytes,
                filename="gse280089-tb-diabetes-tb.zip",
                label="Download results and provenance",
            ),
        ]
    )
    return export_bytes, export_manifest


@app.cell
def _(mapped_asset, mo, runtime_versions, small_check):
    """Attribution, provenance and the versions this run used."""
    _versions = ", ".join(f"{k} {v}" for k, v in runtime_versions.items())
    mo.md(
        f"""
        ## Attribution and provenance

        **Paper.** Chaudhary S, Sravya M, Pahwa F, Sureshkumar V, Singh P,
        Chaturvedi S, Mohanty D, Dash D, Nanda RK. *Single-cell profiling of the
        lung immune cells of diabetes-tuberculosis comorbidity reveals reduced
        type-II interferon and elevated Th17 responses.* bioRxiv, version 4
        (posted 29 November 2026).
        [doi:10.1101/2024.10.24.619799](https://doi.org/10.1101/2024.10.24.619799).
        License: CC BY-NC-ND (bioRxiv).

        **Data.** [GSE280089](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE280089)
        (NCBI GEO, BioProject PRJNA1176186), samples GSM8587221 (TB) and
        GSM8587224 (diabetes-TB), public and read under GEO's open-access
        terms; six files pinned by size and SHA256 above.

        **Authors' code.** [ChaudharyShweta/DM-TB-scRNA-seq](https://github.com/ChaudharyShweta/DM-TB-scRNA-seq)
        has no license file; its scripts were read for methods and not copied.

        **This notebook** is an independent reanalysis, not endorsed by the
        authors. Subset: two pooled libraries, at most {200 if small_check else DEFAULT_CELL_CAP:,}
        post-QC cells each (hash-sampled, seed {SEED}); {"a small check run, not the default subset" if small_check else "the default subset"}.
        Deviations are listed in the table in the immune-state section. Result
        asset: `{mapped_asset.cid}`.

        **Versions.** {_versions}. Image: `{os.environ.get("STARGAZER_NOTEBOOK_IMAGE", "not a hosted pod")}`.
        """
    )
    return


if __name__ == "__main__":
    app.run()
