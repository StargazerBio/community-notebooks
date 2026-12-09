# /// script
# requires-python = ">=3.14"
# dependencies = [
#   "stargazer-bio>=2026.12.4", "marimo==0.26.1", "flyte==2.15.0",
#   "scanpy==1.13.0", "anndata==0.13.4", "numpy==2.5.5",
#   "pandas==3.1.1", "scipy==1.18.1", "matplotlib==3.11.2",
#   "igraph==1.0.0", "scikit-learn==1.9.1",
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
"""Reanalysis of the 14 dpf fracture-callus libraries of GSE341264."""

import marimo

__generated_with = "0.26.1"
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
    from stargazer import AnnData
    from stargazer.config import STARGAZER_ENV_VARS, STARGAZER_SECRETS, logger
    from stargazer.images import notebook_image
    from stargazer.notebooks.ui import dispatch, run_location
    from stargazer.tasks.scrna import (
        cluster,
        find_markers,
        normalize,
        qc_filter,
        reduce_dimensions,
        select_features,
    )
    from stargazer.tasks.scrna.env import scrna_env
    from stargazer.utils import temp_dir

    main_name = "Cx3cr1 fracture callus"
    main_description = (
        "Five 14 dpf mouse callus libraries: paper QC, clusters and markers."
    )

    # Task environments, one per role. Every pod imports this notebook from the
    # image built from the header above; the SDK's scRNA tasks the analysis
    # calls run on their own `scrna_env`, which `depends_on` deploys with them.
    # Memory is each task's measured peak resident set on the default subset
    # (see the PR) with headroom; CPU counts are not measured. The map and
    # run tasks only wait on other pods, so they stay small.
    callus_image = notebook_image(__file__, "stargazer-cx3cr1-callus")
    callus_library_env = flyte.TaskEnvironment(
        name="cx3cr1-callus-library",
        image=callus_image,
        resources=flyte.Resources(cpu=2, memory="4Gi"),
        env_vars=STARGAZER_ENV_VARS,
        secrets=STARGAZER_SECRETS,
    )
    callus_pooled_env = flyte.TaskEnvironment(
        name="cx3cr1-callus-pooled",
        image=callus_image,
        resources=flyte.Resources(cpu=2, memory="8Gi"),
        env_vars=STARGAZER_ENV_VARS,
        secrets=STARGAZER_SECRETS,
    )
    callus_map_env = flyte.TaskEnvironment(
        name="cx3cr1-callus-map",
        image=callus_image,
        resources=flyte.Resources(cpu=1, memory="1Gi"),
        env_vars=STARGAZER_ENV_VARS,
        secrets=STARGAZER_SECRETS,
        depends_on=[scrna_env],
    )
    callus_run_env = flyte.TaskEnvironment(
        name="cx3cr1-callus-run",
        image=callus_image,
        resources=flyte.Resources(cpu=1, memory="1Gi"),
        env_vars=STARGAZER_ENV_VARS,
        secrets=STARGAZER_SECRETS,
        depends_on=[
            callus_library_env,
            callus_pooled_env,
            callus_map_env,
            scrna_env,
        ],
    )

    # The five 14 dpf libraries of GSE341264 (GEO sample titles: "Tomato+
    # saline control" and "Tomato+ Diphtheria Toxin depleted", 14 dpf). The
    # paper's Control 1-3 and Depleted 1-2 are matched to them by order and
    # by cell count (inferred). `paper_cells` is the paper's post-QC count for
    # the library (Table S9, p. 45).
    LIBRARIES = {
        "GSM9903038": {
            "name": "7_D14_CN1",
            "group": "control",
            "replicate": 1,
            "paper_cells": 12244,
        },
        "GSM9903039": {
            "name": "8_D14_CN2",
            "group": "control",
            "replicate": 2,
            "paper_cells": 16447,
        },
        "GSM9903040": {
            "name": "9_D14_CN3",
            "group": "control",
            "replicate": 3,
            "paper_cells": 11605,
        },
        "GSM9903041": {
            "name": "10_D14_DT1",
            "group": "depleted",
            "replicate": 1,
            "paper_cells": 9840,
        },
        "GSM9903042": {
            "name": "11_D14_DT2",
            "group": "depleted",
            "replicate": 2,
            "paper_cells": 10138,
        },
    }
    # Size in bytes and SHA256 of each complete compressed GEO file, measured
    # on 2026-12-09.
    INPUTS = {
        "GSM9903038": {
            "barcodes.tsv.gz": (
                67298,
                "8b5296bb35eca21b59431e30df86abf78488498285788f41ff4aa7ab3b75e3bc",
            ),
            "features.tsv.gz": (
                304337,
                "29754f167bd940fe55858120ad7b89262c8e30f0bd4974883f770a223b39e78d",
            ),
            "matrix.mtx.gz": (
                112796061,
                "600ad4525a43c0c1c600702e71fa36b83d759792957f972468fa0f4b76777d80",
            ),
        },
        "GSM9903039": {
            "barcodes.tsv.gz": (
                95701,
                "2dfabc860b747a889199f77ac7da3479f38a29e59b37f630d95416b569f80f33",
            ),
            "features.tsv.gz": (
                304337,
                "7cfe40612ef180f85a459faea49800489b1fd9c498811b4fb0c75d3106d4a822",
            ),
            "matrix.mtx.gz": (
                142200243,
                "037f8a049734b57e11212606a5f373e0cf192e89aab9283e9c19201df718ad3b",
            ),
        },
        "GSM9903040": {
            "barcodes.tsv.gz": (
                69833,
                "c9b254cd04cdb4886d31a41c72aa09b2d85b29adf3313cf5ed66cd9e7cd8a4e9",
            ),
            "features.tsv.gz": (
                304337,
                "4ee996713b5b26080e6fa7bc2c25105884ebe866cd69d45db8c8e365f788a583",
            ),
            "matrix.mtx.gz": (
                106883622,
                "529ce24bb23b3d1cc1a05b5d5ec8676c063924428ffc568eefe86052ace364a6",
            ),
        },
        "GSM9903041": {
            "barcodes.tsv.gz": (
                58349,
                "dd6477202d8e7d8bcd416c4fb60060c0c9f4f6fb2b4c8d374d7677fe54007c5e",
            ),
            "features.tsv.gz": (
                304337,
                "48f88cc14923efa58f47988400037f8a1cc963ebab4c17505ab91ca5665c09ac",
            ),
            "matrix.mtx.gz": (
                90711955,
                "4521766a51dc5d1098e0c2fd71ee59876879848144329bccd8d8a48add0aa674",
            ),
        },
        "GSM9903042": {
            "barcodes.tsv.gz": (
                58240,
                "d5fa4624f860e62fc3f687158842976671bcfa980cc77bace067cf3ea553db4e",
            ),
            "features.tsv.gz": (
                304337,
                "6987071f52e08fac3c9ba86a846ce1aaab9b44d340e1e48506c85d2d90733f0c",
            ),
            "matrix.mtx.gz": (
                96838917,
                "7f869907c4e51ebc26bf25762d2afe08414029cc2ba0cff9efff786197344c95",
            ),
        },
    }
    GEO_BASE = "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM9903nnn"
    INPUT_BYTES = sum(size for files in INPUTS.values() for size, _ in files.values())

    # Cell filters stated in the paper's methods (p. 23, Fig. S4 legend p. 32).
    # The complexity rule is applied as log10(genes) / log10(UMI) > 0.80 (see
    # `cell_metrics`).
    PAPER_QC = {
        "min_genes": 200,
        "min_umi": 1000,
        "max_genes": 6000,
        "max_pct_mt": 10.0,
        "max_pct_hb": 5.0,
        "min_novelty": 0.80,
    }
    # What the SDK's `qc_filter` does with no arguments, passed explicitly so
    # the run records them: a looser cell filter plus Scrublet doublet removal.
    SDK_DEFAULT_QC = {"min_genes": 100, "min_cells": 3, "max_pct_mt": 20.0}
    SETTINGS = {
        "paper-qc": "The paper's cell filters, no Scrublet",
        "sdk-default": "SDK qc_filter defaults (100 genes, <20% mt, Scrublet)",
    }
    # Clustering follows the paper: dims = 1:14 and resolution 0.2 (p. 23, p. 5).
    # The number of variable genes and neighbours are not stated; 2,000 and 15
    # are Seurat's and Scanpy's defaults.
    N_HVG = 2000
    N_PCS = 14
    N_NEIGHBORS = 15
    RESOLUTION = 0.2
    MAX_PARALLEL = 3
    # The SDK's scRNA tasks default to 2-6 GiB. On this data `qc_filter` (Scrublet
    # on 11,000-20,000 unfiltered cells) was killed at that limit and the
    # pooled 60,000-cell tasks used up to about 6 GiB, so the notebook calls
    # them with its own sizes (see the PR for what was measured).
    sdk_qc_filter = qc_filter.override(resources=flyte.Resources(cpu=2, memory="16Gi"))
    sdk_map_resources = flyte.Resources(cpu=2, memory="12Gi")

    # Facts from the preprint (v1 of 30 November 2026), each with its page.
    PAPER = {
        "control_cells": 40296,  # Fig. 3 legend, p. 27
        "tdtomato_pos": 4572,  # p. 6
        "clusters": 17,  # p. 5, at resolution 0.2
        "endothelial": {  # Table S9, p. 45
            "GSM9903038": 21,
            "GSM9903039": 44,
            "GSM9903040": 33,
            "GSM9903041": 16,
            "GSM9903042": 10,
        },
    }
    # Marker genes the paper names for its smallest populations (p. 6) and
    # broad lineage markers this notebook adds. Neither assigns an identity.
    PANELS = {
        "Stromal / osteochondral (paper p. 6)": [
            "Dcn",
            "Lum",
            "Bgn",
            "Col1a1",
            "Pdgfra",
        ],
        "Endothelial (paper p. 6)": ["Cdh5", "Pecam1", "Kdr", "Emcn", "Tek", "Egfl7"],
        "Plasma cell (paper p. 6)": ["Jchain", "Mzb1", "Sdc1", "Xbp1"],
        "Neutrophil (added)": ["S100a8", "S100a9", "Ly6g"],
        "Monocyte / macrophage (added)": ["Lyz2", "Csf1r", "C1qa"],
        "B cell (added)": ["Cd79a", "Ms4a1"],
        "T / NK (added)": ["Cd3e", "Nkg7"],
        "Osteoclast (added)": ["Ctsk"],
    }
    DEVIATIONS = [
        {
            "step": "Scope",
            "detail": "The five 14 dpf libraries (three saline, two diphtheria toxin). The six 7 dpf libraries of the same series, the 21 dpf and microCT work, and everything after clustering in the paper are outside this notebook.",
        },
        {
            "step": "Input",
            "detail": "GEO's Cell Ranger filtered matrices (mm39_tdTomato-wpre reference). No FASTQ realignment, and no SoupX: it is an R package, and the ambient-RNA estimate behind the paper's tdTomato calls is not repeated.",
        },
        {
            "step": "Cell filters",
            "detail": "The paper's thresholds, per library on raw counts: at least 200 genes and 1,000 UMI, at most 6,000 genes, mitochondrial fraction below 10%, hemoglobin fraction below 5%, complexity above 0.80. The hemoglobin gene set is Seurat's usual ^Hb[^(p)] pattern; the paper does not give its pattern.",
        },
        {
            "step": "Complexity filter",
            "detail": "The methods write log10(genes/count) > 0.80, which no cell can satisfy: genes never exceed counts, so the value is never above 0. It is applied here as the conventional novelty score log10(genes) / log10(UMI) > 0.80 (inferred). The audit table shows how many cells fail it and the cells kept with and without it.",
        },
        {
            "step": "Doublets",
            "detail": "The paper's only doublet control is the 6,000-gene ceiling. The paper-qc setting does the same; the sdk-default setting uses Scrublet instead.",
        },
        {
            "step": "Integration",
            "detail": "The paper integrates the five libraries with Seurat anchors. Here they are pooled without integration; variable genes are chosen within each library. The GEO records give the same batch date for all five, but an unintegrated map can still separate libraries.",
        },
        {
            "step": "Normalization and clustering",
            "detail": "Scanpy normalize_total and log1p, 2,000 variable genes, PCA without gene scaling, 14 PCs, 15 neighbours, Leiden at 0.2 (igraph). The paper used Seurat's normalization, scaling, anchors and clustering at the same resolution and dims; cluster numbers are not comparable.",
        },
        {
            "step": "Annotation",
            "detail": "None. Marker panels and ranked markers support manual review. The paper's 17 populations, the endothelial split and the tdTomato+ re-clustering are not reproduced.",
        },
        {
            "step": "Lineage label",
            "detail": "tdTomato+ is at least one UMI of the tdTomato feature, as in the paper (p. 5), without SoupX correction.",
        },
        {
            "step": "Inference",
            "detail": "Cluster markers are within-pool cell-level tests. No pseudobulk DESeq2, propeller, CellChat or depletion claims.",
        },
        {
            "step": "Versions",
            "detail": "Scanpy and the Stargazer SDK in place of Seurat 5, SoupX 1.6.2 and the paper's other R packages; the versions this run used are in the attribution cell and the export.",
        },
    ]


@app.function
def download_input(url: str, destination: Path, size: int, sha256: str) -> None:
    """Cache a pinned GEO file atomically; reject truncation or changed bytes."""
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
def peak_memory_mib() -> int:
    """This process's peak resident memory in MiB (Linux reports KiB)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024


@app.function
def cell_metrics(counts) -> pd.DataFrame:
    """Per-cell QC measures on unmodified counts, one row per cell.

    `total_counts` is the UMI total, `n_genes` the genes with a count,
    `pct_mt` and `pct_hb` the share of UMI in mitochondrial (`mt-`) and
    hemoglobin (`^Hb[^(p)]`) genes. `novelty` is log10(genes) / log10(UMI),
    the complexity score the paper's `> 0.80` threshold names (inferred, see
    DEVIATIONS); `literal_complexity` is log10(genes / UMI) as the methods
    print it, which is never above 0.
    """
    total = np.asarray(counts.X.sum(axis=1)).ravel()
    genes = np.asarray((counts.X > 0).sum(axis=1)).ravel()
    mt = counts.var_names.str.startswith("mt-")
    hb = counts.var_names.str.contains(r"^Hb[^(p)]")
    if not mt.any():
        raise ValueError("No mouse mt- symbols found; check the feature annotation")
    denominator = np.maximum(total, 1)
    safe_genes = np.maximum(genes, 1)
    return pd.DataFrame(
        {
            "total_counts": total,
            "n_genes": genes,
            "pct_mt": np.asarray(counts.X[:, mt].sum(axis=1)).ravel()
            / denominator
            * 100,
            "pct_hb": np.asarray(counts.X[:, hb].sum(axis=1)).ravel()
            / denominator
            * 100,
            "novelty": np.where(
                total > 1, np.log10(safe_genes) / np.log10(np.maximum(total, 2)), 0.0
            ),
            "literal_complexity": np.log10(safe_genes / denominator),
        },
        index=counts.obs_names,
    )


@app.function
def paper_qc_passes(metrics: pd.DataFrame) -> pd.DataFrame:
    """Which cells pass each of the paper's filters, as booleans per filter.

    The inequalities follow the methods (p. 23) and the Fig. S4 legend (p. 32):
    at least 200 genes and 1,000 UMI, at most 6,000 genes, mitochondrial and
    hemoglobin fractions below 10% and 5%, complexity above 0.80.
    """
    limits = PAPER_QC
    return pd.DataFrame(
        {
            "min_genes": metrics.n_genes >= limits["min_genes"],
            "min_umi": metrics.total_counts >= limits["min_umi"],
            "max_genes": metrics.n_genes <= limits["max_genes"],
            "mt": metrics.pct_mt < limits["max_pct_mt"],
            "hb": metrics.pct_hb < limits["max_pct_hb"],
            "complexity": metrics.novelty > limits["min_novelty"],
        }
    )


@app.function
@callus_library_env.task(cache="disable")
async def prepare_callus_library(accession: str) -> AnnData:
    """Resolve one library's raw counts as a stored `AnnData` asset.

    Looks the library up in the asset store by sample ID (`stage="raw"`,
    mouse) and returns it untouched when present, so nothing is downloaded.
    Only a missing library is fetched from GEO: three pinned files checked
    by size and SHA256, read with their original gene symbols and Ensembl
    IDs, and stored with their source URLs and the reference name in `uns`.
    Counts are checked to be non-negative integers. Cache is disabled because
    the output depends on what the store holds, not only on the accession.
    Runs on `callus_library_env` (the Matrix Market file is decompressed and
    parsed in memory; see the PR for the measured peak).
    """
    if accession not in LIBRARIES:
        raise ValueError(f"Not a 14 dpf library of GSE341264: {accession}")
    stored = await AnnData.find(
        required=False, sample_id=accession, stage="raw", organism="mouse"
    )
    if stored is not None:
        logger.info(f"{accession}: found in the asset store {stored.cid}, no download")
        return stored
    logger.info(f"{accession}: not in the asset store, downloading from GEO")
    meta = LIBRARIES[accession]
    prefix = f"{accession}_{meta['name']}_"
    directory = Path(os.environ["STARGAZER_LOCAL"]) / "geo" / "GSE341264"
    files = []
    for suffix, (size, digest) in INPUTS[accession].items():
        name = prefix + suffix
        url = f"{GEO_BASE}/{accession}/suppl/{name}"
        download_input(url, directory / name, size, digest)
        files.append({"url": url, "bytes": size, "sha256": digest})
    counts = sc.read_10x_mtx(
        directory, prefix=prefix, var_names="gene_symbols", gex_only=True
    )
    counts.var_names_make_unique()
    if (counts.X.data < 0).any() or (counts.X.data != np.floor(counts.X.data)).any():
        raise ValueError("Expected non-negative integer counts")
    counts.var = counts.var[["gene_ids"]].rename(columns={"gene_ids": "gene_id"})
    counts.obs_names = accession + ":" + counts.obs_names
    counts.obs["library"] = accession
    counts.obs["group"] = meta["group"]
    counts.obs["replicate"] = meta["replicate"]
    counts.uns["callus_input_json"] = json.dumps(
        {
            "geo": "GSE341264",
            "accession": accession,
            "library": meta["name"],
            "group": meta["group"],
            "replicate": meta["replicate"],
            "reference": "mm39_tdTomato-wpre (GEO sample processing)",
            "files": files,
            "input_cells": int(counts.n_obs),
            "input_genes": int(counts.n_vars),
        }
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
@callus_library_env.task(cache="auto")
async def paper_qc_callus_library(raw: AnnData) -> AnnData:
    """Apply the paper's cell filters to one library's raw counts.

    Keeps cells with at least 200 genes and 1,000 UMI, at most 6,000 genes,
    mitochondrial fraction below 10%, hemoglobin fraction below 5% and
    complexity above 0.80 (`paper_qc_passes`), all measured on the unmodified
    counts. Genes are left alone; the pooled step drops those seen in fewer
    than three cells. How many cells each filter rejects, alone and together,
    rides in the stored asset's `uns["callus_qc_json"]`, with the counts the
    literal complexity formula and the conventional one would keep. Stored as
    a `qc_filtered` `AnnData` with the raw asset as its source. Cached: the
    output is fixed by the raw asset. Runs on `callus_library_env` (one
    library in memory).
    """
    counts = sc.read_h5ad(await raw.fetch())
    metrics = cell_metrics(counts)
    passes = paper_qc_passes(metrics)
    keep = passes.all(axis=1).to_numpy()
    audit = {
        "input_cells": int(counts.n_obs),
        **{f"fail_{name}": int((~passes[name]).sum()) for name in passes},
        "kept": int(keep.sum()),
        "kept_without_complexity": int(
            passes.drop(columns="complexity").all(axis=1).sum()
        ),
        "kept_literal_complexity": int(
            (
                passes.drop(columns="complexity").all(axis=1)
                & (metrics.literal_complexity > PAPER_QC["min_novelty"])
            ).sum()
        ),
    }
    filtered = counts[keep].copy()
    for column in metrics:
        filtered.obs[column] = metrics.loc[filtered.obs_names, column].to_numpy()
    filtered.uns["callus_qc_json"] = json.dumps(audit)
    out = temp_dir() / f"{raw.sample_id}_paper_qc.h5ad"
    filtered.write_h5ad(out, compression="gzip")
    result = await AnnData.store(
        out,
        sample_id=raw.sample_id,
        organism=raw.organism,
        source_cid=raw.cid,
        n_obs=filtered.n_obs,
        n_vars=filtered.n_vars,
        stage="qc_filtered",
    )
    logger.info(
        f"{raw.sample_id}: paper QC kept {audit['kept']} of {audit['input_cells']}, "
        f"peak memory {peak_memory_mib()} MiB"
    )
    return result


@app.function
@callus_pooled_env.task(cache="auto")
async def pool_callus_libraries(qc_assets: list[AnnData], setting: str) -> AnnData:
    """Pool the libraries that passed one QC setting into one analysis object.

    Concatenates the per-library `qc_filtered` assets (union of genes, a
    gene absent from a library counts 0 there), then drops genes seen in fewer
    than three cells. Before that filter it records, per cell, `tdtomato_umi`
    (UMI of the tdTomato reporter feature; at least 1 is the paper's
    tdTomato+) and `endothelial_triple` (Cdh5, Pecam1 and Kdr all above 0, the
    paper's rule for its endothelial subset, p. 24, here over the whole library
    rather than inside one cluster). The pool's `uns["callus_manifest_json"]`
    holds the input files, asset CIDs, per-library cell counts, setting and
    parameters. Stored as a `qc_filtered` `AnnData` named for the setting.
    Cached: fixed by its inputs. Runs on `callus_pooled_env` (all selected
    libraries in memory at once).
    """
    if setting not in SETTINGS:
        raise ValueError(f"Unknown QC setting: {setting}")
    libraries = [
        sc.read_h5ad(await asset.fetch())
        for asset in sorted(qc_assets, key=lambda a: a.sample_id)
    ]
    sources = sorted(qc_assets, key=lambda a: a.sample_id)
    gene_ids = {}
    for library in libraries:
        gene_ids.update(library.var["gene_id"].to_dict())
    inputs = []
    qc_rows = []
    for asset, library in zip(sources, libraries, strict=True):
        provenance = json.loads(library.uns["callus_input_json"])
        inputs.append({**provenance, "raw_cid": asset.source_cid, "qc_cid": asset.cid})
        qc_rows.append(
            {
                "library": asset.sample_id,
                "group": provenance["group"],
                "input_cells": provenance["input_cells"],
                "qc_cells": int(library.n_obs),
                "paper_cells": LIBRARIES[asset.sample_id]["paper_cells"],
                **(
                    json.loads(library.uns["callus_qc_json"])
                    if "callus_qc_json" in library.uns
                    else {}
                ),
            }
        )
    pooled = ad.concat(libraries, join="outer", merge=None, uns_merge=None)
    pooled.var["gene_id"] = pooled.var_names.map(gene_ids).to_numpy()
    for reporter in ("tdTomato", "Cdh5", "Pecam1", "Kdr"):
        if reporter not in pooled.var_names:
            raise ValueError(f"Feature {reporter} missing from the pooled counts")
    umi = {
        gene: np.asarray(pooled[:, gene].X.todense()).ravel()
        for gene in ("tdTomato", "Cdh5", "Pecam1", "Kdr")
    }
    pooled.obs["tdtomato_umi"] = umi["tdTomato"]
    pooled.obs["endothelial_triple"] = (
        (umi["Cdh5"] > 0) & (umi["Pecam1"] > 0) & (umi["Kdr"] > 0)
    )
    sc.pp.filter_genes(pooled, min_cells=3)
    pooled.uns["callus_manifest_json"] = json.dumps(
        {
            "paper": "10.64898/2026.11.27.769699",
            "version": 1,
            "geo": "GSE341264",
            "setting": setting,
            "setting_description": SETTINGS[setting],
            "qc_parameters": PAPER_QC if setting == "paper-qc" else SDK_DEFAULT_QC,
            "gene_min_cells": 3,
            "task_versions": {
                p: importlib.metadata.version(p)
                for p in (
                    "stargazer-bio",
                    "flyte",
                    "scanpy",
                    "anndata",
                    "numpy",
                    "pandas",
                )
            },
            "inputs": inputs,
            "qc": qc_rows,
        }
    )
    out = temp_dir() / f"GSE341264-14dpf-{setting}.h5ad"
    pooled.write_h5ad(out, compression="gzip")
    result = await AnnData.store(
        out,
        sample_id=f"GSE341264-14dpf-{setting}",
        organism="mouse",
        stage="qc_filtered",
        n_obs=pooled.n_obs,
        n_vars=pooled.n_vars,
    )
    logger.info(
        f"pool {setting}: {pooled.n_obs} cells, {pooled.n_vars} genes, "
        f"peak memory {peak_memory_mib()} MiB"
    )
    return result


@app.function
@callus_map_env.task(cache="auto")
async def map_callus_pool(pooled: AnnData) -> AnnData:
    """Normalize, select genes, embed, cluster and rank markers with the SDK.

    Calls the public scRNA tasks in order on the pooled cells: `normalize`
    (Scanpy default target, then log1p; raw counts kept in the `counts`
    layer), `select_features` (2,000 variable genes, chosen within each
    library), `reduce_dimensions` (14 PCs as in the paper, 15 neighbours,
    UMAP), `cluster` (Leiden, resolution 0.2 as in the paper) and
    `find_markers` (Wilcoxon, one cluster against the rest). Each runs as its
    own task on `scrna_env`, so this one only waits and needs little memory
    (`callus_map_env`). Cached: fixed by the pooled asset.
    """
    sized = sdk_map_resources
    normalized = await normalize.override(resources=sized)(adata=pooled)
    featured = await select_features.override(resources=sized)(
        adata=normalized, n_top_genes=N_HVG, batch_key="library"
    )
    reduced = await reduce_dimensions.override(resources=sized)(
        adata=featured, n_pcs=N_PCS, n_neighbors=N_NEIGHBORS
    )
    clustered = await cluster.override(resources=sized)(
        adata=reduced, resolution=RESOLUTION
    )
    marked = await find_markers.override(resources=sized)(adata=clustered)
    logger.info(f"map {pooled.sample_id}: peak memory {peak_memory_mib()} MiB")
    return marked


@app.function
def result_checks(pooled, manifest: dict, setting: str) -> list[dict]:
    """Checks on one clustered pool; each row says what was checked and whether it held.

    The pool's cells per library equal the per-library QC counts in its
    manifest, the counts layer is still non-negative integers, every cell has
    a cluster, a UMAP position and `N_PCS` PC scores, the marker ranking
    covers every cluster, and, for `paper-qc`, the per-cell QC measures kept
    in `obs` still satisfy every one of the paper's filters.
    """
    counts = pooled.layers["counts"]
    rows = [
        {
            "check": f"{setting}: pooled cells equal the per-library QC counts",
            "passed": pooled.obs["library"].value_counts().to_dict()
            == {row["library"]: row["qc_cells"] for row in manifest["qc"]},
        },
        {
            "check": f"{setting}: counts layer holds non-negative integers",
            "passed": bool(
                (counts.data >= 0).all()
                and (counts.data == np.floor(counts.data)).all()
            ),
        },
        {
            "check": f"{setting}: every cell has a cluster, a UMAP position and PC scores",
            "passed": bool(
                pooled.obs["leiden"].notna().all()
                and np.isfinite(pooled.obsm["X_umap"]).all()
                and pooled.obsm["X_pca"].shape == (pooled.n_obs, N_PCS)
            ),
        },
        {
            "check": f"{setting}: marker ranking covers every cluster",
            "passed": set(pooled.uns["rank_genes_groups"]["names"].dtype.names)
            == set(pooled.obs["leiden"].astype(str).unique()),
        },
    ]
    if setting == "paper-qc":
        rows.append(
            {
                "check": "paper-qc: every kept cell passes every paper filter on its stored QC measures",
                "passed": bool(paper_qc_passes(pooled.obs).all(axis=None)),
            }
        )
    return rows


@app.function
def setting_agreement(paper, default) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare the two settings' clusters on the barcodes both kept.

    `paper` and `default` are the pools' Leiden labels indexed by cell. Returns
    one row of cell overlap, cluster counts and the adjusted Rand index (1 for
    identical groupings, near 0 for unrelated ones, blind to cluster numbers),
    and the cluster-by-cluster contingency table of the shared cells.
    """
    from sklearn.metrics import adjusted_rand_score

    shared = paper.index.intersection(default.index)
    agreement = pd.DataFrame(
        [
            {
                "shared_cells": len(shared),
                "paper_qc_only": len(paper.index.difference(default.index)),
                "sdk_default_only": len(default.index.difference(paper.index)),
                "paper_qc_clusters": paper.nunique(),
                "sdk_default_clusters": default.nunique(),
                "adjusted_rand_index": adjusted_rand_score(
                    paper.loc[shared], default.loc[shared]
                ),
            }
        ]
    )
    contingency = (
        pd.crosstab(
            paper.loc[shared].rename("paper_qc_cluster"),
            default.loc[shared].rename("sdk_default_cluster"),
        )
        .stack()
        .rename("cells")
        .reset_index()
    )
    return agreement, contingency


@app.function
@callus_pooled_env.task(cache="auto")
async def check_callus_results(results: list[AnnData]) -> list[AnnData]:
    """Check both clustered pools in the cluster and log what they hold.

    Loads the `paper-qc` and `sdk-default` pools and raises if any of
    `result_checks` fails. Logs one `summary` line per setting (cells,
    clusters, the per-library QC rows, tdTomato+ and endothelial-triple counts per
    library, cells per cluster) and one `markers` line per cluster (its top
    ranked genes), then the agreement between the settings, so the run's log
    carries the measured results. Returns the assets unchanged. Cached:
    fixed by the result assets. Runs on `callus_pooled_env` (both pools in
    memory at once; see the PR for the measured peak).
    """
    pools = {}
    for setting, asset in zip(SETTINGS, results, strict=True):
        pooled = sc.read_h5ad(await asset.fetch())
        summary = summarize_pool(pooled, setting)
        checks = pd.DataFrame(result_checks(pooled, summary["manifest"], setting))
        if not checks.passed.all():
            raise ValueError(f"Result checks failed:\n{checks[~checks.passed]}")
        sizes = pooled.obs["leiden"].astype(str).value_counts().sort_index()
        logger.info(
            f"summary {setting}: "
            + json.dumps(
                {
                    "cells": int(pooled.n_obs),
                    "genes": int(pooled.n_vars),
                    "clusters": summary["clusters"],
                    "qc": summary["manifest"]["qc"],
                    "per_library": summary["per_library"]
                    .drop(columns="setting")
                    .to_dict("records"),
                    "cluster_sizes": sizes.to_dict(),
                }
            )
        )
        for cluster_id, frame in summary["markers"].groupby("group", observed=True):
            logger.info(
                f"markers {setting} cluster {cluster_id}: {','.join(frame.names)}"
            )
        pools[setting] = pooled.obs["leiden"].astype(str)
        del pooled
    agreement, _ = setting_agreement(pools["paper-qc"], pools["sdk-default"])
    logger.info(f"agreement: {json.dumps(agreement.iloc[0].to_dict(), default=int)}")
    logger.info(f"checks passed; peak memory {peak_memory_mib()} MiB")
    return results


@app.function
@callus_run_env.task(cache="disable")
async def analyze_callus(accessions: list[str]) -> list[AnnData]:
    """The whole analysis as one run: libraries, two QC settings, clusters.

    The parent workflow the notebook submits. Each selected library resolves
    from the store or from GEO (`prepare_callus_library`, at most
    `MAX_PARALLEL` at once, as is each QC call). Then each QC setting runs on its own, the two in
    parallel: `paper-qc` filters every library with the paper's thresholds
    (`paper_qc_callus_library`), `sdk-default` with the SDK's `qc_filter`
    defaults; the survivors are pooled (`pool_callus_libraries`) and mapped
    (`map_callus_pool`). `check_callus_results` then checks both pools and
    logs their measured results. Returns the two clustered, marker-ranked
    pools in that order (`paper-qc`, `sdk-default`); the intermediate assets stay in
    the store and are listed in each pool's manifest. Cache is disabled: the
    libraries resolve from the store by name, so its inputs don't capture what
    it will do; its cacheable children skip work whose inputs haven't changed.
    Runs on `callus_run_env` (1 CPU, 1 GiB), small so the children's pods
    fit beside it.
    """
    if not accessions or any(a not in LIBRARIES for a in accessions):
        raise ValueError("Select at least one 14 dpf library of GSE341264.")
    gate = asyncio.Semaphore(MAX_PARALLEL)

    async def resolve(accession: str) -> AnnData:
        async with gate:
            return await prepare_callus_library(accession=accession)

    raw = list(await asyncio.gather(*(resolve(a) for a in sorted(set(accessions)))))

    async def qc_library(setting: str, asset: AnnData) -> AnnData:
        async with gate:
            if setting == "paper-qc":
                return await paper_qc_callus_library(raw=asset)
            return await sdk_qc_filter(adata=asset, **SDK_DEFAULT_QC)

    async def run_setting(setting: str) -> AnnData:
        qc = await asyncio.gather(*(qc_library(setting, a) for a in raw))
        pooled = await pool_callus_libraries(qc_assets=list(qc), setting=setting)
        return await map_callus_pool(pooled=pooled)

    mapped = await asyncio.gather(*(run_setting(s) for s in SETTINGS))
    checked = await check_callus_results(results=list(mapped))
    logger.info(f"run: peak memory {peak_memory_mib()} MiB")
    return checked


@app.function
def summarize_pool(pooled, setting: str) -> dict:
    """Tables for one clustered pool: QC, clusters, composition, panels, markers.

    `pooled` is a clustered, marker-ranked pool. Returns the per-library QC
    rows from its manifest, cells per cluster and library, the paper's
    tdTomato+ definition per library, the endothelial triple count per
    library, marker-panel detection per cluster (fraction of cells with at
    least one UMI and mean log expression), and the top ranked markers.
    """
    manifest = json.loads(pooled.uns["callus_manifest_json"])
    obs = pooled.obs
    labels = obs["leiden"].astype(str)
    composition = (
        pd.crosstab(labels, obs["library"]).rename_axis("cluster").reset_index()
    )
    composition.insert(0, "setting", setting)
    per_library = (
        obs.assign(tdtomato_positive=obs.tdtomato_umi >= 1)
        .groupby(["library", "group"], observed=True)
        .agg(
            cells=("tdtomato_umi", "size"),
            tdtomato_positive=("tdtomato_positive", "sum"),
            endothelial_triple=("endothelial_triple", "sum"),
        )
        .reset_index()
    )
    per_library.insert(0, "setting", setting)
    counts = pooled.layers["counts"]
    rows = []
    for panel, genes in PANELS.items():
        for gene in genes:
            if gene not in pooled.var_names:
                rows.append(
                    {"setting": setting, "panel": panel, "gene": gene, "present": False}
                )
                continue
            j = pooled.var_names.get_loc(gene)
            detected = np.asarray(counts[:, j].todense()).ravel() > 0
            logged = np.asarray(pooled.X[:, j].todense()).ravel()
            grouped = pd.DataFrame(
                {"cluster": labels.to_numpy(), "detected": detected, "logged": logged}
            ).groupby("cluster")
            for cluster_id, frame in grouped:
                rows.append(
                    {
                        "setting": setting,
                        "panel": panel,
                        "gene": gene,
                        "cluster": cluster_id,
                        "present": True,
                        "cells": len(frame),
                        "fraction_detected": float(frame.detected.mean()),
                        "mean_log_expression": float(frame.logged.mean()),
                    }
                )
    markers = sc.get.rank_genes_groups_df(pooled, group=None)
    markers = markers[(markers.pvals_adj < 0.05) & (markers.logfoldchanges > 0)]
    markers = markers.groupby("group", observed=True, sort=False).head(5).copy()
    markers["gene_id"] = markers.names.map(pooled.var.gene_id)
    markers.insert(0, "setting", setting)
    return {
        "manifest": manifest,
        "composition": composition,
        "per_library": per_library,
        "panels": pd.DataFrame(rows),
        "markers": markers,
        "clusters": int(labels.nunique()),
    }


@app.cell
def _():
    mo.md(f"""
    # Embryonic Cx3cr1 lineage and the 14 dpf fracture callus

    A reanalysis of *Contribution of embryonically labeled Cx3cr1-lineage cells to
    adult fracture callus maturation* (Marius et al., Duke University,
    [bioRxiv v1, 30 November 2026](https://doi.org/10.64898/2026.11.27.769699), CC BY 4.0),
    from the public counts of [GEO GSE341264](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE341264).

    Mice labeled with tdTomato at E9.5 in the Cx3cr1 lineage had a tibial
    fracture; calluses were collected 14 days later for single-cell RNA-seq,
    from three saline controls and two with diphtheria toxin (DT) depletion
    (GEO notes that depletion efficiency varied). The paper reports 60,274 cells
    after QC (p. 5) and 17 clusters at resolution 0.2.

    **Scope.** The five 14 dpf libraries (GSM9903038-42), every cell. The six 7 dpf
    libraries of the series are not read. The libraries are looked up in the
    asset store first and only missing ones downloaded: {INPUT_BYTES:,} bytes
    (~{INPUT_BYTES / 1e6:.0f} MB) in 15 pinned files. No reference download is
    needed.

    **Run.** One parent run (`analyze_callus`): each library resolves, then two
    QC settings run in parallel on the pooled libraries: **paper-qc** (the
    paper's cell filters) and **sdk-default** (the SDK's `qc_filter`
    defaults, a looser filter with Scrublet), each followed by the SDK's
    normalization, variable genes, 14 PCs, UMAP, Leiden at 0.2 and markers.
    The two are compared cell by cell on the shared barcodes.

    **Interpretation.** The pools are unintegrated and unannotated. Clusters
    are exploratory, the two QC settings are a sensitivity check, and nothing
    here tests an effect of depletion: with two depleted mice, a
    comparison would need mouse-level inference, which is outside this notebook.
    The notebook code is MIT licensed; the paper and the data keep their own terms.
    """)


@app.cell
def _():
    # Where runs go: "On the cluster" submits the analysis as a Flyte run.
    where = run_location()
    cli_libraries = mo.cli_args().get("libraries")
    sample_picker = mo.ui.multiselect(
        options=list(LIBRARIES),
        value=cli_libraries.split(",") if cli_libraries else list(LIBRARIES),
        label="14 dpf libraries",
    )
    run_button = mo.ui.run_button(label="Download and analyze both QC settings")
    # Explicit opt-in for a reproducible headless run: marimo export html ... -- --run
    headless_run = mo.cli_args().get("run") in ("", True)
    mo.vstack(
        [
            mo.ui.table(
                [
                    {
                        "accession": key,
                        "library": value["name"],
                        "group": value["group"],
                        "replicate": value["replicate"],
                        "paper post-QC cells": value["paper_cells"],
                    }
                    for key, value in LIBRARIES.items()
                ],
                selection=None,
            ),
            sample_picker,
            where,
            run_button,
            mo.md(
                "All five libraries are the default, and the only selection the paper's totals compare with."
            ),
        ]
    )
    return headless_run, run_button, sample_picker, where


@app.cell
async def _(headless_run, run_button, sample_picker, where):
    """Submit the analysis and wait for its two result assets.

    `analyze_callus` is the one Flyte task this notebook submits; it calls the
    library, QC, pooling and mapping tasks itself. `dispatch()` keys the run on
    the task, this notebook's code and the library list, so re-running this
    cell on the cluster attaches to the run in flight or finished, and
    recovers a failed one, instead of submitting another.
    """
    mo.stop(
        not (run_button.value or headless_run),
        mo.md("Press **Download and analyze** to start the analysis."),
    )
    mo.stop(not sample_picker.value, mo.md("Select at least one library."))
    with mo.status.spinner(title="Resolving libraries, filtering and clustering"):
        result_assets = await dispatch(
            where, analyze_callus, accessions=sorted(sample_picker.value)
        )
    return (result_assets,)


@app.cell
async def _(result_assets):
    pools = {}
    summaries = {}
    for _setting, _asset in zip(SETTINGS, result_assets, strict=True):
        _pooled = sc.read_h5ad(await _asset.fetch())
        pools[_setting] = _pooled
        summaries[_setting] = summarize_pool(_pooled, _setting)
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
            "scikit-learn",
            "marimo",
        ]
    }
    qc_table = pd.concat(
        [
            pd.DataFrame(summaries[s]["manifest"]["qc"]).assign(setting=s)
            for s in SETTINGS
        ],
        ignore_index=True,
    )
    results_table = pd.DataFrame(
        [
            {
                "setting": s,
                "description": SETTINGS[s],
                "cells": pools[s].n_obs,
                "genes": pools[s].n_vars,
                "clusters": summaries[s]["clusters"],
                "cid": a.cid,
                "source_cid": a.source_cid,
            }
            for s, a in zip(SETTINGS, result_assets, strict=True)
        ]
    )
    mo.vstack(
        [
            mo.md(
                "## Results\n\nCells kept per library by each setting, and the pools "
                "that were clustered. The paper-qc rows also give how many cells "
                "each of the paper's filters rejects alone (they overlap)."
            ),
            mo.ui.table(qc_table, selection=None),
            mo.ui.table(results_table, selection=None),
        ]
    )
    return pools, qc_table, results_table, runtime_versions, summaries


@app.cell
def _(pools, summaries):
    umap_figures = []
    for _setting, _pooled in pools.items():
        _figure, _axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=80)
        sc.pl.umap(
            _pooled,
            color="leiden",
            ax=_axes[0],
            show=False,
            frameon=False,
            legend_loc="on data",
            legend_fontsize=7,
            title=f"{_setting}: Leiden {RESOLUTION}",
        )
        sc.pl.umap(
            _pooled,
            color="library",
            ax=_axes[1],
            show=False,
            frameon=False,
            title=f"{_setting}: library",
        )
        _figure.tight_layout()
        umap_figures.append(_figure)
        plt.close(_figure)
    mo.vstack(
        [
            mo.md(
                "## Cell maps\n\nLeft: Leiden clusters; right: the library of each "
                "cell. The maps are unintegrated, so a cluster made of one library "
                "points to a library effect, not a population. Cluster numbers and "
                "axes are independent between the two settings."
            ),
            *umap_figures,
            mo.md("### Cells per cluster and library"),
            mo.ui.table(
                pd.concat([s["composition"] for s in summaries.values()]),
                selection=None,
            ),
        ]
    )
    return (umap_figures,)


@app.cell
def _(summaries):
    panels_table = pd.concat(
        [s["panels"] for s in summaries.values()], ignore_index=True
    )
    markers_table = pd.concat(
        [s["markers"] for s in summaries.values()], ignore_index=True
    )
    mo.vstack(
        [
            mo.md(
                "## Marker evidence\n\nThe first three panels use genes the paper names "
                "for its smallest populations (p. 6); the rest are broad lineage "
                "genes added here. Read the detection fraction and mean log "
                "expression per cluster together with the top ranked markers "
                "(adjusted p < 0.05, positive fold change, five per cluster). They "
                "support a manual annotation; none assigns one, and a single "
                "gene such as Ctsk or Col1a1 is not a specific identity. "
                "Marker p-values are cell-level and exploratory."
            ),
            mo.ui.table(panels_table, selection=None),
            mo.ui.table(markers_table, selection=None),
        ]
    )
    return markers_table, panels_table


@app.cell
def _(pools):
    agreement_table, contingency_table = setting_agreement(
        pools["paper-qc"].obs["leiden"].astype(str),
        pools["sdk-default"].obs["leiden"].astype(str),
    )
    mo.vstack(
        [
            mo.md(
                "## Sensitivity to QC\n\nThe same barcodes, clustered after each "
                "setting. The adjusted Rand index is 1 for identical groupings and "
                "near 0 for unrelated ones, and ignores cluster numbering. The two "
                "settings differ in several ways at once (gene and UMI floors, "
                "mitochondrial limit, hemoglobin, complexity, doublet method), so "
                "this is their combined effect."
            ),
            mo.ui.table(agreement_table, selection=None),
            mo.ui.table(contingency_table, selection=None),
        ]
    )
    return agreement_table, contingency_table


@app.cell
def _(pools, summaries):
    """Run the same checks the workflow ran, on the stored results."""
    checks_table = pd.DataFrame(
        [
            row
            for setting, pooled in pools.items()
            for row in result_checks(pooled, summaries[setting]["manifest"], setting)
        ]
    )
    assert checks_table.passed.all(), checks_table[~checks_table.passed]
    mo.vstack(
        [
            mo.md(
                "### Checks\n\nThe run already checked these results; they run "
                "again each time the notebook renders, and a failure stops it."
            ),
            mo.ui.table(checks_table, selection=None),
        ]
    )
    return (checks_table,)


@app.cell
def _(summaries):
    """Set the notebook's measurements beside the values the paper reports."""
    _paper_run = summaries["paper-qc"]
    _library_rows = _paper_run["per_library"].set_index("library")
    _qc = pd.DataFrame(_paper_run["manifest"]["qc"]).set_index("library")
    _selected = list(_qc.index)
    _all_five = len(_selected) == len(LIBRARIES)
    _control = _library_rows[_library_rows.group == "control"]
    _rows = []
    for _accession in _selected:
        _rows.append(
            {
                "quantity": f"Post-QC cells, {LIBRARIES[_accession]['name']}",
                "paper": LIBRARIES[_accession]["paper_cells"],
                "source": "Table S9 (p. 45); Fig. S4f (p. 32)",
                "this run (paper-qc)": int(_qc.loc[_accession, "qc_cells"]),
                "without complexity filter": int(
                    _qc.loc[_accession, "kept_without_complexity"]
                ),
            }
        )
    _rows.append(
        {
            "quantity": "Post-QC cells, selected libraries",
            "paper": sum(LIBRARIES[a]["paper_cells"] for a in _selected),
            "source": "p. 5 (60,274 for all five)",
            "this run (paper-qc)": int(_qc.qc_cells.sum()),
            "without complexity filter": int(_qc.kept_without_complexity.sum()),
        }
    )
    if len(_control) == 3:
        _rows += [
            {
                "quantity": "tdTomato+ cells, three controls (at least 1 UMI)",
                "paper": PAPER["tdtomato_pos"],
                "source": "p. 6; Fig. 3 legend (p. 27)",
                "this run (paper-qc)": int(_control.tdtomato_positive.sum()),
                "without complexity filter": None,
            },
            {
                "quantity": "tdTomato+ share of control cells",
                "paper": round(PAPER["tdtomato_pos"] / PAPER["control_cells"], 4),
                "source": "p. 6 (about 11%)",
                "this run (paper-qc)": round(
                    _control.tdtomato_positive.sum() / _control.cells.sum(), 4
                ),
                "without complexity filter": None,
            },
        ]
    _rows.append(
        {
            "quantity": "Clusters at resolution 0.2",
            "paper": PAPER["clusters"],
            "source": "p. 5 (integrated, three controls)",
            "this run (paper-qc)": _paper_run["clusters"],
            "without complexity filter": None,
        }
    )
    _rows.append(
        {
            "quantity": "Clusters at resolution 0.2 (sdk-default)",
            "paper": PAPER["clusters"],
            "source": "p. 5",
            "this run (paper-qc)": summaries["sdk-default"]["clusters"],
            "without complexity filter": None,
        }
    )
    for _accession in _selected:
        _rows.append(
            {
                "quantity": f"Cdh5+Pecam1+Kdr+ cells, {LIBRARIES[_accession]['name']}",
                "paper": PAPER["endothelial"][_accession],
                "source": "Table S9 (p. 45), inside the OCP cluster",
                "this run (paper-qc)": int(
                    _library_rows.loc[_accession, "endothelial_triple"]
                ),
                "without complexity filter": None,
            }
        )
    comparison_table = pd.DataFrame(_rows)
    _checked_totals = (
        "The totals are for all five libraries."
        if _all_five
        else "A subset is selected, so only the per-library counts are like for like."
    )
    mo.vstack(
        [
            mo.md(
                f"""
                ## Comparison with the paper

                The paper's values are read from the preprint (v1; page numbers
                are the preprint's). {_checked_totals}

                **Cells.** The paper keeps 60,274 cells (p. 5, Table S9) after
                the filters it lists on p. 23, which paper-qc applies as
                written. Its per-library counts are therefore the closest
                check there is: the table sets this run's count beside the
                paper's, with and without the complexity rule, whose printed
                formula cannot pass any cell. A match shows the filters agree,
                not that the same cells were kept.

                **Lineage label.** The paper calls a cell tdTomato+ with at least
                one UMI of the reporter (p. 5), then checks it with SoupX (Table
                S3, p. 39), which is not repeated here. The share is compared
                for the three controls only, as in the paper (p. 6).

                **Clusters.** The paper's 17 clusters (p. 5) come from the five
                libraries integrated with Seurat anchors and annotated; this
                run clusters unintegrated pools in Scanpy, so the count is
                reported, not matched. The paper's 18 annotated populations
                (Table S9) are not reproduced, nor its per-population shares,
                tdTomato+ re-clustering (p. 6), Propeller, DESeq2 or CellChat
                results.

                **Endothelial cells.** The paper defines them as cells with
                Cdh5, Pecam1 and Kdr all above 0 inside its osteochondral
                progenitor cluster (p. 24). Here the rule is applied to every
                kept cell of a library, so these counts are expected to be
                larger than the paper's and are not the same quantity.

                **Depletion.** The paper's methods describe 3 control and 3
                depleted mice (p. 23, Table S11, p. 47) and its results use 2
                depleted (p. 5); GEO holds 2. No depletion effect is tested.
                """
            ),
            mo.ui.table(comparison_table, selection=None),
        ]
    )
    return (comparison_table,)


@app.cell
def _(
    agreement_table,
    checks_table,
    comparison_table,
    contingency_table,
    markers_table,
    panels_table,
    pools,
    qc_table,
    result_assets,
    results_table,
    runtime_versions,
    summaries,
    umap_figures,
):
    export_manifest = {
        "run_kind": "analysis",
        "settings": SETTINGS,
        "paper_qc": PAPER_QC,
        "sdk_default_qc": SDK_DEFAULT_QC,
        "analysis": {
            "hvg": N_HVG,
            "hvg_batch_key": "library",
            "pcs": N_PCS,
            "neighbors": N_NEIGHBORS,
            "leiden_resolution": RESOLUTION,
            "integration": "none",
            "scanpy_default_random_state": 0,
        },
        "pools": {
            s: {
                "output_cid": a.cid,
                "manifest": summaries[s]["manifest"],
            }
            for s, a in zip(SETTINGS, result_assets, strict=True)
        },
        "runtime_versions": runtime_versions,
        "task_versions": "Notebook tasks run on an image built from this notebook's header; the SDK's scRNA tasks on the SDK's scrna image. runtime_versions lists the notebook kernel's packages.",
    }
    _buffer = io.BytesIO()
    with zipfile.ZipFile(_buffer, "w", compression=zipfile.ZIP_DEFLATED) as _zip:
        for _name, _table in {
            "qc": qc_table,
            "results": results_table,
            "comparison-with-paper": comparison_table,
            "checks": checks_table,
            "marker-panels": panels_table,
            "markers": markers_table,
            "qc-agreement": agreement_table,
            "cluster-contingency": contingency_table,
            "deviations": pd.DataFrame(DEVIATIONS),
        }.items():
            _zip.writestr(f"{_name}.csv", _table.to_csv(index=False))
        for _setting, _pooled in pools.items():
            _zip.writestr(
                f"cell-clusters-{_setting}.csv",
                _pooled.obs[["library", "group", "leiden", "tdtomato_umi"]].to_csv(),
            )
        _zip.writestr("manifest.json", json.dumps(export_manifest, indent=2))
        for _setting, _figure in zip(SETTINGS, umap_figures, strict=True):
            _image = io.BytesIO()
            _figure.savefig(_image, format="png", dpi=120, bbox_inches="tight")
            _zip.writestr(f"umap-{_setting}.png", _image.getvalue())
    export_bytes = _buffer.getvalue()
    _output_directory = mo.cli_args().get("output-dir")
    if _output_directory:
        _destination = Path(str(_output_directory)).expanduser()
        _destination.mkdir(parents=True, exist_ok=True)
        (_destination / "gse341264-14dpf.zip").write_bytes(export_bytes)
    mo.vstack(
        [
            mo.md(
                "## Export\n\nDownload the tables, per-cell clusters, plots and "
                "provenance. The clustered AnnData stays in the asset store under "
                "the CIDs in the results table."
            ),
            mo.md("### Deviations from the paper"),
            mo.ui.table(DEVIATIONS, selection=None),
            mo.download(
                export_bytes,
                filename="gse341264-14dpf.zip",
                label="Download results and provenance",
            ),
        ]
    )
    return export_bytes, export_manifest


@app.cell
def _(result_assets, runtime_versions):
    """Attribution, provenance and the versions this run used."""
    _versions = ", ".join(f"{k} {v}" for k, v in runtime_versions.items())
    _outputs = ", ".join(f"`{a.cid}`" for a in result_assets)
    mo.md(
        f"""
        ## Attribution and provenance

        **Paper.** Marius C, Ishikawa K, Shimada E, Puviindran V, Nadesan P,
        Nguyen T, Alman B. *Contribution of embryonically labeled Cx3cr1-lineage
        cells to adult fracture callus maturation.* bioRxiv, version 1 (posted
        30 November 2026).
        [doi:10.64898/2026.11.27.769699](https://doi.org/10.64898/2026.11.27.769699).
        License: CC BY 4.0.

        **Data.** [GSE341264](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE341264)
        (NCBI GEO, BioProject PRJNA1500037), public from 26 November 2026,
        samples GSM9903038 to GSM9903042 (14 dpf), read under GEO's open-access
        terms; each of the 15 files is pinned by size and SHA256 in this
        notebook and recorded in the stored assets.

        **Authors' code.** The paper reports no original code, so none was
        used; the methods are implemented from its text.

        **This notebook** is an independent reanalysis, not endorsed by the
        authors. Subset: the five 14 dpf libraries, all cells. Deviations are
        listed in the table above. Result assets: {_outputs}.

        **Versions.** {_versions}. Image: `{os.environ.get("STARGAZER_NOTEBOOK_IMAGE", "not a hosted pod")}`.
        """
    )


if __name__ == "__main__":
    app.run()
