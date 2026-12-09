# /// script
# requires-python = ">=3.14"
# dependencies = [
#   "anndata==0.13.4", "flyte", "harmonypy==2.1.0", "igraph==1.0.0", "marimo",
#   "matplotlib==3.11.2", "numpy==2.5.5", "pandas==3.1.1", "scanpy==1.13.0",
#   "scikit-image==0.26.0", "scipy==1.18.1", "stargazer-bio",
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
"""Human SLE B-cell mapping and independent ABC candidate subclustering."""

import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium")

with app.setup:
    # Imports and config. Everything here also loads in each cluster pod, which
    # imports this module to find the tasks it runs.
    import asyncio
    import gzip
    import hashlib
    import importlib.metadata
    import json
    import resource
    import shutil
    import tarfile
    import urllib.request
    from pathlib import Path

    import anndata as ad
    import flyte
    import harmonypy
    import marimo as mo
    import numpy as np
    import pandas as pd
    import scanpy as sc
    from scipy import sparse
    from scipy.io import mmread
    from stargazer import AnnData
    from stargazer.config import STARGAZER_ENV_VARS, STARGAZER_SECRETS
    from stargazer.images import notebook_image
    from stargazer.notebooks.ui import dispatch, run_location
    from stargazer.tasks.scrna import (
        cluster,
        find_markers,
        normalize,
        qc_filter,
        select_features,
    )
    from stargazer.tasks.scrna.env import scrna_env
    from stargazer.utils import temp_dir

    main_name = "SLE ABC subsets"
    main_description = (
        "Six human donors: B-cell map, ABC candidates and CD68/NKG7/AREG evidence."
    )

    # Every notebook-defined task runs on this notebook's image (its header,
    # then the SDK). Resources are per environment, so each resource class is
    # a clone: the orchestrators wait on children and stay small; the work
    # tasks are sized from peaks measured on the default subset (their
    # `[resources]` log line). The SDK tasks they call run on `scrna_env`.
    abc_env = flyte.TaskEnvironment(
        name="sle-abc",
        image=notebook_image(__file__, "stargazer-sle-abc"),
        resources=flyte.Resources(cpu=1, memory="1Gi"),
        env_vars=STARGAZER_ENV_VARS,
        secrets=STARGAZER_SECRETS,
    )
    fetch_env = abc_env.clone_with(
        name="sle-abc-fetch", resources=flyte.Resources(cpu=1, memory="2Gi")
    )
    cohort_env = abc_env.clone_with(
        name="sle-abc-cohort", resources=flyte.Resources(cpu=1, memory="2Gi")
    )
    embed_env = abc_env.clone_with(
        name="sle-abc-embed", resources=flyte.Resources(cpu=2, memory="4Gi")
    )
    select_env = abc_env.clone_with(
        name="sle-abc-select", resources=flyte.Resources(cpu=1, memory="2Gi")
    )
    flow_env = abc_env.clone_with(
        name="sle-abc-flow",
        depends_on=[fetch_env, cohort_env, embed_env, select_env, scrna_env],
    )

    SAMPLES = {
        "GSM4972213": {
            "series": "GSE163121",
            "donor": "HC1",
            "condition": "HC",
            "reference": "GRCh38",
            "bytes": 19830195,
        },
        "GSM4972214": {
            "series": "GSE163121",
            "donor": "HC2",
            "condition": "HC",
            "reference": "GRCh38",
            "bytes": 17100472,
        },
        "GSM4972215": {
            "series": "GSE163121",
            "donor": "SLE1",
            "condition": "SLE",
            "reference": "GRCh38",
            "bytes": 17378525,
        },
        "GSM4972216": {
            "series": "GSE163121",
            "donor": "SLE2",
            "condition": "SLE",
            "reference": "GRCh38",
            "bytes": 25956887,
        },
        "GSM4972217": {
            "series": "GSE163121",
            "donor": "SLE3",
            "condition": "SLE",
            "reference": "GRCh38",
            "bytes": 15706352,
        },
        "GSM7766340": {
            "series": "GSE242615",
            "donor": "SLE4",
            "condition": "SLE",
            "reference": "GRCh37",
            "bytes": 24378545,
        },
    }
    DEFAULT_CELL_CAP = 2000
    SEED = 17
    B_GENES = ["CD19", "MS4A1", "CD79A", "CD79B", "PAX5"]
    ABC_GENES = ["TBX21", "ZEB2", "ITGAX", "FCRL5", "FCRL3"]
    COUNTER_GENES = {
        "T": ["CD3D", "CD3E", "TRAC"],
        "NK": ["GNLY", "KLRD1", "PRF1"],
        "myeloid": ["LYZ", "S100A8", "FCN1"],
    }
    SUBTYPE_GENES = ["CD68", "NKG7", "AREG"]
    TOOL_VERSIONS = (
        "stargazer-bio",
        "scanpy",
        "harmonypy",
        "anndata",
        "numpy",
        "pandas",
        "scipy",
        "igraph",
        "marimo",
        "flyte",
    )
    DEVIATIONS = [
        {
            "step": "Scope",
            "detail": "Six human libraries only, max 2,000 retained cells/donor by default; no murine, array or wet-lab reproduction. Composition after capping is descriptive, not original cohort prevalence.",
        },
        {
            "step": "QC",
            "detail": "Paper bounds (Methods 2.2.2, p. 6): 200 < genes < 5,000, UMIs < 10,000, mt < 12%, haemoglobin < 0.0001. The paper gives no unit for the haemoglobin bound, while mt is a percentage; it is applied here as a percentage (HBA/HBB/HBD/HBE/HBG/HBQ/HBZ counts over total), which is effectively zero haemoglobin counts, and would be 0.01% if the bound is a fraction. The paper's CreateSeuratObject filters (min 3 cells per gene, 200 genes per cell) correspond to the SDK min_cells=3 and min_genes=200. Scrublet replaces DoubletFinder; the paper's DoubletFinder settings (expected rate 10% with homotypic adjustment, PCs 1-45, pN = 0.30, pK = 0.01) are not reproduced, and the paper both describes a find.pK optimisation and fixes pK at 0.01 without saying which was used.",
        },
        {
            "step": "Preprocessing",
            "detail": "SDK normalize_total uses the median library size; the paper names Seurat's NormalizeData without stating its scale factor (Seurat's default is 10,000). The paper's top 4,000 VST variable features (Methods 2.2.2, p. 6) become 4,000 Scanpy dispersion HVGs, chosen batch-aware here. The paper regresses mitochondrial, ribosomal and immunoglobulin transcript percentages in ScaleData and scores cell cycle with CellCycleScoring; neither is done here. The paper states Seurat v3 (Methods 2.2.1, p. 5).",
        },
        {
            "step": "Integration",
            "detail": "Union of gene symbols across GRCh38 and GRCh37 (zero fill after per-donor gene filtering), batch-aware HVGs, then Harmony on donor PCA, not Seurat CCA anchors. Counts and expression remain uncorrected; study and donor confounding can persist.",
        },
        {
            "step": "Clustering",
            "detail": "45 PCs and Leiden resolution 1.2 globally; resolution 0.5 for ABC candidates. The paper uses Louvain at resolution 1.2 on 45 PCs globally (Methods 2.2.2, p. 6), chosen from a 0.2-2.0 sweep, and its Methods do not describe how the ABC cluster was subclustered or at what resolution. No forced three-way partition.",
        },
        {
            "step": "ABC selection",
            "detail": "Exploratory cluster gate using independent TBX21/ZEB2/ITGAX/FCRL5/FCRL3 evidence and B-lineage versus counter-lineage expression; not author-provided labels. CD68/NKG7/AREG are held out of selection.",
        },
        {
            "step": "Inference",
            "detail": "Cluster markers are exploratory cell-level tests, not donor-level differential expression. No hdWGCNA, decoupleR, monocle3, scMetabolism, CellChat or MEBOCOST; counts do not measure metabolic flux or establish SCENITH/redox claims.",
        },
        {
            "step": "Source corrections",
            "detail": "The paper's Methods 2.1 (p. 5) cite GSE163121 and GSE242615, while its Data Availability statement (p. 46) lists GSE156751 and GSE242615 for the human data; this notebook uses GSE163121 and GSE242615. The statement's Zenodo DOI is left as a placeholder, so no deposited objects are used. The paper does not map SLE1-SLE4 or HC1-HC2 to accessions; this notebook's donor-to-library mapping is its own. Figure 1 shows the ABC subsets; Figure 2 shows hdWGCNA modules, not a subset-proportion reference.",
        },
    ]


@app.function
def fetch_input(url: str, destination: Path) -> dict:
    """Write a complete download atomically, recording its checksum and size."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    try:
        with (
            urllib.request.urlopen(url, timeout=180) as response,
            partial.open("wb") as out,
        ):
            shutil.copyfileobj(response, out)
        partial.replace(destination)
    finally:
        partial.unlink(missing_ok=True)
    with destination.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    return {"url": url, "sha256": digest, "bytes": destination.stat().st_size}


@app.function
def unpack_10x(archive: Path, destination: Path) -> None:
    """Read only the expected regular files; never extract archive paths."""
    destination.mkdir(parents=True, exist_ok=True)
    expected = {"genes.tsv", "barcodes.tsv", "matrix.mtx"}
    with tarfile.open(archive, "r:gz") as handle:
        members = [
            m
            for m in handle.getmembers()
            if m.isfile() and Path(m.name).name in expected
        ]
        if len(members) != 3 or {Path(m.name).name for m in members} != expected:
            raise ValueError(
                "Expected exactly one genes/barcodes/matrix triple in the sample archive"
            )
        for member in members:
            with (
                handle.extractfile(member) as source,
                (destination / Path(member.name).name).open("wb") as out,
            ):
                shutil.copyfileobj(source, out)


@app.function
def read_counts(directory: Path, accession: str):
    """Read legacy 10x triplets, collapsing duplicate symbols by summing counts."""

    def _path(name):
        plain = directory / name
        return plain if plain.exists() else directory / (name + ".gz")

    features = pd.read_csv(
        _path("genes.tsv"), sep="\t", header=None, keep_default_na=False
    )
    barcodes = pd.read_csv(
        _path("barcodes.tsv"), sep="\t", header=None, keep_default_na=False
    )[0].astype(str)
    symbols = features[1].where(features[1] != "", features[0]).astype(str)
    codes, unique_symbols = pd.factorize(symbols, sort=False)
    matrix_path = _path("matrix.mtx")
    opener = gzip.open if matrix_path.suffix == ".gz" else open
    with opener(matrix_path, "rb") as handle:
        counts = sparse.csr_matrix(mmread(handle).T, dtype=np.float32)
    if counts.shape != (len(barcodes), len(features)):
        raise ValueError(
            f"Matrix dimensions disagree with features/barcodes for {accession}"
        )
    if np.any(counts.data < 0) or np.any(counts.data != np.floor(counts.data)):
        raise ValueError("Expected nonnegative, unnormalized UMI counts")
    projection = sparse.csr_matrix(
        (np.ones(len(codes)), (np.arange(len(codes)), codes)),
        shape=(len(codes), len(unique_symbols)),
    )
    counts = (counts @ projection).astype(np.float32).tocsr()
    ids = (
        pd.DataFrame({"symbol": symbols, "gene_id": features[0].astype(str)})
        .groupby("symbol", sort=False)["gene_id"]
        .agg(";".join)
    )
    result = ad.AnnData(counts)
    result.var_names = unique_symbols
    result.var[f"gene_ids_{accession}"] = ids.reindex(unique_symbols).values
    result.obs_names = accession + ":" + barcodes.values
    for key, value in SAMPLES[accession].items():
        if key != "bytes":
            result.obs[key] = value
    result.obs["library"] = accession
    return result


@app.function
def paper_qc_mask(counts):
    """Apply the paper's strict numeric inequalities on original feature counts."""
    genes = np.asarray((counts.X > 0).sum(axis=1)).ravel()
    totals = np.asarray(counts.X.sum(axis=1)).ravel()
    denom = np.maximum(totals, 1)
    mt = (
        np.asarray(
            counts.X[:, counts.var_names.str.startswith("MT-")].sum(axis=1)
        ).ravel()
        / denom
        * 100
    )
    hb = (
        np.asarray(
            counts.X[:, counts.var_names.str.match(r"^HB[ABDEGQZ]")].sum(axis=1)
        ).ravel()
        / denom
        * 100
    )
    return (genes > 200) & (genes < 5000) & (totals < 10000) & (mt < 12) & (hb < 0.0001)


@app.function
def capped_indices(names, cap: int, seed: int):
    """Choose cells reproducibly independent of their input row order."""
    if cap < 1:
        raise ValueError("Cell cap must be positive")
    ranked = sorted(
        range(len(names)),
        key=lambda i: hashlib.sha256(f"{seed}:{names[i]}".encode()).digest(),
    )
    return np.asarray(sorted(ranked[:cap]), dtype=int)


@app.function
def log_peak(task: str) -> None:
    """Log the process's peak memory, the figure the task's `resources=` are sized from."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"[resources] {task} peak_rss_mib={peak:.0f}")


@app.function
@fetch_env.task(cache="disable")
async def resolve_library(accession: str) -> AnnData:
    """Return one donor's raw 10x counts as a `raw` AnnData asset, fetching only if absent.

    Input resolution. The asset store is searched first by the accession this
    notebook stamps on what it fetches (`source_accession`); a hit is returned
    untouched and nothing is downloaded. Otherwise the library's processed
    10x matrix is downloaded from its public GEO sample page (about 15-25 MB;
    no FASTQs, no reference), read with duplicate gene symbols summed, tagged
    with the paper's numeric QC pass flag and its provenance (URLs, sha256,
    bytes), and stored as a new asset. Cache is disabled because the result
    depends on what the store holds, not on `accession` alone. Memory scales
    with the matrix and its sparse transpose, hence `fetch_env`.
    """
    existing = await AnnData.find(
        required=False, source_accession=accession, stage="raw"
    )
    if existing is not None:
        print(f"[lookup] {accession} already in the store ({existing.cid}); no fetch")
        log_peak("resolve_library")
        return existing
    print(f"[lookup] {accession} not in the store; fetching from GEO")
    meta = SAMPLES[accession]
    directory = temp_dir()
    base = f"https://ftp.ncbi.nlm.nih.gov/geo/samples/{accession[:-3]}nnn/{accession}/suppl/"
    if meta["series"] == "GSE163121":
        name = f"{accession}_filtered_gene_bc_matrices-{meta['donor']}.tar.gz"
        source_files = [fetch_input(base + name, directory / name)]
        unpack_10x(directory / name, directory)
    else:
        source_files = []
        for name in ("genes.tsv.gz", "barcodes.tsv.gz", "matrix.mtx.gz"):
            source_files.append(
                fetch_input(base + accession + "_" + name, directory / name)
            )
    counts = read_counts(directory, accession)
    if not counts.var_names.str.startswith("MT-").any():
        raise ValueError(
            f"No human MT- symbols in {accession}; check feature annotation"
        )
    counts.obs["paper_numeric_qc_pass"] = paper_qc_mask(counts)
    counts.uns["input_provenance_json"] = json.dumps(
        {"accession": accession, **meta, "files": source_files}
    )
    path = directory / f"{accession}.h5ad"
    counts.write_h5ad(path)
    asset = await AnnData.store(
        path,
        sample_id=accession,
        organism="human",
        stage="raw",
        n_obs=counts.n_obs,
        n_vars=counts.n_vars,
        keyvalues={"source_accession": accession, "source": "NCBI GEO supplementary"},
    )
    log_peak("resolve_library")
    return asset


@app.function
@cohort_env.task(cache="auto")
async def assemble_bcell_cohort(
    raw_assets: list[AnnData], cell_cap: int = DEFAULT_CELL_CAP
) -> AnnData:
    """Apply the paper's per-donor QC, cap each donor reproducibly, and merge the six.

    Inputs are the six raw library assets and `cell_cap`, so the output is
    fixed by them and the task is cached. Per donor: the SDK `qc_filter`
    (min_genes=200, min_cells=3, max_pct_mt=12), then the paper's strict
    numeric bounds stored at fetch time; the survivors are cut to `cell_cap`
    cells by a seeded hash of the barcode, independent of row order. Merging
    is an outer join on gene symbols with zero fill (GRCh38 and GRCh37 symbol
    sets differ). Output is a `qc_filtered` AnnData whose `uns` carries the
    per-donor audit table, input provenance and parameters. Memory: all six
    capped donors are held at once, hence `cohort_env`.
    """
    donors, audit, provenance = [], [], []
    for raw in raw_assets:
        filtered = await qc_filter(
            adata=raw, min_genes=200, min_cells=3, max_pct_mt=12.0
        )
        donor = sc.read_h5ad(await filtered.fetch())
        retained = donor[donor.obs["paper_numeric_qc_pass"].astype(bool)].copy()
        if retained.n_obs < 50:
            raise ValueError(
                f"Only {retained.n_obs} cells pass QC in {raw.sample_id}; inspect rather than silently dropping this donor"
            )
        chosen = retained[capped_indices(retained.obs_names, cell_cap, SEED)].copy()
        audit.append(
            {
                "sample": raw.sample_id,
                "donor": SAMPLES[raw.sample_id]["donor"],
                "condition": SAMPLES[raw.sample_id]["condition"],
                "input_cells": raw.n_obs,
                "after_sdk_qc": donor.n_obs,
                "after_paper_numeric_qc": retained.n_obs,
                "selected_cells": chosen.n_obs,
                "raw_cid": raw.cid,
                "qc_cid": filtered.cid,
            }
        )
        provenance.append(json.loads(donor.uns["input_provenance_json"]))
        donors.append(chosen)
    merged = ad.concat(donors, join="outer", merge="first", fill_value=0)
    merged.uns["audit_json"] = json.dumps(audit)
    merged.uns["input_provenance_json"] = json.dumps(provenance)
    merged.uns["parameters_json"] = json.dumps(
        {"cell_cap_per_donor": cell_cap, "seed": SEED}
    )
    path = temp_dir() / "sle-bcells-cohort.h5ad"
    merged.write_h5ad(path)
    asset = await AnnData.store(
        path,
        sample_id="sle-abc-human-cohort",
        organism="human",
        stage="qc_filtered",
        n_obs=merged.n_obs,
        n_vars=merged.n_vars,
    )
    log_peak("assemble_bcell_cohort")
    return asset


@app.function
@embed_env.task(cache="auto")
async def embed_bcells(featured: AnnData) -> AnnData:
    """Embed cells: PCA, Harmony correction by donor, neighbours and UMAP.

    Input is a `select_features` asset (log-normalized, batch-aware HVGs
    marked); output is a `reduced` AnnData with `X_pca`, `X_pca_harmony`,
    the neighbour graph and `X_umap`, all seeded. Harmony replaces the
    paper's Seurat integration (see Deviations); only the embedding is
    corrected, expression stays uncorrected so marker tests read real
    values. Up to 45 PCs. PCA and UMAP on the full cohort dominate memory,
    hence `embed_env`.
    """
    counts = sc.read_h5ad(await featured.fetch())
    n_pcs = min(45, counts.n_obs - 1, int(counts.var["highly_variable"].sum()) - 1)
    if n_pcs < 2:
        raise ValueError("Too few cells or variable genes for PCA")
    sc.pp.pca(counts, n_comps=n_pcs, random_state=SEED)
    if counts.obs["donor"].nunique() > 1:
        harmony = harmonypy.run_harmony(
            counts.obsm["X_pca"], counts.obs, "donor", random_state=SEED, verbose=False
        )
        corrected = np.asarray(harmony.Z_corr)
        # Harmony releases differ in whether cells or PCs form the first axis.
        counts.obsm["X_pca_harmony"] = (
            corrected if corrected.shape == (counts.n_obs, n_pcs) else corrected.T
        )
        representation = "X_pca_harmony"
    else:
        representation = "X_pca"
    sc.pp.neighbors(
        counts,
        n_neighbors=min(15, counts.n_obs - 1),
        n_pcs=n_pcs,
        use_rep=representation,
        random_state=SEED,
    )
    sc.tl.umap(counts, random_state=SEED)
    counts.uns["embedding_parameters_json"] = json.dumps(
        {"pcs": n_pcs, "representation": representation, "seed": SEED}
    )
    path = temp_dir() / "sle-bcells-embedded.h5ad"
    counts.write_h5ad(path)
    asset = await AnnData.store(
        path,
        sample_id=featured.sample_id,
        organism="human",
        source_cid=featured.cid,
        stage="reduced",
        n_obs=counts.n_obs,
        n_vars=counts.n_vars,
    )
    log_peak("embed_bcells")
    return asset


@app.function
@flow_env.task(cache="auto")
async def map_bcells(cohort: AnnData, resolution: float = 1.2) -> AnnData:
    """The shared mapping chain used for both passes, as one workflow.

    `normalize` -> `select_features` (4,000 HVGs, per-donor batch key) ->
    `embed_bcells` -> `cluster` (Leiden at `resolution`) -> `find_markers`.
    Input is a `qc_filtered` AnnData of raw counts; output has Leiden labels
    and ranked markers. Pass 1 runs it on the whole cohort at resolution 1.2
    (the paper's global value); pass 2 on the ABC candidates at 0.5. It only
    orchestrates, so it stays small; the SDK tasks run on `scrna_env`.
    Cached: its output is fixed by its inputs.
    """
    normalized = await normalize(adata=cohort)
    featured = await select_features(
        adata=normalized, n_top_genes=4000, batch_key="donor"
    )
    embedded = await embed_bcells(featured=featured)
    clustered = await cluster(adata=embedded, resolution=resolution)
    return await find_markers(adata=clustered)


@app.function
def abc_cluster_evidence(mapped):
    """Select ABC candidates without using any of the three tested subtype markers."""
    pools = {"B": B_GENES, "ABC": ABC_GENES, **COUNTER_GENES}
    gene_means = np.asarray(mapped.X.mean(axis=0)).ravel()
    gene_sq = np.asarray(mapped.X.multiply(mapped.X).mean(axis=0)).ravel()
    gene_sd = np.sqrt(np.maximum(gene_sq - gene_means**2, 0))
    lookup = {g: i for i, g in enumerate(mapped.var_names)}
    rows = []
    for label in sorted(mapped.obs["leiden"].astype(str).unique()):
        group = mapped[mapped.obs["leiden"].astype(str) == label]
        row = {"cluster": label, "cells": group.n_obs}
        for panel, genes in pools.items():
            present = [g for g in genes if g in lookup]
            if len(present) < 2:
                raise ValueError(
                    f"Fewer than two {panel} markers present; cannot apply ABC candidate gate"
                )
            row[f"{panel}_fraction"] = float((group[:, present].X > 0).mean())
            indices = [lookup[g] for g in present]
            means = np.asarray(group[:, present].X.mean(axis=0)).ravel()
            row[f"{panel}_z_mean"] = float(
                np.mean(
                    (means - gene_means[indices]) / np.maximum(gene_sd[indices], 1e-6)
                )
            )
        abc_present = [g for g in ABC_GENES if g in lookup]
        fractions = np.asarray((group[:, abc_present].X > 0).mean(axis=0)).ravel()
        row["abc_markers_detected_in_10pct"] = int((fractions >= 0.10).sum())
        row["b_lineage_supported"] = row["B_fraction"] >= 0.10 and row[
            "B_fraction"
        ] > max(row[f"{p}_fraction"] for p in COUNTER_GENES)
        row["abc_candidate"] = (
            row["b_lineage_supported"]
            and row["ABC_z_mean"] >= 0.5
            and row["abc_markers_detected_in_10pct"] >= 2
        )
        rows.append(row)
    return pd.DataFrame(rows)


@app.function
def abc_count_subset(source, cluster_ids: list[str]):
    """Create a fresh count matrix so second-pass HVGs and embeddings are independent."""
    available = set(source.obs["leiden"].astype(str))
    if not cluster_ids or not set(cluster_ids).issubset(available):
        raise ValueError(
            "Select existing global clusters with ABC and B-lineage evidence"
        )
    mask = source.obs["leiden"].astype(str).isin(cluster_ids)
    if int(mask.sum()) < 50:
        raise ValueError(
            "Fewer than 50 ABC candidate cells: inspect selection or increase the cell cap"
        )
    subset = ad.AnnData(
        X=source.layers["counts"][mask.to_numpy()].copy(),
        obs=source.obs.loc[mask].copy(),
        var=pd.DataFrame(index=source.var_names.copy()),
    )
    subset.obs["global_leiden"] = subset.obs.pop("leiden").astype(str)
    subset.uns["selected_global_clusters_json"] = json.dumps(cluster_ids)
    return subset


@app.function
@select_env.task(cache="auto")
async def select_abc_cells(mapped: AnnData, cluster_ids: list[str]) -> AnnData:
    """Cut the chosen global clusters out as a fresh count matrix for pass 2.

    Inputs are the pass-1 asset and the researcher's chosen cluster labels.
    The output is a `qc_filtered` AnnData of the selected cells' original
    counts (not the pass-1 normalized values), with donor, condition and
    their `global_leiden` label kept, so the second pass finds its own
    variable genes and embedding. Raises if fewer than 50 cells are selected.
    """
    source = sc.read_h5ad(await mapped.fetch())
    subset = abc_count_subset(source, cluster_ids)
    path = temp_dir() / "sle-abc-candidates.h5ad"
    subset.write_h5ad(path)
    asset = await AnnData.store(
        path,
        sample_id="sle-abc-candidates",
        organism="human",
        source_cid=mapped.cid,
        stage="qc_filtered",
        n_obs=subset.n_obs,
        n_vars=subset.n_vars,
    )
    log_peak("select_abc_cells")
    return asset


@app.function
@flow_env.task(cache="disable")
async def map_cohort(cell_cap: int = DEFAULT_CELL_CAP) -> AnnData:
    """Pass 1 workflow: acquire the six libraries, QC and cap them, map the B cells.

    Order: `resolve_library` for each accession (at most three at once, so the
    parallel pods fit a project's CPU and memory quota) -> `assemble_bcell_cohort`
    -> `map_bcells` at resolution 1.2. Returns the global map. The parent
    resolves its inputs from the store by name, so its cache is disabled; the
    children it calls are cached on their own inputs, so an edit reuses every
    step it didn't change.
    """
    gate = asyncio.Semaphore(3)

    async def _resolve(accession: str) -> AnnData:
        async with gate:
            return await resolve_library(accession=accession)

    libraries = await asyncio.gather(*(_resolve(a) for a in SAMPLES))
    cohort = await assemble_bcell_cohort(raw_assets=list(libraries), cell_cap=cell_cap)
    return await map_bcells(cohort=cohort, resolution=1.2)


@app.function
@flow_env.task(cache="auto")
async def recluster_abc(mapped: AnnData, cluster_ids: list[str]) -> AnnData:
    """Pass 2 workflow: recluster the researcher's chosen ABC candidate clusters.

    `select_abc_cells` then `map_bcells` at resolution 0.5 (the paper gives no
    reproducible value for its ABC subclustering). Its inputs are the pass-1
    asset and literal labels, so it is cached.
    """
    candidates = await select_abc_cells(mapped=mapped, cluster_ids=cluster_ids)
    return await map_bcells(cohort=candidates, resolution=0.5)


@app.function
def marker_expression(mapped, groupby: str, genes: list[str]):
    """Report missing markers explicitly, without assigning forced subtype labels."""
    rows = []
    for label in sorted(mapped.obs[groupby].astype(str).unique()):
        group = mapped[mapped.obs[groupby].astype(str) == label]
        for gene in genes:
            present = gene in mapped.var_names
            x = group[:, [gene]].X if present else None
            rows.append(
                {
                    "cluster": label,
                    "gene": gene,
                    "gene_present": present,
                    "cells": group.n_obs,
                    "mean_log_expression": float(x.mean()) if present else None,
                    "fraction_expressing": float((x > 0).mean()) if present else None,
                }
            )
    return pd.DataFrame(rows)


@app.cell
def _():
    mo.md("""
    # Are three ABC marker patterns recovered in public SLE B cells?

    A bounded reanalysis of [Stylianakis et al., bioRxiv v1 (26 November 2026)](https://doi.org/10.64898/2026.11.23.767014).
    The paper reports CD68-, NKG7- and AREG-associated heterogeneity among
    age-associated B cells (ABCs). This notebook tests that pattern without
    forcing three clusters or using those markers to select the ABC compartment.

    **Default:** six human donors (two HC, four SLE), at most **2,000 QC-passing
    cells per donor**, selected reproducibly. The [GSE163121](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE163121)
    and [GSE242615](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE242615)
    processed inputs total about **120 MB**, below the ~20 GB subset guideline;
    the cell cap bounds computation and does not equalize original donor biology.
    Each library is looked up in your asset store first and fetched from GEO
    only when missing.
    These are B-cell-enriched samples, not an unbiased PBMC atlas.

    Global clustering → inspect independent ABC/B-lineage evidence → recluster
    candidate ABCs from raw counts → inspect CD68/NKG7/AREG and contaminants.
    Harmony replaces Seurat anchors. Marker expression and proportions are
    descriptive: the study/disease imbalance and small donor count limit inference.
    No aging contrast or metabolic flux is measured by this human-only run.

    Paper text/figures: CC-BY-NC-ND 4.0; this independent analysis does not bundle
    or modify the paper's figures. Source data retain their original terms.
    Notebook code follows the repository license.
    """)


@app.cell
def _():
    """Inputs: the six libraries (accession, donor, condition, reference, size) and the run controls.

    `cap` is the per-donor cell cap, the one parameter that sets the subset's
    size; `where` chooses this machine or the cluster, and the button submits.
    """
    cap = mo.ui.number(
        start=250,
        stop=20000,
        step=250,
        value=DEFAULT_CELL_CAP,
        label="Maximum cells per donor",
    )
    where = run_location()
    global_run = mo.ui.run_button(label="Run six-donor B-cell map")
    mo.vstack(
        [
            mo.ui.table(
                [{"accession": k, **v} for k, v in SAMPLES.items()], selection=None
            ),
            cap,
            where,
            global_run,
        ]
    )
    return cap, global_run, where


@app.cell
async def _(cap, global_run, where):
    """Pass 1: submit the whole data-to-map workflow and wait for it.

    `map_cohort` is a Flyte task that calls other tasks: it resolves the six
    libraries from the asset store (fetching only what is missing), applies
    per-donor QC and the cell cap, then runs the mapping chain, and returns
    the global map asset. `dispatch` is the call that submits it: on the
    cluster it labels the run with a key of the task, this file's code and
    `cap`, so re-running this cell attaches to the run in flight or done, and
    recovers a failed one, rather than starting over.
    """
    mo.stop(
        not global_run.value,
        mo.md(
            "Press **Run six-donor B-cell map** to download and analyse the default subset."
        ),
    )
    with mo.status.spinner(title="Acquiring six libraries and mapping B cells"):
        global_asset = await dispatch(where, map_cohort, cell_cap=int(cap.value))
    return (global_asset,)


@app.cell
async def _(global_asset):
    """Review gate: score every global cluster for B-lineage, ABC and counter-lineage evidence.

    `abc_cluster_evidence` uses only the B, ABC and counter-lineage gene
    panels, never CD68/NKG7/AREG. The suggested clusters preselect the picker;
    the researcher confirms or changes them before pass 2.
    """
    global_ad = sc.read_h5ad(await global_asset.fetch())
    evidence = abc_cluster_evidence(global_ad)
    _defaults = evidence.loc[evidence["abc_candidate"], "cluster"].tolist()
    abc_picker = mo.ui.multiselect(
        options=evidence["cluster"].tolist(),
        value=_defaults,
        label="Global clusters to examine as ABC candidates",
    )
    abc_run = mo.ui.run_button(label="Recluster selected ABC candidates")
    mo.vstack(
        [
            mo.md(
                "## Review the candidate compartment\n\nAutomatic suggestions require B-lineage support, "
                "at least two independent ABC markers detected in ≥10% of a cluster, "
                "and mean standardized ABC expression ≥0.5. These are declared exploratory "
                "thresholds, not paper labels. Inspect counter-lineage evidence before "
                "changing the selection. CD68/NKG7/AREG do not enter this gate."
            ),
            mo.ui.table(evidence, selection=None),
            abc_picker,
            abc_run,
        ]
    )
    return abc_picker, abc_run, evidence, global_ad


@app.cell
async def _(abc_picker, abc_run, global_asset, where):
    """Pass 2: recluster the chosen ABC candidates through `recluster_abc`.

    A researcher decision separates the passes: the clusters in the picker
    are the input. They are sorted so the same choice gives the same run key
    and re-running this cell recovers the same run.
    """
    mo.stop(
        not abc_run.value,
        mo.md(
            "Review the suggested clusters and press **Recluster selected ABC candidates**."
        ),
    )
    mo.stop(
        not abc_picker.value,
        mo.md(
            "No ABC candidates selected. Inspect marker evidence rather than forcing a compartment."
        ),
    )
    with mo.status.spinner(
        title="Rebuilding the ABC expression space and marker tests"
    ):
        abc_asset = await dispatch(
            where,
            recluster_abc,
            mapped=global_asset,
            cluster_ids=sorted(abc_picker.value),
        )
    return (abc_asset,)


@app.cell
async def _(abc_asset):
    """Load the pass-2 result from the asset store."""
    abc_ad = sc.read_h5ad(await abc_asset.fetch())
    return (abc_ad,)


@app.cell
def _(global_ad):
    """Pass-1 results: donor QC table, UMAPs by cluster/donor/condition, marker panels and rankings."""
    import matplotlib.pyplot as plt

    global_plots = []
    for _color in ("leiden", "donor", "condition"):
        _fig, _ax = plt.subplots(figsize=(6, 5))
        sc.pl.umap(
            global_ad,
            color=_color,
            ax=_ax,
            show=False,
            title=f"Global B-cell map: {_color}",
        )
        global_plots.append(_fig)
        plt.close(_fig)
    global_panel = marker_expression(
        global_ad,
        "leiden",
        B_GENES + ABC_GENES + [g for genes in COUNTER_GENES.values() for g in genes],
    )
    global_markers = sc.get.rank_genes_groups_df(global_ad, group=None)
    qc_table = pd.DataFrame(json.loads(global_ad.uns["audit_json"]))
    mo.vstack(
        [
            mo.md(
                "## Global map and selection evidence\n\nInspect donor mixing and B/ABC "
                "versus counter-lineage markers before choosing clusters below. Harmony "
                "can remove donor-associated biology as well as technical variation."
            ),
            mo.ui.table(qc_table, selection=None),
            *global_plots,
            mo.ui.table(global_panel, selection=None),
            mo.ui.table(global_markers, selection=None),
        ]
    )
    return global_markers, global_panel, global_plots, plt, qc_table


@app.cell
def _(abc_ad, plt):
    """Pass-2 results: UMAPs, and CD68/NKG7/AREG expression per Leiden group beside the other panels.

    Read the subtype table as per-group detection fractions; it assigns no
    subtype names.
    """
    plots = []
    for _color in (
        "leiden",
        "donor",
        "condition",
        *[g for g in SUBTYPE_GENES if g in abc_ad.var_names],
    ):
        _fig, _ax = plt.subplots(figsize=(6, 5))
        sc.pl.umap(
            abc_ad, color=_color, ax=_ax, show=False, title=f"ABC candidates: {_color}"
        )
        plots.append(_fig)
        plt.close(_fig)
    panel_table = marker_expression(
        abc_ad,
        "leiden",
        list(
            dict.fromkeys(
                SUBTYPE_GENES
                + ABC_GENES
                + B_GENES
                + [g for genes in COUNTER_GENES.values() for g in genes]
            )
        ),
    )
    subtype_evidence = panel_table[panel_table["gene"].isin(SUBTYPE_GENES)].copy()
    markers = sc.get.rank_genes_groups_df(abc_ad, group=None)
    mo.vstack(
        [
            mo.md(
                "## Marker patterns, not forced subtype names\n\nMultiple clusters may share a marker "
                "or show none of the three. NKG7 or CD68 expression requires scrutiny "
                "of B-lineage and counter-lineage evidence; it does not establish a "
                "new B-cell state by itself. UMAP proximity is not a lineage trajectory."
            ),
            *plots,
            mo.ui.table(subtype_evidence, selection=None),
            mo.ui.table(panel_table, selection=None),
            mo.ui.table(markers, selection=None),
        ]
    )
    return markers, panel_table, plots, subtype_evidence


@app.cell
def _(abc_ad, global_ad):
    """Donor composition of each ABC-candidate group, as counts and fractions (descriptive only)."""
    _all_counts = global_ad.obs.groupby("donor", observed=True).size()
    proportions = (
        abc_ad.obs.groupby(["donor", "condition", "leiden"], observed=True)
        .size()
        .rename("cells")
        .reset_index()
    )
    _grid = pd.MultiIndex.from_product(
        [global_ad.obs["donor"].unique(), abc_ad.obs["leiden"].unique()],
        names=["donor", "leiden"],
    )
    proportions = (
        proportions.set_index(["donor", "leiden"])[["cells"]]
        .reindex(_grid, fill_value=0)
        .reset_index()
    )
    proportions["condition"] = proportions["donor"].map(
        global_ad.obs.drop_duplicates("donor")
        .set_index("donor")["condition"]
        .astype(str)
    )
    proportions["all_retained_bcells"] = proportions["donor"].map(_all_counts)
    proportions["donor_abc_candidates"] = proportions.groupby("donor")[
        "cells"
    ].transform("sum")
    proportions["fraction_of_abc_candidates"] = proportions["cells"] / proportions[
        "donor_abc_candidates"
    ].replace(0, np.nan)
    proportions["fraction_of_retained_bcells"] = (
        proportions["cells"] / proportions["all_retained_bcells"]
    )
    cluster_support = (
        proportions.groupby("leiden", observed=True)
        .agg(
            cells=("cells", "sum"),
            donors_with_cells=("cells", lambda values: int((values > 0).sum())),
            largest_donor_cells=("cells", "max"),
        )
        .reset_index()
    )
    cluster_support["largest_donor_fraction"] = (
        cluster_support["largest_donor_cells"] / cluster_support["cells"]
    )
    mo.vstack(
        [
            mo.md(
                f"## Descriptive donor composition\n\nThis run finds **{abc_ad.obs['leiden'].nunique()}** ABC-candidate "
                "Leiden groups. The paper reports three phenotypic patterns in Figure 1C–D; "
                "equal counts do not establish matching identities. Figure 2 is hdWGCNA, "
                "which is outside this run. The paper states subsets 0 and 1 are present "
                "only in SLE and subset 2 in both HC and SLE (Fig. 1B, pp. 10-11 and 14), "
                "and gives no per-subset cell counts or proportions, so the "
                "condition columns below are read against that statement only "
                "qualitatively. "
                "Zeros indicate no selected cells; undefined within-ABC fractions remain blank. "
                "Groups dominated by one donor may reflect donor or technical effects; "
                "they do not establish a shared state across patients. "
                "No condition-level p-values are calculated."
            ),
            mo.ui.table(cluster_support, selection=None),
            mo.ui.table(proportions, selection=None),
        ]
    )
    return cluster_support, proportions


@app.cell
def _(abc_ad, global_ad, panel_table):
    """Set this run's key numbers beside what the paper reports, and say where they agree.

    The paper's values are cited to the PDF page of bioRxiv v1 and to the
    figure or section that states them. The paper's text and legends give no
    per-subset cell counts, proportions or cluster sizes, so none is compared
    numerically; where a figure is read for a qualitative pattern the row
    says so. Counts of groups are compared as counts only: equal numbers do
    not make the groups the same populations.
    """
    _audit = pd.DataFrame(json.loads(global_ad.uns["audit_json"]))
    _lead = {}
    for _gene in SUBTYPE_GENES:
        _rows = panel_table[
            (panel_table["gene"] == _gene) & panel_table["gene_present"]
        ].dropna(subset=["fraction_expressing"])
        if _rows.empty:
            _lead[_gene] = None
            continue
        _top = _rows.sort_values("fraction_expressing", ascending=False).iloc[0]
        _lead[_gene] = (
            str(_top["cluster"]),
            float(_top["fraction_expressing"]),
            float(_rows["fraction_expressing"].median()),
        )
    _n_abc = abc_ad.obs["leiden"].nunique()
    _distinct = len({v[0] for v in _lead.values() if v}) == len(SUBTYPE_GENES)
    _n_hc = sum(m["condition"] == "HC" for m in SAMPLES.values())
    _n_sle = sum(m["condition"] == "SLE" for m in SAMPLES.values())
    comparison = pd.DataFrame(
        [
            {
                "quantity": "Donors",
                "paper": "Two healthy controls (HC1, HC2) and four SLE (SLE1-SLE4) (Methods 2.2.2, p. 5; Fig. 1 legend, p. 29)",
                "this run": f"{_n_hc} HC and {_n_sle} SLE libraries",
                "reading": "Agree. The paper does not say which accession holds which donor; the mapping here is this notebook's own.",
            },
            {
                "quantity": "Datasets",
                "paper": "GSE163121 and GSE242615 (Methods 2.1, p. 5); GSE156751 and GSE242615 (Data Availability, p. 46)",
                "this run": "GSE163121 (five libraries) and GSE242615 (one library)",
                "reading": "The paper's two statements disagree on the first series; GSE163121 is used (see Deviations).",
            },
            {
                "quantity": "Populations in the global map",
                "paper": "Eight annotated populations: B cells, plasma cells, ABCs, early B cells, T cells, NKT cells, CD8 T cells, Mo/Mphi (Results 3.1, p. 10; Fig. 1A, p. 48)",
                "this run": f"{global_ad.obs['leiden'].nunique()} Leiden groups, not annotated into those populations",
                "reading": "Not comparable: the paper's eight are annotated populations built from its resolution-1.2 clusters, and it does not state the cluster count.",
            },
            {
                "quantity": "Global clustering",
                "paper": "Louvain, resolution 1.2, 45 PCs, chosen from a 0.2-2.0 sweep (Methods 2.2.2, p. 6)",
                "this run": f"Leiden, resolution 1.2, 45 PCs: {global_ad.obs['leiden'].nunique()} groups",
                "reading": "Algorithm and integration differ (see Deviations); cluster numbers are not expected to match.",
            },
            {
                "quantity": "Per-donor QC",
                "paper": "200 < genes < 5,000, UMIs < 10,000, mt < 12%, haemoglobin < 0.0001 with no unit stated (Methods 2.2.2, p. 6)",
                "this run": f"{int(_audit['after_paper_numeric_qc'].sum()):,} of {int(_audit['input_cells'].sum()):,} input cells pass; {int(_audit['selected_cells'].sum()):,} kept after the cap",
                "reading": "Bounds applied as written, with the haemoglobin unit assumed to be a percentage. The paper's text reports no retained cell counts (its QC workflow is Supplementary Fig. S1, legend p. 33), so retention is not compared.",
            },
            {
                "quantity": "ABC subsets from reclustering",
                "paper": "Three: CD68+, NKG7+ and AREG+ (Abstract, p. 2; Results 3.1, p. 11; Fig. 1B and 1D, p. 48). Labelled 0 = NKG7+, 1 = CD68+, 2 = AREG+ (Fig. 4 legend, pp. 29-30)",
                "this run": f"{_n_abc} Leiden groups at resolution 0.5",
                "reading": (
                    "Same count, identities unestablished."
                    if _n_abc == 3
                    else "Different count; the notebook does not force three."
                ),
            },
            {
                "quantity": "Subset presence by condition",
                "paper": "Subsets 0 and 1 only in SLE; subset 2 in HC and SLE (Results 3.1, pp. 10-11; 3.4, p. 14; Fig. 1B, p. 48)",
                "this run": "Per-condition cells of each group in the donor composition tables above",
                "reading": "Compare qualitatively with those tables. The paper's p. 11 text calls the subpopulations present only in SLE two (0 and 1) while Fig. 1B shows three, with subset 2 in both conditions.",
            },
            {
                "quantity": "Marker per subset",
                "paper": "NKG7, CD68 and AREG are co-expressed in the ABC cluster and vary across its three subclusters; NKG7 is present in subsets 0 and 2 (Results 3.1, pp. 11-12; Fig. 1C-D, p. 48)",
                "this run": "; ".join(
                    f"{g}: cluster {v[0]} ({v[1]:.0%} of cells, median {v[2]:.0%})"
                    for g, v in _lead.items()
                    if v
                ),
                "reading": (
                    "Each marker is led by a different group, a sharper separation than the paper's description of co-expression with varying levels."
                    if _distinct
                    else "The markers are not led by three distinct groups, consistent with the paper's description of co-expression with varying levels."
                ),
            },
            {
                "quantity": "NKG7 and CD68 outside the ABC cluster",
                "paper": "Read from the Fig. 1C UMAP (p. 48), no values given: NKG7 is highest in the T/NKT cluster and CD68 in the Mo/Mphi cluster",
                "this run": "Counter-lineage panels beside the three markers in the pass-2 results",
                "reading": "Qualitatively the same caution: both markers are strongest in non-B lineages, so contamination has to be excluded before reading them as ABC subset markers.",
            },
            {
                "quantity": "Cells per subset, ABC total, subset proportions",
                "paper": "Not stated in the text or legends. The Fig. 4D axis carries (306), (859) and (273) under clusters 0, 1 and 2, which the legend does not define (p. 51)",
                "this run": f"{len(abc_ad):,} ABC-candidate cells in total",
                "reading": "No numeric comparison made.",
            },
            {
                "quantity": "hdWGCNA modules, metabolic programmes, trajectory, cell-cell communication, mouse and flow-cytometry experiments (Results 3.2 onward)",
                "paper": "Reported",
                "this run": "Not run",
                "reading": "Outside this notebook.",
            },
        ]
    )
    mo.vstack(
        [
            mo.md(
                "## Comparison with the paper\n\nPaper values are cited to the page of bioRxiv v1 "
                "and the section or figure that states them; this run's are computed from the stored results above. "
                "The subset (six donors, capped cells) and the deviations below limit "
                "what any difference means."
            ),
            mo.ui.table(comparison, selection=None),
        ]
    )
    return (comparison,)


@app.cell
def _():
    """Deviations from the paper and limits of this subset, one row per step."""
    mo.vstack(
        [mo.md("## Deviations and limits"), mo.ui.table(DEVIATIONS, selection=None)]
    )


@app.cell
def _(
    abc_ad,
    abc_asset,
    cluster_support,
    evidence,
    global_ad,
    global_asset,
    global_markers,
    global_panel,
    global_plots,
    markers,
    panel_table,
    plots,
    proportions,
):
    """Export: every table, the plots, and a manifest of inputs, assets, parameters and versions."""
    import io
    import zipfile

    _audit = pd.DataFrame(json.loads(global_ad.uns["audit_json"]))
    _manifest = {
        "paper": "10.64898/2026.11.23.767014",
        "version": 1,
        "inputs": json.loads(global_ad.uns["input_provenance_json"]),
        "parameters": json.loads(global_ad.uns["parameters_json"]),
        "global_embedding": json.loads(global_ad.uns["embedding_parameters_json"]),
        "abc_embedding": json.loads(abc_ad.uns["embedding_parameters_json"]),
        "abc_global_clusters": json.loads(abc_ad.uns["selected_global_clusters_json"]),
        "resolutions": {"global": 1.2, "abc": 0.5},
        "hvgs": 4000,
        "abc_gate": {
            "mean_gene_z_min": 0.5,
            "min_markers_in_10pct_cells": 2,
            "min_b_marker_fraction": 0.1,
            "genes": ABC_GENES,
        },
        "assets": [
            {"role": r, "cid": a.cid, "sample_id": a.sample_id}
            for r, a in [("global", global_asset), ("abc", abc_asset)]
        ],
        "raw_and_qc_cids": json.loads(global_ad.uns["audit_json"]),
        "notebook_versions": {p: importlib.metadata.version(p) for p in TOOL_VERSIONS},
        "sdk_task_versions": "SDK tasks run in scrna_env; preserve Flyte image/run identity for exact deployment provenance.",
        "deviations": DEVIATIONS,
    }
    _buffer = io.BytesIO()
    with zipfile.ZipFile(_buffer, "w", compression=zipfile.ZIP_DEFLATED) as _zip:
        for _name, _table in {
            "qc": _audit,
            "abc-selection": evidence,
            "global-markers": global_markers,
            "global-marker-expression": global_panel,
            "abc-markers": markers,
            "marker-expression": panel_table,
            "donor-proportions": proportions,
            "cluster-donor-support": cluster_support,
            "deviations": pd.DataFrame(DEVIATIONS),
            "global-cell-labels": global_ad.obs,
            "abc-cell-labels": abc_ad.obs,
        }.items():
            _zip.writestr(
                _name + ".csv",
                _table.to_csv(
                    index=_name.endswith("cell-labels"), index_label="barcode"
                ),
            )
        _zip.writestr("manifest.json", json.dumps(_manifest, indent=2))
        for _i, _fig in enumerate(global_plots + plots):
            _image = io.BytesIO()
            _fig.savefig(_image, format="png", dpi=120, bbox_inches="tight")
            _zip.writestr(f"plots/{_i + 1:02d}.png", _image.getvalue())
    analysis_archive = _buffer.getvalue()
    mo.vstack(
        [
            mo.md(
                "## QC and downloadable results\n\nThe archive includes plots, cell labels, "
                "markers, donor proportions, input hashes, parameters and deviations. "
                "AnnData outputs remain in the asset graph. Pin the notebook commit and "
                "task images when sharing a run; a version list alone is not an environment lock."
            ),
            mo.ui.table(_audit, selection=None),
            mo.download(
                analysis_archive,
                filename="sle-abc-reanalysis.zip",
                label="Download analysis and provenance",
            ),
        ]
    )
    return (analysis_archive,)


@app.cell
def _(analysis_archive):
    """Attribution: the paper, the data, the tools, and what this reanalysis is and is not."""
    _versions = {p: importlib.metadata.version(p) for p in TOOL_VERSIONS}
    mo.md(f"""
    ## Attribution

    **Paper reanalysed.** Stylianakis E., Bissinger C., Weinmann-Menke J.,
    Hövelmeyer N. *Single cell mapping reveals phenotypic, immunometabolic and
    functional heterogeneity among age-associated B cells in systemic lupus
    erythematosus and aging.* bioRxiv, v1, posted 26 November 2026.
    [doi:10.64898/2026.11.23.767014](https://doi.org/10.64898/2026.11.23.767014).
    License CC-BY-NC-ND 4.0. No figures or text of the paper are reproduced
    here.

    **Data.** Human B-cell-enriched 10x libraries from
    [GSE163121](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE163121)
    (GSM4972213-GSM4972217) and
    [GSE242615](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE242615)
    (GSM7766340), public in NCBI GEO and used under their original terms.
    The paper credits GSE163121 to Bhamidipati et al., 2021 and GSE242615 to
    Dai et al., 2024. Input sizes and checksums are in the exported manifest.

    **Code.** No code from the authors was used; the analysis is
    reimplemented from the methods text.

    **What this is.** An independent reanalysis, not endorsed by the authors,
    of a bounded human subset: six donors, at most {int(DEFAULT_CELL_CAP):,}
    retained cells per donor by default, global B-cell map then ABC-candidate
    subclustering. It does not reproduce the mouse experiments, hdWGCNA,
    trajectory or metabolic analyses. Deviations: Harmony for Seurat
    integration, Scrublet for DoubletFinder, Leiden for Louvain, SDK
    normalization and an exploratory ABC gate; see the table above.

    **Software.** Versions this run used: {", ".join(f"{k} {v}" for k, v in _versions.items())}.
    The notebook pod's image was the Stargazer image for commit `a14f5fc7`;
    its tasks run on images built from this file's header with stargazer-bio
    from the same release as the pod. Notebook code follows the repository
    license.
    """)
    return


if __name__ == "__main__":
    app.run()
