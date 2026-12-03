# /// script
# requires-python = ">=3.14"
# dependencies = [
#   "anndata", "flyte", "harmonypy", "igraph", "marimo", "matplotlib",
#   "numpy", "pandas", "scanpy", "scikit-image", "scipy", "stargazer-bio",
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
    import gzip
    import hashlib
    import importlib.metadata
    import json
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

    abc_env = flyte.TaskEnvironment(
        name="sle-abc",
        image=notebook_image(__file__, "stargazer-sle-abc"),
        resources=flyte.Resources(cpu=2, memory="8Gi", disk="10Gi"),
        env_vars=STARGAZER_ENV_VARS,
        secrets=STARGAZER_SECRETS,
        depends_on=[scrna_env],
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
    DEVIATIONS = [
        {
            "step": "Scope",
            "detail": "Six human libraries only, max 2,000 retained cells/donor by default; no murine, array or wet-lab reproduction. Composition after capping is descriptive, not original cohort prevalence.",
        },
        {
            "step": "QC",
            "detail": "Paper bounds: >200 and <5,000 genes, <10,000 UMIs, <12% mt, <0.0001% Hb. SDK min_cells=3 and Scrublet replace DoubletFinder; no homotypic-rate adjustment. Hb is interpreted literally as percentage.",
        },
        {
            "step": "Preprocessing",
            "detail": "SDK normalize_total uses the median library size, not Seurat's 10,000 target; 4,000 Scanpy dispersion HVGs differ from Seurat VST. No mitochondrial/ribosomal/Ig regression or cell-cycle scoring.",
        },
        {
            "step": "Integration",
            "detail": "Union of gene symbols across GRCh38 and GRCh37 (zero fill after per-donor gene filtering), batch-aware HVGs, then Harmony on donor PCA, not Seurat CCA anchors. Counts and expression remain uncorrected; study and donor confounding can persist.",
        },
        {
            "step": "Clustering",
            "detail": "45 PCs and Leiden resolution 1.2 globally; resolution 0.5 for ABC candidates. Paper uses Louvain 1.2 globally and does not specify a reproducible ABC subclustering resolution. No forced three-way partition.",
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
            "detail": "Paper methods cite GSE163121; availability text instead lists GSE156751 (an array). Supplied Zenodo 18625985/18635596 describe unrelated BCG data and are not used. Figure 1 contains ABC subsets; Figure 2 contains hdWGCNA modules, not a replicated subset-proportion reference.",
        },
    ]
    # Orchestration waits for child tasks; it must leave their CPU and memory available.
    workflow_env = flyte.TaskEnvironment(
        name="abc-workflow",
        image=abc_env.image,
        resources=flyte.Resources(cpu=0.25, memory="512Mi"),
        env_vars=STARGAZER_ENV_VARS,
        secrets=STARGAZER_SECRETS,
        depends_on=[abc_env],
    )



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
@abc_env.task(cache="disable")
async def prepare_bcell_inputs() -> list[AnnData]:
    """Download the six public libraries, with no full FASTQ or reference download."""
    assets = []
    for accession, meta in SAMPLES.items():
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
        assets.append(
            await AnnData.store(
                path,
                sample_id=accession,
                organism="human",
                stage="raw",
                n_obs=counts.n_obs,
                n_vars=counts.n_vars,
            )
        )
    return assets


@app.function
@abc_env.task(cache="disable")
async def assemble_bcell_cohort(
    raw_assets: list[AnnData], cell_cap: int = DEFAULT_CELL_CAP
) -> AnnData:
    """QC per donor, retain a deterministic subset, then align gene symbols."""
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
    return await AnnData.store(
        path,
        sample_id="sle-abc-human-cohort",
        organism="human",
        stage="qc_filtered",
        n_obs=merged.n_obs,
        n_vars=merged.n_vars,
    )


@app.function
@abc_env.task(cache="disable")
async def embed_bcells(featured: AnnData) -> AnnData:
    """Correct PCA by donor with Harmony; keep uncorrected expression for markers."""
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
    return await AnnData.store(
        path,
        sample_id=featured.sample_id,
        organism="human",
        source_cid=featured.cid,
        stage="reduced",
        n_obs=counts.n_obs,
        n_vars=counts.n_vars,
    )


@app.function
@workflow_env.task(cache="disable")
async def map_bcells(cohort: AnnData, resolution: float = 1.2) -> AnnData:
    """Shared first/second-pass normalization, HVG, Harmony, Leiden and markers."""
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
@abc_env.task(cache="disable")
async def select_abc_cells(mapped: AnnData, cluster_ids: list[str]) -> AnnData:
    """Reset to raw retained UMIs before the second pass; preserve donor/global labels."""
    source = sc.read_h5ad(await mapped.fetch())
    subset = abc_count_subset(source, cluster_ids)
    path = temp_dir() / "sle-abc-candidates.h5ad"
    subset.write_h5ad(path)
    return await AnnData.store(
        path,
        sample_id="sle-abc-candidates",
        organism="human",
        source_cid=mapped.cid,
        stage="qc_filtered",
        n_obs=subset.n_obs,
        n_vars=subset.n_vars,
    )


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


@app.function
@workflow_env.task(cache="disable")
async def refine_abc(mapped: AnnData, cluster_ids: list[str]) -> dict[str, list[AnnData]]:
    """Select the reviewed compartment, rebuild its expression space and test markers."""
    selected = await select_abc_cells(mapped=mapped, cluster_ids=cluster_ids)
    mapped_abc = await map_bcells(cohort=selected, resolution=0.5)
    return {"abc_input": [selected], "abc": [mapped_abc]}


@app.function
@abc_env.task(cache="disable")
async def suggest_abc_clusters(mapped: AnnData) -> list[str]:
    """Evaluate the declared ABC marker gate on the global map."""
    evidence = abc_cluster_evidence(sc.read_h5ad(await mapped.fetch()))
    return evidence.loc[evidence["abc_candidate"], "cluster"].tolist()


@app.function
@workflow_env.task(cache="disable")
async def analyze_bcells(cell_cap: int = DEFAULT_CELL_CAP) -> dict[str, list[AnnData]]:
    """Run six-donor preparation through global mapping and suggested ABC subclustering.

    All execution dependencies live in this workflow. The notebook renders its
    assets and can optionally refine the automatically suggested compartment.
    """
    raw = await prepare_bcell_inputs()
    cohort = await assemble_bcell_cohort(raw_assets=raw, cell_cap=cell_cap)
    mapped = await map_bcells(cohort=cohort, resolution=1.2)
    selected = await suggest_abc_clusters(mapped=mapped)
    abc = await refine_abc(mapped=mapped, cluster_ids=selected) if selected else {"abc_input": [], "abc": []}
    return {"raw": raw, "cohort": [cohort], "global": [mapped], **abc}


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
    cap = mo.ui.number(
        start=250,
        stop=20000,
        step=250,
        value=DEFAULT_CELL_CAP,
        label="Maximum cells per donor",
    )
    where = run_location()
    global_run = mo.ui.run_button(label="Run complete B-cell workflow")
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
    mo.stop(
        not global_run.value,
        mo.md(
            "Press **Run complete B-cell workflow** to download and analyse the default subset."
        ),
    )
    with mo.status.spinner(title="Running the complete B-cell and ABC workflow"):
        analysis_result = await dispatch(where, analyze_bcells, cell_cap=int(cap.value))
    raw_assets = analysis_result["raw"]
    cohort = analysis_result["cohort"][0]
    global_asset = analysis_result["global"][0]
    return analysis_result, cohort, global_asset, raw_assets


@app.cell
async def _(global_asset):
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
async def _(abc_picker, abc_run, analysis_result, global_asset, where):
    result = analysis_result
    if abc_run.value:
        mo.stop(not abc_picker.value, mo.md("Select at least one ABC candidate cluster."))
        with mo.status.spinner(title="Refining the reviewed ABC compartment"):
            result = await dispatch(where, refine_abc, mapped=global_asset, cluster_ids=list(abc_picker.value))
    mo.stop(not result["abc"], mo.md("No ABC candidates met the declared thresholds. Review the global evidence and select a compartment to refine."))
    abc_input = result["abc_input"][0]
    abc_asset = result["abc"][0]
    return abc_asset, abc_input


@app.cell
async def _(abc_asset):
    abc_ad = sc.read_h5ad(await abc_asset.fetch())
    return (abc_ad,)


@app.cell
def _(global_ad):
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
                "which is outside this run. Author per-cell labels and numerical subset "
                "proportions are unavailable here, so no quantitative paper agreement is claimed. "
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
def _():
    mo.vstack(
        [mo.md("## Deviations and limits"), mo.ui.table(DEVIATIONS, selection=None)]
    )


@app.cell
def _(
    abc_ad,
    abc_asset,
    abc_input,
    cohort,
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
    raw_assets,
):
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
            for r, a in [
                ("cohort", cohort),
                ("global", global_asset),
                ("abc_input", abc_input),
                ("abc", abc_asset),
            ]
            + [("raw", a) for a in raw_assets]
        ],
        "notebook_versions": {
            p: importlib.metadata.version(p)
            for p in (
                "stargazer-bio",
                "scanpy",
                "harmonypy",
                "anndata",
                "numpy",
                "pandas",
                "marimo",
                "flyte",
            )
        },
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


if __name__ == "__main__":
    app.run()
