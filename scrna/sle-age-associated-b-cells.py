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
    import importlib.metadata
    import json
    import resource
    import tarfile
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
    from stargazer.utils import (
        RemoteFile,
        capped_sample,
        fetch_remote,
        geo_supplementary_url,
        temp_dir,
    )

    main_name = "SLE ABC subsets"
    main_description = (
        "Six human donors: do CD68, NKG7 and AREG each lead a distinct ABC group?"
    )

    # Every notebook-defined task runs on this notebook's image (its header,
    # then the SDK). Resources are per environment, so each resource class is a
    # clone: the orchestrators wait on children and stay small; the work tasks
    # are sized from peaks measured on the default subset (their `[resources]`
    # log line). The SDK tasks they call run on `scrna_env`.
    abc_env = flyte.TaskEnvironment(
        name="sle-abc",
        image=notebook_image(__file__, "stargazer-sle-abc"),
        resources=flyte.Resources(cpu=1, memory="1Gi"),
        env_vars=STARGAZER_ENV_VARS,
        secrets=STARGAZER_SECRETS,
    )
    work_env = abc_env.clone_with(
        name="sle-abc-work", resources=flyte.Resources(cpu=1, memory="2Gi")
    )
    embed_env = abc_env.clone_with(
        name="sle-abc-embed", resources=flyte.Resources(cpu=2, memory="4Gi")
    )
    flow_env = abc_env.clone_with(
        name="sle-abc-flow",
        depends_on=[work_env, embed_env, scrna_env],
    )

    # accession -> (series, donor, condition, reference)
    SAMPLES = {
        accession: dict(zip(("series", "donor", "condition", "reference"), meta))
        for accession, meta in {
            "GSM4972213": ("GSE163121", "HC1", "HC", "GRCh38"),
            "GSM4972214": ("GSE163121", "HC2", "HC", "GRCh38"),
            "GSM4972215": ("GSE163121", "SLE1", "SLE", "GRCh38"),
            "GSM4972216": ("GSE163121", "SLE2", "SLE", "GRCh38"),
            "GSM4972217": ("GSE163121", "SLE3", "SLE", "GRCh38"),
            "GSM7766340": ("GSE242615", "SLE4", "SLE", "GRCh37"),
        }.items()
    }
    # GEO supplementary file sizes and sha256; `fetch_remote` rejects any
    # download that differs.
    PINS = {
        name: (int(size), sha256)
        for size, sha256, name in (
            line.split()
            for line in """
        19830195 4c89c1c45b71bc6ed2490b45a14bebdf8c4da73ed770843d376d667af9649ac9 GSM4972213_filtered_gene_bc_matrices-HC1.tar.gz
        17100472 f7cfb0714cde20132015e61803997d63186d56e1e065fd92a05f8ce77e5cf3b2 GSM4972214_filtered_gene_bc_matrices-HC2.tar.gz
        17378525 70c36ffb163ab4cc2ea6496f3d9b7e0badec49670e840b5adad4829c81411661 GSM4972215_filtered_gene_bc_matrices-SLE1.tar.gz
        25956887 ad212b85bfb52e0bd95da2470c9e84b95afb70b63d7a92b756dd65578ed6820e GSM4972216_filtered_gene_bc_matrices-SLE2.tar.gz
        15706352 536aec352875b04df6926f52f576fa6dcecbc375b37efb1d083c057788552903 GSM4972217_filtered_gene_bc_matrices-SLE3.tar.gz
        264783 0d783013be30bf6922f7837a15e8a06e602466643498fe64da3a755f4de8b10e GSM7766340_genes.tsv.gz
        17311 869b1c8e8c7364668b6ac1dee9b871d96f7533ef68c26564d21008d3fc0a8e8c GSM7766340_barcodes.tsv.gz
        24096451 e80bee2ce22dbcf0fa9d86b1dc9f60f290b5a69254b8398b25b306a2885c7885 GSM7766340_matrix.mtx.gz
        """.splitlines()
            if line.strip()
        )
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
    TOOL_VERSIONS = ("stargazer-bio", "scanpy", "harmonypy", "anndata", "flyte")


@app.function
def read_counts(directory: Path, accession: str):
    """Read a legacy 10x triplet found anywhere under `directory` as raw UMI counts.

    Duplicate gene symbols get a numeric suffix, as Seurat's Read10X does.
    """

    def _path(name):
        return next(directory.rglob(f"*{name}*"))

    features = pd.read_csv(
        _path("genes.tsv"), sep="\t", header=None, keep_default_na=False
    )
    barcodes = pd.read_csv(
        _path("barcodes.tsv"), sep="\t", header=None, keep_default_na=False
    )[0].astype(str)
    matrix_path = _path("matrix.mtx")
    opener = gzip.open if matrix_path.suffix == ".gz" else open
    with opener(matrix_path, "rb") as handle:
        counts = sparse.csr_matrix(mmread(handle).T, dtype=np.float32)
    result = ad.AnnData(counts)
    result.var_names = features[1].where(features[1] != "", features[0]).astype(str)
    result.var_names_make_unique()
    result.obs_names = accession + ":" + barcodes.values
    for key, value in SAMPLES[accession].items():
        result.obs[key] = value
    return result


@app.function
def paper_qc_mask(counts):
    """Apply the paper's strict numeric inequalities on original feature counts."""
    totals = np.asarray(counts.X.sum(axis=1)).ravel()

    def percent(genes):
        return (
            np.asarray(counts.X[:, genes].sum(axis=1)).ravel()
            / np.maximum(totals, 1)
            * 100
        )

    genes = np.asarray((counts.X > 0).sum(axis=1)).ravel()
    mt = percent(counts.var_names.str.startswith("MT-"))
    hb = percent(counts.var_names.str.match(r"^HB[ABDEGQZ]"))
    return (genes > 200) & (genes < 5000) & (totals < 10000) & (mt < 12) & (hb < 0.0001)


@app.function
def log_peak(task: str) -> None:
    """Log the process's peak memory, the figure the task's `resources=` are sized from."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"[resources] {task} peak_rss_mib={peak:.0f}")


@app.function
@work_env.task(cache="disable")
async def resolve_library(accession: str) -> AnnData:
    """Return one donor's raw 10x counts as a `raw` AnnData asset, fetching only if absent.

    The store is searched first by the accession and pinned checksum this
    notebook stamps on what it fetches (`source_accession`, `source_sha256`);
    a hit is returned and nothing is downloaded. Otherwise the library's
    processed 10x matrix (15-25 MB, no FASTQs) is fetched from GEO and checked
    against its pinned size and sha256, tagged with the paper's numeric QC pass
    flag, and stored. Cache is disabled because the result depends on what the
    store holds, not on `accession`.
    """
    names = [n for n in PINS if n.startswith(accession)]
    sha256 = max(PINS[n] for n in names)[1]
    existing = await AnnData.find(
        required=False, source_accession=accession, source_sha256=sha256, stage="raw"
    )
    if existing is not None:
        print(f"[lookup] {accession} already in the store ({existing.cid}); no fetch")
        log_peak("resolve_library")
        return existing
    print(f"[lookup] {accession} not in the store; fetching from GEO")
    directory = temp_dir()
    for name in names:
        file = RemoteFile(geo_supplementary_url(accession, name), *PINS[name])
        fetched = await fetch_remote(file, directory)
        if name.endswith(".tar.gz"):
            with tarfile.open(fetched.path) as archive:
                archive.extractall(directory, filter="data")
    counts = read_counts(directory, accession)
    counts.obs["paper_numeric_qc_pass"] = paper_qc_mask(counts)
    path = directory / f"{accession}.h5ad"
    counts.write_h5ad(path)
    asset = await AnnData.store(
        path,
        sample_id=accession,
        organism="human",
        stage="raw",
        n_obs=counts.n_obs,
        n_vars=counts.n_vars,
        keyvalues={
            "source_accession": accession,
            "source_sha256": sha256,
            "source": "NCBI GEO supplementary",
        },
    )
    log_peak("resolve_library")
    return asset


@app.function
@work_env.task(cache="auto")
async def assemble_bcell_cohort(
    raw_assets: list[AnnData], cell_cap: int = DEFAULT_CELL_CAP
) -> AnnData:
    """Apply the paper's per-donor QC, cap each donor reproducibly, and merge the six.

    Per donor: the SDK `qc_filter` (min_genes=200, min_cells=3, max_pct_mt=12),
    then the paper's numeric bounds stored at fetch time; survivors are cut to
    `cell_cap` cells with `capped_sample` (seeded, independent of row order).
    The six merge by outer join on gene symbols with zero fill, since GRCh38
    and GRCh37 symbol sets differ. Output is a `qc_filtered` AnnData whose
    `uns` carries the per-donor cell counts. Cached on its inputs.
    """
    donors, audit = [], []
    for raw in raw_assets:
        filtered = await qc_filter(
            adata=raw, min_genes=200, min_cells=3, max_pct_mt=12.0
        )
        donor = sc.read_h5ad(await filtered.fetch())
        retained = donor[donor.obs["paper_numeric_qc_pass"].astype(bool)].copy()
        chosen = retained[
            capped_sample(list(retained.obs_names), cell_cap, SEED)
        ].copy()
        audit.append(
            {
                "donor": SAMPLES[raw.sample_id]["donor"],
                "condition": SAMPLES[raw.sample_id]["condition"],
                "input_cells": raw.n_obs,
                "after_sdk_qc": donor.n_obs,
                "after_paper_numeric_qc": retained.n_obs,
                "selected_cells": chosen.n_obs,
            }
        )
        donors.append(chosen)
    merged = ad.concat(donors, join="outer", merge="first", fill_value=0)
    merged.uns["audit_json"] = json.dumps(audit)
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

    Harmony replaces the paper's Seurat integration; only the embedding is
    corrected, so marker tests read uncorrected expression. Up to 45 PCs,
    seeded. Input is a `select_features` asset, output a `reduced` AnnData.
    """
    counts = sc.read_h5ad(await featured.fetch())
    n_pcs = min(45, counts.n_obs - 1, int(counts.var["highly_variable"].sum()) - 1)
    sc.pp.pca(counts, n_comps=n_pcs, random_state=SEED)
    harmony = harmonypy.run_harmony(
        counts.obsm["X_pca"], counts.obs, "donor", random_state=SEED, verbose=False
    )
    corrected = np.asarray(harmony.Z_corr)
    # Harmony releases differ in whether cells or PCs form the first axis.
    counts.obsm["X_pca_harmony"] = (
        corrected if corrected.shape == (counts.n_obs, n_pcs) else corrected.T
    )
    sc.pp.neighbors(
        counts,
        n_neighbors=min(15, counts.n_obs - 1),
        n_pcs=n_pcs,
        use_rep="X_pca_harmony",
        random_state=SEED,
    )
    sc.tl.umap(counts, random_state=SEED)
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
async def map_bcells(cohort: AnnData, resolution: float) -> AnnData:
    """The mapping chain shared by both passes, as one workflow.

    `normalize` -> `select_features` (4,000 HVGs, per-donor batch key) ->
    `embed_bcells` -> `cluster` (Leiden at `resolution`) -> `find_markers`.
    Input is a `qc_filtered` AnnData of raw counts; output has Leiden labels
    and ranked markers. It only orchestrates, so it stays small; the SDK tasks
    run on `scrna_env`.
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
    """Score each global cluster for B-lineage and ABC evidence, never using CD68/NKG7/AREG.

    A cluster is an ABC candidate when it is B-lineage (B-panel genes detected
    in at least 10% of cells, and more than any counter-lineage panel), at
    least two ABC-panel genes are detected in 10% of its cells, and the mean
    standardized ABC expression is at least 0.5. These are exploratory
    thresholds, not paper labels.
    """
    panels = {}
    for panel, genes in {"B": B_GENES, "ABC": ABC_GENES, **COUNTER_GENES}.items():
        genes = [g for g in genes if g in mapped.var_names]
        if len(genes) < 2:
            raise ValueError(f"Fewer than two {panel} markers present; cannot gate")
        x = mapped[:, genes].X
        panels[panel] = x.toarray() if sparse.issparse(x) else np.asarray(x)
    abc = panels["ABC"]
    z = (abc - abc.mean(axis=0)) / np.maximum(abc.std(axis=0), 1e-6)
    leiden = mapped.obs["leiden"].astype(str).to_numpy()
    rows = []
    for label in sorted(set(leiden)):
        members = leiden == label
        row = {"cluster": label, "cells": int(members.sum())}
        for panel, x in panels.items():
            row[f"{panel}_fraction"] = float((x[members] > 0).mean())
        row["ABC_z_mean"] = float(z[members].mean())
        row["abc_markers_in_10pct"] = int(
            ((abc[members] > 0).mean(axis=0) >= 0.1).sum()
        )
        row["abc_candidate"] = bool(
            row["B_fraction"] >= 0.10
            and row["B_fraction"] > max(row[f"{p}_fraction"] for p in COUNTER_GENES)
            and row["ABC_z_mean"] >= 0.5
            and row["abc_markers_in_10pct"] >= 2
        )
        rows.append(row)
    return pd.DataFrame(rows)


@app.function
@work_env.task(cache="auto")
async def select_abc_cells(mapped: AnnData) -> AnnData:
    """Cut the ABC-candidate clusters out as a fresh count matrix for pass 2.

    `abc_cluster_evidence` picks the candidate clusters of the pass-1 asset.
    The output is a `qc_filtered` AnnData of those cells' original counts, so
    pass 2 finds its own variable genes and embedding; the evidence table and
    per-donor cell counts travel in its `uns`. Raises when fewer than 50 cells
    are selected.
    """
    source = sc.read_h5ad(await mapped.fetch())
    evidence = abc_cluster_evidence(source)
    chosen = evidence.loc[evidence["abc_candidate"], "cluster"].tolist()
    mask = source.obs["leiden"].astype(str).isin(chosen).to_numpy()
    if mask.sum() < 50:
        raise ValueError(
            f"{int(mask.sum())} ABC candidate cells in clusters {chosen}: inspect the gate or raise the cell cap"
        )
    subset = ad.AnnData(
        X=source.layers["counts"][mask].copy(),
        obs=source.obs.loc[mask].copy(),
        var=pd.DataFrame(index=source.var_names.copy()),
    )
    subset.obs["global_leiden"] = subset.obs.pop("leiden").astype(str)
    subset.uns["audit_json"] = source.uns["audit_json"]
    subset.uns["selection_json"] = evidence.to_json(orient="records")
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
async def analyze_abc(cell_cap: int = DEFAULT_CELL_CAP) -> AnnData:
    """The parent workflow: six libraries to reclustered ABC candidates.

    `resolve_library` per accession (three at a time, so the pods fit a
    project's quota) -> `assemble_bcell_cohort` -> `map_bcells` at 1.2, the
    paper's global resolution -> `select_abc_cells` -> `map_bcells` at 0.5.
    The parent resolves inputs from the store by name, so its cache is
    disabled; its children are cached on their own inputs.
    """
    gate = asyncio.Semaphore(3)

    async def _resolve(accession: str) -> AnnData:
        async with gate:
            return await resolve_library(accession=accession)

    libraries = await asyncio.gather(*(_resolve(a) for a in SAMPLES))
    cohort = await assemble_bcell_cohort(raw_assets=list(libraries), cell_cap=cell_cap)
    mapped = await map_bcells(cohort=cohort, resolution=1.2)
    candidates = await select_abc_cells(mapped=mapped)
    return await map_bcells(cohort=candidates, resolution=0.5)


@app.function
def marker_leaders(abc_ad):
    """Per subtype marker: the Leiden group that expresses it most, and who is in that group.

    Detection fraction (cells with a nonzero value) is compared across the
    reclustered groups; `donor makeup` lists the leading group's donors by
    share of its cells, so a group that is one donor reads as one donor.
    """
    groups = abc_ad.obs["leiden"].astype(str)
    rows = []
    for gene in SUBTYPE_GENES:
        x = abc_ad[:, gene].X
        expressed = pd.Series(
            np.ravel(x.toarray() if sparse.issparse(x) else x) > 0,
            index=abc_ad.obs_names,
        )
        fraction = expressed.groupby(groups).mean()
        lead = fraction.idxmax()
        cells = abc_ad.obs[groups == lead]
        donors = cells["donor"].astype(str).value_counts()
        rows.append(
            {
                "marker": gene,
                "leading group": lead,
                "cells expressing": f"{fraction[lead]:.0%} (median group {fraction.median():.0%})",
                "group cells": len(cells),
                "conditions": "+".join(sorted(cells["condition"].astype(str).unique())),
                "donor makeup": ", ".join(
                    f"{d} {n / len(cells):.0%}" for d, n in donors.items() if n
                ),
            }
        )
    return pd.DataFrame(rows)


@app.cell
def _():
    mo.md("""
    # Are three ABC marker patterns recovered in public SLE B cells?

    A bounded reanalysis of [Stylianakis et al., bioRxiv v1 (26 November 2026)](https://doi.org/10.64898/2026.11.23.767014).
    The paper's central human claim is three age-associated B-cell (ABC)
    subsets marked by CD68, NKG7 and AREG (Abstract, p. 2; Fig. 1B-D, p. 48).
    This notebook reports what the public data give against that claim: it maps
    six donors' B cells, selects ABC candidates **without** CD68/NKG7/AREG,
    reclusters them without forcing three groups, and shows which group leads
    each marker and which donors make that group up.

    **Default:** six human donors (two HC, four SLE) from
    [GSE163121](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE163121)
    and [GSE242615](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE242615),
    at most **2,000 QC-passing cells per donor** (about 120 MB downloaded). Each
    library is looked up in your asset store first and fetched from GEO only
    when missing. These are B-cell-enriched samples, and the cell cap does not
    preserve donor proportions. Outside this notebook: the paper's mouse and
    flow-cytometry experiments, hdWGCNA, metabolic, trajectory and
    cell-communication analyses.
    """)


@app.cell
def _():
    # A headless render of a finished run: marimo export html ... -- --run-name <run>
    attach_run = mo.cli_args().get("run-name")
    where = (
        mo.ui.radio(options={"On the cluster": "remote"}, value="On the cluster")
        if attach_run
        else run_location()
    )
    run_button = mo.ui.run_button(label="Run the six-donor analysis")
    mo.vstack(
        [
            mo.ui.table(
                [{"accession": k, **v} for k, v in SAMPLES.items()], selection=None
            ),
            where,
            run_button,
        ]
    )
    return attach_run, run_button, where


@app.cell
async def _(attach_run, run_button, where):
    """Submit the whole analysis and wait for the reclustered ABC candidates.

    `analyze_abc` is the one Flyte task this notebook submits; it calls the
    others itself: libraries from the asset store (fetching only what is
    missing), per-donor QC and cap, the B-cell map, ABC selection and
    reclustering. `dispatch` is the call that submits it: on the cluster it
    labels the run with a key of the task and this file's code, so
    re-running this cell attaches to the run in flight or done, and recovers a
    failed one. With `--run-name` it attaches to that finished run instead.
    """
    mo.stop(
        not (run_button.value or attach_run),
        mo.md(
            "Press **Run the six-donor analysis** to download and analyse the subset."
        ),
    )
    with mo.status.spinner(title="Mapping six donors and reclustering ABC candidates"):
        abc_asset = await dispatch(
            where,
            analyze_abc,
            run_name=attach_run,
        )
    abc_ad = sc.read_h5ad(await abc_asset.fetch())
    return abc_ad, abc_asset


@app.cell
def _(abc_ad):
    """The result: which group leads each marker, and which donors make that group up.

    Each row is one marker. `leading group` is the reclustered ABC-candidate
    Leiden group in which the largest share of cells express it; `donor
    makeup` is that group's cells by donor. A group that is nearly one donor may
    reflect that donor, not a shared state. The UMAP panels show the groups,
    the donors and the three markers on the same cells.
    """
    import io

    import matplotlib.pyplot as plt

    leaders = marker_leaders(abc_ad)
    _sizes = abc_ad.obs.groupby("leiden", observed=True).size()
    _fig, _axes = plt.subplots(2, 3, figsize=(18, 9), gridspec_kw={"wspace": 0.6})
    for _ax, _color in zip(_axes.ravel(), ["leiden", "donor", *SUBTYPE_GENES]):
        sc.pl.umap(
            abc_ad, color=_color, ax=_ax, show=False, title=f"ABC candidates: {_color}"
        )
    _axes.ravel()[-1].axis("off")
    _png = io.BytesIO()
    _fig.savefig(_png, format="png", dpi=100, bbox_inches="tight")
    plt.close(_fig)
    mo.vstack(
        [
            mo.md(
                f"## Marker leaders\n\n**{len(abc_ad):,}** ABC-candidate cells fall into "
                f"**{len(_sizes)}** Leiden groups at resolution 0.5 "
                f"({', '.join(f'{k}: {v:,}' for k, v in _sizes.items())} cells)."
            ),
            mo.ui.table(leaders, selection=None),
            mo.image(_png.getvalue()),
        ]
    )
    return (leaders,)


@app.cell
def _(abc_ad, leaders):
    """Set this run beside the paper's claim and say where they agree.

    The paper's values are cited to the PDF page of bioRxiv v1. Its text and
    legends give no cell or cluster counts for the human data, so none is
    compared numerically; equal numbers of groups would not make them the
    same populations.
    """
    _audit = pd.DataFrame(json.loads(abc_ad.uns["audit_json"]))
    _selection = pd.DataFrame(json.loads(abc_ad.uns["selection_json"]))
    _n_groups = abc_ad.obs["leiden"].nunique()
    comparison = pd.DataFrame(
        [
            {
                "quantity": "ABC subsets",
                "paper": "Three: NKG7+ (0), CD68+ (1), AREG+ (2) (Abstract, p. 2; Fig. 1B and 1D, p. 48)",
                "this run": f"{_n_groups} Leiden groups at resolution 0.5",
                "reading": "Same count, identities unestablished."
                if _n_groups == 3
                else "Different count; the notebook does not force three.",
            },
            {
                "quantity": "Marker per subset",
                "paper": "NKG7, CD68 and AREG co-expressed in the ABC cluster, varying across its subclusters (Results 3.1, pp. 11-12; Fig. 1C-D, p. 48)",
                "this run": "; ".join(
                    f"{m}: group {g}"
                    for m, g in zip(leaders["marker"], leaders["leading group"])
                ),
                "reading": "Each marker is led by a different group."
                if leaders["leading group"].nunique() == len(SUBTYPE_GENES)
                else "The markers are not led by three distinct groups.",
            },
            {
                "quantity": "Cells",
                "paper": "No human cell counts stated (QC workflow: Supplementary Fig. S1, p. 33)",
                "this run": f"{int(_audit['input_cells'].sum()):,} input; {int(_audit['after_paper_numeric_qc'].sum()):,} pass QC; {int(_audit['selected_cells'].sum()):,} kept after the cap; {len(abc_ad):,} ABC candidates in {int(_selection['abc_candidate'].sum())} of {len(_selection)} global clusters",
                "reading": "Not compared.",
            },
        ]
    )
    mo.vstack(
        [
            mo.md("## Comparison with the paper"),
            mo.ui.table(comparison, selection=None),
            mo.md("""
            **Fidelity.** The paper's Methods 2.1 (p. 5) cite GSE163121 for the
            human data, while its Data Availability statement (p. 46) lists
            GSE156751, an expression array; this notebook uses GSE163121. The
            paper does not say which accession holds which donor, so that mapping
            is this notebook's own. Other deviations that can move the headline:
            Harmony replaces Seurat anchors and Leiden replaces Louvain; resolution
            0.5 for the ABC subclustering is this notebook's choice, since the
            paper does not describe it; ABC candidates are picked by an exploratory
            marker gate, not the authors' labels; and the haemoglobin QC bound is
            read as a percentage. Cells from one donor are not replicates.
            """),
        ]
    )
    return (comparison,)


@app.cell
def _():
    """Attribution: the paper, the data, the tools, and what this reanalysis is and is not."""
    _versions = {p: importlib.metadata.version(p) for p in TOOL_VERSIONS}
    mo.md(f"""
    ## Attribution

    **Paper reanalysed.** Stylianakis E., Bissinger C., Weinmann-Menke J.,
    Hövelmeyer N. *Single cell mapping reveals phenotypic, immunometabolic and
    functional heterogeneity among age-associated B cells in systemic lupus
    erythematosus and aging.* bioRxiv, v1, 26 November 2026,
    [doi:10.64898/2026.11.23.767014](https://doi.org/10.64898/2026.11.23.767014),
    CC-BY-NC-ND 4.0. None of its figures or text is reproduced.

    **Data.** Human B-cell-enriched 10x libraries from
    [GSE163121](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE163121)
    (GSM4972213-GSM4972217; Bhamidipati et al., 2021) and
    [GSE242615](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE242615)
    (GSM7766340; Dai et al., 2024), public in NCBI GEO under their original
    terms. Each file's size and sha256 are pinned in this notebook and checked
    on download.

    **What this is.** An independent reanalysis, not endorsed by the authors,
    reimplemented from the methods text with none of their code: six donors, at
    most {DEFAULT_CELL_CAP:,} retained cells per donor, Harmony, Scrublet, Leiden
    and an exploratory ABC gate in place of the paper's choices.

    **Software.** {", ".join(f"{k} {v}" for k, v in _versions.items())}. Tasks
    run on images built from this file's header, with the Stargazer package
    from the same release as the notebook pod. Notebook code follows the
    repository license.
    """)
    return


if __name__ == "__main__":
    app.run()
