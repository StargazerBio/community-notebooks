# /// script
# requires-python = ">=3.14"
# dependencies = [
#   "flyte", "igraph", "marimo", "matplotlib", "numpy", "pandas",
#   "scanpy", "scikit-image", "scikit-learn", "stargazer-bio",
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
"""Per-library reproduction of the Cx3cr1 fracture-callus scRNA-seq study."""

import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium")

with app.setup:
    import asyncio
    import json
    from pathlib import Path

    import flyte
    import marimo as mo
    import numpy as np
    import pandas as pd
    import scanpy as sc
    from stargazer import AnnData
    from stargazer.config import STARGAZER_ENV_VARS, STARGAZER_SECRETS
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
        "GSE341264: five mouse libraries, two QC settings, clusters and markers."
    )

    callus_env = flyte.TaskEnvironment(
        name="cx3cr1-callus",
        image=notebook_image(__file__, "stargazer-cx3cr1-callus"),
        resources=flyte.Resources(cpu=2, memory="8Gi", disk="10Gi"),
        env_vars=STARGAZER_ENV_VARS,
        secrets=STARGAZER_SECRETS,
        depends_on=[scrna_env],
    )

    LIBRARIES = {
        "GSM9903038": ("7_D14_CN1", "saline", 1, 12244),
        "GSM9903039": ("8_D14_CN2", "saline", 2, 16447),
        "GSM9903040": ("9_D14_CN3", "saline", 3, 11605),
        "GSM9903041": ("10_D14_DT1", "DT", 1, 9840),
        "GSM9903042": ("11_D14_DT2", "DT", 2, 10138),
    }
    QC_SETTINGS = {"paper-supported": (200, 10.0), "platform-default": (100, 20.0)}
    MARKERS = {
        "osteochondral candidates": ["Pdgfra", "Col1a1"],
        "osteoclast candidates": ["Ctsk"],
        "myeloid candidates": ["Lyz2"],
        "T-cell candidates": ["Cd3e"],
    }
    DEVIATIONS = [
        {
            "step": "Input",
            "implementation": "Cell Ranger filtered counts; no FASTQ realignment or SoupX correction.",
        },
        {
            "step": "QC",
            "implementation": "200 genes and <10% mt versus defaults 100 / <20%; both use min_cells=3 and Scrublet removal. Not full paper QC.",
        },
        {
            "step": "Other paper thresholds",
            "implementation": "1,000 UMI, 6,000-gene ceiling and <5% Hb audited only; complexity formula requires clarification. No full paper-QC run.",
        },
        {
            "step": "Doublets",
            "implementation": "SDK Scrublet removes predicted doublets; paper's 6,000-gene proxy is only counted here. Differences cannot be attributed solely to that proxy.",
        },
        {
            "step": "Integration",
            "implementation": "Independent Scanpy libraries; no Seurat anchors. Cluster numbers are local to each library and setting.",
        },
        {
            "step": "Annotation",
            "implementation": "Four marker panels support manual review; no validated 17-population assignments or integration-only population claims.",
        },
        {
            "step": "Lineage",
            "implementation": "Reporter features preserved. No validated tdTomato +/- calls; transcript absence cannot prove lineage absence.",
        },
        {
            "step": "Inference",
            "implementation": "Cluster markers are within-library cell-level tests, not mouse-level pseudobulk DE. No CellChat or causal depletion claims.",
        },
        {
            "step": "Versions",
            "implementation": "Stargazer/Scanpy rather than paper's SoupX 1.6.2, Seurat 5.5.1, uwot 0.2.4, msigdbr 26.1.1 or QuPath; runtime versions exported.",
        },
    ]
    # Orchestration waits for child tasks; it must leave their CPU and memory available.
    workflow_env = flyte.TaskEnvironment(
        name="callus-workflow",
        image=callus_env.image,
        resources=flyte.Resources(cpu=0.25, memory="512Mi"),
        env_vars=STARGAZER_ENV_VARS,
        secrets=STARGAZER_SECRETS,
        depends_on=[callus_env],
    )



@app.function
def download_geo_file(url: str, destination: Path) -> str:
    """Download atomically and hash the complete compressed input."""
    import hashlib
    import shutil
    import urllib.request

    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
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
        return hashlib.file_digest(handle, "sha256").hexdigest()


@app.function
@callus_env.task(cache="disable")
async def prepare_callus_library(accession: str) -> AnnData:
    """Fetch the three GEO files, retain feature IDs, and store mouse counts."""
    if accession not in LIBRARIES:
        raise ValueError(f"Unsupported 14-dpf library: {accession}")
    suffix, treatment, replicate, reported_cells = LIBRARIES[accession]
    prefix = f"{accession}_{suffix}_"
    directory = temp_dir()
    base = f"https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM9903nnn/{accession}/suppl/"
    provenance = []
    for name in ("barcodes.tsv.gz", "features.tsv.gz", "matrix.mtx.gz"):
        url = base + prefix + name
        digest = download_geo_file(url, directory / (prefix + name))
        provenance.append({"url": url, "sha256": digest})
    ad = sc.read_10x_mtx(
        directory, prefix=prefix, var_names="gene_symbols", gex_only=True
    )
    ad.var_names_make_unique()
    if not ad.var_names.str.startswith("mt-").any():
        raise ValueError(
            "No mouse mt- symbols found; check feature annotation before QC."
        )
    ad.obs["library"] = accession
    ad.obs["treatment"] = treatment
    ad.obs["replicate"] = replicate
    ad.obs["days_post_fracture"] = 14
    ad.obs_names = accession + ":" + ad.obs_names
    ad.uns["callus_input"] = {
        "geo": "GSE341264",
        "accession": accession,
        "reference": "mm39_tdTomato-wpre (GEO sample metadata)",
        "files_json": json.dumps(provenance),
        "paper_reported_cells": reported_cells,
    }
    output = directory / f"{accession}.h5ad"
    ad.write_h5ad(output)
    return await AnnData.store(
        output,
        sample_id=accession,
        organism="mouse",
        stage="raw",
        n_obs=ad.n_obs,
        n_vars=ad.n_vars,
    )


@app.function
@workflow_env.task(cache="disable")
async def cluster_callus_library(raw: AnnData, setting: str) -> AnnData:
    """Compose SDK primitives because its stock pipeline lacks min_genes."""
    min_genes, max_pct_mt = QC_SETTINGS[setting]
    filtered = await qc_filter(
        adata=raw,
        min_genes=min_genes,
        min_cells=3,
        max_pct_mt=max_pct_mt,
    )
    normalized = await normalize(adata=filtered)
    featured = await select_features(adata=normalized, n_top_genes=2000)
    reduced = await reduce_dimensions(adata=featured, n_pcs=50, n_neighbors=15)
    clustered = await cluster(adata=reduced, resolution=0.5)
    return await find_markers(adata=clustered)


@app.function
def audit_callus_counts(ad) -> dict:
    """Count independent threshold failures on unmodified filtered counts."""
    total = np.asarray(ad.X.sum(axis=1)).ravel()
    genes = np.asarray((ad.X > 0).sum(axis=1)).ravel()
    mt = ad.var_names.str.startswith("mt-")
    hb = ad.var_names.str.contains(r"^Hb[^(p)]")
    denominator = np.maximum(total, 1)
    pct_mt = np.asarray(ad.X[:, mt].sum(axis=1)).ravel() / denominator * 100
    pct_hb = np.asarray(ad.X[:, hb].sum(axis=1)).ravel() / denominator * 100
    supported = (genes >= 200) & (pct_mt < 10)
    other = (total >= 1000) & (genes <= 6000) & (pct_hb < 5)
    return {
        "input_cells": ad.n_obs,
        "input_genes": ad.n_vars,
        "fail_min_200_genes": int((genes < 200).sum()),
        "fail_min_1000_umi": int((total < 1000).sum()),
        "above_6000_genes": int((genes > 6000).sum()),
        "fail_mt_lt_10": int((pct_mt >= 10).sum()),
        "fail_hb_lt_5": int((pct_hb >= 5).sum()),
        "pass_supported_raw_thresholds": int(supported.sum()),
        "pass_all_unambiguous_raw_thresholds": int((supported & other).sum()),
        "complexity_filter": "not applied: formula unresolved",
    }


@app.function
@workflow_env.task(cache="disable")
async def analyze_callus(accessions: list[str]) -> dict[str, list[AnnData]]:
    """Prepare selected libraries and run both QC analyses as one durable workflow."""
    if not accessions or any(accession not in LIBRARIES for accession in accessions):
        raise ValueError("Select at least one known callus library.")
    raw = [await prepare_callus_library(accession=sid) for sid in accessions]
    jobs = [(asset, setting) for asset in raw for setting in QC_SETTINGS]
    clustered = []
    # Bound nested workflows so their waiting parents cannot occupy every
    # action slot before an SDK task can start.
    for offset in range(0, len(jobs), 2):
        clustered.extend(await asyncio.gather(*[
            cluster_callus_library(raw=asset, setting=setting)
            for asset, setting in jobs[offset:offset + 2]
        ]))
    return {"raw": raw, "clustered": clustered}


@app.cell
def _():
    mo.md("""
    # Embryonic Cx3cr1 lineage and adult fracture callus

    A **partial, per-library reproduction** of *Contribution of embryonically
    labeled Cx3cr1-lineage cells to adult fracture callus maturation*,
    [v1, 30 November 2026](https://doi.org/10.64898/2026.11.27.769699),
    Marius et al., Duke Orthopaedic Surgery. Paper license: CC-BY 4.0;
    notebook code follows this repository's MIT license.

    E9.5 lineage labeling precedes tibial fracture. This notebook uses the
    five **14-dpf** libraries, with three saline and two attempted-DT-depletion
    replicates. The supplied paper summary reports 60,274 analysed cells and
    17 populations; neither is a target forced onto the new analysis.
    The study's biological claim concerns ontogeny within transcriptomic groups.
    Independent clustering cannot establish that claim.

    **Verified input metadata:** [GEO GSE341264](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE341264)
    describes variable depletion efficiency and a custom **mm39_tdTomato-wpre**
    reference. It is not interchangeable with mm10. No reference download is
    needed for these processed counts. Sample titles say “Tomato+”; they do
    not supply per-cell lineage labels. Paper-specific counts, filters and
    software versions below follow the supplied reproduction brief; the DOI
    full text was not retrievable during notebook authoring.

    Outputs: two QC settings per library, UMAPs, ranked markers, marker-panel
    summaries, barcode-matched cluster agreement, a raw-threshold audit and
    downloadable provenance. Runs are serial to bound notebook memory.
    """)


@app.cell
def _():
    sample_picker = mo.ui.multiselect(
        options=list(LIBRARIES),
        value=list(LIBRARIES),
        label="14-dpf libraries",
    )
    where = run_location()
    run_button = mo.ui.run_button(label="Download and run both QC settings")
    mo.vstack(
        [
            mo.ui.table(
                [
                    {
                        "accession": k,
                        "library": v[0],
                        "treatment": v[1],
                        "replicate": v[2],
                        "reported_analysed_cells": v[3],
                    }
                    for k, v in LIBRARIES.items()
                ],
                selection=None,
            ),
            mo.md(
                "The five direct GEO matrix downloads total about 550 MB compressed; "
                "the 1.24 GB archive also contains six 7-dpf libraries. "
                "The workflow prepares inputs and runs ten analyses if all "
                "libraries are selected. Prefer the cluster for full libraries."
            ),
            sample_picker,
            where,
            run_button,
        ]
    )
    return run_button, sample_picker, where


@app.cell
async def _(run_button, sample_picker, where):
    mo.stop(
        not run_button.value,
        mo.md("Select libraries and press **Download and run both QC settings**."),
    )
    mo.stop(not sample_picker.value, mo.md("Select at least one library."))
    with mo.status.spinner(title="Running the complete callus workflow"):
        analysis_result = await dispatch(where, analyze_callus, accessions=list(sample_picker.value))
    raw_assets = analysis_result["raw"]
    pairs = [(asset.sample_id, setting) for asset in raw_assets for setting in QC_SETTINGS]
    result_assets = [(sid, setting, asset) for (sid, setting), asset in zip(pairs, analysis_result["clustered"], strict=True)]
    return raw_assets, result_assets


@app.cell
async def _(raw_assets, result_assets):
    import importlib.metadata

    qc_rows = []
    input_provenance = []
    for _asset in raw_assets:
        _raw_ad = sc.read_h5ad(await _asset.fetch())
        qc_rows.append({"sample": _asset.sample_id, **audit_callus_counts(_raw_ad)})
        input_provenance.append(
            {
                "sample": _asset.sample_id,
                "cid": _asset.cid,
                **dict(_raw_ad.uns["callus_input"]),
                "paper_reported_cells": int(
                    _raw_ad.uns["callus_input"]["paper_reported_cells"]
                ),
            }
        )
    runtime_versions = {}
    for _package in (
        "stargazer-bio",
        "scanpy",
        "anndata",
        "numpy",
        "pandas",
        "marimo",
        "flyte",
        "umap-learn",
    ):
        runtime_versions[_package] = importlib.metadata.version(_package)
    qc_table = pd.DataFrame(qc_rows)
    mo.vstack(
        [
            mo.md(
                "## Raw-count QC audit\n\nFailure counts overlap; they are not sequential losses. "
                "SDK QC additionally filters genes in fewer than three cells and runs Scrublet. "
                "The gene ceiling is a doublet proxy, not a doublet measurement. "
                "The supplied `log10(genes/count) > 0.80` is impossible for integer UMI "
                "counts because genes/count ≤ 1. Confirm whether the authors meant "
                "`log10(genes)/log10(counts)` before applying a complexity threshold."
            ),
            mo.ui.table(qc_table, selection=None),
        ]
    )
    return input_provenance, qc_table, runtime_versions


@app.cell
async def _(result_assets):
    import matplotlib.pyplot as plt

    result_rows = []
    marker_tables = []
    panel_rows = []
    label_tables = {}
    umap_figures = []
    for _sid, _setting, _asset in result_assets:
        _ad = sc.read_h5ad(await _asset.fetch())
        _labels = _ad.obs["leiden"].astype(str)
        label_tables[(_sid, _setting)] = _labels.copy()
        result_rows.append(
            {
                "sample": _sid,
                "setting": _setting,
                "treatment": LIBRARIES[_sid][1],
                "cells": _ad.n_obs,
                "genes": _ad.n_vars,
                "clusters": _labels.nunique(),
                "cid": _asset.cid,
                "source_cid": _asset.source_cid,
            }
        )
        _markers = sc.get.rank_genes_groups_df(_ad, group=None)
        _markers.insert(0, "setting", _setting)
        _markers.insert(0, "sample", _sid)
        marker_tables.append(_markers)
        _fig, _ax = plt.subplots(figsize=(6, 5))
        sc.pl.umap(_ad, color="leiden", title=f"{_sid}: {_setting}", ax=_ax, show=False)
        umap_figures.append(_fig)
        plt.close(_fig)
        for _panel, _symbols in MARKERS.items():
            for _gene in _symbols:
                for _label in sorted(_labels.unique()):
                    _subset = _ad[_labels == _label]
                    _present = _gene in _ad.var_names
                    _x = _subset[:, [_gene]].X if _present else None
                    panel_rows.append(
                        {
                            "sample": _sid,
                            "setting": _setting,
                            "cluster": _label,
                            "panel": _panel,
                            "gene": _gene,
                            "gene_present": _present,
                            "cells": _subset.n_obs,
                            "mean_log_expression": float(_x.mean())
                            if _present
                            else None,
                            "fraction_expressing": float((_x > 0).mean())
                            if _present
                            else None,
                        }
                    )
        del _ad
    results_table = pd.DataFrame(result_rows)
    markers_table = pd.concat(marker_tables, ignore_index=True)
    panels_table = pd.DataFrame(panel_rows)
    mo.vstack(
        [
            mo.md(
                "## Per-library results\n\nLeiden resolution 0.5; 2,000 HVGs, "
                "50 PCs, 15 neighbors. UMAP axes and cluster IDs are independent "
                "between panels. These are measured results of the current run."
            ),
            mo.ui.table(results_table, selection=None),
            *umap_figures,
            mo.md(
                "### Annotation evidence\n\nInspect expression and ranked markers "
                "together. These broad candidate panels do not assign the paper's "
                "17 populations; Ctsk or Col1a1 alone is not a specific cell identity."
            ),
            mo.ui.table(panels_table, selection=None),
            mo.ui.table(markers_table, selection=None),
        ]
    )
    return label_tables, markers_table, panels_table, results_table


@app.cell
def _(label_tables):
    from sklearn.metrics import adjusted_rand_score

    agreement_rows = []
    contingency_tables = []
    for _sid in dict.fromkeys(k[0] for k in label_tables):
        _paper = label_tables[(_sid, "paper-supported")]
        _default = label_tables[(_sid, "platform-default")]
        _shared = _paper.index.intersection(_default.index)
        agreement_rows.append(
            {
                "sample": _sid,
                "shared_cells": len(_shared),
                "paper_supported_only": len(_paper.index.difference(_default.index)),
                "platform_default_only": len(_default.index.difference(_paper.index)),
                "adjusted_rand_index": adjusted_rand_score(
                    _paper.loc[_shared], _default.loc[_shared]
                )
                if len(_shared) > 1
                else None,
            }
        )
        _cross = (
            pd.crosstab(
                _paper.loc[_shared].rename("paper_supported_cluster"),
                _default.loc[_shared].rename("platform_default_cluster"),
            )
            .stack()
            .rename("cells")
            .reset_index()
        )
        _cross.insert(0, "sample", _sid)
        contingency_tables.append(_cross)
    agreement_table = pd.DataFrame(agreement_rows)
    contingency_table = pd.concat(contingency_tables, ignore_index=True)
    mo.vstack(
        [
            mo.md(
                "## Sensitivity to QC\n\nAgreement compares the same barcodes "
                "within each mouse. Adjusted Rand index is invariant to cluster "
                "numbering; it does not validate a biological identity. "
                "Both thresholds change together, so this is their combined effect."
            ),
            mo.ui.table(agreement_table, selection=None),
            mo.ui.table(contingency_table, selection=None),
        ]
    )
    return agreement_table, contingency_table


@app.cell
def _():
    mo.vstack(
        [
            mo.md(
                "## Reproduction limits\n\nWhich of the 17 populations survives, "
                "or appears only after integration, is **not determined** here. "
                "That requires the authors' population definitions or per-cell labels "
                "and a paired integrated analysis. A missing marker-supported group "
                "in one library is not evidence that batch correction created it. "
                "Validated lineage calls, mouse-level pseudobulk tests and CellChat "
                "are outside this notebook's implemented workflow."
            ),
            mo.ui.table(DEVIATIONS, selection=None),
        ]
    )


@app.cell
def _(
    agreement_table,
    contingency_table,
    input_provenance,
    markers_table,
    panels_table,
    qc_table,
    results_table,
    runtime_versions,
):
    import io
    import zipfile

    _manifest = {
        "paper_doi": "10.64898/2026.11.27.769699",
        "paper_version": 1,
        "geo": "GSE341264",
        "inputs": input_provenance,
        "settings": QC_SETTINGS,
        "resolution": 0.5,
        "min_cells": 3,
        "n_top_genes": 2000,
        "n_pcs": 50,
        "n_neighbors": 15,
        "notebook_runtime_versions": runtime_versions,
        "task_runtime": "SDK tasks use scrna_env; inspect Flyte run image for its package versions.",
        "deviations": DEVIATIONS,
        "reproducibility": "Pin the notebook Git commit and task images when publishing; versions alone are not an environment lock.",
    }
    _buffer = io.BytesIO()
    with zipfile.ZipFile(_buffer, "w", compression=zipfile.ZIP_DEFLATED) as _zip:
        for _name, _table in {
            "qc": qc_table,
            "results": results_table,
            "markers": markers_table,
            "marker-panels": panels_table,
            "qc-agreement": agreement_table,
            "cluster-contingency": contingency_table,
        }.items():
            _zip.writestr(f"{_name}.csv", _table.to_csv(index=False))
        _zip.writestr("manifest.json", json.dumps(_manifest, indent=2))
        _zip.writestr("deviations.csv", pd.DataFrame(DEVIATIONS).to_csv(index=False))
    mo.vstack(
        [
            mo.md(
                "## Export and publish\n\nDownload the tables and manifest; final "
                "AnnData assets are retained in Stargazer under the CIDs above. "
                "Publish this notebook from its dashboard tile and share its "
                "commit-pinned link alongside this export. Publishing does not "
                "happen automatically when an analysis finishes."
            ),
            mo.download(
                _buffer.getvalue(),
                filename="gse341264-per-library.zip",
                label="Download reproduction tables and provenance",
            ),
        ]
    )


if __name__ == "__main__":
    app.run()
