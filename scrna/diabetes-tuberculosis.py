# /// script
# requires-python = ">=3.14"
# dependencies = [
#   "stargazer-bio==2026.12.10", "marimo==0.26.1", "flyte==2.15.0",
#   "anndata==0.13.5", "numpy==2.5.5", "pandas==3.1.2", "scipy==1.18.1",
# ]
#
# [tool.pixi.dependencies]
# python = "3.14.*"
#
# [tool.stargazer]
# owners = ["maintainers"]
# ///
"""Cells per library after the paper's QC, for the TB and diabetes-TB lungs of GSE280089."""

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")

with app.setup:
    import asyncio
    import gzip
    import importlib.metadata
    import json
    import os
    import resource
    from pathlib import Path

    import anndata as ad
    import flyte
    import marimo as mo
    import numpy as np
    import pandas as pd
    from scipy import sparse
    from scipy.io import mmread
    from stargazer import AnnData
    from stargazer.config import STARGAZER_ENV_VARS, STARGAZER_SECRETS, logger
    from stargazer.notebooks.ui import dispatch, run_location
    from stargazer.utils import temp_dir
    from stargazer.utils.fetch import RemoteFile, fetch_remote, geo_supplementary_url

    main_name = "Diabetes TB lung"
    main_description = (
        "Cells per library after the paper's QC, TB and diabetes-TB lungs."
    )

    # Every pod imports this notebook on one image, pinned by digest and built
    # with stargazer-bio 2026.12.10. Memory is the peak resident set measured on the tenant (library
    # 739 MiB, QC 669 MiB) with headroom. CPU was measured locally on the
    # larger library: the GEO download averages 0.1 core, parsing and storing
    # 1.2, QC 1.0, so one CPU serves. The run task only waits on other pods,
    # so it stays small.
    tb_image = flyte.Image.from_base(
        "791359099513.dkr.ecr.us-west-2.amazonaws.com/union/stargazerbio"
        "@sha256:683d0ac3cc51649e1dcda1f7a7eee7da2d8ade8a76f8810f5d02786c627c864c"
    )
    tb_library_env = flyte.TaskEnvironment(
        name="diabetes-tb-library",
        image=tb_image,
        resources=flyte.Resources(cpu=1, memory="2Gi"),
        env_vars=STARGAZER_ENV_VARS,
        secrets=STARGAZER_SECRETS,
    )
    tb_run_env = flyte.TaskEnvironment(
        name="diabetes-tb-run",
        image=tb_image,
        resources=flyte.Resources(cpu=1, memory="1Gi"),
        env_vars=STARGAZER_ENV_VARS,
        secrets=STARGAZER_SECRETS,
        depends_on=[tb_library_env],
    )

    # `prefix` is the file-name stem GEO gives each sample's files; `paper_cells`
    # is the paper's post-QC count (p. 8, citing Fig. 5A and Fig. S3).
    LIBRARIES = {
        "GSM8587221": {"prefix": "S1", "condition": "TB", "paper_cells": 5747},
        "GSM8587224": {"prefix": "S4", "condition": "Diabetes-TB", "paper_cells": 5888},
    }
    # Size in bytes and SHA256 of each complete GEO file, measured on 2026-12-02.
    PINNED = {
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
    INPUT_BYTES = sum(size for files in PINNED.values() for size, _ in files.values())


@app.function
def peak_memory_mib() -> int:
    """This process's peak resident memory in MiB (Linux reports KiB)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024


@app.function
def read_library(files: dict[str, Path]) -> ad.AnnData:
    """Read one library's 10x files into RNA counts plus its four hashtag counts.

    The matrix holds the Gene Expression rows and the four Antibody Capture
    (hashtag) rows S1-S4. RNA is kept with its original Ensembl IDs and gene
    symbols, cells as rows; the hashtag counts ride in `obsm["hto_counts"]`.
    Raises if the files disagree on shape, repeat an identifier, or hold
    anything but non-negative integer counts.
    """
    features = pd.read_csv(files["features.tsv.gz"], sep="\t", header=None, dtype=str)
    barcodes = pd.read_csv(files["barcodes.tsv.gz"], sep="\t", header=None, dtype=str)[
        0
    ]
    with gzip.open(files["matrix.mtx.gz"], "rb") as handle:
        matrix = sparse.csr_matrix(
            mmread(handle, spmatrix=True), dtype=np.float32
        ).T.tocsr()
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    if matrix.shape != (len(barcodes), len(features)) or len(features.columns) != 3:
        raise ValueError("Matrix, barcode and feature dimensions disagree")
    if barcodes.duplicated().any() or features[0].duplicated().any():
        raise ValueError("Duplicate barcode or feature identifier")
    if np.any(matrix.data < 0) or np.any(matrix.data != np.floor(matrix.data)):
        raise ValueError("Expected non-negative integer counts")
    rna = features[2].eq("Gene Expression").to_numpy()
    hto = features[2].eq("Antibody Capture").to_numpy()
    if features.loc[hto, 0].tolist() != ["S1", "S2", "S3", "S4"]:
        raise ValueError("Expected hashtag rows S1-S4 in order")
    counts = ad.AnnData(matrix[:, rna].copy())
    counts.var["gene_id"] = features.loc[rna, 0].to_numpy()
    counts.var["gene_symbol"] = features.loc[rna, 1].to_numpy()
    counts.var_names = pd.Index(counts.var.gene_symbol, name="feature")
    counts.var_names_make_unique()
    counts.obs_names = pd.Index(barcodes.to_numpy(), name="cell_id")
    counts.obsm["hto_counts"] = matrix[:, hto].toarray()
    return counts


@app.function
def paper_qc_pass(counts: ad.AnnData) -> np.ndarray:
    """Which cells pass the paper's QC limits, measured on the RNA counts.

    The methods (p. 17) give 1,000-7,000 genes, 1,500-20,000 counts and a
    mitochondrial fraction of at most 5%, without saying whether the ends are
    included. The authors' script applies them as strict inequalities, which
    is what is applied here.
    """
    mt = counts.var.gene_symbol.str.startswith("mt-").to_numpy()
    if not mt.any():
        raise ValueError("No mouse mitochondrial genes in the RNA features")
    totals = np.asarray(counts.X.sum(axis=1)).ravel()
    genes = np.asarray((counts.X > 0).sum(axis=1)).ravel()
    pct_mt = np.asarray(counts.X[:, mt].sum(axis=1)).ravel() / np.maximum(totals, 1)
    return (
        (genes > 1000)
        & (genes < 7000)
        & (totals > 1500)
        & (totals < 20000)
        & (pct_mt * 100 < 5)
    )


@app.function
def hashtag_ambiguous(hto: np.ndarray) -> np.ndarray:
    """Which cells fail a stricter hashtag check than the authors' own.

    The authors name each cell's replicate by its largest hashtag count
    (`max.col`), with no threshold. A cell passes the stricter check when its
    largest count is at least 10, at least 3 times the second largest
    (a second of 0 counts as 1) and not tied; the rest are ambiguous.
    """
    order = np.sort(hto, axis=1)
    largest, second = order[:, -1], order[:, -2]
    tied = (hto == largest[:, None]).sum(axis=1) > 1
    return ~((largest >= 10) & (largest / np.maximum(second, 1) >= 3) & ~tied)


@app.function
@tb_library_env.task(cache="disable")
async def prepare_tb_library(accession: str) -> AnnData:
    """Resolve one library's raw RNA and hashtag counts as a stored `AnnData`.

    Looks the library up in the asset store by sample ID (`stage="raw_counts"`,
    mouse) and returns it untouched when present, so nothing is downloaded.
    Only a missing library is fetched from GEO: three files, each checked
    against its pinned size and SHA256 by `fetch_remote`, read by
    `read_library` and stored with their URLs and checksums in `uns`. Cache
    is disabled because the output depends on what the store holds, not only
    on the accession. Runs on `tb_library_env` (the Matrix Market file is
    decompressed and parsed in memory; peak 739 MiB).
    """
    if accession not in LIBRARIES:
        raise ValueError(f"Not a TB or diabetes-TB library of GSE280089: {accession}")
    stored = await AnnData.find(
        required=False, sample_id=accession, stage="raw_counts", organism="mouse"
    )
    if stored is not None:
        logger.info(f"{accession}: found in the asset store {stored.cid}, no download")
        return stored
    logger.info(f"{accession}: not in the asset store, downloading from GEO")
    prefix = LIBRARIES[accession]["prefix"]
    directory = Path(os.environ["STARGAZER_LOCAL"]) / "geo" / "GSE280089"
    fetched = await asyncio.gather(
        *(
            fetch_remote(
                RemoteFile(
                    geo_supplementary_url(accession, f"{accession}_{prefix}_{name}"),
                    size,
                    sha256,
                ),
                directory,
            )
            for name, (size, sha256) in PINNED[accession].items()
        )
    )
    counts = read_library(dict(zip(PINNED[accession], (f.path for f in fetched))))
    counts.uns["input_json"] = json.dumps(
        [{"url": f.url, "bytes": f.bytes, "sha256": f.sha256} for f in fetched]
    )
    out = temp_dir() / f"{accession}.h5ad"
    counts.write_h5ad(out, compression="gzip")
    stored = await AnnData.store(
        out,
        sample_id=accession,
        organism="mouse",
        stage="raw_counts",
        n_obs=counts.n_obs,
        n_vars=counts.n_vars,
    )
    logger.info(
        f"{accession}: stored {stored.cid}, peak memory {peak_memory_mib()} MiB"
    )
    return stored


@app.function
@tb_library_env.task(cache="auto")
async def paper_qc_tb_library(raw: AnnData) -> AnnData:
    """Apply the paper's QC to one library and audit its hashtag assignment.

    Keeps the cells passing `paper_qc_pass`, each named for its largest
    hashtag as the authors do (`max.col`: the first channel on a tie, where
    the authors' tie-break is random), and stores them as a `qc_filtered`
    `AnnData` with the raw asset as its source. Its `uns["qc_json"]` holds the
    audit: the input cells, the cells kept, and how many input cells fail the
    stricter check of `hashtag_ambiguous`. Those cells are kept regardless, so
    the counts match the paper's. Cached: the output is fixed by the raw
    asset. Runs on `tb_library_env` (one library in memory).
    """
    counts = ad.read_h5ad(await raw.fetch())
    keep = paper_qc_pass(counts)
    hto = counts.obsm["hto_counts"]
    audit = {
        "condition": LIBRARIES[raw.sample_id]["condition"],
        "input_cells": int(counts.n_obs),
        "kept": int(keep.sum()),
        "ambiguous": int(hashtag_ambiguous(hto).sum()),
    }
    filtered = counts[keep].copy()
    filtered.obs["replicate"] = [f"S{i + 1}" for i in hto[keep].argmax(axis=1)]
    filtered.uns["qc_json"] = json.dumps(audit)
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
        f"{audit['ambiguous']} ambiguous, peak memory {peak_memory_mib()} MiB"
    )
    return result


@app.function
@tb_run_env.task(cache="disable")
async def analyze_tb() -> list[AnnData]:
    """The whole analysis as one run: each library resolved, then filtered.

    The parent workflow the notebook submits. The two libraries run side by
    side: each resolves from the store or from GEO (`prepare_tb_library`) and
    passes through the paper's QC (`paper_qc_tb_library`). Returns the two
    `qc_filtered` assets in the order of `LIBRARIES`; each carries its audit.
    Cache is disabled: the libraries resolve from the store by name, so its
    inputs don't capture what it will do; its cacheable child skips work whose
    inputs haven't changed. Runs on `tb_run_env` (1 CPU, 1 GiB), small so the
    children's pods fit beside it.
    """

    async def one_library(accession: str) -> AnnData:
        raw = await prepare_tb_library(accession=accession)
        return await paper_qc_tb_library(raw=raw)

    return list(await asyncio.gather(*(one_library(a) for a in LIBRARIES)))


@app.cell
def _():
    mo.md(f"""
    # Diabetes, tuberculosis and the lung immune cells

    A reanalysis of *Single-cell profiling of the lung immune cells of
    diabetes-tuberculosis comorbidity reveals reduced type-II interferon and
    elevated Th17 responses* (Chaudhary et al.,
    [bioRxiv v4](https://doi.org/10.1101/2024.10.24.619799), CC BY-NC-ND), from
    the public counts of [GEO GSE280089](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE280089).

    Male C57BL/6 mice were infected with tuberculosis, with or without
    diabetes, and lung CD3+/CD11c+ cells were sequenced 21 days later.

    **Result reproduced.** The cells each library keeps after the paper's
    QC, the TB and the diabetes-TB pool, set against the counts the paper
    prints (p. 8) below.

    **Run.** One parent run (`analyze_tb`): each library resolves from the
    asset store, or downloads from GEO ({INPUT_BYTES:,} bytes in 6 pinned
    files), and passes through the paper's cell filters on its unmodified
    counts. Normalization, clustering, the T-cell subtypes and the Th1/Th17
    comparison, the healthy and diabetes-only groups, and every later
    analysis of the paper are outside this notebook.
    """)


@app.cell
def _():
    # A headless render of a finished run: marimo export html ... -- --run-name <run>
    where = run_location()
    run_button = mo.ui.run_button(label="Download and filter the two libraries")
    headless_run = mo.cli_args().get("run") in ("", True) or bool(
        mo.cli_args().get("run-name")
    )
    mo.vstack([where, run_button])
    return headless_run, run_button, where


@app.cell
async def _(headless_run, run_button, where):
    """Submit the analysis and wait for its two filtered libraries.

    `analyze_tb` is the one Flyte task this notebook submits; it calls the
    library tasks itself. `dispatch()` keys the run on the task and this
    notebook's code, so re-running this cell on the cluster attaches to the
    run in flight or finished, and recovers a failed one, instead of
    submitting another. With `--run-name`, it attaches to that finished run
    and renders its stored results.
    """
    mo.stop(
        not (run_button.value or headless_run),
        mo.md("Press **Download and filter** to start the analysis."),
    )
    with mo.status.spinner(title="Resolving and filtering the libraries"):
        result_assets = await dispatch(where, analyze_tb)
    return (result_assets,)


@app.cell
async def _(result_assets):
    _rows = []
    for _asset in result_assets:
        _filtered = ad.read_h5ad(await _asset.fetch(), backed="r")
        _audit = json.loads(_filtered.uns["qc_json"])
        _filtered.file.close()
        _rows.append({"library": _asset.sample_id, **_audit, "cid": _asset.cid})
    qc_table = pd.DataFrame(_rows)
    comparison_table = pd.DataFrame(
        [
            {
                "quantity": f"Post-QC cells, {row['condition']}",
                "paper": LIBRARIES[row["library"]]["paper_cells"],
                "source": "p. 8; Fig. 5A, Fig. S3",
                "this run": row["kept"],
                "difference": row["kept"] - LIBRARIES[row["library"]]["paper_cells"],
            }
            for _, row in qc_table.iterrows()
        ]
    )
    ambiguity_table = qc_table.assign(
        percent=(100 * qc_table.ambiguous / qc_table.input_cells).round(1)
    )[["library", "condition", "input_cells", "ambiguous", "percent"]]
    mo.vstack(
        [
            mo.md(
                """
                ## Comparison with the paper

                Page numbers are the preprint's (v4). A matching count shows the
                filters agree, not that the same cells were kept.

                **Fidelity note.** The authors assign each cell's replicate by its
                largest hashtag count (`max.col`) with no ambiguity threshold, and
                the paper states no rule (p. 18). This notebook does the same, so
                its counts match the paper's, and measures on its own input cells
                how many fail a stricter check: a largest count of at least 10,
                at least 3 times the second, and no tie. Those cells are kept.
                The QC limits are the authors' script's strict inequalities
                (p. 17 gives the ranges without saying whether the ends count).
                """
            ),
            mo.ui.table(comparison_table, selection=None),
            mo.md("### Cells failing the stricter hashtag check"),
            mo.ui.table(ambiguity_table, selection=None),
        ]
    )
    return comparison_table, qc_table


@app.cell
def _(result_assets):
    """Attribution, provenance and the versions this run used."""
    _versions = ", ".join(
        f"{p} {importlib.metadata.version(p)}"
        for p in ("stargazer-bio", "flyte", "anndata", "numpy", "pandas", "scipy")
    )
    _outputs = ", ".join(f"`{a.cid}`" for a in result_assets)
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
        terms; each of the six files is pinned by size and SHA256 in this
        notebook and recorded, with its URL, in the stored raw assets.

        **Reference.** The authors' Cell Ranger v7.2 counts, against the 10x
        Genomics mouse transcriptome probe set v1.0.1 (mm10-2020-A), as the
        [GEO sample records](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM8587221)
        describe it. Nothing is realigned here.

        **Authors' code.** [ChaudharyShweta/DM-TB-scRNA-seq](https://github.com/ChaudharyShweta/DM-TB-scRNA-seq/tree/d0b3d73f5418084614098151fc47b0b2d37b4945)
        at commit `d0b3d73` has no license file; its scripts were read for the
        QC limits and the replicate rule, and not copied.

        **This notebook** is an independent reanalysis, not endorsed by the
        authors. Subset: the two pooled libraries, all cells, the paper's QC
        only; no doublet step, which neither the paper nor the script describes.
        Filtered assets: {_outputs}.

        **Tools.** [Stargazer](https://github.com/StargazerBio/stargazer),
        [Flyte](https://flyte.org) and [anndata](https://anndata.readthedocs.io).
        Versions: {_versions}.
        Image: `{os.environ.get("STARGAZER_NOTEBOOK_IMAGE", "not a hosted pod")}`.

        **License.** This notebook's code is MIT licensed; the paper, the
        authors' code and the data keep their own terms.
        """
    )


if __name__ == "__main__":
    app.run()
