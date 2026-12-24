# /// script
# requires-python = ">=3.14"
# dependencies = [
#   "stargazer-bio==2026.12.10", "marimo==0.26.1", "flyte==2.15.0",
#   "scanpy==1.13.0", "anndata==0.13.4", "numpy==2.5.5",
#   "pandas==3.1.1", "matplotlib==3.11.2",
# ]
#
# [tool.pixi.dependencies]
# python = "3.14.*"
#
# [tool.stargazer]
# owners = ["maintainers"]
# ///
"""Cells per library after the paper's QC, for the 14 dpf callus of GSE341264."""

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")

with app.setup:
    import asyncio
    import importlib.metadata
    import json
    import os
    import resource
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
    from stargazer.notebooks.ui import dispatch, run_location
    from stargazer.utils import temp_dir
    from stargazer.utils.fetch import RemoteFile, fetch_remote, geo_supplementary_url

    main_name = "Cx3cr1 fracture callus"
    main_description = "Cells per library after the paper's QC, five 14 dpf calluses."

    # Every pod imports this notebook on one image, pinned by digest and built
    # with stargazer-bio 2026.12.10. Memory is the peak resident set measured on the tenant (library
    # 1.8 to 2.6 GiB, QC 1.0 to 1.4 GiB) with headroom. CPU was measured
    # locally on the largest library: the GEO download averages 0.1 core,
    # parsing and storing 1.1, QC 0.9, so one CPU serves. The run task only
    # waits on other pods, so it stays small.
    callus_image = flyte.Image.from_base(
        "791359099513.dkr.ecr.us-west-2.amazonaws.com/union/stargazerbio"
        "@sha256:1cc2323770b140381808ba5ff16f35b0f5a7da1b4254d944597096cf79e76871"
    )
    callus_library_env = flyte.TaskEnvironment(
        name="cx3cr1-callus-library",
        image=callus_image,
        resources=flyte.Resources(cpu=1, memory="4Gi"),
        env_vars=STARGAZER_ENV_VARS,
        secrets=STARGAZER_SECRETS,
    )
    callus_run_env = flyte.TaskEnvironment(
        name="cx3cr1-callus-run",
        image=callus_image,
        resources=flyte.Resources(cpu=1, memory="1Gi"),
        env_vars=STARGAZER_ENV_VARS,
        secrets=STARGAZER_SECRETS,
        depends_on=[callus_library_env],
    )

    # The five 14 dpf libraries of GSE341264 (GEO sample titles: "Tomato+
    # saline control" and "Tomato+ Diphtheria Toxin depleted"). The paper's
    # Control 1-3 and Depleted 1-2 are matched to them by order and by cell
    # count (inferred). `paper_cells` is the paper's post-QC count (Table S9,
    # p. 45).
    LIBRARIES = {
        "GSM9903038": {"name": "7_D14_CN1", "group": "control", "paper_cells": 12244},
        "GSM9903039": {"name": "8_D14_CN2", "group": "control", "paper_cells": 16447},
        "GSM9903040": {"name": "9_D14_CN3", "group": "control", "paper_cells": 11605},
        "GSM9903041": {"name": "10_D14_DT1", "group": "depleted", "paper_cells": 9840},
        "GSM9903042": {"name": "11_D14_DT2", "group": "depleted", "paper_cells": 10138},
    }
    # Accession, file suffix, size in bytes and SHA256 of each complete GEO
    # file, measured on 2026-12-09.
    INPUT_TABLE = """
    GSM9903038 barcodes.tsv.gz 67298 8b5296bb35eca21b59431e30df86abf78488498285788f41ff4aa7ab3b75e3bc
    GSM9903038 features.tsv.gz 304337 29754f167bd940fe55858120ad7b89262c8e30f0bd4974883f770a223b39e78d
    GSM9903038 matrix.mtx.gz 112796061 600ad4525a43c0c1c600702e71fa36b83d759792957f972468fa0f4b76777d80
    GSM9903039 barcodes.tsv.gz 95701 2dfabc860b747a889199f77ac7da3479f38a29e59b37f630d95416b569f80f33
    GSM9903039 features.tsv.gz 304337 7cfe40612ef180f85a459faea49800489b1fd9c498811b4fb0c75d3106d4a822
    GSM9903039 matrix.mtx.gz 142200243 037f8a049734b57e11212606a5f373e0cf192e89aab9283e9c19201df718ad3b
    GSM9903040 barcodes.tsv.gz 69833 c9b254cd04cdb4886d31a41c72aa09b2d85b29adf3313cf5ed66cd9e7cd8a4e9
    GSM9903040 features.tsv.gz 304337 4ee996713b5b26080e6fa7bc2c25105884ebe866cd69d45db8c8e365f788a583
    GSM9903040 matrix.mtx.gz 106883622 529ce24bb23b3d1cc1a05b5d5ec8676c063924428ffc568eefe86052ace364a6
    GSM9903041 barcodes.tsv.gz 58349 dd6477202d8e7d8bcd416c4fb60060c0c9f4f6fb2b4c8d374d7677fe54007c5e
    GSM9903041 features.tsv.gz 304337 48f88cc14923efa58f47988400037f8a1cc963ebab4c17505ab91ca5665c09ac
    GSM9903041 matrix.mtx.gz 90711955 4521766a51dc5d1098e0c2fd71ee59876879848144329bccd8d8a48add0aa674
    GSM9903042 barcodes.tsv.gz 58240 d5fa4624f860e62fc3f687158842976671bcfa980cc77bace067cf3ea553db4e
    GSM9903042 features.tsv.gz 304337 6987071f52e08fac3c9ba86a846ce1aaab9b44d340e1e48506c85d2d90733f0c
    GSM9903042 matrix.mtx.gz 96838917 7f869907c4e51ebc26bf25762d2afe08414029cc2ba0cff9efff786197344c95
    """
    PINNED = {
        (accession, suffix): (int(size), sha256)
        for accession, suffix, size, sha256 in (
            row.split() for row in INPUT_TABLE.strip().splitlines()
        )
    }
    INPUT_BYTES = sum(size for size, _ in PINNED.values())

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
    MAX_PARALLEL = 3
    # The paper's totals (p. 5, p. 6): all five libraries, and the three controls.
    PAPER_TOTAL_CELLS = 60274
    PAPER_TDTOMATO_POSITIVE = 4572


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
    the complexity score the paper's `> 0.80` threshold names (inferred; the
    methods print log10(genes / UMI), which is never above 0).
    """
    total = np.asarray(counts.X.sum(axis=1)).ravel()
    genes = np.asarray((counts.X > 0).sum(axis=1)).ravel()
    mt = counts.var_names.str.startswith("mt-")
    hb = counts.var_names.str.contains(r"^Hb[^(p)]")
    if not mt.any():
        raise ValueError("No mouse mt- symbols found; check the feature annotation")
    denominator = np.maximum(total, 1)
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
                total > 1,
                np.log10(np.maximum(genes, 1)) / np.log10(np.maximum(total, 2)),
                0.0,
            ),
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
    Only a missing library is fetched from GEO: three files, each checked
    against its pinned size and SHA256 by `fetch_remote`, read with their
    original gene symbols and Ensembl IDs, and stored with their source URLs
    and checksums in `uns`. Counts are checked to be non-negative integers.
    Cache is disabled because the output depends on what the store holds, not
    only on the accession. Runs on `callus_library_env` (the Matrix Market
    file is decompressed and parsed in memory; peak 1.8 to 2.6 GiB).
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
    fetched = await asyncio.gather(
        *(
            fetch_remote(
                RemoteFile(
                    geo_supplementary_url(accession, prefix + suffix), size, sha256
                ),
                directory,
            )
            for (acc, suffix), (size, sha256) in PINNED.items()
            if acc == accession
        )
    )
    counts = sc.io.read_10x_mtx(
        directory, prefix=prefix, var_names="gene_symbols", gex_only=True
    )
    counts.var_names_make_unique()
    if (counts.X.data < 0).any() or (counts.X.data != np.floor(counts.X.data)).any():
        raise ValueError("Expected non-negative integer counts")
    counts.var = counts.var[["gene_ids"]].rename(columns={"gene_ids": "gene_id"})
    counts.obs_names = accession + ":" + counts.obs_names
    counts.uns["callus_input_json"] = json.dumps(
        {
            "geo": "GSE341264",
            "accession": accession,
            "library": meta["name"],
            "group": meta["group"],
            "reference": "mm39_tdTomato-wpre (GEO sample processing)",
            "files": [
                {"url": f.url, "bytes": f.bytes, "sha256": f.sha256} for f in fetched
            ],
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
    counts. The audit rides in the stored asset's `uns["callus_qc_json"]`: the
    input cells, how many each filter rejects alone (they overlap), the cells
    kept, the cells kept without the complexity filter, and the kept cells
    with at least one UMI of the tdTomato reporter (the paper's tdTomato+,
    p. 5, without SoupX). Stored as a `qc_filtered` `AnnData` with the raw
    asset as its source. Cached: the output is fixed by the raw asset. Runs on
    `callus_library_env` (one library in memory).
    """
    counts = ad.read_h5ad(await raw.fetch())
    if "tdTomato" not in counts.var_names:
        raise ValueError("Feature tdTomato missing from the counts")
    passes = paper_qc_passes(cell_metrics(counts))
    keep = passes.all(axis=1).to_numpy()
    tdtomato = np.asarray(counts[:, "tdTomato"].X.todense()).ravel()
    meta = LIBRARIES[raw.sample_id]
    audit = {
        "group": meta["group"],
        "input_cells": int(counts.n_obs),
        **{f"fail_{name}": int((~passes[name]).sum()) for name in passes},
        "kept": int(keep.sum()),
        "kept_without_complexity": int(
            passes.drop(columns="complexity").all(axis=1).sum()
        ),
        "tdtomato_positive": int((tdtomato[keep] >= 1).sum()),
    }
    filtered = counts[keep].copy()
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
        f"tdTomato+ {audit['tdtomato_positive']}, "
        f"peak memory {peak_memory_mib()} MiB"
    )
    return result


@app.function
@callus_run_env.task(cache="disable")
async def analyze_callus() -> list[AnnData]:
    """The whole analysis as one run: each library resolved, then filtered.

    The parent workflow the notebook submits. Each of the five libraries
    resolves from the store or from GEO (`prepare_callus_library`) and passes
    through the paper's filters (`paper_qc_callus_library`), at most
    `MAX_PARALLEL` libraries at once. Returns the five `qc_filtered` assets in
    the order of `LIBRARIES`; each carries its audit. Cache is disabled: the
    libraries resolve from the store by name, so its inputs don't capture what
    it will do; its cacheable child skips work whose inputs haven't changed.
    Runs on `callus_run_env` (1 CPU, 1 GiB), small so the children's pods fit
    beside it.
    """
    gate = asyncio.Semaphore(MAX_PARALLEL)

    async def one_library(accession: str) -> AnnData:
        async with gate:
            raw = await prepare_callus_library(accession=accession)
            return await paper_qc_callus_library(raw=raw)

    return list(await asyncio.gather(*(one_library(a) for a in LIBRARIES)))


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
    from three saline controls and two with diphtheria toxin depletion.

    **Result reproduced.** The cells each library keeps after the paper's
    filters (Table S9, p. 45; 60,274 in all, p. 5) and the tdTomato+ cells among
    the three controls (4,572, p. 6), set against the paper's counts below.

    **Run.** One parent run (`analyze_callus`): each of the five libraries
    resolves from the asset store, or downloads from GEO ({INPUT_BYTES:,} bytes
    in 15 pinned files), and passes through the paper's cell filters, per library
    on its unmodified counts. Clustering, annotation, the 17-population map,
    SoupX and every downstream analysis of the paper, and the six 7 dpf
    libraries of the series, are outside this notebook. Input is GEO's Cell
    Ranger filtered matrices; the hemoglobin gene pattern is Seurat's usual
    `^Hb[^(p)]`, which the paper does not give.
    """)


@app.cell
def _():
    # A headless render of a finished run: marimo export html ... -- --run-name <run>
    where = run_location()
    run_button = mo.ui.run_button(label="Download and filter the five libraries")
    # Explicit opt-in for a reproducible headless run: marimo export html ... -- --run
    headless_run = mo.cli_args().get("run") in ("", True) or bool(
        mo.cli_args().get("run-name")
    )
    mo.vstack([where, run_button])
    return headless_run, run_button, where


@app.cell
async def _(headless_run, run_button, where):
    """Submit the analysis and wait for its five filtered libraries.

    `analyze_callus` is the one Flyte task this notebook submits; it calls the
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
        result_assets = await dispatch(where, analyze_callus)
    return (result_assets,)


@app.cell
async def _(result_assets):
    _rows = []
    for _asset in result_assets:
        _filtered = ad.read_h5ad(await _asset.fetch(), backed="r")
        _audit = json.loads(_filtered.uns["callus_qc_json"])
        _filtered.file.close()
        _rows.append(
            {
                "library": _asset.sample_id,
                "name": LIBRARIES[_asset.sample_id]["name"],
                **_audit,
                "cid": _asset.cid,
                "source_cid": _asset.source_cid,
            }
        )
    qc_table = pd.DataFrame(_rows)
    _control = qc_table[qc_table.group == "control"]
    comparison_table = pd.DataFrame(
        [
            *(
                {
                    "quantity": f"Post-QC cells, {row['name']}",
                    "paper": LIBRARIES[row["library"]]["paper_cells"],
                    "source": "Table S9, p. 45",
                    "this run": row["kept"],
                    "difference": row["kept"]
                    - LIBRARIES[row["library"]]["paper_cells"],
                }
                for _, row in qc_table.iterrows()
            ),
            {
                "quantity": "Post-QC cells, five libraries",
                "paper": PAPER_TOTAL_CELLS,
                "source": "p. 5",
                "this run": qc_table.kept.sum(),
                "difference": qc_table.kept.sum() - PAPER_TOTAL_CELLS,
            },
            {
                "quantity": "tdTomato+ cells, three controls (at least 1 UMI)",
                "paper": PAPER_TDTOMATO_POSITIVE,
                "source": "p. 6",
                "this run": _control.tdtomato_positive.sum(),
                "difference": _control.tdtomato_positive.sum()
                - PAPER_TDTOMATO_POSITIVE,
            },
        ]
    )
    mo.vstack(
        [
            mo.md(
                """
                ## Comparison with the paper

                Page numbers are the preprint's (v1). A matching count shows the
                filters agree, not that the same cells were kept.

                **Fidelity note.** The methods write the complexity filter as
                log10(genes/count) > 0.80 (p. 23), which no cell can pass: genes
                never exceed counts, so the value is never above 0. It is applied
                here as log10(genes) / log10(UMI) > 0.80 (inferred), the
                conventional novelty score. This is the one deviation that moves
                these counts; the QC table shows how many cells fail each filter
                and how many are kept without the complexity rule. tdTomato+ is
                at least one UMI of the reporter, as in the paper, without its
                SoupX correction.
                """
            ),
            mo.ui.table(comparison_table, selection=None),
            mo.md(
                "### Cells per filter\n\nFailures overlap, so they exceed the cells removed."
            ),
            mo.ui.table(qc_table.drop(columns=["cid", "source_cid"]), selection=None),
        ]
    )
    return comparison_table, qc_table


@app.cell
def _(comparison_table):
    _libraries = comparison_table.iloc[:5]
    _figure, _axis = plt.subplots(figsize=(7, 3.5), dpi=80)
    _positions = np.arange(len(_libraries))
    _axis.bar(_positions - 0.2, _libraries.paper, 0.4, label="paper (Table S9)")
    _axis.bar(_positions + 0.2, _libraries["this run"], 0.4, label="this run")
    _axis.set_xticks(
        _positions, [q.split(", ")[1] for q in _libraries.quantity], rotation=20
    )
    _axis.set_ylabel("cells after QC")
    _axis.legend(frameon=False)
    _figure.tight_layout()
    mo.vstack(
        [
            mo.md(
                "### Cells kept per library\n\nEach pair of bars is one library: the "
                "paper's post-QC count beside this run's, from the table above. Bars "
                "of equal height mean the filters kept the same number of cells."
            ),
            mo.mpl.interactive(_figure),
        ]
    )


@app.cell
def _(result_assets):
    """Attribution, provenance and the versions this run used."""
    _versions = ", ".join(
        f"{p} {importlib.metadata.version(p)}"
        for p in ("stargazer-bio", "flyte", "scanpy", "anndata", "numpy", "pandas")
    )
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
        notebook and recorded, with its URL, in the stored raw assets.

        **Reference.** The authors' Cell Ranger v8.0.1 counts, against mouse
        [GRCm39 (mm39)](https://www.ncbi.nlm.nih.gov/datasets/genome/GCF_000001635.27/)
        with a tdTomato-WPRE reporter sequence added (`mm39_tdTomato-wpre`, as
        the GEO sample records describe it). Nothing is realigned here.

        **Authors' code.** The paper reports no original code, so none was
        used; the methods are implemented from its text.

        **This notebook** is an independent reanalysis, not endorsed by the
        authors. Subset: the five 14 dpf libraries, all cells, the paper's
        filters only. Filtered assets: {_outputs}.

        **Tools.** [Stargazer](https://github.com/StargazerBio/stargazer),
        [Flyte](https://flyte.org), [scanpy](https://scanpy.readthedocs.io) and
        [anndata](https://anndata.readthedocs.io). Versions: {_versions}.
        Image: `{os.environ.get("STARGAZER_NOTEBOOK_IMAGE", "not a hosted pod")}`.

        **License.** This notebook's code is MIT licensed; the paper and the
        data keep their own terms.
        """
    )


if __name__ == "__main__":
    app.run()
