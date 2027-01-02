# Meniscus

Part of [Panbiota](https://github.com/openevidence/panbiota) — OpenEvidence's open-source computational biology stack.

**One count model for four single-cell RNA-seq preprocessing tasks: ambient RNA, doublets, a depth-corrected embedding with batch alignment, and denoising. Zero tuning knobs.**

https://github.com/user-attachments/assets/2ae559bc-5c40-446b-aaaa-2be35377599a

*Meniscus — Two droplets (4:50 explainer; [1080p60 MP4](https://github.com/openevidence/meniscus/releases/download/v0.4.0/MENISCUS_explainer_1080p60.mp4)).*

Standard single-cell pipelines chain together separate tools for ambient RNA removal, doublet detection, normalization with PCA, and batch integration or denoising. Each step has its own settings and passes its errors to the next step. Meniscus runs all four tasks inside one statistical count model on raw UMI counts.

<p align="center">
  <img src="https://raw.githubusercontent.com/openevidence/meniscus/main/figures/fig1_architecture_and_scaling.png" alt="Four separate preprocessing tools on top, and the single Meniscus model that covers their tasks below" width="100%">
</p>

## Installation

Install from PyPI, with support for `AnnData` and `.h5ad` files:

```bash
pip install 'meniscus-sc[anndata]'
```

On Linux this also brings PyTorch for NVIDIA graphics cards, 5.8 GiB in all. On a computer without one, the processor-only PyTorch takes 1.4 GiB:

```bash
pip install --extra-index-url https://download.pytorch.org/whl/cpu torch 'meniscus-sc[anndata]'
```

Meniscus runs on PyTorch (CPU or CUDA) and accepts `AnnData`, NumPy or SciPy sparse matrices, `.h5ad` files, 10x Cell Ranger folders and `.h5` files, and Panbiota `.pbx` archives (local paths or `https://` URLs). `AnnData`, `.h5ad`, 10x `.h5` files and the command line need the `anndata` extra; plain `pip install meniscus-sc` is enough for NumPy and SciPy matrices.

## Quick Start

```python
import anndata as ad
from meniscus import Meniscus

adata = ad.read_h5ad("raw_counts.h5ad")

model = Meniscus()
adata = model.fit_transform(adata, batch_key="batch")

# Project new cells onto the fitted reference without moving reference cells
query = model.transform(new_adata)

# Denoise expression counts for downstream gene analysis
denoised = model.denoise(adata, batch_key="batch")

# Only the embedding, without doublets and ambient RNA: much faster
Z = Meniscus().fit_embed(adata, batch_key="batch")

# Keep the fitted model inside the AnnData file
adata.uns["meniscus_model"] = model.to_arrays()
model = Meniscus.from_arrays(adata.uns["meniscus_model"])
```

You can also pass a file path or `.pbx` URL straight to any method, or run the command-line tool:

```bash
meniscus sample.pbx --out cleaned.h5ad --denoise
meniscus filtered_feature_bc_matrix/ --empty raw_feature_bc_matrix/ --out cleaned.h5ad --round-counts --threads 16
```

Empty droplets show what the ambient RNA is made of. Pass them as `empty_adata`, tagged with the same `sample_key` column as the cells so that every capture lane is cleaned with its own, or pass an unfiltered matrix, whose empty droplets are found and marked in `adata.obs["meniscus_is_empty"]`. Set `round_counts=True` for tools that need whole counts, such as DESeq2, and `Meniscus(n_threads=16)` to work on many lanes side by side.

`fit_transform` writes cleaned sparse counts to `adata.layers["meniscus_clean"]`, doublet probabilities and automatic calls to `adata.obs["meniscus_doublet_prob"]` and `adata.obs["meniscus_predicted_doublet"]`, removed and estimated ambient shares to `adata.obs["meniscus_ambient_fraction"]` and `adata.obs["meniscus_estimated_ambient_fraction"]`, droplet occupancy weights to `adata.obs["meniscus_occupancy"]`, and the batch-integrated embedding to `adata.obsm["X_meniscus"]`.

## Headline Results

The figure shows doublet detection, ambient RNA removal, the influence of sequencing depth, batch integration, and time and memory. All results are from the current version.

<p align="center">
  <img src="https://raw.githubusercontent.com/openevidence/meniscus/main/figures/fig_benchmarks.png" alt="Meniscus benchmark overview across doublets, ambient RNA removal, depth invariance, integration, and memory scaling" width="100%">
</p>

- **Doublet detection:** On ten datasets from one species with known doublets, Meniscus ranks doublets best of four tools (mean AUPRC 0.545; scDblFinder 0.490, Scrublet 0.386, DoubletFinder 0.361). With each tool's own threshold, scDblFinder does as well (mean F1 0.454, Meniscus 0.447). In four human–mouse mixtures scDblFinder ranks best (0.995 against 0.978), and the threshold of Meniscus is the most accurate (F1 0.913; next Scrublet, 0.855). A rerun with the same seed gives the same calls.
- **Ambient RNA removal:** Meniscus is cautious and removes only what is very likely ambient. In four tissues it keeps more than 99% of native marker counts and removes 10% to 30% of those found in the wrong cell type. Other tools remove as much or more (SoupX 23% to 48%, decontX 60% to 62%, scAR 49% to 82%) and mostly keep less (down to 98%, 96% and 87%). In a human–mouse mixture it removes 96% of wrong-species counts, scAR 99%.
- **Sequencing depth:** After cells are thinned to a third of their molecules, a linear probe cannot tell them from the others (mean AUROC 0.50, which is chance). A quadratic probe reaches 0.51 for cells in the fit and 0.53 for new ones.
- **Batch integration:** On seven open atlases of raw counts, the mean scIB score is 0.711. PCA of scaled data followed by Harmony scores higher (0.736, and higher on all seven), and Scanpy PCA without batch correction lower (0.581 unscaled, 0.628 scaled). Meniscus gives this integration in the same pass that cleans the counts and calls doublets; where integration alone matters, Harmony is the stronger choice today.
- **No false structure:** Simulated counts without cell types, ambient RNA or doublets lose no counts and give no doublets, and no component is found in noise with the depths of real blood cells, from 5,000 to 100,000 cells. Of 288 on/off matrices without structure, 5 show a component, all of them with 98% of entries filled.
- **Speed and memory:** On one L40S GPU, 119,000 cells take 4.9 minutes. An atlas of 1.26 million lupus blood cells, read from disk, takes 17 minutes and 18.2 GiB of GPU and host memory together. On eight processor threads, 300,000 simulated cells take 36 minutes and 10.5 GiB.

## How It Works

Meniscus fits a single Negative Binomial count model directly to raw molecules in five connected steps. First, it checks each sample for over-called empty droplets so that low-complexity background barcodes do not distort downstream estimates. Second, it estimates per-gene technical dispersion and uses a variance-stabilized spectral decomposition with exact parallel-analysis null draws to choose the latent dimension automatically. Third, it removes residual depth curvature through a closed-form acquisition-flow map and aligns batches with a harmonic ridge solver that keeps unique cell populations distinct. Fourth, it scores doublets by simulating realistic heterotypic mixtures inside each sample and fitting a calibrated positive-unlabeled classifier. Finally, it separates ambient RNA from native expression: ambient molecules are about as many in every droplet, whatever cell it holds, while native ones grow with the cell's depth. Counts are removed only if the ambient explanation is far likelier, so weak evidence leaves the data as they are.

## Scope and Limitations

- **Raw counts work best:** Meniscus expects raw integer UMI counts. If you pass log-normalized, scaled, or binary matrices, Meniscus emits a warning and protects your data against false edits, though count-physics separation is weaker than on raw counts.
- **Conservative ambient removal:** When a gene is broadly shared across all cell types, Meniscus preserves native counts rather than guessing, so `meniscus_ambient_fraction` reports the conservatively removed count share rather than total soup share.
- **Nearly pure samples:** Where one cell type makes up more than about 95% of a sample, its cells resemble the ambient RNA. In simulations they were sometimes marked as empty droplets, and doublets of two cell types were often missed. Check `meniscus_is_empty` before you drop droplets.
- **One gene in nearly every cell:** When a gene of a few cells makes up much of the ambient RNA, as *Ttr* does in some mouse brain samples, Meniscus can take it for RNA that every cell makes a little of, and leaves it in most cells.
- **Deep full-length counts:** On Smart-seq2 muscle, Meniscus keeps components that no cell-type label explains, and its integration score there is well below that of Harmony.
- **Continuous development:** Cells on the way between two cell types can look like doublets of both. In simulated paths without any doublet, 9% to 13% of cells were called. In other simulated paths, 13% to 15% of the cells were marked as empty droplets. Check both along a trajectory before you drop cells.
- **Cells of equal depth:** Ambient RNA is told from native RNA by how counts grow with depth. Where all cells have nearly the same depth (a spread of 5% or less, as after downsampling), none is removed, even with empty droplets.
- **Homotypic doublets:** Like all expression-based methods, Meniscus detects doublets formed from distinct cell states and cannot identify two identical cells from expression alone.

## Reproduce

```bash
python3 benchmarks/reproduce_public.py --quick --device cpu  # simulated data only, needs no AnnData
python3 benchmarks/reproduce_public.py --public-10x          # also a public 10x human-mouse mixture
python3 benchmarks/reproduce.py --all --data-dir ./data      # Meniscus on six public 10x datasets
```

[`reproduce_public.py`](https://github.com/openevidence/meniscus/blob/main/benchmarks/reproduce_public.py) checks simulated noise, planted ambient RNA and doublets, and repeatability, and exits with an error if one fails.

## Citation and License

- Full release notes and version-by-version benchmark tables live in [CHANGELOG.md](https://github.com/openevidence/meniscus/blob/main/CHANGELOG.md) and [GitHub Releases](https://github.com/openevidence/meniscus/releases).
- License: [MIT](https://github.com/openevidence/meniscus/blob/main/LICENSE) (`Copyright (c) 2026 Alexander Tarashansky, OpenEvidence`).

```bibtex
@software{tarashansky2026meniscus,
  author    = {Tarashansky, Alexander and {OpenEvidence}},
  title     = {Meniscus: Unified Count-Physics Preprocessing for Single-Cell RNA Sequencing},
  year      = {2026},
  publisher = {OpenEvidence},
  url       = {https://github.com/openevidence/meniscus},
  note      = {Corresponding author: OpenEvidence}
}
```
