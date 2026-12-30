# Meniscus

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/meniscus/blob/main/paper/MENISCUS.pdf)

**One count-physics model that replaces four separate single-cell RNA-seq preprocessing tools, with zero tuning knobs.**

https://github.com/user-attachments/assets/2ae559bc-5c40-446b-aaaa-2be35377599a

*Meniscus — Two droplets (4:50 explainer; [1080p60 MP4](https://github.com/openevidence/meniscus/releases/download/v0.4.0/MENISCUS_explainer_1080p60.mp4)).*

Standard single-cell pipelines chain together separate tools for ambient RNA removal, doublet detection, normalization with PCA, and batch integration or denoising. Each step has its own settings and passes its errors to the next step. Meniscus runs all four tasks inside one statistical count model on raw UMI counts.

<p align="center">
  <img src="figures/fig1_architecture_and_scaling.png" alt="Meniscus unified count-physics overview and runtime scaling" width="100%">
</p>

## Installation

Install the pure-Python package from PyPI:

```bash
pip install meniscus-sc
```

Meniscus runs on PyTorch (CPU or CUDA) and accepts `AnnData`, NumPy or SciPy sparse matrices, `.h5ad` files, 10x Cell Ranger folders and `.h5` files, and Panbiota `.pbx` archives (local paths or `https://` URLs) with no extra required dependencies.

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
denoised = model.denoise(adata)
```

You can also pass a file path or `.pbx` URL straight to any method, or run the command-line tool:

```bash
meniscus sample.pbx --out cleaned.h5ad --denoise
meniscus filtered_feature_bc_matrix/ --empty raw_feature_bc_matrix/ --out cleaned.h5ad --round-counts --threads 16
```

Empty droplets show what the ambient RNA is made of. Pass them as `empty_adata`, tagged with the same `sample_key` column as the cells so that every capture lane is cleaned with its own, or pass an unfiltered matrix, whose empty droplets are found and marked in `adata.obs["meniscus_is_empty"]`. Set `round_counts=True` for tools that need whole counts, such as DESeq2, and `Meniscus(n_threads=16)` to work on many lanes side by side.

`fit_transform` writes cleaned sparse counts to `adata.layers["meniscus_clean"]`, doublet probabilities and automatic calls to `adata.obs["meniscus_doublet_prob"]` and `adata.obs["meniscus_predicted_doublet"]`, removed and estimated ambient shares to `adata.obs["meniscus_ambient_fraction"]` and `adata.obs["meniscus_estimated_ambient_fraction"]`, droplet occupancy weights to `adata.obs["meniscus_occupancy"]`, and the batch-integrated embedding to `adata.obsm["X_meniscus"]`.

## Headline Results

The figure below summarizes current benchmarks across real doublet datasets, real multi-lineage tissues and species mixtures, depth-thinning invariance checks, multi-batch integration atlases, and GPU or CPU memory scaling.

<p align="center">
  <img src="figures/fig_benchmarks.png" alt="Meniscus benchmark overview across doublets, ambient RNA removal, depth invariance, integration, and memory scaling" width="100%">
</p>

- **Doublet detection:** Across fifteen real ground-truth doublet datasets, Meniscus averages 0.847 AUROC, 0.629 AUPRC, and 0.549 automatic F1, with zero false doublets on the Human–mouse 12k singlet-only control (19 on Human–mouse 10k) and zero same-seed repeat flips.
- **Ambient RNA removal:** With empty droplets supplied, Meniscus removes 25% to 33% of off-target marker counts in real same-species tissues and 84% to 92% in cross-species mixtures (81% to 94% de novo, abstaining on Brain E18 without empty droplets), while keeping over 99% of native marker expression.
- **Depth invariance:** After three-fold random binomial thinning across six cohorts, the linear depth probe sits at chance (0.50 mean AUROC) and the mean quadratic probe drops to 0.53 refit and 0.54 inductive (remaining 0.56 to 0.62 on Mouse heart 10k and Human–mouse 10k).
- **Batch integration and denoising:** Across seven clean-count multi-batch atlases, Meniscus averages 0.727 overall scIB integration score compared with 0.581 for standard Scanpy PCA, and it improves held-out Poisson deviance over raw counts, MAGIC, and scVI.
- **Null safety and scale:** Structureless Poisson, depth-gradient, heavy-noise, log-normalized, and binary null matrices produce zero false doublets and zero false ambient removal. Bounded sparse storage keeps six-tissue mean combined host and GPU memory at 15.2 GiB on an L40S GPU (55.6 GiB on the Lupus PBMC 111k multi-batch atlas) and fits a simulated 300,000-cell by 4,096-gene matrix on an eight-thread CPU in 23 minutes using 9.0 GiB of RAM.

<p align="center">
  <img src="figures/fig3_integration_and_denoising.png" alt="Meniscus batch integration, denoising accuracy, and reference transfer safety" width="100%">
</p>

## How It Works

Meniscus fits a single Negative Binomial count model directly to raw molecules in five connected steps. First, it checks each sample for over-called empty droplets so that low-complexity background barcodes do not distort downstream estimates. Second, it estimates per-gene technical dispersion and uses a variance-stabilized spectral decomposition with exact parallel-analysis null draws to choose the latent dimension automatically. Third, it removes residual depth curvature through a closed-form acquisition-flow map and aligns batches with a harmonic ridge solver that keeps unique cell populations distinct. Fourth, it scores doublets by simulating realistic heterotypic mixtures inside each sample and fitting a calibrated positive-unlabeled classifier. Finally, it separates ambient RNA from native expression by comparing depth-independent background growth against native cell-type expression, preserving native molecules whenever evidence is weak.

## Scope and Limitations

- **Raw counts work best:** Meniscus expects raw integer UMI counts. If you pass log-normalized, scaled, or binary matrices, Meniscus emits a warning and protects your data against false edits, though count-physics separation is weaker than on raw counts.
- **Conservative ambient removal:** When a gene is broadly shared across all cell types, Meniscus preserves native counts rather than guessing, so `meniscus_ambient_fraction` reports the conservatively removed count share rather than total soup share.
- **Homotypic doublets:** Like all expression-based methods, Meniscus detects doublets formed from distinct cell states and cannot identify two identical cells from expression alone.

## Reproduce

```bash
python3 benchmarks/reproduce.py --quick                  # self-contained 5-null & invariance check
python3 benchmarks/reproduce.py --all --data-dir ./data  # full public 10x / GEO / Zenodo suite
```

## Citation and License

- Full release notes and version-by-version benchmark tables live in [CHANGELOG.md](CHANGELOG.md) and [GitHub Releases](https://github.com/openevidence/meniscus/releases).
- License: [MIT](LICENSE) (`Copyright (c) 2026 Alexander Tarashansky, OpenEvidence`).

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
