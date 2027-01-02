# Changelog

## v0.24.1 (2027-01-01)

### Fixed
- **Empty droplets in unfiltered matrices.** v0.24.0 split the droplets of a sample once, which told barcodes with a stray molecule from all others, and kept 76,000 to 94,000 barcodes as cells. The droplets that are kept are now split again until all of them stay. In five unfiltered 10x samples, 93% to 99% of the barcodes that are kept are cells by Cell Ranger's call (1% to 13% before), and 95% to 100% of its cells are kept.
- **Time and memory on unfiltered matrices.** `heart_1k_v3`, with 329,000 barcodes, takes 1.6 minutes on 16 threads instead of 64, and 4.8 GiB instead of 24.4.
- **The embedding was fitted on empty droplets, too.** With 6,000 empty droplets beside 1,222 blood cells, 89% instead of 84% of nearest neighbours have the same cell type, as many as without them. Cell types were told from marker genes.
- **Doublets in unfiltered matrices.** Each empty droplet counted as a small part of a cell, and together they outweighed the cells. In `heart_1k_v3` no doublet was called, where 67 to 80 are called among its filtered cells. Doublets are now scored among the cells alone, and 66 to 108 are called.
- **Samples with cells of two depths,** such as two batches, could lose the shallow ones as empty droplets. In 128 simulated samples the worst loss is 1.5% of the cells (23.8% before).
- **New cells** are compared by `transform()` with the cells of the fitted data, no longer with its empty droplets, and batches are aligned by the cells alone.

### Weaker than v0.24.0
- **Recall:** up to 5.3% of the cells in the unfiltered samples are marked as empty, most of them with few molecules. Check `meniscus_is_empty` if small cells matter to you.
- **Very shallow cells:** where half the cells of a cord blood sample were thinned to about 100 molecules, 45% of all cells are marked as empty (none before). Of 40 datasets thinned in this way, 17 lost more than a tenth of their cells before, and 18 do now.

### Known limits
- Soup in a human-mouse mixture can look like cells: of 40,000 empty droplets beside 11,165 cells, 763 are kept, as before.
- In simulated paths between two cell types, 13% to 15% of the cells are marked as empty, as before.
- With several batches, `transform()` does not place the cells of the fitted data exactly where the fit put them. In a simulated sample of two batches they are off by at most 0.04% of the largest coordinate, with or without empty droplets (0.3% with them before). With one batch there is no difference.

Data in which no droplet is marked as empty give the same results as in v0.24.0.

## v0.24.0 (2026-12-31)

### Added
- `fit_embed()` also takes `batch_key=`, as `fit_transform()` does, and `denoise()` works after `fit_embed()`.
- Counts in `adata.raw` are found in `AnnData` objects as they were in `.h5ad` files.
- `benchmarks/reproduce_public.py` checks an installed copy on simulated data and needs no AnnData.

### Fixed
- **Heavy ambient RNA was missed.** Where 40% of all RNA was ambient, nothing was removed, because ambient RNA makes cell types look alike and they were taken for one. Now 99.8% is removed in three simulated samples of three cell types, and 88% of native RNA is kept.
- **Empty droplets shared by several lanes.** Given empty droplets whose RNA does not fit a sample, cleaning nearly stopped (9% of ambient RNA removed in six simulated lanes, now 95%). They are now used only if they explain the cells better than the cells themselves do.
- **Cells marked as empty droplets.** In simulated noise 27% of cells were marked, now none. Most RNA of the deeper droplets must now lie in droplets that each show they hold a cell. Four unfiltered 10x samples and some 40 other datasets give the same marks as before.
- **Components in noise.** In 60,000 cells of noise with the depths of blood cells 2 components were found, now none. The largest component that chance makes was not searched far enough.
- **A crash on unfiltered matrices** with many cell types and more than one thread ("Pivots given to lu_solve must all be greater or equal to 1").
- Repeated GPU runs give no more warnings from `torch.use_deterministic_algorithms`.
- A cell without a single detected gene in on/off data is placed by `transform()` where the fit put it.
- `save("model.v1")` keeps its name and adds `.npz`. Missing batch names, one-dimensional arrays and negative counts are refused with a clear message.
- `meniscus_estimated_ambient_fraction` includes molecules swapped between droplets, so it is no longer smaller than what is removed.
- **Command line:** `--version` and `--help` no longer load PyTorch. Wrong options, missing files, unwritable outputs, `-o -` and `.gz` outputs are refused before any work, with exit status 2 and one line. `--denoise` and `--denoise-sparse` exclude each other.
- **Threads:** in a container, no more threads are started than it may use, and small matrices use one. On a busy machine threads had waited for each other for minutes.

### Changed
- One strongly expressed gene no longer splits a cell type. Of two mouse brain samples, 60–83% of cells still carry *Ttr* after cleaning (58–95% before).
- With empty droplets, Brain E18 loses 10% of off-target markers instead of 8%.

### Slower or weaker than v0.23.0
- **Ambient RNA:** the human-mouse 10k mixture loses 95.8% instead of 96.8% of wrong-species counts.
- **Nearly pure samples:** earlier versions marked most cells of the main type as empty, and doublets of two types stood out against the rest. Now those cells are kept, and where one type is 96% of 100,000 simulated cells, F1 for such doublets falls from 1.00 to 0.36; where it is 85%, from 0.99 to 0.96.
- **Doublets:** in human-mouse 10k the AUPRC falls from 0.984 to 0.968. Means over 15 datasets change by at most 0.001.
- **Time:** ambient RNA is searched for from two starting points. On a GPU, Brain E18 takes 39 s instead of 26 s and 111,000 lupus cells 183 s instead of 140 s; on 60 threads, 32 samples take 105 s instead of 80 s. The embedding alone takes 20 s for the lupus cells as before, but 30 s instead of 25 s for 30,000 simulated cells on eight threads.

## v0.23.0 (2026-12-31)

### Added
- `Meniscus.fit_embed()` and `meniscus.embed()`: the embedding alone, `(cells, components)` in float32, from a sparse or dense matrix, `AnnData`, a backed `.h5ad`, `.pbx`, or 10x files. It leaves out doublets and ambient RNA (20 s on 111,000 lupus PBMC on a GPU, where the whole v0.22.0 fit takes 155 s; 23 s for 30,000 simulated cells on eight processor threads).
- `Meniscus.to_arrays()` and `Meniscus.from_arrays()`: a fitted model as plain arrays, which can be kept in `adata.uns`.

### Changed
- **No caps on cells, genes or cell types.** All droplets serve as the reference for doublets (40,000 before), more than 12 cell types judge the ambient RNA, more than 128 components are kept, and the null is drawn for every cell (15,000 before).
- **Cell types are told apart by the noise that their molecules make.** The limit was wrong for two groups of very different size, so that a small cell type was joined with another one and its cells were called doublets. In a brain sample (SRR38212705, four seeds) wrongly called T cells fall from 7–16 to 6–8 of 35, and B cells from 5–8 to 2 of 16.
- **The ambient step is rewritten.** Brain E18 without empty droplets is now cleaned (6% of off-target markers; 0% before), and hashed cord blood loses 88% instead of 63% of its mouse RNA.
- **The embedding corrects sequencing depth by a law for genes that are on or off.** In this version, cells thinned to a third of their molecules are harder to spot with a quadratic probe (mean AUROC 0.529 to 0.505). Models saved by earlier versions keep the law they were fitted with.
- **A component must stand out from chance by an amount that shrinks with the size of the data**, not by 8% at any size. On 111,000 lupus cells 91% instead of 88% of nearest neighbours have the same cell type. On/off (0/1) data and the first component keep the 8%.
- **Memory:** GPU and host memory together fall from 15.2 to 12.1 GiB on average over six samples. 1.26 million cells, read from disk, take 16 minutes and 18.3 GiB.
- **Many samples on processors:** 119,000 cells in eight samples take 41% less time on eight threads, and 32 samples 80 s instead of 392 s on 60.

### Fixed
- On/off data without structure showed components in all of 288 simulated matrices. Now 5 do, all with 98% of their entries filled.

### Slower or weaker than v0.22.0
- **Batch integration:** the mean scIB score falls from 0.727 to 0.711 on seven atlases of raw counts, and from 0.698 to 0.684 on all nine. Smart-seq2 muscle loses most (0.781 to 0.705). PCA of scaled data followed by Harmony scores 0.736 and 0.705, higher than either version.
- **Ambient RNA:** with empty droplets, Brain E18 loses 8% of off-target markers instead of 33%, PBMC 5' 18% instead of 29%, and the 1k human-mouse mixture 79% instead of 84% of wrong-species counts. When 5% and 15% more soup are added to brain, 71% and 84% of it is found (131% and 105% before, which is too much), and 78% and 61% in heart (90% and 84% before).
- **Doublets:** mean F1 on 15 datasets is 0.545 instead of 0.549, and 0.240 instead of 0.274 in one HMEC sample. In one sample of T cells and microglia (SRR32922138) 16 of 196 T cells are wrongly called doublets, where 8–10 were. Of 54,000 single cells in a simulated sample of six types 146 are called doublets instead of 95; of 90,000, nearly all of one type, 4 instead of 35.
- **One large sample on processors:** 100,000 cells take 38% more time and 300,000 cells 19% more (10.1 GiB instead of 10.5), since the null has all cells. The command line needs 1.7 GiB instead of 1.1 to denoise 100,000 cells.
- **GPU time:** a 69,000-gene mixture takes 60 s instead of 49 s, and 119,000 cells in eight samples 280 s instead of 255 s.

## v0.22.0 (2026-12-29)

- **Rare-cell-type doublet fix:** Fixed false-positive doublet calls on pure rare cell types by clustering core lineages on unit-sphere directions and importance-weighting cross-cluster synthetic pairs; barnyard and species-only F1 dip slightly as genuine same-species doublets are also detected.
- **Per-lane and automatic empty-droplet decontamination:** `empty_adata` is now matched per lane via `sample_key` and aligned by Ensembl `gene_id` or `var_names`, warning and falling back to de novo estimation when a lane lacks empty barcodes. On unfiltered matrices with at least `10` detected empty droplets and no external `empty_adata` or `empty_profile`, Meniscus now automatically uses those droplets for ambient removal and exposes `obs['meniscus_is_empty']` (with higher recall and a slight F1 dip on one unfiltered cohort).
- **Exact integer count rounding:** Added `round_counts=True` for deterministic stochastic rounding to `int32`, preserving exact per-cell expected counts for downstream integer-count tools such as DESeq2, edgeR, and scVI.
- **CPU parallelism, speed, and thread-limit safety:** Added `Meniscus(n_threads=...)` and CLI `--threads` to parallelize multi-sample occupancy, doublet, and ambient stages, along with CPU cache tiling in ambient removal that cuts multi-channel CPU wall time by `33.5%` and lowers peak memory without changing results. CPU thread budgets now clamp to `OMP_THREAD_LIMIT` when set, preventing silent row-zeroing in PyTorch `torch.sparse.mm` on thread-capped environments.
- **Direct Cell Ranger inputs, backed `.h5ad` parity, and CLI overwrite:** Added direct support for Cell Ranger MEX folders (`matrix.mtx[.gz]`) and `.h5` files alongside `.h5ad` and `.pbx`. Backed `.h5ad` fits now match in-memory results with clean `write_h5ad()` round-trips, and `meniscus --denoise` safely overwrites pre-existing `layers["meniscus_denoised"]`.

## [0.21.0] - 2026-12-29

- **Estimated ambient fraction:** Added `adata.obs["meniscus_estimated_ambient_fraction"]` (dict key `"estimated_ambient_fraction"`) for the model-expected soup share, with exact `0.0` on zero-UMI barcodes, alongside the existing `adata.obs["meniscus_ambient_fraction"]`.
- **Linear-normalized inputs:** Automatically detects and inverts exact per-cell `float32` linear normalization (such as unlogged `normalize_total`) across `fit_transform()`, `transform()`, `denoise()`, `denoise_iter()`, and backed `.h5ad` inputs, preserving the caller's output units without applying recovery to raw integer, fractional-EM, `log1p`, or PCR matrices.
- **Doublet numerical stability:** Switched the depth-richness quadratic fit in doublet detection to a centered, scaled `float64` basis for both observed and synthetic doublets, improving numerical conditioning on deep-UMI cells.
- **Fractional EM count matrices:** Unblocked positive near-integer fractional EM and UMI-collision-corrected count matrices (such as `alevin-fry` and `STARsolo EM`) while continuing to reject `log1p`, binary, TF-IDF, and FPKM non-count matrices.
- **PBX handling fixes:** Eliminated a pandas `3.1` `Pandas4Warning` in `.pbx` handling, enforced 1-D categorical validation, and wrapped corrupt category or length descriptors in `PbxError`.

## [0.20.0] - 2026-12-29

- **Native PBX reader:** Added a zero-dependency Panbiota PBX v1 (`.pbx`) reader (`read_pbx`, `PbxReader`, `PbxError`, `is_pbx_source`) supporting local paths, HTTP(S) Range URLs, optional `panbiota_atlas` delegation, Zstandard cell chunks, and automatic deflate-raw gene-shard fallback.
- **Direct file and URL ingestion:** `Meniscus.fit()`, `fit_transform()` (including `empty_adata`), `transform()`, `denoise()`, and `denoise_iter()` now accept `.pbx` and `.h5ad` paths or URLs directly, with strict `gene_id` / `gene_name` alignment and `var_ids_` persistence in `save()` and `load()`.
- **Command-line interface:** Added a CLI (`meniscus` / `python -m meniscus`) accepting `.pbx` files, HTTP(S) `.pbx` URLs, and `.h5ad` inputs.
- **Ambient lineage fix:** Hardened multi-sample ambient lineage initialization against all-zero-row lineage edge cases.
- **Portal coordinate handling:** Normalized delegated portal `obsm["X_meniscus"]` to `obsm["X_latent"]` and bypassed stale portal coordinates during `denoise()` and `denoise_iter()` on `.pbx` inputs.
- **Malformed PBX validation:** Enforced pre-allocation bounds checks on headers, directories, omitted counts, and shard tables so malformed `.pbx` files raise `PbxError`.

## v0.19.0 (2026-12-28)

- **New ambient RNA model:** Replaced the legacy ambient search with a depth-growth generative model that compares soup and no-soup explanations on equal terms, adding empirical droplet-variance lineage merging, gene-sampling uncertainty, and a fallback for sparse low-count inputs with `empty_profile`.
- **Non-count input rejection:** Added a molecule-count check that rejects binary and `log1p` `float32` inputs, eliminating false ambient claims on those non-count formats.
- **Better accuracy and stability:** Improved ambient RNA removal across real-tissue and barnyard datasets (with 99.06%–99.93% retention), eliminated false claims on heavy-noise depth-gradient inputs, and reduced drift under row and column shuffling.
- **Bounded memory usage:** Added row-slabbed processing with cache release and precomputed BLAS operations and scan buffers to bound memory usage during ambient estimation.
- **Unchanged downstream steps:** Outputs for embedding, doublet detection, flow, occupancy, batch alignment, and denoising are unchanged.
- **Slower CPU fitting:** The new equal-terms ambient search increases CPU fit time on large datasets.

## v0.18.0 (2026-12-28)

- **Faster, lower-memory CPU engine:** Reworked the CPU execution path across ambient RNA removal, embedding, doublet detection, and batch alignment using bounded caches, streaming likelihoods, packed k-NN, and reduced allocations. CPU runs are up to 1.90x faster with lower peak memory usage, while keeping outputs bit-exact and adding no new dependencies.
- **Lower GPU memory usage:** Reduced peak GPU VRAM on large datasets (for example, from 8.08 to 7.49 GB on a large multi-channel dataset) while keeping GPU outputs unchanged.
- **Cleanup and documentation:** Removed an unused internal parameter and restored missing prior release highlights in `README.md`.

## v0.17.0 (2026-12-28)

- **Lower memory usage:** Replaced dense temporary scratch buffers in ambient RNA removal, doublet detection, and spectral steps with tiled sparse reductions, cutting peak host RAM and GPU VRAM usage and slightly speeding up doublet detection.
- **PCR scale invariance:** Scaled the discrete single-molecule deletion step in `fit_acquisition_flow` by the exact integer count greatest common divisor, removing depth bias on PCR-amplified counts with no change on standard UMI data.
- **More robust doublet detection:** Preserved interior doublet geometry in single-dimension cases and improved heterotypic parent sampling for imbalanced populations, improving F1 scores, reducing run-to-run label flips, and lowering false positives on pure-singlet data.
- **Upgraded `transform()` and OOD scoring:** Updated `transform()` and `meniscus_ood_distance` with scale-invariant per-cell amplification estimation and locally normalized nearest-neighbor plus Poisson-debiased Hellinger distance, eliminating rare-subtype drift and scaling cleanly to amplified unseen queries while keeping `save` and `load` parity.
- **Ambient removal, spectral, and alignment hardening:** Made parallel analysis invariant to column order (reducing drift and doublet flips when columns are shuffled), improved empty-droplet ambient removal while conserving housekeeping genes, refined spectral dispersion and deep-UMI Fano estimation, added harmonic batch balancing in alignment, and handled empty or single-cell inputs cleanly.
- **Droplet occupancy and provenance:** Added `adata.obs["meniscus_occupancy"]` (`"occupancy_weights"` in dict output and `"n_occupied_barcodes"` in `uns["meniscus"]`), a `UserWarning` when unsupervised occupancy flags `>= 5%` empty droplets, and `HDF5`-safe Merkle provenance chaining.

## v0.16.0 (2026-12-27)

- **Nonlinear depth invariance:** Added closed-form acquisition-flow calibration with bounded VRAM usage to reduce nonlinear depth effects during both fitting and inductive `transform()`, while maintaining backward-compatible loading of v0.15.0 checkpoints.
- **Empty-droplet handling:** Tightened occupancy EM convergence and restricted sample PCR factor and gene dispersion estimation to the occupied foreground when excess empty droplets are detected, improving accuracy, consistency, and runtime on datasets with large empty-droplet backgrounds.
- **Edge-case guards:** Added guards for degenerate spectral `topk` inputs, empty occupied-component alignment, and non-finite or mixed non-integer inputs during occupancy estimation.
- **Faster large GPU atlases:** Expanded packed GPU CSR memory headroom, achieving a 2.12x speedup on a large multi-sample GPU atlas with bit-identical doublet calls.

## v0.15.0 (2026-12-27)

- **Unsupervised droplet occupancy:** Added zero-cutoff, per-sample droplet occupancy estimation that streams directly over the data and is invariant to integer PCR count scaling.
- **Empty-droplet handling in doublet detection:** When excess low-complexity empty droplets are statistically supported, spectral references are fitted on occupied droplets and continuous occupancy weights propagate through doublet detection, rescuing over-called cohorts with +40k empty droplets from 0.00% recall collapse.
- **Unchanged clean-cohort behavior:** Clean cohorts and peak VRAM remain bit-exact with previous versions.

## v0.14.0 (2026-12-27)

- **Lower peak VRAM and faster runtimes:** Sparse gene-moment and synthetic-count accumulation now reuses bounded row-compressed count operators in fixed ordered runs, cutting peak VRAM (by 25% to 31% on PBMC datasets) and reducing wall time across doublet detection and preprocessing workloads while keeping bit-exact accuracy.
- **Faster out-of-range `transform()` queries:** A compressed out-of-range exposure basis is now compiled lazily on the first out-of-range `transform()` call, greatly accelerating out-of-range queries and also speeding up in-range `transform()`.
- **Checkpoint compatibility and zero setup overhead:** The lazy out-of-range basis adds no new checkpoint fields, preserves exact `save()`/`load()` parity, and adds no overhead to `fit()`, `load()`, or in-range `transform()`.

## v0.13.0 (2026-12-27)

- **Faster GPU SVD:** Improved GPU speed for Frullani rate SVD by replacing atomic updates with sparse-transpose multiplication, trimming negligible trailing Chebyshev modes, and extending bounded-VRAM caching to multi-block matrices up to 120M nonzeros, while preserving bit-exact accuracy and depth invariance.
- **Reproducible CUDA sparse products:** Switched CUDA sparse-dense matrix multiplications to fixed-row-order weighted row sums, eliminating run-to-run drift across repeated GPU runs and clearing PyTorch 2.8 CUDA warnings.
- **Faster CPU fitting and lower memory use:** Sped up CPU whole-fit scoring and reduced host memory usage through compressed parent-row merging, shared IVF density indexing across observed and synthetic queries, and faster CPU CSR transposition.
- **Ambient RNA stability on ultra-low-gene libraries:** Added a double-precision solver with a damped Levenberg-Marquardt ridge fallback in the ambient RNA EM update so degenerate, ultra-low-gene libraries recover without `LinAlgError`, with no change on well-conditioned matrices.

## v0.12.0 (2026-12-26)

- **Depth-invariant rate embedding:** Replaces the previous rate embedding with a pure-PyTorch Frullani-calibrated log-rate SVD and adaptive Chebyshev exposure schedule (requiring no native CUDA extensions). This reduces sequencing-depth leakage on refit (mean depth AUROC drops from 0.7184 to 0.5328) and unseen `transform()` calls, improves denoising, and preserves row-independent `transform()`, exact `save()`/`load()` parity, and backward-compatible loading of `v0.11.0` checkpoints.
- **Faster CPU spectral computation:** Adds a deterministic, zero-copy sparse-transpose fast path on CPU that speeds up spectral computation without introducing spurious components.
- **Per-library QC telemetry:** Emits `n_raw_barcodes`, `n_called_singlets`, `n_doublets_removed`, and `ambient_umi_frac` in `adata.uns["meniscus"]` and dictionary returns.

## v0.11.0 (2026-12-26)

- **Exact spectral variance:** Replaced the Chebyshev variance approximation with an exact column-wise Gram calculation, eliminating spurious latent components on dense noise while preserving true ranks and slightly improving doublet detection accuracy.
- **Portable pure-PyTorch GPU engine:** Added bounded-VRAM sparse caching, chunked projection, and optimized spectral, ambient, and k-NN operations to reduce both runtime and GPU memory usage.
- **Atlas-scale numerical stability:** Switched to a minority-weight Bernoulli-KL likelihood to prevent single-precision overflow at 10^8+ cluster counts.
- **CUDA determinism and warning fixes:** Made row-median sorting deterministic and added version-aware CUDA determinism scoping, eliminating PyTorch 2.8 warning storms and repeated-run CUDA drift in `denoise()`.

## v0.10.0 (2026-12-26)

- **Adaptive doublet detection:** Replaced the fixed tail cutoff in doublet detection with a continuous adaptive threshold and smooth support regularization, paired with an unweighted initial warmup, matched homotypic control, unconditional thinned self-copy masking, iterative singlet-weighted k-NN, and multi-replicate Monte Carlo pooling.
- **GPU determinism and batch-order symmetry:** Replaced non-deterministic GPU float reductions and sparse query projections with deterministic fixed-point integer reductions and order-invariant per-sample RNG seeding. `fit_transform` now scopes its determinism guard to CUDA only and never mutates global PyTorch state on CPU.
- **GPU spectral cache:** Added a memory-budgeted GPU operator cache for spectral computations, matching streamed mode with exact parity.
- **Direct ambient RNA filter:** Replaced cuDNN `conv1d` in ambient RNA removal with an exact direct matrix filter, cutting ~540 MB of host memory usage and supporting arbitrary kernel widths while keeping ambient removal behavior bit-identical to v0.9.0.

## v0.9.0 (2026-12-24)

- **Rebuilt ambient RNA removal:** Replaces ambient decontamination with a streamed count-physics model that separates ambient soup, swapped molecules, per-droplet second lineages (doublets and transitional paths), and endogenous expression. Removes the circular bulk empty reading to better protect native expression on sorted and single-population lanes, avoid false removal on clean raw datasets, and improve agreement between de novo and empty-guided modes.
- **Lower GPU memory for doublet building:** Chunks synthetic doublet parent gathering and deduplication into bit-exact blocks, substantially reducing peak GPU memory usage while improving doublet detection and preserving true doublets and transitional paths.
- **Stability, compatibility, and bug fixes:** Uses fixed-point integer GPU sums for reproducible results across runs, guards zero-row FFTs for older PyTorch versions, unifies empty-droplet summaries via `empties_from_profile`, warns when no lineage has enough cells, removes `empty_sd_frac`, and fixes slicing on backed CSR datasets.
- **Changed behaviour and known limitations:** Equal-depth datasets now abstain from removal in both empty-guided and de novo modes, and non-raw binary or log-transformed inputs paired with real empty droplets can still trigger unwanted removal (with a warning). Unfiltered real-tissue removal is lower than in the previous release, and trade-offs on real brain tissue with empty droplets, subsampled tissues, sublinear native genes, and small clusters are documented in `README.md`.
- **Slower runtime and higher host RAM:** Runtime is 1.8x–3.0x that of the previous release, and host RAM usage rises by ~850 MB from loading cuFFT.

## v0.8.4 (2026-12-22)

- **Known-batch alignment in `transform()`:** `save()` and `load()` now persist the ridge alignment state so `transform()` aligns known reference batches with row-independent projection, without changing `fit_transform()` outputs. This substantially reduces known-batch reference drift while keeping existing local nearest-neighbor alignment for unseen or unlabelled queries when `unseen_batch=False` and unshifted raw rate space when `unseen_batch=True`; older checkpoints load cleanly.
- **Hardened batch-label handling in `transform()`:** Fixed alignment when integer batch labels are upcast to floats by pandas due to `NaN` values, made out-of-distribution distances row-independent on mixed known and unlabelled queries, and moved `batch_key` (`KeyError`) and `batch_idx` length (`ValueError`) validation ahead of empty-input early returns.
- **Backed `denoise()` and input handling:** `denoise()` now supports chunked execution on `backed='r'` AnnData objects, accepts boolean gene masks and empty gene lists in `genes=`, and handles non-numeric `obs['meniscus_ambient_fraction']` columns without warnings (contributed by `@kvnloo` in #10).
- **More deterministic clustering and doublet detection:** Replaced non-deterministic multinomial sampling and atomic centroid reductions with deterministic CPU sampling (which now raises `ValueError` on `NaN`, `Inf`, negative, or empty inputs) and atomic-free reductions. This removes same-seed doublet flips on most datasets and cuts shallow-UMI false doublet calls by 84% on one dataset, though residual same-seed jitter and seed-varying false calls still occur on some datasets.
- **Accuracy and performance trade-offs:** Regressions were observed in doublet F1/AUPRC on several datasets, cross-seed doublet flip rates on some datasets, and held-out known-batch F1 on several multi-batch datasets. Dense `fit()` can reserve up to +22.2% more PyTorch VRAM (with allocated VRAM and `denoise()` VRAM unchanged), and large presorted runs are slower at the same memory footprint, although large multi-batch runs reserve less VRAM.

## v0.8.3 (2026-12-22)

- **Faster dense `denoise()` when all genes are expressed:** When every output gene is expressed, dense `denoise()` now uses contiguous slicing and runs 1.20x–1.94x faster than the previous release with bit-exact CPU results and no extra VRAM. Matrices with even a single unexpressed gene still take the slower indexed path.
- **Consistent SVD solver for large matrices:** When there are more cells than genes and more than 15,000 genes, the null-edge SVD now uses the same Gram-matrix Krylov solver as the data SVD, fixing a solver mismatch. On such datasets, this can shift the chosen component count `K`, doublet calls, and ambient estimates, and raises PyTorch's peak reserved GPU memory (though peak allocated VRAM drops slightly and runtime stays similar).
- **New input warnings and `X_clean` ambient weighting in `denoise()`:** Meniscus now emits a `UserWarning` when `empty_adata` has no barcodes below `u_max`, when `empty_adata` is passed with non-`AnnData` input, or when `denoise()` receives a raw matrix or stripped `AnnData` whose row order does not match the fitted data while `Z` is `None`. Fit-order `out['X_clean']` is now recognized (including after `load()`) without false warnings and receives ambient weighting matching `AnnData` `layer='meniscus_clean'`, which changes denoised values compared to the previous release's depth-only fallback.
- **Internal cleanup and error wording:** Replaced duplicate legacy COO implementations of `decontaminate_ambient_spike_slab` and `estimate_conditional_eb_dispersion_from_clusters` with thin wrappers around the streamed versions (including the uniform fallback for empty batches), fixed the docstring and `TypeError` wording in `estimate_batch_pcr_factor`, and removed unused internal code.

## v0.8.2 (2026-12-21)

- **Faster sparse `denoise()` and lower large-dataset GPU memory:** `denoise()` now packs only nonzero genes and caps its working buffer, speeding up full-transcriptome runs on small datasets and cutting peak GPU memory on large datasets. Trade-offs: peak GPU memory increases on smaller datasets (remaining under 1 GiB), and dense calls where nearly all requested genes are expressed run slower.
- **Clean-molecule weighting in `denoise()`:** `denoise()` now weights its transition columns using each cell's clean-molecule fraction from `ambient_fraction` (falling back to library size alone when `ambient_fraction` is unavailable or an explicit `Z` is passed), preserving column mass and reducing cross-species contamination. Trade-offs: across validation splits, Poisson deviance is evenly split between improvements and regressions, sqrt-MSE and per-gene Pearson correlation are slightly worse on most splits, and per-cell Pearson correlation is slightly lower across all splits.
- **Row-order-safe `AnnData` `save()`, `load()`, and `denoise()`:** `save()` and `load()` now persist `ambient_fraction` and chunked row fingerprints without copying the full matrix, keeping `denoise()` consistent across reordered `AnnData` objects, `load()`, and `backed='r'` mode while still loading older checkpoints cleanly. `AnnData` `denoise()` reads `obs['meniscus_ambient_fraction']` directly; raw CSR matrices without `Z` must still stay in fit order.
- **Unseen-sample `transform()` and batch-lookup fixes:** Fixed row-count tracking on sliced row blocks, added per-unseen-sample `phi_q` estimation in `transform()`, and fixed multiplexed batch-only lookup (contributed by `@kvnloo` in #8). This lowers error on PCR-amplified data and reduces memory usage on large unseen datasets, with a small latency increase on small labelled-unseen queries.
- **Numerical precision and sparse-slicing hardening:** Promoted doublet-detection centroid accumulation to double precision and guarded single-chunk sparse CSR slicing.
- **Expanded constant documentation:** Expanded the `README.md` Fixed Constants Inventory to document all algorithmic, infrastructure, and convention constants across the package.

## v0.8.1 (2026-12-21)

- **Depth-invariant `X_meniscus` embedding:** Exported `X_meniscus` embeddings are now computed from globally centered, depth-normalized `log1p` counts with multi-block VRAM streaming, while `asinh`-Pearson space is retained internally for null testing, gene weighting, doublet detection, and rare-lineage ambient micro-clustering. This reduces sequencing-depth bias and improves overall bio-conservation, though batch-mixing scores dip slightly on some multi-batch datasets and overall scores decline on several individual cohorts.
- **New LOMO denoiser and API change:** Replaces the Gamma-Poisson denoiser with a smooth, bounded-memory per-gene leave-one-molecule-out denoiser (with cell-slab streaming in `axis='cells'`), improving Poisson deviance and MSE. `denoise(return_sparse_operator=True)` now returns `(K_loo, L)` up to `100,000` cells and `(P_1, L)` above that. Trade-offs: `denoise()` is substantially slower per call, and on cross-species mixed data, human-transcript spillover into pure-mouse cells increases while pure-human cells improve.
- **Overdispersed empty-droplet ambient removal:** Ambient RNA removal now adds empirical empty-droplet variability to the soup ceiling (with no effect on homogeneous empties or in de novo mode), increasing off-target ambient removal on heterogeneous empty-droplet datasets while maintaining rare-lineage retention.
- **Faster fitting and lower VRAM:** Optimizes sparse projection with sorted CSR matrix multiplication and reuses lineage and co-expression models across doublet replicates, speeding up fitting (`1.14x` geometric mean) and lowering peak VRAM usage.
- **Full-file `backed='r'` validation and checkpoint metadata:** Non-integer and strictly binary `UserWarning` checks on `backed='r'` inputs now stream across all chunks past row `32,768`. Saved checkpoints now record `version` and `emb_mode`, while legacy checkpoints continue to load in `asinh_pearson` mode without drift.

## v0.8.0 (2026-12-20)

- **Derived gene weighting and `adata.var` outputs:** Replaced hand-set constants in Empirical-Bayes gene weighting with data-derived dispersion and EM rules, and exposed five per-gene arrays (`meniscus_gene_weight`, `meniscus_gene_significance`, `meniscus_gene_amplitude`, `meniscus_gene_within_batch_share`, and `meniscus_gene_svd_scale`) on `adata.var` and SciPy dict outputs.
- **Zero-rank embeddings on structureless data:** Removed the forced minimum latent rank floor and subtracted the negative-binomial null expectation in the `asinh` spectral core, so structureless raw-count inputs now return zero latent rank (`K_raw` and `K_star` set to `0`), an empty-width embedding, `has_latent_structure = False`, and no false doublets.
- **Doublet detection updates:** Added singlet-deconvolved k-NN density ratios, unclipped Bayes posteriors (eliminating probability ties at the top of the scale), pooled synthetic controls, paired local-homotypic controls, and bridge-cluster pruning. This improved doublet AUPRC, AUROC, and Brier score and reduced cross-seed flip variability, though automatic threshold F1 dipped slightly.
- **Ambient RNA cleanup:** Decoupled lineage merging from Monte Carlo doublet weights to reduce cross-seed and row-shuffle ambient drift, added a physical ambient profile ceiling, and replaced step thresholds with smooth depletion rules. Empty-droplet ambient cleanup improved, while de novo ambient accuracy decreased.
- **Deterministic alignment, numerical stability, and input warnings:** Replaced stochastic alignment seeding with deterministic double-precision medoid-Gonzalez alignment (invariant to random seed, row order, sign flips, and orthogonal rotations), improving batch mixing with a small drop in bio conservation. Promoted small Krylov SVD/eigendecompositions to double precision with fallbacks to eliminate CuBLAS/cuSOLVER warnings, and added `UserWarning` checks for fractional or strictly binary inputs (scanning only the leading rows on `backed="r"` AnnData).
- **Higher runtime and memory usage:** Runs on structured datasets are slower (`1.53x–2.07x` wall time) and use more VRAM than the previous release.

## v0.7.0 (2026-12-17)

- Self-stopping single-pass block-Krylov `A^T A` SVD with CGS2 re-orthogonalization, Ritz recycling, and matched converged null sketch (`1.37x` at 100k, `2.38x` at 412k, `1.80x` at 1.06M cells / 2.234B nnz).
- Cached IVF-Flat index persisted without pickle cuts `transform(1k)` on 1.06M cells `1,649 -> 214 ms` warm (`7.71x`).
- Profile-alpha LLR + deterministic binomial-thinned `sep_sp`: 16 Xi & Li doublets up (`AUROC 0.8099`, `AUPRC 0.5412`, `F1 0.4906`), SRA runaway cut `3.2–4.8x` (`SRX20787342 16.5% -> 3.44%`, `SRX5779277 8.4% -> 0.00%`, `SRX18945634 6.4% -> 2.03%`), `0/40` NB nulls, and `60k x 3k` Poisson null `K_raw = 0`.
- Molecule-scale ambient fixes (`HEK293T` false ambient `0.00271 -> 0.00076`, `heart_1k_v3` `69.4% / 70.2%` with halved seed spread), exact 2-step LOO (`8.7% -> 4e-7` self-leak), and exact Kish ESS Bessel denominators.

## v0.6.0 — 2026-12-17

- **Past the 2^31-nonzero wall:** row-block streamed CSR shards and `backed='r'` AnnData run 1.06M real-density cells (2.234B nnz) in 18.65 GB VRAM and 31.6 GB RSS.
- **Multi-batch scale:** O(nnz) contiguous batch grouping (B = 200), `float64` accumulators and primitives safe beyond 16.78M cells.
- **Streaming denoising:** lazy GPU `denoise_iter()` on 100k × 23k in 1.46 GB VRAM.
- **Ergonomics:** physical `sample_key` separated from integration `batch_key`, and portable `save()`/`load()`.
- **Integration:** data-weighted NB parallel-analysis null and adaptive block SVD.
- **Ambient RNA:** exact unequal-depth harmonic JSD null (HEK293T ambient bleed 6.9x cleaner; heart_1k +2.5 / +4.0 pp).
- **Doublets:** Blanchard–Lee–Scott mixture-proportion estimation plus a small-batch fix: 0.8070 AUROC and 0.0848 Brier across 16 Xi & Li benchmarks, cutting homogeneous-lineage runaway 3.1x–5.4x. Thanks to @birnayt for the small-batch doublet ratio fix (#5).

## v0.5.2 — 2026-12-17

- Multi-batch `transform()` aligns queries into `Z_ref_` by chunked local displacement transport while scoring OOD in raw `spec_state_` space; masks absent-in-batch lineages and zero-UMI rows in ambient decontamination; lazily slices and validates `empty_adata` (including COO). Thanks to Andrea Causio (@causius0) in #3.
- `denoise(..., return_sparse_operator=True)` applies per-batch `phi_b` scaling, dense `denoise()` runs in 2048-cell slabs to bound peak RAM, and `gpu_batched_knn()` caps query slab size. Thanks to Andrea Causio (@causius0) in #4.

## v0.5.1 — 2026-12-16

- `estimate_conditional_eb_dispersion_from_clusters` counts only occupied `(batch, state)` strata in its Bessel correction, preventing dispersion underestimates when lineages are batch-specific. Thanks to Kevin Rajan (@kvnloo) in #1.
- `_orth_unit_sphere` uses a `float64` thin-SVD projector instead of reduced QR, preserving signal and row-permutation equivariance when library sizes take one or two distinct values. Thanks to Kevin Rajan (@kvnloo) in #2.

## v0.5.0 — 2026-12-16

- Outlier-proof Hurdle-NB ambient EM (heart_1k_v3 +45.3 pp to 63.2% / 64.3% at 99.8% retention; pbmc_10k_v3 92.7%; hgmm_10k_v3 87.5%; hgmm_1k_v3 85.1%).
- Fixed-point doublet engine with coupon-collector richness and a 2-lineage likelihood ratio (16-dataset mean AUROC 0.805, AUPRC 0.539, F1 0.505 = 2.14x Scrublet, Brier 0.085; cycling-singlet FPR cut 4x to 5.0%; high-depth NB noise 18/30 → 1/30).

## v0.4.0 — 2026-12-16

- Replaced rescue gates, ambient cutoffs and doublet fallback ladders with a physical Anscombe-NB noise curve and a 3-draw Gamma–Poisson parallel analysis.
- Monotone spike-and-slab ambient EM (pbmc_10k_v3 91.2%, HEK293T 0.0000), continuous doublet EM (AUROC 0.782, 1.73x Scrublet F1), and strictly local adaptive-manifold `denoise()` that removes cross-species soup inflation.
- Batch-entropy-normalized alignment, with small losses in ambient RNA removal and doublet F1 on some datasets.

## v0.3.0 — 2026-12-15

- Exact O(nnz) Anscombe–Bartlett NB transform with a rescaled NB null and GPU ridge-intercept alignment.
- Geometric-mean Bayes doublets (AUROC 0.798, AUPRC 0.527, F1 0.475 = 2.01x Scrublet at 11.8x speed), Q98 ambient cleanup (hgmm_10k_v3 35.8% → 85.0%), and 1M-cell sparse GPU scaling in 15.9 s.

## v0.2.0 — 2026-12-15

- First release: unified count-physics single-cell preprocessing.
