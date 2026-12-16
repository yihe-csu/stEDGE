# Changelog

## [1.2.0] - 2026-12-16

Backward-compatible effectiveness, scalability, and reliability release.

### Algorithmic & Effectiveness Improvements
- **Stage 1 (Consensus & Boundary Modeling)**:
  - Reuses a single `igraph.Graph` across all multi-resolution Leiden runs via native `leidenalg` (eliminating per-resolution graph reconstruction, Scanpy `FutureWarning`, and Windows `int32` RNG overflow while preserving exact Stage 1 partitions).
  - Introduces exact low-rank sparse indicator consensus (`C = (1/K) H @ H.T`), automatically switching to O(KN) implicit mode for large datasets (`N > max_dense_n`, default `25000`, e.g., Slide-seqV2 & Xenium) with identical numerical outputs (`< 1e-6` vs dense) and >25×–30× lower peak RAM.
  - Eliminates floating-point drift in `resolution_range` grids and replaces the O(N²) `POT` distance matrix in `refine_label` with O(N log N) spatial kNN.
- **Stage 2 (Edge-guided Fine-domain Discovery)**:
  - Vectorizes weighted least-squares gradient estimation (`compute_gradient`) and excludes self from the `k` spatial neighbors.
  - Speeds up seed connected components via `scipy.sparse.csgraph`; preserves explicit `min_seed_size=1` singleton seeds while retaining `min_seed_size=0` edge-connected (`>= 2`) semantics.
  - Refines `region_growing_segmentation` with upfront seed stamping, vectorized symmetric `jump_thr`, priority-queue relaxation, synchronous hole filling, and exact Eq. (5) per-seed thresholds.
  - Precomputes spatial kNN once in `propagate_domains_from_regions` and makes surrounded-spot absorption synchronous.
  - Enhances `detect_new_domains_from_unassigned` with macroscopic sparse single-linkage bridge detection and Leiden splitting (`split_sparse_components=True`, `min_component_density=0.5`, `min_bridge_fraction=0.05`) to prevent boundary/transition spots from chaining into giant mixed bridge domains while preserving compact unassigned domains.
  - Upgrades `label_propagation_with_pca` and `label_spreading_with_pca` to reuse `adata.obsm["X_pca"]` (preserving multiscale neighborhood representations on Xenium/Slide-seqV2), support sparse `adata.X` via `TruncatedSVD` fallback, and cleanly assign disconnected kNN components via 1-NN fallback.
- **Stage 3 (Transition-aware Hierarchical Refinement)**:
  - Adds geometric-mean soft-probability mass normalization (`norm="mass"`, default; `"raw"` and `"cosine"` also supported) to `compute_domain_sim` to remove domain-area bias in similarity and DTI scoring, and sets the distance matrix diagonal to `0.0`.
  - Aligns `merge_clusters_by_DTI` with manuscript Eq. (10) boundary-strength standardization, weights merged boundary strength by interface edge count (`n_edges`), recomputes post-merge `domain_boundary_strength` in `run_stage3`, and uses native `leidenalg` directly in `search_coarse_domains`.
- **Stage 4 (Tree-guided Multiscale Gene Attribution — Enhanced Optimizer)**:
  - Adds `mode="enhanced"` (default, with `mode="legacy"` retained for backward compatibility): class-balanced sample-size-normalized loss with exact unpenalized intercept (sparse-safe implicit centering), node-batched BLAS3 operations, exact closed-form O(m log m) vectorized exclusive-lasso proximal operator, and FISTA with O'Donoghue–Candès adaptive gradient restart.
  - Supports HVG selection across `seurat_v3`, `seurat`, and variance fallbacks.

### Bug Fixes & API Polish
- Fixes `StEDGE.set_defaults()` mutating shared class attributes across instances; adds `StEDGE.from_preset("stereo-seq" | "visium" | "slide-seqv2" | "xenium")`, supports `output_dir=None`, and warns on unrecognized `kwargs`.
- Fixes `TGL_module.compute_edge_discrimination` returning `None` when `out_dir=None`, explicit `step_size` raising `UnboundLocalError`, single-branch inheritance writing grandparent edge keys, and nested `Parallel`/`LogisticRegression` CPU oversubscription.
- Fixes `plot_boundary.prepare_interface_data` crashing when `adata.raw is None`.
- Fixes `plot.py` circular import, `batch_detect_and_plot` invalid `th_inner` argument, `plot_cluster_count_resolution` crashing on `leiden_con`, deprecated `cm.get_cmap`, `plot_stage2` legend duplication, and `plot_domain_tree_spatial` variable shadowing.
- Fixes `util_multi_scale.radius_representation` crashing when total multiscale features < 50.
- Exports `plot_boundary` in `stEDGE.__init__` and removes the heavy `POT` dependency.
