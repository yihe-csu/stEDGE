"""stEDGE — Spatial Transcriptomics Edge-guided Domain Discovery.

Four-stage architecture (see Methods):

    Stage 1 — Consensus-based boundary modeling
        Multi-resolution consensus clustering → boundary probability field p_edge.

    Stage 2 — Edge-guided fine-domain discovery
        Seed detection → boundary-preserving region growing → consensus propagation
        → label propagation → fine-domain assignment.

    Stage 3 — Transition-aware hierarchical refinement
        DTI scoring → domain similarity → boundary strength → DTI-guided merging
        → domain / coarse-domain hierarchy.

    Stage 4 — Tree-guided multiscale gene attribution
        Node-split task construction → tree-group lasso + exclusive lasso optimisation
        → multiscale gene rankings.

Typical usage::

    import stEDGE

    stedge = stEDGE.StEDGE(output_dir="./results", verbose=True)
    result = stedge.run_full_pipeline(adata)

Or with a platform preset::

    stedge = stEDGE.StEDGE.from_preset("visium", output_dir="./results")
    result = stedge.run_full_pipeline(adata)
"""

from __future__ import annotations

import os
import warnings
from typing import Any, Dict, Optional, Tuple, Union

import pandas as pd
import scanpy as sc

from . import plot
from . import preprocess
from . import TGL_module
from . import utils


# ============================================================================
# Default parameters (aligned with Methods section)
# ============================================================================

DEFAULTS_STAGE1 = dict(
    # ---- consensus clustering ----
    method="leiden",
    resolution_range=(0.1, 2.0, 0.1),
    n_neighbors=15,
    graph_key=None,
    use_rep="X_pca",
    metric="cosine",
    random_state=0,
    n_jobs=-1,
    leiden_flavor="leidenalg",
    leiden_iterations=2,
    clustering_backend="threading",
    consensus_backend="threading",
    store_dense="auto",
    max_dense_n=25000,
    use_memmap=False,
    memmap_path=None,
    zero_diagonal=True,
    # ---- boundary probability ----
    boundary_n_neighbors=7,
)

DEFAULTS_STAGE2 = dict(
    # ---- seed detection (Eq. 3) ----
    seed_quantile=0.10,
    seed_n_neighbors=6,
    min_seed_size=5,
    # ---- region growing (Eq. 4-5) ----
    global_thr_k=0.25,
    jump_thr=None,
    jump_thr_quantile=0.95,
    use_global_cap=True,
    hole_fill=True,
    hole_fill_thr="global",
    save_log=False,
    grad_k=12,
    grad_norm=False,
    grad_smooth=False,
    # ---- consensus propagation (Eq. 6) ----
    con_th=0.7,
    detect_unassigned=True,
    con_th_inner=0.7,
    con_min_size=20,
    spatial_n_neighbors=9,
    split_sparse_components=True,
    min_component_density=0.5,
    min_bridge_fraction=0.05,
    # ---- label propagation ----
    lp_n_components=50,
    lp_n_neighbors=7,
    spatial_weight=0.3,
    lp_use_rep="X_pca",
    lp_method="harmonic",
    lp_edge_beta=2.0,
    # ---- ablation (internal / experimental) ----
    ablation=None,
)

DEFAULTS_STAGE3 = dict(
    # ---- DTI & similarity ----
    domain_key="fine",
    # ---- DTI-guided merging (Eq. 10) ----
    new_domain_key="domain",
    min_gain=1.0,
    max_dti_threshold=0.65,
    w_sim=1.0,
    w_dti=0.3,
    w_boundary=0.5,
    dti_mode="dH",
    target_n_domains=None,
    recompute_post=True,
    # ---- boundary strength ----
    boundary_n_neighbors=6,
    # ---- coarse-domain discovery ----
    min_sim_threshold=None,
    min_sim_quantile=0.5,
    coarse_resolution=1.0,
    coarse_n_target=None,
    coarse_pca_weight=0.5,
    coarse_boundary_gamma=1.0,
    random_state=0,
    similarity_norm="mass",
)

DEFAULTS_STAGE4 = dict(
    max_genes=3000,
    lam=0.2,
    lam_excl=0.1,
    max_iter=200,
    tol=1e-4,
    step_size=None,
    top_n=50,
    random_state=0,
    use_tree=True,
    mode="enhanced",
    class_balanced=True,
    save_outputs=True,
)

# Platform presets aligned with README & paper benchmarks
PLATFORM_PRESETS: Dict[str, Dict[int, Dict[str, Any]]] = {
    "stereo-seq": {
        1: dict(resolution_range=(1.0, 3.0, 0.1), n_neighbors=13, boundary_n_neighbors=7),
        2: dict(seed_quantile=0.45, seed_n_neighbors=6, min_seed_size=5, global_thr_k=0.45, con_th=0.6, con_min_size=20),
        3: dict(min_sim_quantile=0.95, coarse_resolution=1.0),
        4: dict(lam=0.1, lam_excl=0.1),
    },
    "visium": {
        1: dict(resolution_range=(0.1, 2.0, 0.1), n_neighbors=15, boundary_n_neighbors=7),
        2: dict(seed_quantile=0.35, seed_n_neighbors=6, min_seed_size=0, global_thr_k=0.45, con_th=0.7, con_min_size=5),
        3: dict(min_sim_quantile=0.8, coarse_resolution=1.0),
        4: dict(lam=0.2, lam_excl=0.1),
    },
    "slide-seqv2": {
        1: dict(resolution_range=(0.1, 1.0, 0.1), n_neighbors=15, boundary_n_neighbors=7),
        2: dict(seed_quantile=0.15, seed_n_neighbors=6, min_seed_size=40, global_thr_k=0.45, con_th=0.7, con_min_size=50),
        3: dict(min_gain=2.5, min_sim_quantile=0.8, coarse_resolution=1.0),
        4: dict(lam=0.2, lam_excl=0.1),
    },
    "xenium": {
        1: dict(resolution_range=(0.1, 1.0, 0.1), n_neighbors=15, boundary_n_neighbors=15),
        2: dict(seed_quantile=0.05, seed_n_neighbors=15, min_seed_size=140, global_thr_k=0.45, con_th=0.6, con_th_inner=0.6, con_min_size=80),
        3: dict(min_sim_quantile=0.8, coarse_resolution=1.0),
        4: dict(lam=0.2, lam_excl=0.1),
    },
}


# ============================================================================
# StEDGE class
# ============================================================================


class StEDGE:
    """Spatial transcriptomics edge-guided domain discovery pipeline.

    Parameters
    ----------
    output_dir : str
        Root directory for intermediate and final outputs.
    verbose : bool
        Whether to print progress messages.
    """

    def __init__(self, output_dir: str = "./stEDGE_output", verbose: bool = True):
        self.output_dir = output_dir
        self.verbose = verbose
        # Instance-level defaults so set_defaults() never mutates other instances
        self.defaults_stage1 = DEFAULTS_STAGE1.copy()
        self.defaults_stage2 = DEFAULTS_STAGE2.copy()
        self.defaults_stage3 = DEFAULTS_STAGE3.copy()
        self.defaults_stage4 = DEFAULTS_STAGE4.copy()
        self.platform = None
        self.gene_tree = None
        if self.output_dir is not None:
            os.makedirs(self.output_dir, exist_ok=True)

    @classmethod
    def from_preset(
        cls,
        platform: str,
        output_dir: str = "./stEDGE_output",
        verbose: bool = True,
    ) -> "StEDGE":
        """Create an ``StEDGE`` instance pre-configured for a spatial platform.

        Parameters
        ----------
        platform : {"stereo-seq", "visium", "slide-seqv2", "xenium"}
            Spatial transcriptomics platform preset (case-insensitive).
        output_dir : str
            Root directory for outputs.
        verbose : bool
            Whether to print progress messages.
        """
        key = platform.strip().lower().replace("_", "-").replace("10x ", "")
        if key not in PLATFORM_PRESETS:
            valid = ", ".join(sorted(PLATFORM_PRESETS.keys()))
            raise ValueError(f"Unknown platform preset {platform!r}. Choose from: {valid}.")
        inst = cls(output_dir=output_dir, verbose=verbose)
        inst.platform = key
        for stage, overrides in PLATFORM_PRESETS[key].items():
            inst.set_defaults(stage, **overrides)
        return inst

    def preprocess(
        self,
        adata: sc.AnnData,
        platform: Optional[str] = None,
        n_top_genes: Optional[int] = None,
        n_comps: int = 50,
        n_scales: int = 4,
        nn_para: float = 15,
        leiden_resolution: Optional[float] = None,
        group_norm: Union[bool, str] = "auto",
        random_state: int = 0,
        copy: bool = False,
    ) -> sc.AnnData:
        """Platform-aware preprocessing entry point for stEDGE.

        Automatically prepares ``adata.raw``, ``adata.layers["counts"]``, and
        ``adata.obsm["X_pca"]`` (using multiscale concentric neighborhood
        representation on cell/bead-resolved platforms such as Slide-seqV2 and
        Xenium, and HVG + normalize + log1p + PCA on spot/bin platforms).

        Parameters
        ----------
        adata : AnnData
            Raw or count-level spatial transcriptomics AnnData with ``obsm["spatial"]``.
        platform : {"auto", "stereo-seq", "visium", "slide-seqv2", "xenium"} or None
            Platform strategy. If None, uses ``self.platform`` (when created via
            ``StEDGE.from_preset``) or ``"auto"``.
        n_top_genes : int or None
            Number of HVGs (defaults to 3000 for Visium/Stereo-seq, 4000 for
            Slide-seqV2, and None/all genes for targeted panels like Xenium).
        n_comps : int, default 50
            Number of PCA components.
        n_scales : int, default 4
            Concentric spatial scales for high-resolution platforms.
        nn_para : float, default 15
            Base spatial radius for ``util_multi_scale.radius_representation``.
        leiden_resolution : float or None
            Initial cell-type clustering resolution for high-resolution platforms
            (defaults to 3.0 for Slide-seqV2, 2.0 for Xenium).
        group_norm : bool or "auto", default "auto"
            Passed to ``util_multi_scale.radius_representation``.
        random_state : int, default 0
            Random seed for PCA, neighbors, and Leiden.
        copy : bool, default False
            If True, operates on and returns a copy of ``adata``.
        """
        from . import util_multi_scale

        if copy:
            adata = adata.copy()
        adata.var_names_make_unique()
        if adata.raw is None:
            adata.raw = adata.copy()
        if "counts" not in adata.layers:
            adata.layers["counts"] = adata.X.copy()

        plat = platform if platform is not None else (self.platform or "auto")
        key = plat.strip().lower().replace("_", "-").replace("10x ", "")
        if key == "auto":
            if adata.n_obs >= 25000:
                key = "xenium" if adata.n_vars <= 2000 else "slide-seqv2"
            else:
                key = "visium"
            self._log(f">>> StEDGE.preprocess(platform='auto') -> detected '{key}' (n_obs={adata.n_obs}, n_vars={adata.n_vars}).")

        if key in ("stereo-seq", "visium"):
            sc.pp.filter_genes(adata, min_cells=5)
            sc.pp.filter_genes(adata, min_counts=5)
            ntop = min(int(n_top_genes or 3000), adata.n_vars)
            try:
                sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=ntop)
            except Exception:
                sc.pp.highly_variable_genes(adata, flavor="seurat", n_top_genes=ntop)
            sc.pp.normalize_total(adata, target_sum=1e4)
            sc.pp.log1p(adata)
            n_hvg = int(adata.var["highly_variable"].sum())
            k_pca = max(2, min(int(n_comps), adata.n_obs - 1, n_hvg - 1))
            sc.pp.pca(adata, n_comps=k_pca, mask_var="highly_variable", svd_solver="arpack", random_state=random_state)
        elif key in ("slide-seqv2", "xenium"):
            if key == "slide-seqv2":
                ntop = min(int(n_top_genes or 4000), adata.n_vars)
                if adata.n_vars > ntop:
                    try:
                        sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=ntop)
                    except Exception:
                        sc.pp.highly_variable_genes(adata, flavor="seurat", n_top_genes=ntop)
                sc.pp.normalize_total(adata, inplace=True)
            else:
                sc.pp.normalize_total(adata, inplace=True)
                sc.pp.log1p(adata)
            k_pca = max(2, min(int(n_comps), adata.n_obs - 1, adata.n_vars - 1))
            sc.pp.pca(adata, n_comps=k_pca, random_state=random_state)
            sc.pp.neighbors(adata, random_state=random_state)
            res = float(leiden_resolution) if leiden_resolution is not None else (3.0 if key == "slide-seqv2" else 2.0)
            sc.tl.leiden(adata, resolution=res, flavor="leidenalg", random_state=random_state)
            util_multi_scale.radius_representation(
                adata,
                use_rep="leiden",
                n_scales=int(n_scales),
                nn_para=float(nn_para),
                group_norm=group_norm,
            )
        else:
            valid = ", ".join(["auto", *sorted(PLATFORM_PRESETS.keys())])
            raise ValueError(f"Unknown platform {platform!r}. Choose from: {valid}.")

        return adata

    def _merge(self, defaults: dict, kwargs: dict, stage_name: str = "") -> dict:
        """Merge kwargs over defaults and warn on unrecognized parameter names."""
        merged = defaults.copy()
        unknown = []
        for k, v in kwargs.items():
            if k in defaults:
                merged[k] = v
            else:
                unknown.append(k)
        if unknown:
            warnings.warn(
                f"Ignoring unrecognized parameter(s) in {stage_name or 'StEDGE'}: {unknown}. "
                f"Valid keys: {sorted(defaults.keys())}",
                UserWarning,
                stacklevel=3,
            )
        return merged

    # ------------------------------------------------------------------
    # Stage 1 — Consensus-based boundary modeling
    # ------------------------------------------------------------------

    def run_stage1(self, adata: sc.AnnData, **kwargs) -> sc.AnnData:
        """Consensus-based boundary modeling (Eqs. 1–2 in Methods)."""
        p = self._merge(self.defaults_stage1, kwargs, stage_name="run_stage1")

        if self.verbose:
            print("=" * 60)
            print("  Stage 1 — Consensus-based boundary modeling")
            print("=" * 60)
            print("  Computing multi-resolution consensus matrix ...")

        preprocess.consensus_clustering(
            adata,
            method=p["method"],
            resolution_range=p["resolution_range"],
            n_neighbors=p["n_neighbors"],
            graph_key=p["graph_key"],
            use_rep=p["use_rep"],
            metric=p["metric"],
            random_state=p["random_state"],
            clustering_backend=p["clustering_backend"],
            consensus_backend=p["consensus_backend"],
            n_jobs=p["n_jobs"],
            leiden_flavor=p["leiden_flavor"],
            leiden_iterations=p["leiden_iterations"],
            store_dense=p["store_dense"],
            max_dense_n=p["max_dense_n"],
            use_memmap=p["use_memmap"],
            memmap_path=p["memmap_path"],
            zero_diagonal=p["zero_diagonal"],
        )

        if self.verbose:
            print("  Estimating boundary probability field ...")

        utils.compute_boundary_probability(
            adata,
            n_neighbors=p["boundary_n_neighbors"],
        )

        if self.verbose:
            print("  Stage 1 complete — p_edge stored in adata.obs['p_edge'].\n")

        return adata

    # ------------------------------------------------------------------
    # Stage 2 — Edge-guided fine-domain discovery
    # ------------------------------------------------------------------

    def run_stage2(self, adata: sc.AnnData, **kwargs) -> sc.AnnData:
        """Edge-guided fine-domain discovery (Eqs. 3–6 in Methods)."""
        p = self._merge(self.defaults_stage2, kwargs, stage_name="run_stage2")
        ablation = p.pop("ablation")

        if self.verbose:
            print("=" * 60)
            print("  Stage 2 — Edge-guided fine-domain discovery")
            print("=" * 60)

        # ---- boundary → seed → region growing ----
        if ablation == "no_boundary":
            self._log("  [ABLATION] Skipping boundary/seed/region growing; using pre_domain.")
            if "pre_domain" in adata.obs:
                adata.obs["region_label"] = (
                    adata.obs["pre_domain"].astype(int).astype("category")
                )
            else:
                cols = adata.obsm["clusters_results"].columns
                mid_col = cols[len(cols) // 2]
                adata.obs["region_label"] = pd.Categorical(
                    adata.obsm["clusters_results"][mid_col].values.astype(int)
                )
                self._log(f"  [FALLBACK] pre_domain missing; using {mid_col} as region_label.")
        else:
            if ablation != "no_region_growing":
                self._log("  Detecting seed regions ...")
                utils.find_seed_regions(
                    adata,
                    seed_quantile=p["seed_quantile"],
                    n_neighbors=p["seed_n_neighbors"],
                    min_seed_size=p["min_seed_size"],
                )
                self._log("  Performing boundary-preserving region growing ...")
                utils.compute_gradient(
                    adata,
                    k=p["grad_k"],
                    norm=p["grad_norm"],
                    smooth=p["grad_smooth"],
                )
                utils.region_growing_segmentation(
                    adata,
                    output_dir=self.output_dir,
                    global_thr_k=p["global_thr_k"],
                    jump_thr=p["jump_thr"],
                    jump_thr_quantile=p["jump_thr_quantile"],
                    use_global_cap=p["use_global_cap"],
                    hole_fill=p["hole_fill"],
                    hole_fill_thr=p["hole_fill_thr"],
                    save_log=p["save_log"],
                )
            else:
                self._log("  Detecting seed regions ...")
                utils.find_seed_regions(
                    adata,
                    seed_quantile=p["seed_quantile"],
                    n_neighbors=p["seed_n_neighbors"],
                    min_seed_size=p["min_seed_size"],
                )
                self._log("  [ABLATION] Skipping region growing; using seeds as region_label.")
                adata.obs["region_label"] = (
                    adata.obs["labeled_seeds"].astype(int).astype("category")
                )

        # ---- consensus-based domain propagation (Eq. 6) ----
        self._log("  Propagating domains via consensus support ...")
        utils.propagate_domains_from_regions(
            adata,
            con_th=p["con_th"],
            detect_unassigned=p["detect_unassigned"],
            con_th_inner=p["con_th_inner"],
            min_size=p["con_min_size"],
            spatial_n_neighbors=p["spatial_n_neighbors"],
            split_sparse_components=p["split_sparse_components"],
            min_component_density=p["min_component_density"],
            min_bridge_fraction=p["min_bridge_fraction"],
        )

        # ---- label propagation → fine ----
        if ablation == "no_label_prop":
            self._log("  [ABLATION] Skipping label propagation; using con_region as fine.")
            adata.obs["fine"] = (
                adata.obs["con_region"].astype(int).astype("category").cat.rename_categories(str)
            )
        elif ablation == "label_spreading":
            self._log("  Completing fine labels via label spreading ...")
            utils.label_spreading_with_pca(
                adata,
                n_components=p["lp_n_components"],
                n_neighbors=p["lp_n_neighbors"],
                spatial_weight=p["spatial_weight"],
                use_rep=p["lp_use_rep"],
            )
        else:
            self._log("  Completing fine labels via label propagation ...")
            utils.label_propagation_with_pca(
                adata,
                n_components=p["lp_n_components"],
                n_neighbors=p["lp_n_neighbors"],
                spatial_weight=p["spatial_weight"],
                use_rep=p["lp_use_rep"],
                method=p["lp_method"],
                edge_beta=p["lp_edge_beta"],
            )

        if self.verbose:
            n_fine = adata.obs["fine"].nunique()
            print(f"  Stage 2 complete — {n_fine} fine domains.\n")

        return adata

    # ------------------------------------------------------------------
    # Stage 3 — Transition-aware hierarchical refinement
    # ------------------------------------------------------------------

    def run_stage3(self, adata: sc.AnnData, **kwargs) -> sc.AnnData:
        """Transition-aware hierarchical refinement of spatial domains (Eqs. 7–10)."""
        p = self._merge(self.defaults_stage3, kwargs, stage_name="run_stage3")

        if self.verbose:
            print("=" * 60)
            print("  Stage 3 — Transition-aware hierarchical refinement")
            print("=" * 60)

        # ---- 1) DTI & soft assignment (Eqs. 7-9) ----
        self._log("  Computing transition scores and DTI ...")
        utils.compute_transition_scores_entropy(
            adata,
            domain_key=p["domain_key"],
        )

        # ---- 2) domain similarity ----
        self._log("  Building inter-domain similarity matrix ...")
        utils.compute_domain_sim(
            adata,
            domain_key=p["domain_key"],
            norm=p["similarity_norm"],
        )

        # ---- 3) spatial adjacency & boundary strength ----
        self._log("  Computing domain adjacency and boundary strength ...")
        utils.compute_domain_adjacency(
            adata,
            domain_key=p["domain_key"],
            n_neighbors=p["boundary_n_neighbors"],
        )

        # ---- 4) DTI-guided hierarchical merging (Eq. 10) ----
        self._log("  Performing DTI-guided domain merging ...")
        utils.merge_clusters_by_DTI(
            adata,
            domain_key=p["domain_key"],
            new_domain_key=p["new_domain_key"],
            min_gain=p["min_gain"],
            max_dti_threshold=p["max_dti_threshold"],
            w_sim=p["w_sim"],
            w_dti=p["w_dti"],
            w_boundary=p["w_boundary"],
            dti_mode=p["dti_mode"],
            target_n_domains=p["target_n_domains"],
            recompute_post=p["recompute_post"],
            similarity_norm=p["similarity_norm"],
        )

        # ---- 4b) post-merge domain boundary strength ----
        if p["recompute_post"]:
            utils.compute_domain_adjacency(
                adata,
                domain_key=p["new_domain_key"],
                n_neighbors=p["boundary_n_neighbors"],
            )

        # ---- 5) coarse-domain discovery ----
        self._log("  Discovering coarse domains ...")
        utils.search_coarse_domains(
            adata,
            domain_key=p["new_domain_key"],
            min_sim_threshold=p["min_sim_threshold"],
            min_sim_quantile=p["min_sim_quantile"],
            resolution=p["coarse_resolution"],
            n_target=p["coarse_n_target"],
            random_state=p["random_state"],
            pca_weight=p["coarse_pca_weight"],
            boundary_gamma=p["coarse_boundary_gamma"],
        )

        if self.verbose:
            n_domain = adata.obs[p["new_domain_key"]].nunique()
            n_coarse = adata.obs[f"{p['new_domain_key']}_coarse"].nunique()
            print(f"  Stage 3 complete — {n_domain} domains, {n_coarse} coarse domains.\n")

        return adata

    # ------------------------------------------------------------------
    # Stage 4 — Tree-guided multiscale gene attribution
    # ------------------------------------------------------------------

    def run_stage4(self, adata: sc.AnnData, **kwargs) -> dict:
        """Tree-guided multiscale gene attribution (Eqs. 11–15)."""
        verbose_override = kwargs.pop("verbose", self.verbose)
        p = self._merge(self.defaults_stage4, kwargs, stage_name="run_stage4")

        if self.verbose:
            print("=" * 60)
            print("  Stage 4 — Tree-guided multiscale gene attribution")
            print("=" * 60)
            print(
                f"  Optimising {p['max_genes']} genes, lam={p['lam']}, "
                f"lam_excl={p['lam_excl']}, max_iter={p['max_iter']}, "
                f"mode={p['mode']} ..."
            )

        out_dir = os.path.join(self.output_dir, "stage4_gene_tree") if p["save_outputs"] else None

        gene_tree = TGL_module.rank_multiscale_genes_tree(
            adata,
            out_dir=out_dir,
            max_genes=p["max_genes"],
            lam=p["lam"],
            lam_excl=p["lam_excl"],
            max_iter=p["max_iter"],
            tol=p["tol"],
            step_size=p["step_size"],
            top_n=p["top_n"],
            random_state=p["random_state"],
            verbose=verbose_override,
            use_tree=p["use_tree"],
            mode=p["mode"],
            class_balanced=p["class_balanced"],
        )

        self.gene_tree = gene_tree

        if self.verbose:
            n_edges = len(gene_tree.get("edge_rank", {}))
            print(
                f"  Stage 4 complete — {n_edges} edge programs, "
                "gene_tree stored in self.gene_tree.\n"
            )

        return gene_tree

    # ------------------------------------------------------------------
    # Full pipeline
    # ------------------------------------------------------------------

    def run_full_pipeline(
        self,
        adata: sc.AnnData,
        stages: Tuple[int, ...] = (1, 2, 3, 4),
        stage1_kwargs: Optional[Dict[str, Any]] = None,
        stage2_kwargs: Optional[Dict[str, Any]] = None,
        stage3_kwargs: Optional[Dict[str, Any]] = None,
        stage4_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Run the full stEDGE pipeline (or a subset of stages)."""
        if self.verbose:
            print("=" * 60)
            print("  stEDGE — Full pipeline")
            print("=" * 60)

        gene_tree = None
        s1, s2, s3, s4 = (
            (stage1_kwargs or {}),
            (stage2_kwargs or {}),
            (stage3_kwargs or {}),
            (stage4_kwargs or {}),
        )

        if 1 in stages:
            self.run_stage1(adata, **s1)
        if 2 in stages:
            self.run_stage2(adata, **s2)
        if 3 in stages:
            self.run_stage3(adata, **s3)
        if 4 in stages:
            gene_tree = self.run_stage4(adata, **s4)

        if self.verbose:
            print("=" * 60)
            print("  stEDGE pipeline complete.")
            print("=" * 60)

        return {"adata": adata, "gene_tree": gene_tree}

    # ------------------------------------------------------------------
    # Parameter presets
    # ------------------------------------------------------------------

    def set_defaults(self, stage: int, **kwargs) -> None:
        """Update the default parameters for a given stage on this instance."""
        target = {
            1: self.defaults_stage1,
            2: self.defaults_stage2,
            3: self.defaults_stage3,
            4: self.defaults_stage4,
        }.get(stage)
        if target is None:
            raise ValueError(f"stage must be 1-4, got {stage}")
        unknown = [k for k in kwargs if k not in target]
        if unknown:
            warnings.warn(
                f"Setting unrecognized parameter(s) on stage {stage}: {unknown}",
                UserWarning,
                stacklevel=2,
            )
        target.update(kwargs)

    # ------------------------------------------------------------------
    # Plotting
    # ------------------------------------------------------------------

    def plot_stage1(self, adata: sc.AnnData, spot_size: float = 100, **kwargs):
        """Plot Stage 1 diagnostics: cluster count, p_edge, p_edge histogram."""
        plot.plot_cluster_count_resolution(
            adata, output_dir=self.output_dir, **kwargs,
        )
        plot.plot_spatial(
            adata,
            colors=["p_edge", "a_p_edge"],
            spot_size=spot_size,
            cmap="inferno",
            output_dir=self.output_dir,
            **kwargs,
        )
        plot.plot_p_edge_distribution(
            adata, output_dir=self.output_dir, **kwargs,
        )

    def plot_stage2(self, adata: sc.AnnData, spot_size: float = 100, **kwargs):
        """Plot Stage 2 diagnostics: seeds, region_label, gradient, fine."""
        for key in ("labeled_seeds", "region_label", "con_region"):
            if key in adata.obs:
                plot.plot_spatial(
                    adata,
                    colors=[key],
                    spot_size=spot_size,
                    legend_loc="right margin",
                    colorbar_loc=None,
                    output_dir=self.output_dir,
                    **kwargs,
                )
        if "grad_p_edge" in adata.obsm:
            plot.plot_gradient_field(adata, output_dir=self.output_dir, **kwargs)
            plot.plot_gradient_magnitude(adata, output_dir=self.output_dir, **kwargs)
        if "fine" in adata.obs:
            plot.plot_spatial(
                adata,
                colors=["fine"],
                spot_size=spot_size,
                colorbar_loc=None,
                legend_loc="right margin",
                output_dir=self.output_dir,
                **kwargs,
            )

    def plot_stage3(self, adata: sc.AnnData, spot_size: float = 100, **kwargs):
        """Plot Stage 3 diagnostics: DTI, domain/coarse spatial, graph, tree."""
        for prefix in ["fine", "domain"]:
            for suffix in ["_DTI", "_TS"]:
                col = f"{prefix}{suffix}"
                if col in adata.obs:
                    plot.plot_spatial(
                        adata,
                        colors=[col],
                        spot_size=spot_size,
                        cmap="inferno",
                        output_dir=self.output_dir,
                        **kwargs,
                    )
        for key in ["domain", "domain_coarse"]:
            if key in adata.obs:
                plot.plot_spatial(
                    adata,
                    colors=[key],
                    spot_size=spot_size,
                    colorbar_loc=None,
                    legend_loc="right margin",
                    output_dir=self.output_dir,
                    **kwargs,
                )
        if "domain" in adata.obs:
            plot.plot_domain_graph(
                adata,
                domain_key="domain",
                color_mode="dti",
                output_dir=self.output_dir,
                **kwargs,
            )
            plot.plot_domain_tree(
                adata,
                output_dir=self.output_dir,
                **kwargs,
            )

    def plot_stage4(self, adata: sc.AnnData, gene_tree: dict = None, **kwargs):
        """Plot Stage 4 diagnostics."""
        if gene_tree is None:
            gene_tree = getattr(self, "gene_tree", None)
        if gene_tree is None:
            raise ValueError("gene_tree not provided and not found in self.gene_tree.")
        TGL_module.batch_plot_gene_tree_results(
            adata, gene_tree, base_out_dir=self.output_dir, **kwargs,
        )

    def plot_all(self, adata: sc.AnnData, spot_size: float = 100, **kwargs):
        """Run all plotting (Stage 1 + 2 + 3)."""
        self.plot_stage1(adata, spot_size=spot_size, show=False, **kwargs)
        self.plot_stage2(adata, spot_size=spot_size, show=False, **kwargs)
        self.plot_stage3(adata, spot_size=spot_size, show=False, **kwargs)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _log(self, msg: str) -> None:
        """Print a message if verbose mode is on."""
        if self.verbose:
            print(msg)
