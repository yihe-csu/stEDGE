"""Comprehensive unit and integration tests for stEDGE."""

from __future__ import annotations

import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scanpy as sc
from scipy import sparse

import stEDGE
from stEDGE import TGL_module, plot, plot_boundary, preprocess, util_multi_scale, utils


def _make_synthetic_adata(n_per_block=60, n_genes=80, sparse_x=True, seed=0):
    """Create a 4-domain 2D spatial transcriptomics AnnData with clear boundaries."""
    rng = np.random.default_rng(seed)
    # 2x2 grid of 4 domains in 2D space
    coords_list = []
    gt_list = []
    X_list = []
    side = int(np.ceil(np.sqrt(n_per_block)))
    centers = [(0.0, 0.0), (side + 1.0, 0.0), (0.0, side + 1.0), (side + 1.0, side + 1.0)]

    for d_idx, (cx, cy) in enumerate(centers):
        gx, gy = np.meshgrid(np.arange(side), np.arange(side))
        pts = np.column_stack([gx.ravel() + cx, gy.ravel() + cy])[:n_per_block]
        coords_list.append(pts)
        gt_list.extend([f"D{d_idx}"] * len(pts))

        # Domain-specific + shared coarse-level gene programs
        base = rng.gamma(shape=0.5, scale=0.3, size=(len(pts), n_genes))
        # Coarse program: domains 0,1 share genes 0..9; domains 2,3 share genes 10..19
        if d_idx in (0, 1):
            base[:, 0:10] += rng.uniform(1.5, 3.0, size=(len(pts), 10))
        else:
            base[:, 10:20] += rng.uniform(1.5, 3.0, size=(len(pts), 10))
        # Domain-specific program: 10 distinct markers per domain
        start_g = 20 + d_idx * 10
        base[:, start_g : start_g + 10] += rng.uniform(2.5, 4.5, size=(len(pts), 10))
        X_list.append(base)

    X = np.vstack(X_list).astype(np.float32)
    coords = np.vstack(coords_list).astype(np.float64)
    if sparse_x:
        X = sparse.csr_matrix(X)

    adata = ad.AnnData(X=X)
    adata.obs_names = [f"spot_{i}" for i in range(adata.n_obs)]
    adata.var_names = [f"gene_{j}" for j in range(n_genes)]
    adata.obs["ground_truth"] = pd.Categorical(gt_list)
    adata.obsm["spatial"] = coords

    sc.pp.log1p(adata)
    sc.pp.pca(adata, n_comps=20, random_state=seed)
    return adata


def test_dense_vs_implicit_consensus_exact_equivalence():
    """Implicit O(KN) low-rank consensus matches dense O(N^2) consensus to <1e-5."""
    ad_dense = _make_synthetic_adata(n_per_block=40, n_genes=60, sparse_x=True, seed=42)
    ad_impl = ad_dense.copy()

    kw = dict(
        resolution_range=(0.2, 1.2, 0.2),
        n_neighbors=10,
        leiden_flavor="leidenalg",
        clustering_backend="threading",
        consensus_backend="threading",
        random_state=0,
    )
    preprocess.consensus_clustering(ad_dense, store_dense=True, **kw)
    preprocess.consensus_clustering(ad_impl, store_dense=False, **kw)

    assert "consensus_freq" in ad_dense.obsm
    assert "consensus_freq" not in ad_impl.obsm
    assert ad_impl.uns["stedge_consensus"]["use_implicit"] is True

    # Stage 1b: p_edge
    utils.compute_boundary_probability(ad_dense, n_neighbors=6)
    utils.compute_boundary_probability(ad_impl, n_neighbors=6)
    np.testing.assert_allclose(ad_dense.obs["p_edge"], ad_impl.obs["p_edge"], atol=1e-5)

    # Stage 2: seeds -> region growing -> propagation -> label propagation
    for ad_obj in (ad_dense, ad_impl):
        utils.find_seed_regions(ad_obj, seed_quantile=0.25, n_neighbors=6, min_seed_size=3)
        utils.compute_gradient(ad_obj, k=10)
        utils.region_growing_segmentation(ad_obj, global_thr_k=0.35)
        utils.propagate_domains_from_regions(
            ad_obj, con_th=0.6, detect_unassigned=True, con_th_inner=0.6, min_size=5
        )
        utils.label_propagation_with_pca(ad_obj, n_components=20, n_neighbors=7)

    assert (ad_dense.obs["fine"].astype(str).values == ad_impl.obs["fine"].astype(str).values).all()

    # Stage 3: DTI, soft_prob, similarity
    for ad_obj in (ad_dense, ad_impl):
        utils.compute_transition_scores_entropy(ad_obj, domain_key="fine")
        utils.compute_domain_sim(ad_obj, domain_key="fine")

    np.testing.assert_allclose(ad_dense.obs["fine_TS"], ad_impl.obs["fine_TS"], atol=1e-5)
    np.testing.assert_allclose(ad_dense.obs["fine_DTI"], ad_impl.obs["fine_DTI"], atol=1e-5)
    np.testing.assert_allclose(
        ad_dense.obsm["fine_soft_prob"], ad_impl.obsm["fine_soft_prob"], atol=1e-5
    )
    np.testing.assert_allclose(
        ad_dense.uns["fine_similarity"].to_numpy(),
        ad_impl.uns["fine_similarity"].to_numpy(),
        atol=1e-5,
    )
    # Distance diagonal must be 0.0
    np.testing.assert_allclose(np.diag(ad_dense.uns["fine_distance"].to_numpy()), 0.0, atol=1e-12)


def test_exclusive_prox_exact_kkt():
    """Verify exact closed-form exclusive lasso prox satisfies KKT optimality to 1e-10."""
    rng = np.random.default_rng(7)
    m, G = 7, 50
    V = rng.normal(size=(m, G))
    V[:, 0] = 0.0  # all-zero column edge case
    alpha = 0.35
    W = V.copy()
    TGL_module._exclusive_prox_exact_inplace(
        W, [np.arange(m)], [alpha], step_size=1.0
    )
    for j in range(G):
        w = W[:, j]
        v = V[:, j]
        l1 = np.sum(np.abs(w))
        c = 2.0 * alpha * l1
        active = np.abs(w) > 0
        if np.any(active):
            np.testing.assert_allclose(w[active] + c * np.sign(w[active]), v[active], atol=1e-10)
        if np.any(~active):
            assert np.all(np.abs(v[~active]) <= c + 1e-10)


@pytest.mark.parametrize("sparse_x", [True, False])
@pytest.mark.parametrize("stage4_mode", ["enhanced", "legacy"])
def test_full_pipeline_sparse_and_dense(tmp_path, sparse_x, stage4_mode):
    """End-to-end 4-stage pipeline works cleanly on both sparse and dense AnnData."""
    adata = _make_synthetic_adata(n_per_block=45, n_genes=70, sparse_x=sparse_x, seed=1)
    runner = stEDGE.StEDGE(output_dir=str(tmp_path), verbose=False)
    res = runner.run_full_pipeline(
        adata,
        stages=(1, 2, 3, 4),
        stage1_kwargs=dict(resolution_range=(0.2, 1.0, 0.2), n_neighbors=10),
        stage2_kwargs=dict(seed_quantile=0.25, min_seed_size=3, con_min_size=5),
        stage3_kwargs=dict(target_n_domains=4, min_sim_quantile=0.5),
        stage4_kwargs=dict(
            max_genes=60,
            lam=0.1,
            lam_excl=0.1,
            max_iter=80,
            top_n=20,
            mode=stage4_mode,
            save_outputs=False,
        ),
    )
    ad_out = res["adata"]
    gt = res["gene_tree"]

    assert "p_edge" in ad_out.obs
    assert "fine" in ad_out.obs
    assert "domain" in ad_out.obs
    assert "domain_coarse" in ad_out.obs
    assert "domain_boundary_strength" in ad_out.uns
    assert gt["W"].shape[1] == 60
    assert len(gt["edge_rank"]) > 0

    # Verify compute_edge_discrimination returns a dict even when out_dir=None
    first_edge = next(iter(gt["task_info"]["edge_id"]))
    disc = TGL_module.compute_edge_discrimination(
        ad_out, gt, edge_id=first_edge, k=10, cv=3, use_raw=False, out_dir=None
    )
    assert isinstance(disc, dict)
    assert 0.0 <= disc["metrics"]["roc_auc"] <= 1.0


def test_stedge_instance_isolation_presets_and_merge_warnings(tmp_path):
    """Instance defaults are isolated, presets load cleanly, unknown kwargs warn."""
    m1 = stEDGE.StEDGE(output_dir=str(tmp_path / "m1"), verbose=False)
    m2 = stEDGE.StEDGE(output_dir=str(tmp_path / "m2"), verbose=False)
    m1.set_defaults(1, n_neighbors=99)
    assert m1.defaults_stage1["n_neighbors"] == 99
    assert m2.defaults_stage1["n_neighbors"] != 99

    p_vis = stEDGE.StEDGE.from_preset("visium", output_dir=str(tmp_path / "vis"), verbose=False)
    assert p_vis.defaults_stage2["min_seed_size"] == 0
    assert p_vis.defaults_stage3["min_sim_quantile"] == 0.8

    p_ss2 = stEDGE.StEDGE.from_preset("slide-seqv2", output_dir=str(tmp_path / "ss2"), verbose=False)
    assert p_ss2.defaults_stage3["min_gain"] == 2.5

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        m1._merge(m1.defaults_stage1, {"nonexistent_param": 123}, stage_name="test")
        assert any("nonexistent_param" in str(w.message) for w in rec)


def test_zero_iqr_seeds_and_min_seed_size_zero():
    """Zero-IQR seeds (p_edge == 0) still grow and min_seed_size=0 preserves singletons."""
    rng = np.random.default_rng(0)
    gx, gy = np.meshgrid(np.arange(10), np.arange(10))
    coords = np.column_stack([gx.ravel(), gy.ravel()]).astype(float)
    p_edge = np.full(100, 0.2, dtype=np.float32)
    # Create a 5-spot zero-p_edge seed + 1 isolated zero-p_edge singleton
    p_edge[[0, 1, 10, 11, 2]] = 0.0
    p_edge[99] = 0.0
    p_edge[50:70] = 0.8  # high boundary strip

    adata = ad.AnnData(X=rng.random((100, 5), dtype=np.float32))
    adata.obsm["spatial"] = coords
    adata.obs["p_edge"] = p_edge

    # Explicit min_seed_size=1 retains isolated singleton seeds; min_seed_size=0 uses edge-connected (>=2)
    utils.find_seed_regions(adata, seed_quantile=0.06, n_neighbors=4, min_seed_size=1)
    assert adata.obs["labeled_seeds"].astype(int).iloc[99] > 0  # singleton preserved!
    utils.find_seed_regions(adata, seed_quantile=0.06, n_neighbors=4, min_seed_size=0)
    assert adata.obs["labeled_seeds"].astype(int).iloc[99] == 0  # singleton filtered for edge-connected mode

    utils.compute_gradient(adata, k=6)
    utils.region_growing_segmentation(adata, global_thr_k=0.25)
    assert (adata.obs["region_label"].astype(int) > 0).sum() >= 5


def test_merge_gate2_stops_high_dti_and_unassigned_bridge_split():
    """Gate 2 halts merging when the best pair violates max_dti_threshold, and
    detect_new_domains_from_unassigned splits sparse single-linkage bridges."""
    adata = _make_synthetic_adata(n_per_block=20, n_genes=60, sparse_x=False, seed=3)
    doms = np.array(["1"] * 20 + ["2"] * 20 + ["3"] * 20 + ["4"] * 20)
    adata.obs["fine"] = pd.Categorical(doms)
    adata.obs["fine_DTI"] = np.array([0.9] * 40 + [0.1] * 40)
    sim = pd.DataFrame(
        [
            [0.0, 1.0, 0.01, 0.01],
            [1.0, 0.0, 0.01, 0.01],
            [0.01, 0.01, 0.0, 0.95],
            [0.01, 0.01, 0.95, 0.0],
        ],
        index=["1", "2", "3", "4"],
        columns=["1", "2", "3", "4"],
    )
    adata.uns["fine_similarity"] = sim
    adata.uns["fine_boundary_strength"] = pd.DataFrame(
        [
            {"domain_a": "1", "domain_b": "2", "strength": 0.1, "n_edges": 10},
            {"domain_a": "3", "domain_b": "4", "strength": 0.1, "n_edges": 10},
        ]
    )
    meta = utils.merge_clusters_by_DTI(
        adata,
        domain_key="fine",
        new_domain_key="domain",
        min_gain=0.5,
        max_dti_threshold=0.5,
        recompute_post=False,
    )
    # (3, 4) has higher gain due to stability (1 - DTI = 0.9 vs 0.1) so it merges first;
    # next best pair (1, 2) has merged DTI=0.9 > 0.5, halting further merges -> 3 domains.
    assert len(meta) == 3
    merged_groups = [set(v) for v in meta.values()]
    assert {"3", "4"} in merged_groups
    assert {"1"} in merged_groups and {"2"} in merged_groups

    # Single-linkage bridge test: two cliques of 15 connected by a single bridge node
    n_u = 31
    C = np.zeros((n_u, n_u), dtype=np.float32)
    C[:15, :15] = 0.9
    C[16:, 16:] = 0.9
    C[15, 0] = C[0, 15] = 0.8
    C[15, 16] = C[16, 15] = 0.8
    np.fill_diagonal(C, 0.0)
    ad_b = ad.AnnData(X=np.zeros((n_u, 2), dtype=np.float32))
    ad_b.obsm["consensus_freq"] = C
    ad_b.obs["con_region"] = pd.Categorical(np.zeros(n_u, dtype=int))
    utils.detect_new_domains_from_unassigned(ad_b, con_th_inner=0.7, min_size=10)
    # Must split the 31-node sparse bridge into 2 separate cohesive domains (not 1 giant blob)
    new_labels = ad_b.obs["con_region"].astype(int).to_numpy()
    assert len(set(new_labels[new_labels > 0])) == 2
    assert new_labels[0] != new_labels[20]

    # compute_domain_sim supports mass, raw, cosine
    ad_s = _make_synthetic_adata(n_per_block=20, n_genes=60, sparse_x=False, seed=4)
    ad_s.obsm["fine_soft_prob"] = np.random.default_rng(0).dirichlet([1, 1, 1], size=ad_s.n_obs)
    ad_s.uns["fine_soft_domains"] = np.array(["1", "2", "3"], dtype=object)
    for norm in ("mass", "raw", "cosine"):
        utils.compute_domain_sim(ad_s, domain_key="fine", norm=norm)
        dist = ad_s.uns["fine_distance"].to_numpy()
        assert np.allclose(np.diag(dist), 0.0)


def test_regression_fixes_misc():
    """Verify regression fixes for step_size, refine_label, plot_boundary, multi_scale."""
    adata = _make_synthetic_adata(n_per_block=25, n_genes=60, sparse_x=True, seed=5)

    # 1. refine_label works without POT
    adata.obs["lbl"] = adata.obs["ground_truth"].astype(str)
    refined = preprocess.refine_label(adata, radius=5, key="lbl", n_jobs=1)
    assert len(refined) == adata.n_obs

    # 2. plot_boundary.prepare_interface_data works when adata.raw is None
    assert adata.raw is None
    coords, expr = plot_boundary.prepare_interface_data(adata, np.arange(10), "gene_0")
    assert coords.shape == (10, 2) and expr.shape == (10,)

    # 3. util_multi_scale works when total features (n_types * n_scales) < 50
    adata_ms = adata.copy()
    util_multi_scale.radius_representation(adata_ms, use_rep="ground_truth", n_scales=3, nn_para=2.0)
    assert "X_pca" in adata_ms.obsm and adata_ms.obsm["X_pca"].shape[0] == adata_ms.n_obs

    # 4. plot_cluster_count_resolution ignores 'leiden_con'
    adata.obsm["clusters_results"] = pd.DataFrame(
        {"leiden_0.20": np.zeros(adata.n_obs, int), "leiden_0.40": np.ones(adata.n_obs, int), "leiden_con": np.zeros(adata.n_obs, int)},
        index=adata.obs_names,
    )
    fig, ax, _ = plot.plot_cluster_count_resolution(adata, show=False, close=True)
    assert fig is not None

    # 5. Stage 4 explicit step_size no longer raises UnboundLocalError
    adata.obs["fine"] = pd.Categorical(["1"] * 25 + ["2"] * 25 + ["3"] * 25 + ["4"] * 25)
    adata.obs["domain"] = pd.Categorical(["1"] * 50 + ["2"] * 50)
    adata.obs["domain_coarse"] = pd.Categorical(["1"] * 50 + ["2"] * 50)
    adata.uns["domain_map"] = {"1": ["1", "2"], "2": ["3", "4"]}
    adata.uns["domain_coarse_map"] = {"1": ["1"], "2": ["2"]}
    gt = TGL_module.rank_multiscale_genes_tree(
        adata, max_genes=25, step_size=1e-3, max_iter=10, verbose=False, out_dir=None
    )
    assert gt["W"].shape[1] == 25


def test_harmonic_lp_and_disconnected_fallback():
    """Edge-damped harmonic LP assigns all spots cleanly (incl. disconnected islands) and supports sklearn fallback."""
    adata = _make_synthetic_adata(n_per_block=30, n_genes=60, sparse_x=True, seed=11)
    # Create labeled cores (domains 1..4) and leave half of spots unlabeled (0)
    gt_codes = adata.obs["ground_truth"].cat.codes.to_numpy() + 1
    con = np.zeros_like(gt_codes)
    for d in (1, 2, 3, 4):
        idx = np.flatnonzero(gt_codes == d)
        con[idx[:12]] = d
    # Add a disconnected outlier spot far away
    adata.obsm["spatial"][-1] = np.array([1000.0, 1000.0])
    con[-1] = 0
    adata.obs["con_region"] = pd.Categorical(con)
    adata.obs["p_edge"] = np.where(con == 0, 0.7, 0.05).astype(np.float32)

    ad_harm = adata.copy()
    utils.label_propagation_with_pca(ad_harm, n_neighbors=6, method="harmonic", edge_beta=2.0)
    fine_h = ad_harm.obs["fine"].astype(int).to_numpy()
    assert np.all(fine_h > 0)
    # Labeled cores must be preserved exactly
    assert np.array_equal(fine_h[con > 0], con[con > 0])
    # Accuracy on unlabeled spots should be high (>0.85)
    unlab = con == 0
    assert (fine_h[unlab] == gt_codes[unlab]).mean() > 0.85

    ad_sk = adata.copy()
    utils.label_propagation_with_pca(ad_sk, n_neighbors=6, method="sklearn")
    fine_s = ad_sk.obs["fine"].astype(int).to_numpy()
    assert np.all(fine_s > 0)
    assert np.array_equal(fine_s[con > 0], con[con > 0])


def test_dynamic_dti_merge_modes_and_multiview_coarse():
    """Verify dti_mode=('dH','dDTI','legacy') and multi-view boundary-modulated coarse domains."""
    adata = _make_synthetic_adata(n_per_block=40, n_genes=60, sparse_x=True, seed=13)
    preprocess.consensus_clustering(
        adata,
        resolution_range=(0.3, 1.5, 0.3),
        n_neighbors=10,
        leiden_flavor="leidenalg",
        clustering_backend="threading",
        consensus_backend="threading",
        random_state=0,
    )
    utils.compute_boundary_probability(adata, n_neighbors=6)
    utils.find_seed_regions(adata, seed_quantile=0.25, n_neighbors=6, min_seed_size=3)
    utils.compute_gradient(adata, k=10)
    utils.region_growing_segmentation(adata, global_thr_k=0.35)
    utils.propagate_domains_from_regions(
        adata, con_th=0.6, detect_unassigned=True, con_th_inner=0.6, min_size=5
    )
    utils.label_propagation_with_pca(adata, n_components=20, n_neighbors=7, method="harmonic")
    utils.compute_transition_scores_entropy(adata, domain_key="fine")
    utils.compute_domain_sim(adata, domain_key="fine")
    utils.compute_domain_adjacency(adata, domain_key="fine", n_neighbors=6)

    for mode in ("dH", "dDTI", "legacy"):
        ad_m = adata.copy()
        meta = utils.merge_clusters_by_DTI(
            ad_m,
            domain_key="fine",
            new_domain_key="domain",
            target_n_domains=min(4, int(ad_m.obs["fine"].nunique())),
            dti_mode=mode,
            w_dti=0.3,
        )
        assert len(meta) >= 1
        assert "domain_gain_log" in ad_m.uns
        if mode == "dH":
            # Verify multi-view coarse search + graceful fallback without X_pca / boundary
            utils.compute_domain_adjacency(ad_m, domain_key="domain", n_neighbors=6)
            utils.search_coarse_domains(
                ad_m, domain_key="domain", pca_weight=0.5, boundary_gamma=1.0
            )
            assert "domain_coarse" in ad_m.obs
            ad_no_pca = ad_m.copy()
            del ad_no_pca.obsm["X_pca"]
            ad_no_pca.uns.pop("domain_boundary_strength", None)
            utils.search_coarse_domains(
                ad_no_pca, domain_key="domain", pca_weight=0.5, boundary_gamma=1.0
            )
            assert "domain_coarse" in ad_no_pca.obs


def test_multiscale_group_norm_auto_and_no_squidpy():
    """radius_representation works without squidpy and auto-selects group_norm by inner shell density."""
    adata_dense = _make_synthetic_adata(n_per_block=30, n_genes=60, sparse_x=True, seed=17)
    # Dense grid (step=1.0, radius=2.0 -> median > 3 cells in scale0 -> auto group_norm=True)
    util_multi_scale.radius_representation(
        adata_dense, use_rep="ground_truth", n_scales=3, nn_para=2.0, group_norm="auto"
    )
    assert adata_dense.uns["stedge_multiscale_group_norm"] is True
    assert "X_pca" in adata_dense.obsm
    # Row sums of non-empty ring scale0 should be ~1.0 when group_norm=True
    s0_sums = np.asarray(adata_dense.obsm["scale0"].sum(axis=1)).ravel()
    np.testing.assert_allclose(s0_sums[s0_sums > 0], 1.0, atol=1e-5)

    # Sparse coordinates (step=100.0, radius=2.0 -> scale0 is self-only median=1 < 3 -> auto group_norm=False)
    adata_sparse = _make_synthetic_adata(n_per_block=30, n_genes=60, sparse_x=True, seed=17)
    adata_sparse.obsm["spatial"] = adata_sparse.obsm["spatial"] * 100.0
    util_multi_scale.radius_representation(
        adata_sparse, use_rep="ground_truth", n_scales=3, nn_para=2.0, group_norm="auto"
    )
    assert adata_sparse.uns["stedge_multiscale_group_norm"] is False
    assert "X_pca" in adata_sparse.obsm


def test_evaluate_boundary_and_transition_breadth():
    """Verify quantitative boundary evaluation (node & edge) and transition breadth estimation."""
    adata = _make_synthetic_adata(n_per_block=36, n_genes=60, sparse_x=True, seed=19)
    # Assign high p_edge on ground-truth boundary spots
    coords = adata.obsm["spatial"]
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=7).fit(coords)
    nbrs = nn.kneighbors(coords, return_distance=False)[:, 1:]
    codes = adata.obs["ground_truth"].cat.codes.to_numpy()
    is_bnd = (codes[nbrs] != codes[:, None]).any(axis=1)
    rng = np.random.default_rng(0)
    adata.obs["p_edge"] = np.where(is_bnd, 0.85, 0.10) + rng.normal(0, 0.02, size=adata.n_obs)

    res_node = utils.evaluate_boundary(adata, gt_key="ground_truth", level="node", k=6)
    res_edge = utils.evaluate_boundary(adata, gt_key="ground_truth", level="edge", k=6)
    assert res_node["AUROC"] > 0.99 and res_node["AUPRC"] > 0.99
    assert res_edge["AUROC"] > 0.95 and res_edge["AUPRC"] > 0.80

    # Sigmoid transition along signed distance [-50, 50]: sharp vs broad
    x = np.linspace(-50.0, 50.0, 200)
    y_sharp = 1.0 / (1.0 + np.exp(-x / 3.0))
    y_broad = 1.0 / (1.0 + np.exp(-x / 15.0))
    b_sharp = plot_boundary.compute_transition_breadth(x, y_sharp, low_q=0.1, high_q=0.9, frac=0.15)
    b_broad = plot_boundary.compute_transition_breadth(x, y_broad, low_q=0.1, high_q=0.9, frac=0.15)
    assert b_sharp["direction"] == 1 and b_broad["direction"] == 1
    assert b_sharp["breadth"] < b_broad["breadth"]

    # Falling profile
    b_fall = plot_boundary.compute_transition_breadth(x, 1.0 - y_sharp, low_q=0.1, high_q=0.9, frac=0.15)
    assert b_fall["direction"] == -1
    assert abs(b_fall["breadth"] - b_sharp["breadth"]) < 5.0


def test_spline_free_interface_engine_on_closed_ring():
    """Verify spline-free signed distance, summarize_interfaces, and gradient genes work on closed rings."""
    rng = np.random.default_rng(21)
    gx, gy = np.meshgrid(np.arange(16), np.arange(16))
    coords = np.column_stack([gx.ravel(), gy.ravel()]).astype(float)
    r = np.hypot(coords[:, 0] - 7.5, coords[:, 1] - 7.5)
    dom = np.where(r <= 3.5, "Core", np.where(r <= 6.2, "Ring", "Outer"))

    n = len(coords)
    X = rng.normal(0.5, 0.05, size=(n, 20)).astype(np.float32)
    X[:, 0] += np.where(dom == "Core", 3.0, np.where(dom == "Ring", 1.2, 0.0))
    X[:, 1] += np.where(dom == "Outer", 3.0, 0.0)
    X = np.maximum(X, 0.0)

    adata = ad.AnnData(X=X)
    adata.var_names = [f"G{i}" for i in range(20)]
    adata.obsm["spatial"] = coords
    adata.obs["domain"] = pd.Categorical(dom)
    adata.obs["p_edge"] = np.where(np.abs(r - 3.5) < 1.1, 0.85, np.where(np.abs(r - 6.2) < 1.1, 0.35, 0.05))
    adata.obs["domain_TS"] = np.where(dom == "Core", 0.1, np.where(dom == "Ring", 0.5, 0.15))
    adata.obs["domain_DTI"] = np.where(dom == "Core", 0.1, np.where(dom == "Ring", 0.5, 0.15))

    geom = plot_boundary.compute_interface_signed_distance(adata, "Core", "Ring", n_neighbors=6)
    assert geom["n_edges"] >= 10
    assert np.all(geom["signed_distances"][geom["side"] < 0] <= 0)
    assert np.all(geom["signed_distances"][geom["side"] > 0] >= 0)

    df_if = plot_boundary.summarize_interfaces(adata, domain_key="domain", min_edges=5)
    assert len(df_if) >= 2
    assert set(["sharpness_score", "interface_type"]).issubset(df_if.columns)

    df_g = plot_boundary.find_interface_gradient_genes(adata, "Core", "Ring", top_n=5)
    assert df_g.iloc[0]["gene"] == "G0"
    assert df_g.iloc[0]["spearman_r"] < -0.5


def test_transition_series_and_focus_rings():
    """Verify automatic ordered transition series discovery and focus core-ring topology."""
    rng = np.random.default_rng(23)
    # 4 layered horizontal bands D1 -> D2 -> D3 -> D4 with monotonic PCA shift
    gx, gy = np.meshgrid(np.arange(16), np.arange(16))
    coords = np.column_stack([gx.ravel(), gy.ravel()]).astype(float)
    band = np.clip((coords[:, 1] // 4).astype(int) + 1, 1, 4)
    n = len(coords)
    X_pca = np.column_stack([band * 2.0 + rng.normal(0, 0.15, n), rng.normal(0, 0.2, (n, 5))])

    adata = ad.AnnData(X=np.maximum(rng.normal(0.5, 0.1, (n, 10)), 0.0).astype(np.float32))
    adata.var_names = [f"G{i}" for i in range(10)]
    adata.obsm["spatial"] = coords
    adata.obsm["X_pca"] = X_pca
    adata.obs["domain"] = pd.Categorical([str(b) for b in band])
    adata.obs["p_edge"] = np.where((coords[:, 1] % 4 == 0) | (coords[:, 1] % 4 == 3), 0.5, 0.1)
    adata.obs["domain_TS"] = np.where(band == 1, 0.1, np.where(band == 2, 0.45, 0.2))
    adata.obs["domain_DTI"] = adata.obs["domain_TS"]

    series = utils.find_transition_series(adata, domain_key="domain", min_edges=4, min_length=4, max_length=4)
    assert len(series) >= 1
    top_path = series[0]["path"]
    assert top_path in (["1", "2", "3", "4"], ["4", "3", "2", "1"])
    assert series[0]["mono_corr"] > 0.85

    # Focus extraction + concentric ring topology on band 1
    df_foci = utils.extract_domain_foci(adata, domain_id="1", domain_key="domain", min_focus_size=10)
    assert len(df_foci) == 1 and df_foci.iloc[0]["n_spots"] == 64
    ring_res = utils.analyze_focus_rings(
        adata, foci_key="domain_1_foci", domain_key="domain", max_hops=3, genes=["G0"], gene_sets={"S0": ["G0", "G1"]}
    )
    assert len(ring_res["summary"]) == 4  # rings 0..3
    assert ring_res["focus_contrast"].iloc[0]["ts_contrast_r1_minus_r0"] > 0.2


def test_parent_vs_branch_decoupling_cross_section_and_preprocess(tmp_path):
    """Verify StEDGE.preprocess(), parent-vs-branch decoupling, and cross-section projection."""
    ad_src = _make_synthetic_adata(n_per_block=45, n_genes=70, sparse_x=True, seed=31)
    # Remove precomputed PCA so StEDGE.preprocess builds it fresh
    del ad_src.obsm["X_pca"]
    model = stEDGE.StEDGE.from_preset("visium", output_dir=str(tmp_path), verbose=False)
    model.preprocess(ad_src, n_top_genes=60, n_comps=20)
    assert "X_pca" in ad_src.obsm and ad_src.raw is not None

    res = model.run_full_pipeline(
        ad_src,
        stages=(1, 2, 3, 4),
        stage1_kwargs=dict(resolution_range=(0.2, 1.0, 0.2), n_neighbors=10),
        stage2_kwargs=dict(seed_quantile=0.25, min_seed_size=3, con_min_size=5),
        stage3_kwargs=dict(target_n_domains=4, min_sim_quantile=0.5),
        stage4_kwargs=dict(max_genes=60, lam=0.1, lam_excl=0.1, max_iter=80, top_n=20, save_outputs=False),
    )
    ad_src, gt_src = res["adata"], res["gene_tree"]

    # Decouple root (or any multi-child internal node)
    ti = gt_src["task_info"]
    multi_nodes = [nid for nid, g in ti.groupby("node_id") if len(g) >= 2]
    assert len(multi_nodes) >= 1
    dec = TGL_module.extract_parent_vs_branch_programs(ad_src, gt_src, node_id=multi_nodes[0], top_n=10)
    assert len(dec["children"]) >= 2
    assert len(dec["branch_specific"]) == len(dec["children"])

    # Cross-section projection onto an independent second synthetic section
    ad_tgt = _make_synthetic_adata(n_per_block=40, n_genes=70, sparse_x=True, seed=99)
    ad_tgt.obs["domain"] = ad_tgt.obs["ground_truth"]
    dom_edges = [e for e in gt_src["edge_rank_bc"] if e.startswith("domain:")]
    proj = TGL_module.project_gene_tree(ad_tgt, gt_src, edge_ids=dom_edges, top_k=15, target_domain_key="domain")
    assert "projected_edge_scores" in ad_tgt.obsm
    assert proj["matches"]["transfer_auroc"].mean() > 0.90
