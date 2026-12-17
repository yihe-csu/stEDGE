"""
utils.py — Core algorithms for stEDGE Stages 1–3.

Includes:
- Exact dense / low-rank implicit consensus access (O(KN) memory for large N)
- Vectorized boundary probability and weighted least-squares gradient estimation
- Seed detection and boundary-preserving competitive region growing
- Consensus-based domain propagation and spatially constrained label propagation
- Entropy-based transition scores, DTI, domain similarity, boundary strength,
  DTI-guided hierarchical merging, and coarse-domain discovery
"""

from __future__ import annotations

import heapq
import os
from collections import defaultdict
from typing import Optional

import anndata as ad
import igraph as ig
import leidenalg
import networkx as nx
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import cg, spsolve
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.semi_supervised import LabelPropagation, LabelSpreading

from .preprocess import _connectivities_to_igraph, build_consensus_indicator


# ============================================================================
# Internal helper: unified dense / exact low-rank consensus access
# ============================================================================


class _ConsensusAccessor:
    """Transparently reads consensus values from dense ``consensus_freq`` or
    reconstructs exact consensus operations in O(KN) from ``clusters_results``.
    """

    def __init__(
        self,
        adata,
        cons_key: str = "consensus_freq",
        clusters_key: str = "clusters_results",
    ):
        self.n_obs = adata.n_obs
        meta = adata.uns.get("stedge_consensus", {}) if hasattr(adata, "uns") else {}
        self.zero_diagonal = bool(meta.get("zero_diagonal", True))

        if cons_key in adata.obsm and adata.obsm[cons_key] is not None:
            C = adata.obsm[cons_key]
            self.dense = C if isinstance(C, (np.ndarray, np.memmap)) else np.asarray(C)
            self.H = None
            self.K = None
            self.labels_kn = None
        elif clusters_key in adata.obsm:
            df = adata.obsm[clusters_key]
            if isinstance(df, pd.DataFrame):
                # Exclude optional consensus partition column (e.g. "leiden_con")
                cols = [c for c in df.columns if not str(c).endswith("_con")]
                arr = df[cols].to_numpy(dtype=np.int32).T  # (K, N)
            else:
                arr = np.asarray(df, dtype=np.int32).T
            self.dense = None
            self.labels_kn = arr
            self.K = arr.shape[0]
            self.H = build_consensus_indicator(arr, dtype=np.float32)
        else:
            raise KeyError(
                f"Neither adata.obsm['{cons_key}'] nor adata.obsm['{clusters_key}'] found. "
                "Run Stage 1 (consensus_clustering) first."
            )

    def neighbor_mean(self, neighbor_indices: np.ndarray, chunk_size: int = 8192) -> np.ndarray:
        """Return mean consensus between each spot i and its neighbors_indices[i]."""
        n_spots = neighbor_indices.shape[0]
        if self.dense is not None:
            out = np.empty(n_spots, dtype=np.float64)
            for s in range(0, n_spots, chunk_size):
                e = min(s + chunk_size, n_spots)
                rows = np.arange(s, e)[:, None]
                out[s:e] = self.dense[rows, neighbor_indices[s:e]].mean(axis=1)
            return out

        # Exact implicit evaluation: mean over K clusterings and k neighbors
        labels = self.labels_kn  # (K, N)
        K = self.K
        out = np.empty(n_spots, dtype=np.float64)
        for s in range(0, n_spots, chunk_size):
            e = min(s + chunk_size, n_spots)
            nbrs = neighbor_indices[s:e]  # (B, k_sp)
            # Compare each clustering k across batch B and spatial neighbors
            acc = np.zeros(e - s, dtype=np.float64)
            for k_idx in range(K):
                lk = labels[k_idx]
                acc += (lk[s:e, None] == lk[nbrs]).mean(axis=1)
            out[s:e] = acc / K
        return out

    def mean_with_subset(self, subset_indices: np.ndarray) -> np.ndarray:
        """Return vector v[j] = mean_{i in subset} C[i, j] for all j in [0, N)."""
        m = len(subset_indices)
        if m == 0:
            return np.zeros(self.n_obs, dtype=np.float64)
        if self.dense is not None:
            scores = self.dense[subset_indices].mean(axis=0)
            return np.asarray(scores, dtype=np.float64).ravel()

        h_sum = np.asarray(self.H[subset_indices].sum(axis=0)).ravel().astype(np.float64)
        scores = (self.H @ h_sum).astype(np.float64) / (self.K * m)
        if self.zero_diagonal:
            scores[subset_indices] -= 1.0 / m
            np.maximum(scores, 0.0, out=scores)
        return scores

    def domain_affinities(self, domain_to_idx: dict, unique_domains: list) -> np.ndarray:
        """Return (N, K_dom) matrix S[:, k] = mean_{j in domain_k} C[:, j]."""
        K_dom = len(unique_domains)
        if self.dense is not None:
            S = np.zeros((self.n_obs, K_dom), dtype=np.float64)
            for k, d in enumerate(unique_domains):
                idx_d = domain_to_idx[d]
                if len(idx_d) > 0:
                    S[:, k] = self.dense[:, idx_d].mean(axis=1)
            return S

        # Exact low-rank matrix multiply: S = (1/K) * H @ H_dom_mean
        M = self.H.shape[1]
        H_dom = np.zeros((M, K_dom), dtype=np.float64)
        for k, d in enumerate(unique_domains):
            idx_d = domain_to_idx[d]
            if len(idx_d) > 0:
                H_dom[:, k] = np.asarray(self.H[idx_d].mean(axis=0)).ravel()
        S = (self.H @ H_dom).astype(np.float64) / self.K
        if self.zero_diagonal:
            for k, d in enumerate(unique_domains):
                idx_d = domain_to_idx[d]
                if len(idx_d) > 0:
                    S[idx_d, k] -= 1.0 / len(idx_d)
            np.maximum(S, 0.0, out=S)
        return S

    def thresholded_subadjacency(
        self,
        subset_indices: np.ndarray,
        threshold: float,
        block_size: int = 2048,
    ) -> csr_matrix:
        """Return sparse undirected adjacency on ``subset_indices`` where C >= threshold."""
        u = len(subset_indices)
        if u == 0:
            return csr_matrix((0, 0), dtype=np.uint8)

        if self.dense is not None:
            sub_freq = self.dense[np.ix_(subset_indices, subset_indices)]
            if sparse.issparse(sub_freq):
                adj = (sub_freq >= threshold).astype(np.uint8).tocsr()
            else:
                adj = csr_matrix(sub_freq >= threshold, dtype=np.uint8)
            adj.setdiag(0)
            adj.eliminate_zeros()
            return adj

        H_u = self.H[subset_indices]
        H_u_T = H_u.T.tocsc()
        row_parts, col_parts = [], []
        inv_k = np.float32(1.0 / self.K)
        for s in range(0, u, block_size):
            e = min(s + block_size, u)
            blk = (H_u[s:e] @ H_u_T).toarray().astype(np.float32, copy=False)
            blk *= inv_k
            # Zero out diagonal entries in this block
            diag_idx = np.arange(e - s)
            blk[diag_idx, diag_idx + s] = 0.0
            r_loc, c_loc = np.nonzero(blk >= threshold)
            if r_loc.size > 0:
                row_parts.append(r_loc + s)
                col_parts.append(c_loc)

        if not row_parts:
            return csr_matrix((u, u), dtype=np.uint8)
        rows = np.concatenate(row_parts)
        cols = np.concatenate(col_parts)
        data = np.ones(rows.size, dtype=np.uint8)
        adj = csr_matrix((data, (rows, cols)), shape=(u, u), dtype=np.uint8)
        adj.eliminate_zeros()
        return adj


# ============================================================================
# Stage 1b: Boundary probability
# ============================================================================


def compute_boundary_probability(adata, n_neighbors=6):
    """Compute boundary probability (local inconsistency) for each spot.

    Stores the result in ``adata.obs["p_edge"]`` and ``adata.obs["a_p_edge"]``.
    Works seamlessly with both dense ``consensus_freq`` and implicit low-rank
    consensus without copying the N×N matrix.

    Parameters
    ----------
    adata : AnnData
        Must contain ``obsm["spatial"]`` and either ``obsm["consensus_freq"]``
        or ``obsm["clusters_results"]``.
    n_neighbors : int
        Number of spatial neighbours for the local agreement window.
    """
    coords = np.asarray(adata.obsm["spatial"], dtype=np.float64)
    n_spots = coords.shape[0]
    k = min(int(n_neighbors), max(1, n_spots - 1))

    nbrs = NearestNeighbors(n_neighbors=k + 1, algorithm="ball_tree").fit(coords)
    _, indices = nbrs.kneighbors(coords)
    neighbor_indices = indices[:, 1:]  # exclude self

    cons = _ConsensusAccessor(adata)
    local_agreement = cons.neighbor_mean(neighbor_indices)
    p_edge = np.clip(1.0 - local_agreement, 0.0, 1.0).astype(np.float32)

    adata.obs["p_edge"] = p_edge
    adata.obs["a_p_edge"] = (1.0 - p_edge).astype(np.float32)

    print(">>> Computed boundary probabilities and stored in adata.obs['p_edge'].")


# ============================================================================
# Stage 2: Gradient, seed detection, region growing, propagation
# ============================================================================


def compute_gradient(adata, norm=False, k=12, smooth=False):
    """Compute spatial gradient of ``p_edge`` at each spot via weighted least squares.

    Excludes self from the k spatial neighbors and uses batched NumPy linear
    algebra for O(N·k) vectorized execution.

    Parameters
    ----------
    adata : AnnData
        Must contain ``obs["p_edge"]`` and ``obsm["spatial"]``.
    norm : bool
        Whether to standardize spatial coordinates (default False).
    k : int
        Number of spatial neighbors for gradient estimation (default 12).
    smooth : bool
        Whether to pre-smooth ``p_edge`` with local Gaussian averaging (default False).
    """
    p_edge = np.asarray(adata.obs["p_edge"].values, dtype=np.float64)
    coords = np.asarray(adata.obsm["spatial"], dtype=np.float64).copy()
    n, d = coords.shape

    if norm:
        coords = (coords - coords.mean(axis=0)) / (coords.std(axis=0) + 1e-8)

    k_eff = min(int(k), max(1, n - 1))
    # Request k_eff + 1 and drop self (col 0) so all k_eff neighbors are genuine neighbors
    nbrs = NearestNeighbors(n_neighbors=k_eff + 1).fit(coords)
    dist_all, idx_all = nbrs.kneighbors(coords)
    dist = dist_all[:, 1:]     # (N, k_eff)
    indices = idx_all[:, 1:]   # (N, k_eff)

    if smooth:
        sigma = float(np.median(dist)) * 0.5 + 1e-8
        w_s = np.exp(-0.5 * (dist / sigma) ** 2)
        p_nbr = p_edge[indices]
        p_edge_work = (w_s * p_nbr).sum(axis=1) / (w_s.sum(axis=1) + 1e-12)
    else:
        p_edge_work = p_edge

    # Vectorized weighted local least squares:
    # min_g sum_j w_ij (delta_p_ij - g^T delta_x_ij)^2 + 1e-6 ||g||^2
    delta_p = p_edge_work[indices] - p_edge_work[:, None]         # (N, k_eff)
    delta_coords = coords[indices] - coords[:, None, :]           # (N, k_eff, d)

    med_dist = np.median(dist, axis=1, keepdims=True) + 1e-8      # (N, 1)
    weights = np.exp(-0.5 * (dist / med_dist) ** 2)               # (N, k_eff)

    # Normal equations: A[i] = X_i^T W_i X_i + 1e-6 I,  b[i] = X_i^T W_i y_i
    w_dx = delta_coords * weights[:, :, None]                     # (N, k_eff, d)
    A = np.einsum("nki,nkj->nij", w_dx, delta_coords)             # (N, d, d)
    A[:, np.arange(d), np.arange(d)] += 1e-6
    b = np.einsum("nki,nk->ni", w_dx, delta_p)                    # (N, d)

    try:
        grad = np.linalg.solve(A, b[:, :, None])[:, :, 0]
    except np.linalg.LinAlgError:
        grad = np.zeros((n, d), dtype=np.float64)
        for i in range(n):
            try:
                grad[i] = np.linalg.solve(A[i], b[i])
            except np.linalg.LinAlgError:
                grad[i] = np.linalg.lstsq(delta_coords[i], delta_p[i], rcond=None)[0]

    adata.obsm["grad_p_edge"] = grad
    print(">>> Computed gradient of p_edge and stored in adata.obsm['grad_p_edge'].")
    return


def find_seed_regions(
    adata,
    seed_quantile=0.10,
    n_neighbors=6,
    min_seed_size=5,
):
    """Seed region detection via global ``p_edge`` quantile.

    Selects the lowest ``seed_quantile`` fraction of ``p_edge`` spots as
    seed candidates, builds a spatial kNN graph among them, and extracts
    connected components (including isolated candidates when ``min_seed_size <= 1``).
    Components smaller than ``min_seed_size`` are discarded.
    """
    coords = np.asarray(adata.obsm["spatial"], dtype=np.float64)
    p_edge = np.asarray(adata.obs["p_edge"].values, dtype=np.float64)
    n = len(p_edge)

    # ---- 1. Quantile threshold ----
    p_cap = float(np.quantile(p_edge, seed_quantile))
    seed_mask = p_edge <= p_cap
    low_p_indices = np.flatnonzero(seed_mask)

    # ---- 2. Spatial kNN graph (exclude self) ----
    k_eff = min(int(n_neighbors), max(1, n - 1))
    nn = NearestNeighbors(n_neighbors=k_eff + 1).fit(coords)
    knn_graph = nn.kneighbors(coords, return_distance=False)[:, 1:]

    # ---- 3. Connected components among low-p_edge candidates (fast sparse csgraph) ----
    m = len(low_p_indices)
    labeled_seeds = np.zeros(n, dtype=np.int32)
    sizes = []

    if m > 0:
        global_to_local = np.full(n, -1, dtype=np.int32)
        global_to_local[low_p_indices] = np.arange(m, dtype=np.int32)

        nbrs_sub = knn_graph[low_p_indices]                    # (m, k_eff)
        dst_local = global_to_local[nbrs_sub]                  # (m, k_eff)
        valid = dst_local >= 0
        src_local = np.broadcast_to(np.arange(m, dtype=np.int32)[:, None], dst_local.shape)[valid]
        dst_valid = dst_local[valid]

        adj = csr_matrix(
            (np.ones(src_local.size, dtype=np.uint8), (src_local, dst_valid)),
            shape=(m, m),
            dtype=np.uint8,
        )
        # Undirected connected components on all m candidate nodes (includes singletons!)
        n_comp, comp_ids = connected_components(adj, directed=False, connection="weak")

        comp_counts = np.bincount(comp_ids, minlength=n_comp)
        # min_seed_size=0 matches edge-connected seed semantics (>=2 spots);
        # pass min_seed_size=1 explicitly to retain isolated single-spot seeds.
        min_sz = 2 if int(min_seed_size) <= 0 else int(min_seed_size)
        valid_comps = np.flatnonzero(comp_counts >= min_sz)

        # Assign contiguous 1..R labels (deterministic order by first member index)
        if valid_comps.size > 0:
            remap = np.zeros(n_comp, dtype=np.int32)
            for new_lbl, cid in enumerate(valid_comps, start=1):
                remap[cid] = new_lbl
                sizes.append(int(comp_counts[cid]))
            labeled_seeds[low_p_indices] = remap[comp_ids]

    adata.obs["labeled_seeds"] = pd.Categorical(labeled_seeds)
    adata.obsm["knn_graph"] = knn_graph

    n_seed_points = int((labeled_seeds > 0).sum())
    if sizes:
        print(
            f">>> Found {len(sizes)} seed regions "
            f"(seed_quantile={seed_quantile:.2f}, p_cap={p_cap:.5f})."
        )
        print(f"    Seed points: {n_seed_points}/{n} ({n_seed_points / n:.3f})")
        print(
            f"    Seed size: min={np.min(sizes)}, "
            f"median={np.median(sizes):.1f}, max={np.max(sizes)}"
        )
    else:
        print(">>> No valid seed regions found.")

    return


def region_growing_segmentation(
    adata,
    global_thr_k=0.25,
    jump_thr=None,
    jump_thr_quantile=0.95,
    use_global_cap=True,
    hole_fill=True,
    hole_fill_thr="global",
    output_dir=None,
    save_log=False,
):
    """Boundary-preserving competitive region growing.

    All seeds compete in a shared priority queue with priority relaxation
    (strictly lower-barrier paths to a candidate are not blocked).
    Zero-variance seeds (``sq3 == 0`` in crisp tissues) fall back to
    ``global_thr`` so cores are not artificially frozen at threshold 0.
    """
    coords = np.asarray(adata.obsm["spatial"], dtype=np.float64)
    p_edge = np.asarray(adata.obs["p_edge"].values, dtype=np.float64)
    knn_graph = np.asarray(adata.obsm["knn_graph"], dtype=np.int64)
    labeled_seeds = np.asarray(adata.obs["labeled_seeds"].values, dtype=int)
    grad_p_edge = adata.obsm.get("grad_p_edge", None)
    if grad_p_edge is not None:
        grad_p_edge = np.asarray(grad_p_edge, dtype=np.float64)
    n = len(p_edge)
    labels = np.zeros(n, dtype=np.int32)

    unique_seeds = np.unique(labeled_seeds)
    unique_seeds = unique_seeds[unique_seeds > 0]
    if len(unique_seeds) == 0:
        adata.obs["region_label"] = pd.Categorical(labels)
        adata.uns["region_growing_log"] = pd.DataFrame()
        print(">>> No seeds found. All labels set to 0.")
        return

    # ---- 1. Global & jump thresholds (Eq. 5) ----
    global_q1, global_q3 = np.percentile(p_edge, [25, 75])
    global_thr = float(global_q1 + global_thr_k * (global_q3 - global_q1))

    if jump_thr is None:
        # Vectorized over all unique undirected kNN edges
        src = np.repeat(np.arange(n, dtype=np.int64), knn_graph.shape[1])
        dst = knn_graph.ravel()
        a = np.minimum(src, dst)
        b = np.maximum(src, dst)
        edge_codes = a * n + b
        _, uniq_idx = np.unique(edge_codes, return_index=True)
        diffs = np.abs(p_edge[a[uniq_idx]] - p_edge[b[uniq_idx]])
        jump_thr = float(np.quantile(diffs, jump_thr_quantile)) if diffs.size > 0 else np.inf

    # ---- 2. Per-seed thresholds (Eq. 5) ----
    seed_thresholds = {}
    for sl in unique_seeds:
        seed_pe = p_edge[labeled_seeds == sl]
        if len(seed_pe) >= 3:
            sq1, sq3 = np.percentile(seed_pe, [25, 75])
            seed_thr = float(sq3 + global_thr_k * (sq3 - sq1))
        else:
            seed_thr = global_thr
        seed_thresholds[int(sl)] = min(seed_thr, global_thr) if use_global_cap else seed_thr

    # Precompute unit direction vectors along kNN edges if gradient is present
    if grad_p_edge is not None:
        dirs = coords[knn_graph] - coords[:, None, :]              # (N, k, 2)
        norms = np.linalg.norm(dirs, axis=2, keepdims=True)        # (N, k, 1)
        valid_norm = norms > 1e-8
        unit_dirs = np.divide(dirs, norms, out=np.zeros_like(dirs), where=valid_norm)
        dot_vals = np.einsum("nd,nkd->nk", grad_p_edge, unit_dirs)
        toward_all = np.maximum(0.0, dot_vals)
    else:
        toward_all = np.zeros(knn_graph.shape, dtype=np.float64)

    # ---- 3. Init: stamp ALL seeds first, then push frontiers ----
    labels[:] = labeled_seeds.astype(np.int32)
    heap = []
    best_prio = {}
    growth_log = [] if save_log else None

    for sl in unique_seeds:
        sl_int = int(sl)
        for i in np.flatnonzero(labeled_seeds == sl_int):
            pe_i = p_edge[i]
            nbrs_i = knn_graph[i]
            tw_i = toward_all[i]
            for pos_idx in range(nbrs_i.shape[0]):
                j = int(nbrs_i[pos_idx])
                if labels[j] > 0:
                    continue
                pe_j = p_edge[j]
                eb = pe_i if pe_i >= pe_j else pe_j
                prio = (float(tw_i[pos_idx]), float(eb), float(pe_j), float(abs(pe_j - pe_i)), sl_int)
                key = (sl_int, j)
                prev = best_prio.get(key)
                if prev is not None and prio >= prev:
                    continue
                best_prio[key] = prio
                heapq.heappush(heap, (prio, sl_int, int(i), j))

    # ---- 4. Competitive expansion with priority relaxation ----
    while heap:
        prio, seed_label, parent, j = heapq.heappop(heap)
        if labels[j] > 0:
            continue
        key = (seed_label, j)
        # Skip stale heap entries superseded by a better path
        if best_prio.get(key) != prio:
            continue

        _, edge_bar, pe_j, local_jump, _ = prio
        thr = seed_thresholds[seed_label]
        accepted = (pe_j <= thr) and (edge_bar <= thr) and (local_jump <= jump_thr)

        if save_log:
            growth_log.append(
                dict(
                    seed_label=seed_label,
                    node=j,
                    parent=parent,
                    pe_node=pe_j,
                    pe_parent=p_edge[parent],
                    edge_barrier=edge_bar,
                    local_jump=local_jump,
                    seed_thr=thr,
                    global_thr=global_thr,
                    jump_thr=jump_thr,
                    accepted=accepted,
                )
            )

        if not accepted:
            continue

        labels[j] = seed_label
        nbrs_j = knn_graph[j]
        tw_j = toward_all[j]
        for pos_idx in range(nbrs_j.shape[0]):
            k_node = int(nbrs_j[pos_idx])
            if labels[k_node] > 0:
                continue
            pe_k = p_edge[k_node]
            eb_k = pe_j if pe_j >= pe_k else pe_k
            prio_k = (
                float(tw_j[pos_idx]),
                float(eb_k),
                float(pe_k),
                float(abs(pe_k - pe_j)),
                seed_label,
            )
            key_k = (seed_label, k_node)
            prev_k = best_prio.get(key_k)
            if prev_k is not None and prio_k >= prev_k:
                continue
            best_prio[key_k] = prio_k
            heapq.heappush(heap, (prio_k, seed_label, j, k_node))

    # ---- 5. Synchronous conservative hole filling (no index-order cascade) ----
    n_unlabeled_before = int((labels == 0).sum())
    filled = 0
    if hole_fill and n_unlabeled_before > 0:
        unlabeled_idx = np.flatnonzero(labels == 0)
        new_fills = []
        for i in unlabeled_idx:
            nbr = labels[knn_graph[i]]
            pos_nbr = nbr[nbr > 0]
            if pos_nbr.size == 0 or not np.all(pos_nbr == pos_nbr[0]):
                continue
            fl = int(pos_nbr[0])
            thr = seed_thresholds.get(fl, global_thr) if hole_fill_thr == "seed" else global_thr
            if p_edge[i] <= thr:
                new_fills.append((i, fl))
        for i, fl in new_fills:
            labels[i] = fl
        filled = len(new_fills)

    # ---- 6. Write back ----
    adata.obs["region_label"] = pd.Categorical(labels)
    if save_log:
        log_df = pd.DataFrame(growth_log)
        adata.uns["region_growing_log"] = log_df
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            log_df.to_csv(os.path.join(output_dir, "region_growing_log.csv"), index=False)
    else:
        adata.uns["region_growing_log"] = pd.DataFrame()

    n_assigned = int((labels > 0).sum())
    print(">>> Boundary-preserving region growing completed.")
    print(f"    Seeds: {len(unique_seeds)}  |  Assigned: {n_assigned}/{n}")
    print(f"    Global thr: {global_thr:.5f}  |  Jump thr: {jump_thr:.5f}")
    print(f"    Unlabeled → holes filled: {filled}  |  remaining: {n_unlabeled_before - filled}")
    print("    Labels stored in adata.obs['region_label'].")
    return


def propagate_domains_from_regions(
    adata,
    con_th=0.7,
    detect_unassigned=False,
    con_th_inner=0.7,
    min_size=20,
    con_region_key="con_region",
    spatial_n_neighbors=9,
    split_sparse_components: bool = True,
    min_component_density: float = 0.5,
    min_bridge_fraction: float = 0.05,
):
    """Consensus-based domain propagation from ``region_label`` seeds.

    Precomputes the spatial kNN graph once and uses exact dense or low-rank
    consensus scoring (Eq. 6).
    """
    region_labels = np.asarray(adata.obs["region_label"].values)
    cons = _ConsensusAccessor(adata)
    n_spots = adata.n_obs

    con_region = np.zeros(n_spots, dtype=np.int32)
    assigned_mask = np.zeros(n_spots, dtype=bool)
    current_label = 1

    region_ids, region_sizes = np.unique(region_labels, return_counts=True)
    region_info = [(r, int(s)) for r, s in zip(region_ids, region_sizes) if r != 0]
    region_info.sort(key=lambda x: -x[1])
    sorted_regions = [r for r, _ in region_info]

    # Precompute spatial kNN ONCE outside the region loop
    coords = np.asarray(adata.obsm["spatial"], dtype=np.float64)
    k_sp = min(int(spatial_n_neighbors), max(1, n_spots - 1))
    nbrs = NearestNeighbors(n_neighbors=k_sp + 1).fit(coords)
    all_neighbors = nbrs.kneighbors(coords, return_distance=False)[:, 1:]  # (N, k_sp)

    for r in sorted_regions:
        region_indices = np.flatnonzero(region_labels == r)
        if np.all(assigned_mask[region_indices]):
            continue

        cluster_scores = cons.mean_with_subset(region_indices)
        cand_mask = (cluster_scores >= con_th) & (~assigned_mask)
        if not np.any(cand_mask):
            continue

        cluster_mask = cand_mask.copy()

        # Synchronous absorption of unassigned spots fully surrounded by this cluster
        unassigned_idx = np.flatnonzero((~assigned_mask) & (~cluster_mask))
        if unassigned_idx.size > 0:
            surrounded = np.all(cluster_mask[all_neighbors[unassigned_idx]], axis=1)
            if np.any(surrounded):
                cluster_mask[unassigned_idx[surrounded]] = True

        # Remove isolated spots (no spatial neighbour in cluster)
        cluster_idx = np.flatnonzero(cluster_mask)
        if cluster_idx.size > 0:
            has_nbr = np.any(cluster_mask[all_neighbors[cluster_idx]], axis=1)
            if not np.all(has_nbr):
                cluster_mask[cluster_idx[~has_nbr]] = False

        final_idx = np.flatnonzero(cluster_mask)
        if final_idx.size == 0:
            continue

        con_region[final_idx] = current_label
        assigned_mask[final_idx] = True
        current_label += 1

    adata.obs[con_region_key] = pd.Categorical(con_region)

    n_assigned = int((con_region > 0).sum())
    print(">>> Completed domain propagation by Con.")
    print(f"    - {current_label - 1} domains, {n_assigned}/{n_spots} spots assigned.")
    print(f"    - Con domain labels stored in adata.obs['{con_region_key}'].")

    if detect_unassigned:
        print(">>> Detecting new domains from unassigned points.")
        detect_new_domains_from_unassigned(
            adata,
            con_th_inner=con_th_inner,
            min_size=min_size,
            con_region_key=con_region_key,
            split_sparse_components=split_sparse_components,
            min_component_density=min_component_density,
            min_bridge_fraction=min_bridge_fraction,
        )

    return


def detect_new_domains_from_unassigned(
    adata,
    con_th_inner=0.7,
    min_size=20,
    con_region_key="con_region",
    split_sparse_components: bool = True,
    min_component_density: float = 0.5,
    min_bridge_fraction: float = 0.05,
    random_state: int = 0,
):
    """Detect new domains from unassigned spots via thresholded consensus graph.

    When ``split_sparse_components=True`` (default), macroscopic
    connected components (spanning at least ``min_bridge_fraction`` of the
    dataset) whose internal edge density falls below ``min_component_density``
    — indicating single-linkage chaining across transitional/boundary spots —
    are partitioned with Leiden community detection so only cohesive
    sub-domains meeting both ``min_size`` and ``min_component_density`` are
    promoted, while loose boundary spots are left for spatially constrained
    label propagation.
    """
    con_region = adata.obs[con_region_key].astype(int).to_numpy().copy()
    unassigned = np.flatnonzero(con_region == 0)
    if len(unassigned) == 0:
        print("  - No unassigned points to process.")
        return

    cons = _ConsensusAccessor(adata)
    adj = cons.thresholded_subadjacency(unassigned, threshold=float(con_th_inner))

    n_components, comp_labels = connected_components(adj, directed=False, connection="weak")
    comp_counts = np.bincount(comp_labels, minlength=n_components)
    min_bridge_size = max(2 * int(min_size), int(np.ceil(float(min_bridge_fraction) * adata.n_obs)))

    max_label = int(con_region.max())
    new_count = 0
    for comp_id in range(n_components):
        sz = int(comp_counts[comp_id])
        if sz < min_size:
            continue
        local_idx = np.flatnonzero(comp_labels == comp_id)
        if not split_sparse_components or sz < min_bridge_size or sz <= 2:
            max_label += 1
            new_count += 1
            con_region[unassigned[local_idx]] = max_label
            continue

        sub = adj[local_idx][:, local_idx]
        density = float(sub.nnz) / max(1, sz * (sz - 1))
        if density >= min_component_density:
            max_label += 1
            new_count += 1
            con_region[unassigned[local_idx]] = max_label
            continue

        # Split sparse single-linkage bridge via Leiden on the undirected subgraph
        triu = sparse.triu(sub, k=1).tocoo()
        if triu.nnz == 0:
            continue
        edges = np.column_stack((triu.row, triu.col))
        g = ig.Graph(n=sz, edges=edges, directed=False)
        part = leidenalg.find_partition(
            g,
            leidenalg.RBConfigurationVertexPartition,
            resolution_parameter=1.0,
            seed=int(random_state),
        )
        mem = np.asarray(part.membership, dtype=np.int32)
        for m_id in np.unique(mem):
            sub_loc = local_idx[mem == m_id]
            sub_sz = len(sub_loc)
            if sub_sz < min_size:
                continue
            if sub_sz <= 2:
                d2 = 1.0
            else:
                sub2 = adj[sub_loc][:, sub_loc]
                d2 = float(sub2.nnz) / max(1, sub_sz * (sub_sz - 1))
            if d2 >= min_component_density:
                max_label += 1
                new_count += 1
                con_region[unassigned[sub_loc]] = max_label

    adata.obs[con_region_key] = pd.Categorical(con_region)
    print(f"  - New domains detected from unassigned points: {new_count}")
    return


def _build_joint_lp_features(
    adata,
    n_components: int = 50,
    spatial_weight: float = 0.3,
    use_rep: Optional[str] = "X_pca",
) -> np.ndarray:
    """Build joint expression + spatial feature matrix for label propagation.

    Reuses ``adata.obsm[use_rep]`` when available (avoiding redundant full-gene
    PCA and preserving multiscale neighborhood embeddings on high-resolution
    platforms). Safely handles sparse ``adata.X`` via TruncatedSVD when needed.
    """
    n_obs = adata.n_obs

    if use_rep is not None and use_rep in adata.obsm:
        X_rep = np.asarray(adata.obsm[use_rep], dtype=np.float64)
        if X_rep.ndim == 2 and X_rep.shape[0] == n_obs and X_rep.shape[1] > 0:
            X_pca = X_rep[:, : min(int(n_components), X_rep.shape[1])]
        else:
            X_pca = None
    else:
        X_pca = None

    if X_pca is None:
        X = adata.X
        k = max(1, min(int(n_components), n_obs - 1, adata.n_vars - 1))
        if sparse.issparse(X):
            svd = TruncatedSVD(n_components=k, random_state=0)
            X_pca = svd.fit_transform(X).astype(np.float64, copy=False)
        else:
            pca = PCA(n_components=k, random_state=0)
            X_pca = pca.fit_transform(np.asarray(X, dtype=np.float64))

    if spatial_weight > 0:
        coords = np.asarray(adata.obsm["spatial"], dtype=np.float64)
        coords_norm = (coords - coords.mean(axis=0)) / (coords.std(axis=0) + 1e-8)
        pca_std = float(np.std(X_pca))
        if pca_std < 1e-12:
            pca_std = 1.0
        X_combined = np.hstack([X_pca, float(spatial_weight) * coords_norm * pca_std])
    else:
        X_combined = X_pca

    return X_combined


def _fill_disconnected_labels(
    X_combined: np.ndarray,
    transduction: np.ndarray,
    label_distributions: np.ndarray,
    orig_labels: np.ndarray,
) -> np.ndarray:
    """Fix unlabeled spots in disconnected kNN components where LabelPropagation
    yields zero/NaN probability distributions by assigning nearest labeled spot.
    """
    new_labels = np.asarray(transduction, dtype=np.int64).copy()
    labeled_mask = orig_labels != 0
    new_labels[labeled_mask] = orig_labels[labeled_mask]

    unlabeled_mask = ~labeled_mask
    if not np.any(unlabeled_mask) or not np.any(labeled_mask):
        return new_labels

    # Detect disconnected nodes: NaN or all-zero distribution row or invalid label <= 0
    dist_sums = np.nansum(label_distributions, axis=1)
    bad_mask = unlabeled_mask & (
        (~np.isfinite(dist_sums)) | (dist_sums <= 1e-12) | (new_labels <= 0)
    )
    if np.any(bad_mask):
        labeled_idx = np.flatnonzero(labeled_mask)
        bad_idx = np.flatnonzero(bad_mask)
        nn = NearestNeighbors(n_neighbors=1).fit(X_combined[labeled_idx])
        nearest = nn.kneighbors(X_combined[bad_idx], return_distance=False).ravel()
        new_labels[bad_idx] = orig_labels[labeled_idx[nearest]]

    return new_labels


def label_spreading_with_pca(
    adata,
    n_components=50,
    n_neighbors=7,
    alpha=0.8,
    spatial_weight=0.3,
    use_rep: Optional[str] = "X_pca",
):
    """PCA-based LabelSpreading with spatial constraint (sparse-safe)."""
    orig_labels = adata.obs["con_region"].astype(int).to_numpy()

    if np.all(orig_labels != 0):
        adata.obs["fine"] = pd.Categorical(orig_labels.astype(int)).rename_categories(str)
        return None
    if np.all(orig_labels == 0):
        raise ValueError("No labeled spots in adata.obs['con_region'] for label spreading.")

    X_combined = _build_joint_lp_features(
        adata, n_components=n_components, spatial_weight=spatial_weight, use_rep=use_rep
    )
    y = np.where(orig_labels == 0, -1, orig_labels)
    k_eff = min(int(n_neighbors), max(1, adata.n_obs - 1))

    model = LabelSpreading(
        kernel="knn",
        n_neighbors=k_eff,
        alpha=alpha,
        max_iter=1000,
    )
    model.fit(X_combined, y)

    new_labels = _fill_disconnected_labels(
        X_combined, model.transduction_, model.label_distributions_, orig_labels
    )
    adata.obs["fine"] = pd.Categorical(new_labels.astype(int)).rename_categories(str)
    return model


def label_propagation_with_pca(
    adata,
    n_components: int = 50,
    n_neighbors: int = 7,
    spatial_weight: float = 0.3,
    use_rep: Optional[str] = "X_pca",
    method: str = "harmonic",
    edge_beta: float = 2.0,
):
    """Spatially constrained, edge-damped label propagation for fine domains.

    Parameters
    ----------
    adata : AnnData
        Must contain ``obs["con_region"]`` and ``obsm["spatial"]``.
    n_components : int
        Maximum number of embedding dimensions to use (default 50).
    n_neighbors : int
        Number of kNN neighbors in the joint expression-spatial space (default 7).
    spatial_weight : float
        Relative weight on standardized spatial coordinates (default 0.3).
    use_rep : str or None
        Embedding key in ``adata.obsm`` (default ``"X_pca"``).
    method : {"harmonic", "sklearn"}, default "harmonic"
        - ``"harmonic"`` (default): exact sparse harmonic function on a
          self-tuning Gaussian affinity graph with ``p_edge`` boundary damping
          ``exp(-edge_beta * 0.5 * (p_i + p_j))``. Solves the SPD linear system
          directly via ``spsolve`` (or Jacobi-preconditioned CG when ``|U| > 12000``),
          eliminating ``sklearn.LabelPropagation`` convergence warnings and running
          2×–15× faster on large Xenium/Slide-seqV2 datasets.
        - ``"sklearn"``: legacy ``sklearn.semi_supervised.LabelPropagation(kernel="knn")``.
    edge_beta : float, default 2.0
        Boundary-damping strength for ``method="harmonic"`` (``0.0`` disables
        edge damping).
    """
    orig_labels = adata.obs["con_region"].astype(int).to_numpy()

    if np.all(orig_labels != 0):
        adata.obs["fine"] = pd.Categorical(orig_labels.astype(int)).rename_categories(str)
        print(">>> All spots already assigned in con_region; copied directly to adata.obs['fine'].")
        return None
    if np.all(orig_labels == 0):
        raise ValueError("No labeled spots in adata.obs['con_region'] for label propagation.")

    X_combined = _build_joint_lp_features(
        adata, n_components=n_components, spatial_weight=spatial_weight, use_rep=use_rep
    )
    k_eff = min(int(n_neighbors), max(1, adata.n_obs - 1))

    if method == "sklearn":
        y = np.where(orig_labels == 0, -1, orig_labels)
        model = LabelPropagation(
            kernel="knn",
            n_neighbors=k_eff,
            max_iter=1000,
        )
        model.fit(X_combined, y)
        new_labels = _fill_disconnected_labels(
            X_combined, model.transduction_, model.label_distributions_, orig_labels
        )
        adata.obs["fine"] = pd.Categorical(new_labels.astype(int)).rename_categories(str)
        print(">>> Completed domain propagation with LabelPropagation (spatially constrained).")
        print("    - Propagated labels stored in adata.obs['fine'].")
        return model

    if method != "harmonic":
        raise ValueError(f"Unknown label propagation method={method!r}; expected 'harmonic' or 'sklearn'.")

    n = adata.n_obs
    nn = NearestNeighbors(n_neighbors=k_eff + 1).fit(X_combined)
    dists, idx = nn.kneighbors(X_combined)
    dists = dists[:, 1:]
    idx = idx[:, 1:]

    # Local self-tuning Gaussian scale sigma_i = median neighbor distance
    sigma = np.median(dists, axis=1)
    med_pos = float(np.median(sigma[sigma > 1e-12])) if np.any(sigma > 1e-12) else 1.0
    sigma = np.where(sigma > 1e-12, sigma, med_pos)

    src = np.repeat(np.arange(n, dtype=np.int64), k_eff)
    dst = idx.ravel()
    d_flat = dists.ravel()
    w = np.exp(-(d_flat * d_flat) / (2.0 * sigma[src] * sigma[dst] + 1e-12))

    if float(edge_beta) > 0.0 and "p_edge" in adata.obs:
        pe = np.asarray(adata.obs["p_edge"].to_numpy(), dtype=np.float64)
        w *= np.exp(-float(edge_beta) * 0.5 * (pe[src] + pe[dst]))

    W = csr_matrix((w, (src, dst)), shape=(n, n), dtype=np.float64)
    W = 0.5 * (W + W.T)

    labeled_mask = orig_labels > 0
    unlabeled_idx = np.flatnonzero(~labeled_mask)
    labeled_idx = np.flatnonzero(labeled_mask)
    classes = np.unique(orig_labels[labeled_idx])
    c_to_col = {int(c): j for j, c in enumerate(classes)}
    n_classes = len(classes)

    Y_L = np.zeros((len(labeled_idx), n_classes), dtype=np.float64)
    Y_L[np.arange(len(labeled_idx)), [c_to_col[int(c)] for c in orig_labels[labeled_idx]]] = 1.0

    W_uu = W[unlabeled_idx][:, unlabeled_idx]
    W_ul = W[unlabeled_idx][:, labeled_idx]
    deg_u = np.asarray(W[unlabeled_idx].sum(axis=1)).ravel()

    eps_diag = 1e-9
    n_u = len(unlabeled_idx)
    RHS = np.asarray(W_ul @ Y_L, dtype=np.float64)
    if RHS.ndim == 1:
        RHS = RHS[:, None]

    if n_u <= 12000:
        A_csc = sparse.diags(deg_u + eps_diag, format="csc") - W_uu.tocsc()
        F_U = spsolve(A_csc, RHS)
        if F_U.ndim == 1:
            F_U = F_U[:, None]
    else:
        # Fast Jacobi-preconditioned Conjugate Gradient on the SPD harmonic system
        A_csr = sparse.diags(deg_u + eps_diag, format="csr") - W_uu.tocsr()
        M_inv = sparse.diags(1.0 / (deg_u + eps_diag), format="csr")
        F_U = np.empty((n_u, n_classes), dtype=np.float64)
        for c_idx in range(n_classes):
            try:
                sol, _ = cg(A_csr, RHS[:, c_idx], rtol=1e-5, maxiter=500, M=M_inv)
            except TypeError:
                sol, _ = cg(A_csr, RHS[:, c_idx], tol=1e-5, maxiter=500, M=M_inv)
            F_U[:, c_idx] = sol

    new_labels = orig_labels.copy()
    row_sums = np.nansum(F_U, axis=1)
    good = np.isfinite(row_sums) & (row_sums > 1e-6)
    pred_u = np.zeros(n_u, dtype=np.int64)
    if np.any(good):
        pred_u[good] = classes[np.argmax(F_U[good], axis=1)]
    if np.any(~good):
        bad_idx = unlabeled_idx[~good]
        nn1 = NearestNeighbors(n_neighbors=1).fit(X_combined[labeled_idx])
        nearest = nn1.kneighbors(X_combined[bad_idx], return_distance=False).ravel()
        pred_u[~good] = orig_labels[labeled_idx[nearest]]
    new_labels[unlabeled_idx] = pred_u

    adata.obs["fine"] = pd.Categorical(new_labels.astype(int)).rename_categories(str)
    print(
        f">>> Completed domain propagation with edge-damped harmonic LP "
        f"(edge_beta={edge_beta:g})."
    )
    print("    - Propagated labels stored in adata.obs['fine'].")
    return None


# ============================================================================
# Stage 3: DTI, domain similarity, boundary strength, merging, coarse domains
# ============================================================================


def compute_transition_scores_entropy(
    adata,
    cons_key: str = "consensus_freq",
    domain_key: str = "domain",
    eps: float = 1e-12,
):
    """Compute entropy-based transition scores and Domain Transition Index (Eqs. 7–9).

    Supports both dense ``consensus_freq`` and exact low-rank implicit consensus
    (O(KN + ND) complexity).
    """
    cons = _ConsensusAccessor(adata, cons_key=cons_key)

    domains_str = adata.obs[domain_key].astype(str).to_numpy()
    unique_domains = sorted(set(domains_str))
    domain_to_idx = {d: np.flatnonzero(domains_str == d) for d in unique_domains}

    K = len(unique_domains)
    S = cons.domain_affinities(domain_to_idx, unique_domains)  # (N, K)

    row_sum = S.sum(axis=1, keepdims=True)
    zero_rows = (row_sum.ravel() <= 0)
    row_sum_safe = np.where(row_sum > 0, row_sum, 1.0)
    P = S / row_sum_safe

    # Exact Shannon entropy: 0 * log(0) = 0 without artificial floor bias on zero entries
    with np.errstate(divide="ignore", invalid="ignore"):
        logP = np.where(P > eps, np.log(np.maximum(P, eps)), 0.0)
    H = -np.sum(P * logP, axis=1)

    if K > 1:
        TS_entropy = np.clip(H / np.log(K), 0.0, 1.0)
        # Spots with zero affinity across all domains have maximal uncertainty, not 0
        if np.any(zero_rows):
            TS_entropy[zero_rows] = 1.0
    else:
        TS_entropy = np.zeros_like(H)

    adata.obs[f"{domain_key}_TS"] = TS_entropy

    rows = []
    domain_DTI_map = {}
    for d in unique_domains:
        idx_d = domain_to_idx[d]
        if len(idx_d) == 0:
            continue
        dti = float(TS_entropy[idx_d].mean())
        rows.append([d, dti])
        domain_DTI_map[d] = dti

    df_dti = pd.DataFrame(
        rows, columns=[f"{domain_key}_domain", f"{domain_key}_DTI"]
    ).set_index(f"{domain_key}_domain")

    domain_DTI_arr = np.array([domain_DTI_map.get(d, np.nan) for d in domains_str], dtype=float)
    adata.obs[f"{domain_key}_DTI"] = domain_DTI_arr

    adata.obsm[f"{domain_key}_soft_affinity"] = S
    adata.obsm[f"{domain_key}_soft_prob"] = P
    adata.uns[f"{domain_key}_soft_domains"] = np.array(unique_domains, dtype=object)
    adata.uns[f"{domain_key}_DTI"] = df_dti
    return


def compute_domain_sim(
    adata,
    domain_key: str = "domain",
    norm: str = "mass",
):
    """Build domain similarity and distance matrices from ``{domain_key}_soft_prob``.

    Parameters
    ----------
    adata : AnnData
        Must contain ``obsm[f"{domain_key}_soft_prob"]`` and
        ``uns[f"{domain_key}_soft_domains"]``.
    domain_key : str
        Domain level key (default ``"domain"``).
    norm : {"mass", "raw", "cosine"}, default "mass"
        Normalization applied to the soft co-assignment matrix ``P.T @ P`` before
        off-diagonal max scaling:

        - ``"mass"``: divides by ``sqrt(sum(P_a) * sum(P_b))`` so domain
          similarity is unbiased by domain area/size.
        - ``"raw"``: ``(P.T @ P) / N``.
        - ``"cosine"``: divides by ``||P_a||_2 * ||P_b||_2``.
    """
    prob_key = f"{domain_key}_soft_prob"
    soft_domains_key = f"{domain_key}_soft_domains"
    distance_key = f"{domain_key}_distance"
    similarity_key = f"{domain_key}_similarity"

    P = np.asarray(adata.obsm[prob_key], dtype=np.float64)
    domains = np.array(adata.uns[soft_domains_key], dtype=str)

    N = P.shape[0]
    G = P.T @ P
    if norm == "mass":
        masses = P.sum(axis=0)
        denom = np.sqrt(np.outer(masses, masses))
        S = np.divide(G, denom, out=np.zeros_like(G), where=denom > 1e-12)
    elif norm == "cosine":
        norms = np.linalg.norm(P, axis=0)
        denom = np.outer(norms, norms)
        S = np.divide(G, denom, out=np.zeros_like(G), where=denom > 1e-12)
    elif norm == "raw":
        S = G / max(1, N)
    else:
        raise ValueError(f"Unknown norm={norm!r}; expected 'mass', 'raw', or 'cosine'.")
    np.fill_diagonal(S, 0.0)

    upper = S[np.triu_indices_from(S, k=1)]
    max_val = float(upper.max()) if upper.size > 0 else 1.0
    S_norm = S / max_val if max_val > 0 else S

    sim_df = pd.DataFrame(S_norm, index=domains, columns=domains)
    dist_mat = 1.0 - S_norm
    np.fill_diagonal(dist_mat, 0.0)
    dist_df = pd.DataFrame(dist_mat, index=domains, columns=domains)

    adata.uns[similarity_key] = sim_df
    adata.uns[distance_key] = dist_df
    return


def compute_domain_adjacency(
    adata,
    domain_key="domain",
    n_neighbors=6,
    uns_key=None,
):
    """Compute domain spatial adjacency and edge-weighted boundary strength.

    Stores a DataFrame in ``adata.uns[uns_key]`` with columns
    ``domain_a``, ``domain_b``, ``strength``, ``n_edges``.
    """
    coords = np.asarray(adata.obsm["spatial"], dtype=np.float64)
    dom = adata.obs[domain_key].astype(str).to_numpy()
    n = coords.shape[0]
    k_eff = min(int(n_neighbors), max(1, n - 1))

    nbrs = NearestNeighbors(n_neighbors=k_eff + 1).fit(coords)
    neighbor_indices = nbrs.kneighbors(coords, return_distance=False)[:, 1:]

    p_edge = (
        np.asarray(adata.obs["p_edge"].to_numpy(), dtype=np.float64)
        if "p_edge" in adata.obs.columns
        else None
    )

    # Vectorized extraction of cross-domain edges
    src = np.repeat(np.arange(n, dtype=np.int64), k_eff)
    dst = neighbor_indices.ravel()
    cross = dom[src] != dom[dst]
    src_c = src[cross]
    dst_c = dst[cross]

    boundary_sum = defaultdict(float)
    boundary_cnt = defaultdict(int)

    if src_c.size > 0:
        d_src = dom[src_c]
        d_dst = dom[dst_c]
        swap = d_src > d_dst
        da = np.where(swap, d_dst, d_src)
        db = np.where(swap, d_src, d_dst)
        if p_edge is not None:
            edge_str = 0.5 * (p_edge[src_c] + p_edge[dst_c])
        else:
            edge_str = np.full(src_c.size, 0.5, dtype=np.float64)

        for a_val, b_val, val in zip(da.tolist(), db.tolist(), edge_str.tolist()):
            pair = (a_val, b_val)
            boundary_sum[pair] += val
            boundary_cnt[pair] += 1

    boundary_strength_data = [
        {
            "domain_a": d1,
            "domain_b": d2,
            "strength": float(boundary_sum[(d1, d2)] / cnt),
            "n_edges": int(cnt),
        }
        for (d1, d2), cnt in boundary_cnt.items()
    ]

    if uns_key is None:
        uns_key = f"{domain_key}_boundary_strength"

    if boundary_strength_data:
        df_strength = pd.DataFrame(boundary_strength_data)
    else:
        df_strength = pd.DataFrame(columns=["domain_a", "domain_b", "strength", "n_edges"])

    adata.uns[uns_key] = df_strength
    print(f">>> Adjacency pairs calculated. Boundary strength stored in adata.uns['{uns_key}'].")
    return


def search_coarse_domains(
    adata,
    domain_key: str = "domain",
    min_sim_threshold: float = None,
    min_sim_quantile: float = 0.65,
    resolution: float = 1.0,
    n_target: int = None,
    random_state: int = 0,
    leiden_flavor: str = "leidenalg",
    pca_weight: float = 0.5,
    boundary_gamma: float = 1.0,
    use_rep: str = "X_pca",
    boundary_key: Optional[str] = None,
):
    """Leiden clustering on a multi-view, boundary-modulated domain graph.

    Blends soft-consensus domain similarity with domain PCA-centroid cosine
    similarity (when ``pca_weight > 0`` and ``use_rep in adata.obsm``) and
    modulates cross-domain edge weights by ``exp(-boundary_gamma * B_ab)``
    (when boundary strength is available). Setting ``pca_weight=0.0`` and
    ``boundary_gamma=0.0`` recovers the single-view unmodulated graph.
    """
    new_cluster_key = f"{domain_key}_coarse"
    similarity_key = f"{domain_key}_similarity"
    if similarity_key not in adata.uns:
        raise KeyError(f"{similarity_key} not in adata.uns.")

    sim_df = adata.uns[similarity_key].copy()
    sim_df.index = sim_df.index.astype(str)
    sim_df.columns = sim_df.columns.astype(str)
    domains = sim_df.index.to_list()
    K = len(domains)
    dom2i = {d: i for i, d in enumerate(domains)}

    sim = sim_df.to_numpy(dtype=float)
    np.fill_diagonal(sim, 0.0)
    sim = np.maximum(sim, 0.0)

    # Optional multi-view blend with domain PCA-centroid cosine similarity
    pw = float(pca_weight)
    if pw > 0.0 and use_rep is not None and use_rep in adata.obsm and K > 1:
        X_rep = np.asarray(adata.obsm[use_rep], dtype=np.float64)
        if X_rep.ndim == 2 and X_rep.shape[0] == adata.n_obs and X_rep.shape[1] > 0:
            labs = adata.obs[domain_key].astype(str).to_numpy()
            centroids = np.zeros((K, X_rep.shape[1]), dtype=np.float64)
            for i, d in enumerate(domains):
                m = labs == d
                if np.any(m):
                    centroids[i] = X_rep[m].mean(axis=0)
            norms = np.linalg.norm(centroids, axis=1, keepdims=True)
            norms = np.where(norms > 1e-12, norms, 1.0)
            c_unit = centroids / norms
            s_pca = np.clip(c_unit @ c_unit.T, 0.0, 1.0)
            np.fill_diagonal(s_pca, 0.0)
            up_p = s_pca[np.triu_indices(K, k=1)]
            if up_p.size > 0 and up_p.max() > 0:
                s_pca = s_pca / float(up_p.max())
            sim = (1.0 - pw) * sim + pw * s_pca

    # Optional boundary-strength modulation exp(-gamma * B_ab)
    bg = float(boundary_gamma)
    b_key = boundary_key if boundary_key is not None else f"{domain_key}_boundary_strength"
    if bg > 0.0 and b_key in adata.uns and K > 1:
        bdf = adata.uns[b_key]
        if isinstance(bdf, pd.DataFrame) and len(bdf) > 0:
            B = np.zeros((K, K), dtype=float)
            for _, row in bdf.iterrows():
                a = str(row["domain_a"])
                b = str(row["domain_b"])
                if a in dom2i and b in dom2i:
                    i, j = dom2i[a], dom2i[b]
                    val = float(row["strength"])
                    B[i, j] = B[j, i] = val
            sim = sim * np.exp(-bg * B)

    np.fill_diagonal(sim, 0.0)

    if min_sim_threshold is not None:
        thr = float(min_sim_threshold)
    else:
        thr = 0.0
        if min_sim_quantile is not None and K > 1:
            upper = sim[np.triu_indices_from(sim, k=1)]
            if upper.size > 0:
                thr = float(np.quantile(upper, min_sim_quantile))

    sim[sim < thr] = 0.0
    sim = 0.5 * (sim + sim.T)
    adjacency = csr_matrix(sim)
    g, _ = _connectivities_to_igraph(adjacency, directed=False)

    def _run_leiden_dom(res: float) -> np.ndarray:
        if leiden_flavor.lower() == "leidenalg":
            part = leidenalg.find_partition(
                g,
                leidenalg.RBConfigurationVertexPartition,
                weights="weight",
                resolution_parameter=float(res),
                n_iterations=-1,
                seed=int(random_state),
            )
            return np.asarray(part.membership, dtype=np.int32)
        elif leiden_flavor.lower() == "igraph":
            part = g.community_leiden(
                objective_function="modularity",
                weights="weight",
                resolution=float(res),
                n_iterations=2,
            )
            return np.asarray(part.membership, dtype=np.int32)
        else:
            raise ValueError(f"leiden_flavor must be 'leidenalg' or 'igraph', got {leiden_flavor!r}.")

    if n_target is not None and n_target < K:
        best_res = resolution
        best_diff = K
        for r in np.linspace(0.1, 5.0, 30):
            mem = _run_leiden_dom(float(r))
            nc = int(len(np.unique(mem)))
            if abs(nc - n_target) < best_diff:
                best_diff = abs(nc - n_target)
                best_res = float(r)
            if nc == n_target:
                break
        final_res = best_res
    else:
        final_res = resolution

    membership = _run_leiden_dom(final_res)
    dom_cluster = pd.Series((membership + 1).astype(str), index=domains)
    domain_to_cluster = dom_cluster.to_dict()

    cluster_labels = adata.obs[domain_key].astype(str).map(domain_to_cluster)
    adata.obs[new_cluster_key] = pd.Categorical(cluster_labels.astype(int)).rename_categories(str)

    cluster_map = {}
    for d, cid in domain_to_cluster.items():
        cluster_map.setdefault(cid, []).append(d)
    cluster_map = {
        cid: sorted(lst)
        for cid, lst in sorted(cluster_map.items(), key=lambda x: int(x[0]))
    }
    adata.uns[new_cluster_key + "_map"] = cluster_map

    mode = "absolute" if min_sim_threshold is not None else f"quantile({min_sim_quantile})"
    print(
        f">>> {new_cluster_key}: {len(cluster_map)} coarse domains "
        f"(resolution={final_res:.4f}, thr={thr:.4f} by {mode})."
    )
    return cluster_map


def compute_partition_entropy_from_labels(
    adata,
    labels,
    cons_key: str = "consensus_freq",
    normalized: bool = True,
):
    """Compute per-spot partition entropy from consensus and domain labels."""
    cons = _ConsensusAccessor(adata, cons_key=cons_key)
    N = cons.n_obs

    labels = np.asarray(labels).astype(str)
    unique_domains = sorted(set(labels))
    K = len(unique_domains)
    if K == 0:
        H_i = np.full(N, np.nan, dtype=float)
        return np.nan, H_i

    domain_to_idx = {d: np.flatnonzero(labels == d) for d in unique_domains}
    S = cons.domain_affinities(domain_to_idx, unique_domains)

    row_sum = S.sum(axis=1, keepdims=True)
    row_sum_safe = np.where(row_sum > 0, row_sum, 1.0)
    P = S / row_sum_safe

    eps = 1e-12
    with np.errstate(divide="ignore", invalid="ignore"):
        logP = np.where(P > eps, np.log(np.maximum(P, eps)), 0.0)
    H_i = -np.sum(P * logP, axis=1)
    if normalized:
        H_i = np.clip(H_i / np.log(K), 0.0, 1.0) if K > 1 else np.zeros_like(H_i)

    H_global = float(np.nanmean(H_i))
    return H_global, H_i


def merge_clusters_by_DTI(
    adata,
    domain_key: str = "fine",
    new_domain_key: str = "domain",
    target_n_domains: int = None,
    min_gain: float = 1.0,
    w_sim: float = 1.0,
    w_dti: float = 0.3,
    w_boundary: float = 0.5,
    compute_entropy: bool = False,
    entropy_every: int = 1,
    recompute_post: bool = True,
    max_dti_threshold: float = 0.65,
    similarity_norm: str = "mass",
    dti_mode: str = "dH",
):
    """Greedy hierarchical domain merging guided by similarity, entropy/DTI, and boundary.

    Parameters
    ----------
    adata : AnnData
        Must contain ``obs[domain_key]`` and ``uns[f"{domain_key}_similarity"]``.
    domain_key : str
        Source fine-domain column (default ``"fine"``).
    new_domain_key : str
        Output merged-domain column (default ``"domain"``).
    target_n_domains : int or None
        If set, merge until exactly this many domains remain.
    min_gain : float, default 1.0
        Minimum standardized merge gain required to continue merging (Gate 1).
    w_sim, w_dti, w_boundary : float
        Weights on standardized similarity, transition/entropy term, and boundary
        strength (defaults ``1.0, 0.3, 0.5``).
    max_dti_threshold : float or None, default 0.65
        Maximum permitted post-merge DTI outside forced-target mode (Gate 2).
    similarity_norm : {"mass", "raw", "cosine"}, default "mass"
        Normalization used for post-merge ``compute_domain_sim``.
    dti_mode : {"dH", "dDTI", "legacy"}, default "dH"
        - ``"dH"`` (default): exact dynamic O(n1+n2) unnormalized Shannon
          entropy reduction ``H_before - H_after`` on column-merged soft affinities,
          with exact post-merge ``DTI_true(c1 ∪ c2)`` in Gate 2 and scale-invariant
          similarity.
        - ``"dDTI"``: exact dynamic normalized DTI reduction
          ``DTI_before - DTI_after`` with exact post-merge ``DTI_true`` in Gate 2.
        - ``"legacy"``: static ``1 - max(d1, d2)`` and size-weighted DTI.
    """
    if dti_mode not in ("dH", "dDTI", "legacy"):
        raise ValueError(f"Unknown dti_mode={dti_mode!r}; expected 'dH', 'dDTI', or 'legacy'.")

    adata.obs[domain_key] = adata.obs[domain_key].astype(str)

    # ---------- 0. base domains ----------
    sim_df = adata.uns[f"{domain_key}_similarity"].copy()
    sim_df.index = sim_df.index.astype(str)
    sim_df.columns = sim_df.columns.astype(str)

    base_domains = sorted(set(adata.obs[domain_key].unique()) & set(sim_df.index))
    D = len(base_domains)
    if D == 0:
        raise ValueError(f"No valid domains found for {domain_key}")

    dom2idx = {d: i for i, d in enumerate(base_domains)}
    idx2dom = {i: d for i, d in enumerate(base_domains)}

    counts = adata.obs[domain_key].value_counts()
    base_size = np.array([float(counts.get(d, 0.0)) for d in base_domains], dtype=float)

    # Check whether dynamic soft-affinity tracking is available
    aff_key = f"{domain_key}_soft_affinity"
    soft_dom_key = f"{domain_key}_soft_domains"
    use_dynamic = (
        dti_mode in ("dH", "dDTI")
        and aff_key in adata.obsm
        and soft_dom_key in adata.uns
    )

    domain_dti_key = f"{domain_key}_DTI"
    if domain_dti_key in adata.obs.columns:
        df_dti = (
            adata.obs[[domain_key, domain_dti_key]]
            .dropna()
            .groupby(domain_key, observed=True)[domain_dti_key]
            .mean()
        )
        base_dti = np.array([float(df_dti.get(d, 0.0)) for d in base_domains], dtype=float)
        base_dti_valid = np.array([d in df_dti.index for d in base_domains], dtype=bool)
    else:
        base_dti = np.zeros(D, dtype=float)
        base_dti_valid = np.zeros(D, dtype=bool)

    # ---------- 1. base-level sim / boundary matrices ----------
    sim_mat = sim_df.loc[base_domains, base_domains].to_numpy(dtype=float)

    size_outer = np.outer(base_size, base_size)
    sim_num_base = sim_mat * size_outer
    sim_den_base = size_outer.copy()

    b_sum_base = np.zeros((D, D), dtype=float)
    b_cnt_base = np.zeros((D, D), dtype=float)

    boundary_df = adata.uns.get(f"{domain_key}_boundary_strength", pd.DataFrame())
    has_n_edges = "n_edges" in boundary_df.columns if len(boundary_df) > 0 else False
    if len(boundary_df) > 0:
        for _, row in boundary_df.iterrows():
            a = str(row["domain_a"])
            b = str(row["domain_b"])
            s = float(row["strength"])
            w_edge = float(row["n_edges"]) if has_n_edges else 1.0
            if a in dom2idx and b in dom2idx:
                i, j = dom2idx[a], dom2idx[b]
                b_sum_base[i, j] = s * w_edge
                b_sum_base[j, i] = s * w_edge
                b_cnt_base[i, j] = w_edge
                b_cnt_base[j, i] = w_edge

    # ---------- 2. initialize clusters ----------
    active = list(range(D))
    members = {i: [i] for i in range(D)}

    sim_num = sim_num_base.copy()
    sim_den = sim_den_base.copy()
    b_sum = b_sum_base.copy()
    b_cnt = b_cnt_base.copy()

    dti_weight_sum = {}
    cluster_size_sum = {}
    cluster_dti = {}
    for i in range(D):
        cluster_size_sum[i] = base_size[i]
        if base_dti_valid[i]:
            dti_weight_sum[i] = base_dti[i] * base_size[i]
            cluster_dti[i] = base_dti[i]
        else:
            dti_weight_sum[i] = np.nan
            cluster_dti[i] = np.nan

    base_labels = adata.obs[domain_key].astype(str).to_numpy()
    domain_to_cluster = {idx2dom[i]: i for i in range(D)}

    # Dynamic soft-affinity state for O(n1+n2) exact post-merge entropy/DTI
    if use_dynamic:
        S_orig_full = np.asarray(adata.obsm[aff_key], dtype=np.float64)
        soft_doms = [str(x) for x in adata.uns[soft_dom_key]]
        sd_to_col = {d: j for j, d in enumerate(soft_doms)}
        if all(d in sd_to_col for d in base_domains):
            S_cols = {i: S_orig_full[:, sd_to_col[base_domains[i]]].copy() for i in range(D)}
            spots_map = {i: np.flatnonzero(base_labels == base_domains[i]) for i in range(D)}
            N_obs = S_orig_full.shape[0]
        else:
            use_dynamic = False

    def _compute_dyn_state(act):
        K_act = len(act)
        S_mat = np.column_stack([S_cols[c] for c in act])
        R = S_mat.sum(axis=1)
        R_safe = np.where(R > 1e-12, R, 1.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            SlogS = np.where(S_mat > 1e-15, S_mat * np.log(np.maximum(S_mat, 1e-15)), 0.0)
        E = SlogS.sum(axis=1)
        H = np.where(R > 1e-12, np.log(R_safe) - E / R_safe, 0.0)
        TS = np.clip(H / np.log(K_act), 0.0, 1.0) if K_act > 1 else np.zeros(N_obs)
        TS = np.where(R > 1e-12, TS, 1.0 if K_act > 1 else 0.0)
        H_cur = {c: float(H[spots_map[c]].mean()) if spots_map[c].size > 0 else 0.0 for c in act}
        dti_cur = {c: float(TS[spots_map[c]].mean()) if spots_map[c].size > 0 else 0.0 for c in act}
        return S_mat, R, E, SlogS, H_cur, dti_cur

    def _exact_post_stats(c1, c2, pos1, pos2, K_act, S_mat, R, E, SlogS):
        if K_act <= 2:
            return 0.0, 0.0
        idx_u = np.concatenate([spots_map[c1], spots_map[c2]])
        if idx_u.size == 0:
            return 0.0, 0.0
        n1, n2 = cluster_size_sum[c1], cluster_size_sum[c2]
        s1 = S_mat[idx_u, pos1]
        s2 = S_mat[idx_u, pos2]
        s_new = (n1 * s1 + n2 * s2) / (n1 + n2)
        R_new = R[idx_u] - s1 - s2 + s_new
        with np.errstate(divide="ignore", invalid="ignore"):
            sn_log = np.where(s_new > 1e-15, s_new * np.log(np.maximum(s_new, 1e-15)), 0.0)
        E_new = E[idx_u] - SlogS[idx_u, pos1] - SlogS[idx_u, pos2] + sn_log
        R_safe = np.where(R_new > 1e-12, R_new, 1.0)
        H_new = np.where(R_new > 1e-12, np.log(R_safe) - E_new / R_safe, 0.0)
        TS_new = np.where(R_new > 1e-12, np.clip(H_new / np.log(K_act - 1), 0.0, 1.0), 1.0)
        return float(H_new.mean()), float(TS_new.mean())

    gain_log = []
    merge_id = D

    global_entropy = np.nan
    if compute_entropy:
        cur_labels = np.array([domain_to_cluster.get(d, d) for d in base_labels])
        global_entropy, _ = compute_partition_entropy_from_labels(
            adata,
            labels=cur_labels,
            cons_key="consensus_freq",
            normalized=True,
        )

    # ---------- 3. Fixed (mean, std) normalizers ----------
    if use_dynamic:
        S_mat, R_vec, E_vec, SlogS, H_cur, dti_cur = _compute_dyn_state(active)

    def _raw_terms(c1, c2, pos1=None, pos2=None, K_act=None):
        den = sim_den[c1, c2]
        sv = sim_num[c1, c2] / den if den > 0 else 0.0
        cnt = b_cnt[c1, c2]
        bv = (b_sum[c1, c2] / cnt) if cnt > 0 else 0.0
        if use_dynamic:
            h_post, d_post = _exact_post_stats(
                c1, c2, pos1, pos2, K_act, S_mat, R_vec, E_vec, SlogS
            )
            n1, n2 = cluster_size_sum[c1], cluster_size_sum[c2]
            if dti_mode == "dH":
                h_bef = (H_cur[c1] * n1 + H_cur[c2] * n2) / (n1 + n2)
                dt = h_bef - h_post
            else:
                d_bef = (dti_cur[c1] * n1 + dti_cur[c2] * n2) / (n1 + n2)
                dt = d_bef - d_post
            return sv, dt, bv, d_post
        d1 = cluster_dti.get(c1, np.nan)
        d2 = cluster_dti.get(c2, np.nan)
        dt = 0.0 if (np.isnan(d1) or np.isnan(d2)) else (1.0 - max(d1, d2))
        return sv, dt, bv, np.nan

    base_sv, base_dt, base_bv = [], [], []
    for ii in range(D):
        for jj in range(ii + 1, D):
            sv, dt, bv, _ = _raw_terms(ii, jj, ii, jj, D)
            base_sv.append(sv)
            base_dt.append(dt)
            base_bv.append(bv)

    def _mean_std(arr):
        if len(arr) == 0:
            return 0.0, 1.0
        a = np.asarray(arr, dtype=float)
        m, s = float(np.mean(a)), float(np.std(a))
        return m, (s if s > 1e-12 else 1.0)

    sim_mu, sim_sig = _mean_std(base_sv)
    dti_mu, dti_sig = _mean_std(base_dt)
    b_mu, b_sig = _mean_std(base_bv)

    # ---------- 4. Greedy merge loop ----------
    step = 0
    is_force_target_mode = target_n_domains is not None

    while True:
        n_clusters = len(active)
        if target_n_domains is not None and n_clusters <= target_n_domains:
            break
        if n_clusters < 2:
            break

        best_gain = -np.inf
        best_pair = None
        best_d_post = np.nan

        for ii in range(n_clusters):
            c1 = active[ii]
            for jj in range(ii + 1, n_clusters):
                c2 = active[jj]
                sv, dt, bv, d_post = _raw_terms(c1, c2, ii, jj, n_clusters)
                z_sim = (sv - sim_mu) / sim_sig
                z_dti = (dt - dti_mu) / dti_sig
                z_b = (bv - b_mu) / b_sig
                gain = w_sim * z_sim + w_dti * z_dti - w_boundary * z_b

                if gain > best_gain:
                    best_gain = gain
                    best_pair = (c1, c2)
                    best_d_post = d_post

        if best_pair is None:
            break

        # Gate 1: stop on low gain outside forced target mode
        if not is_force_target_mode and best_gain < min_gain:
            break

        c1, c2 = best_pair

        # Gate 2: stop if the best-gain merge would violate stability (max_dti_threshold)
        if not is_force_target_mode and max_dti_threshold is not None:
            if use_dynamic and np.isfinite(best_d_post):
                if best_d_post > max_dti_threshold:
                    break
            else:
                s1 = cluster_size_sum[c1]
                s2 = cluster_size_sum[c2]
                w1 = dti_weight_sum.get(c1, np.nan)
                w2 = dti_weight_sum.get(c2, np.nan)
                if not (np.isnan(w1) and np.isnan(w2)):
                    v1 = 0.0 if np.isnan(w1) else w1
                    v2 = 0.0 if np.isnan(w2) else w2
                    merged_dti_preview = (v1 + v2) / (s1 + s2) if (s1 + s2) > 0 else 0.0
                    if merged_dti_preview > max_dti_threshold:
                        break

        # ---- Execute merge ----
        new_c = merge_id
        merge_id += 1
        step += 1

        new_n = sim_num.shape[0] + 1
        sim_num = _expand_square(sim_num, new_n)
        sim_den = _expand_square(sim_den, new_n)
        b_sum = _expand_square(b_sum, new_n)
        b_cnt = _expand_square(b_cnt, new_n)

        members[new_c] = members[c1] + members[c2]

        for x in active:
            if x in (c1, c2):
                continue
            sim_num[new_c, x] = sim_num[c1, x] + sim_num[c2, x]
            sim_num[x, new_c] = sim_num[new_c, x]

            sim_den[new_c, x] = sim_den[c1, x] + sim_den[c2, x]
            sim_den[x, new_c] = sim_den[new_c, x]

            b_sum[new_c, x] = b_sum[c1, x] + b_sum[c2, x]
            b_sum[x, new_c] = b_sum[new_c, x]

            b_cnt[new_c, x] = b_cnt[c1, x] + b_cnt[c2, x]
            b_cnt[x, new_c] = b_cnt[new_c, x]

        sim_num[new_c, new_c] = 0.0
        sim_den[new_c, new_c] = 0.0
        b_sum[new_c, new_c] = 0.0
        b_cnt[new_c, new_c] = 0.0

        size1 = cluster_size_sum[c1]
        size2 = cluster_size_sum[c2]
        cluster_size_sum[new_c] = size1 + size2

        if use_dynamic:
            spots_map[new_c] = np.concatenate([spots_map[c1], spots_map[c2]])
            S_cols[new_c] = (size1 * S_cols[c1] + size2 * S_cols[c2]) / (size1 + size2)
            for old in (c1, c2):
                spots_map.pop(old, None)
                S_cols.pop(old, None)

        d1 = dti_weight_sum.get(c1, np.nan)
        d2 = dti_weight_sum.get(c2, np.nan)
        if np.isnan(d1) and np.isnan(d2):
            dti_weight_sum[new_c] = np.nan
            cluster_dti[new_c] = np.nan
        else:
            v1 = 0.0 if np.isnan(d1) else d1
            v2 = 0.0 if np.isnan(d2) else d2
            dti_weight_sum[new_c] = v1 + v2
            cluster_dti[new_c] = dti_weight_sum[new_c] / cluster_size_sum[new_c]

        for bi in members[new_c]:
            domain_to_cluster[idx2dom[bi]] = new_c

        entropy_before = np.nan
        entropy_after = np.nan
        entropy_delta = np.nan
        if compute_entropy and (step % entropy_every == 0):
            entropy_before = global_entropy
            cur_labels = np.array([domain_to_cluster.get(d, d) for d in base_labels])
            entropy_after, _ = compute_partition_entropy_from_labels(
                adata,
                labels=cur_labels,
                cons_key="consensus_freq",
                normalized=True,
            )
            entropy_delta = entropy_after - global_entropy
            global_entropy = entropy_after

        gain_log.append(
            {
                "step": step,
                "n_clusters_before": n_clusters,
                "n_clusters_after": n_clusters - 1,
                "best_gain": float(best_gain),
                "best_pair": f"{c1}__{c2}",
                "entropy_before": float(entropy_before) if not np.isnan(entropy_before) else np.nan,
                "entropy_after": float(entropy_after) if not np.isnan(entropy_after) else np.nan,
                "entropy_delta": float(entropy_delta) if not np.isnan(entropy_delta) else np.nan,
            }
        )

        active = [x for x in active if x not in (c1, c2)]
        active.append(new_c)

        for old in (c1, c2):
            cluster_size_sum.pop(old, None)
            cluster_dti.pop(old, None)
            dti_weight_sum.pop(old, None)

        if use_dynamic:
            S_mat, R_vec, E_vec, SlogS, H_cur, dti_cur = _compute_dyn_state(active)

    # ---------- 5. rename and write back ----------
    final_clusters_sorted = sorted(
        active,
        key=lambda c: cluster_size_sum[c],
        reverse=True,
    )
    cluster_rename = {c: f"{i + 1}" for i, c in enumerate(final_clusters_sorted)}

    meta_map = {
        cluster_rename[c]: sorted([idx2dom[i] for i in members[c]])
        for c in final_clusters_sorted
    }

    old_labels = adata.obs[domain_key].astype(str).tolist()
    new_labels_final = [cluster_rename.get(domain_to_cluster.get(d, d), d) for d in old_labels]

    adata.obs[new_domain_key] = pd.Categorical(
        [int(x) for x in new_labels_final]
    ).rename_categories(str)

    adata.uns[new_domain_key + "_map"] = meta_map
    adata.uns[new_domain_key + "_gain_log"] = pd.DataFrame(gain_log)

    if recompute_post:
        compute_transition_scores_entropy(adata, domain_key=new_domain_key)
        compute_domain_sim(adata, domain_key=new_domain_key, norm=similarity_norm)

    return meta_map


def evaluate_boundary(
    adata,
    gt_key: str,
    pred_key: str = "p_edge",
    k: int = 6,
    level: str = "node",
    tau_quantile: float = 0.95,
) -> dict:
    """Evaluate predicted boundary probabilities against ground-truth labels.

    Parameters
    ----------
    adata : AnnData
        Must contain ``obsm["spatial"]``, ``obs[gt_key]``, and ``obs[pred_key]``.
    gt_key : str
        Reference domain/region annotation column in ``adata.obs``.
    pred_key : str, default "p_edge"
        Continuous boundary probability column in ``adata.obs``.
    k : int, default 6
        Number of spatial neighbors used to define ground-truth boundaries.
    level : {"node", "edge"}, default "node"
        - ``"node"``: a spot is a boundary node if any of its ``k`` spatial
          neighbors has a different reference label.
        - ``"edge"``: each undirected spatial neighbor edge ``(i, j)`` is a
          boundary edge if ``gt[i] != gt[j]``; edge score is ``0.5*(p_i + p_j)``.
    tau_quantile : float, default 0.95
        Quantile threshold used for ``F1@q``, ``P@q``, and ``R@q``.

    Returns
    -------
    dict
        ``AUPRC``, ``AUROC``, ``F1``, ``precision``, ``recall``, ``tau``,
        ``pos_rate``, and ``n``.
    """
    coords = np.asarray(adata.obsm["spatial"], dtype=np.float64)
    gt_series = adata.obs[gt_key].astype(str)
    scores_all = np.asarray(adata.obs[pred_key], dtype=np.float64)
    valid = (gt_series.to_numpy() != "nan") & np.isfinite(scores_all)

    coords = coords[valid]
    gt_codes = pd.Categorical(gt_series.to_numpy()[valid]).codes
    scores = scores_all[valid]

    n_pts = coords.shape[0]
    k_eff = min(int(k), max(1, n_pts - 1))
    nn = NearestNeighbors(n_neighbors=k_eff + 1).fit(coords)
    nbrs = nn.kneighbors(coords, return_distance=False)[:, 1:]

    if level == "node":
        y_true = (gt_codes[nbrs] != gt_codes[:, None]).any(axis=1).astype(np.int8)
        y_score = scores
    elif level == "edge":
        src = np.repeat(np.arange(n_pts, dtype=np.int64), k_eff)
        dst = nbrs.ravel()
        u = np.minimum(src, dst)
        v = np.maximum(src, dst)
        pairs = np.unique(np.column_stack((u, v)), axis=0)
        y_true = (gt_codes[pairs[:, 0]] != gt_codes[pairs[:, 1]]).astype(np.int8)
        y_score = 0.5 * (scores[pairs[:, 0]] + scores[pairs[:, 1]])
    else:
        raise ValueError(f"level must be 'node' or 'edge', got {level!r}.")

    tau = float(np.quantile(y_score, tau_quantile))
    y_hat = (y_score >= tau).astype(np.int8)
    has_both = len(np.unique(y_true)) == 2
    return {
        "AUPRC": float(average_precision_score(y_true, y_score)) if has_both else float("nan"),
        "AUROC": float(roc_auc_score(y_true, y_score)) if has_both else float("nan"),
        "F1": float(f1_score(y_true, y_hat, zero_division=0)),
        "precision": float(precision_score(y_true, y_hat, zero_division=0)),
        "recall": float(recall_score(y_true, y_hat, zero_division=0)),
        "tau": tau,
        "pos_rate": float(y_true.mean()),
        "n": int(len(y_true)),
    }


def _expand_square(A, new_n):
    """Grow a square matrix by padding with zeros to ``(new_n, new_n)``."""
    old_n = A.shape[0]
    if new_n <= old_n:
        return A
    B = np.zeros((new_n, new_n), dtype=A.dtype)
    B[:old_n, :old_n] = A
    return B


# ============================================================================
# Downstream Spatial Architecture Analysis:
# 1. Ordered Spatial Transition Series Discovery
# 2. Compact Low-DTI Focus Extraction & Core-Ring Spatial Topology
# ============================================================================


def find_transition_series(
    adata,
    domain_key: str = "domain",
    start_domain=None,
    end_domain=None,
    min_edges: int = 5,
    min_length: int = 3,
    max_length: int = 7,
    pca_weight: float = 0.5,
    boundary_gamma: float = 1.0,
    max_branch: int = 4,
    top_k: int = 5,
    n_neighbors: int = 6,
    use_rep: str = "X_pca",
):
    """Automatically discover ordered spatial transition series across domains.

    Builds a spatially adjacent domain graph weighted by transition continuity
    (consensus + PCA similarity modulated by boundary permeability
    ``exp(-boundary_gamma * B_ab)``) and identifies simple spatial paths
    ``(d_0 -> d_1 -> ... -> d_m)`` that jointly maximize:

    1. Local step-to-step transcriptional continuity,
    2. Global transcriptional monotonicity along the path (Spearman correlation
       between path step distance ``|j - i|`` and inter-domain expression distance),
    3. Spatial layering / non-shortcutting (non-consecutive domains on the path
       do not strongly bypass intermediate domains).

    Stores the discovered series in ``adata.uns[f"{domain_key}_transition_series"]``.
    """
    from scipy.stats import spearmanr

    b_key = f"{domain_key}_boundary_strength"
    if b_key not in adata.uns:
        compute_domain_adjacency(adata, domain_key=domain_key, n_neighbors=n_neighbors)
    bdf = adata.uns[b_key]

    labels = adata.obs[domain_key].astype(str).to_numpy()
    domains = sorted(set(labels.tolist()))
    K = len(domains)
    if K < 2:
        adata.uns[f"{domain_key}_transition_series"] = []
        return []
    dom2i = {d: i for i, d in enumerate(domains)}

    # Consensus similarity matrix
    sim_key = f"{domain_key}_similarity"
    if sim_key in adata.uns:
        sim_df = adata.uns[sim_key].copy()
        sim_df.index = sim_df.index.astype(str)
        sim_df.columns = sim_df.columns.astype(str)
        S_cons = np.zeros((K, K), dtype=np.float64)
        for i, da in enumerate(domains):
            if da in sim_df.index:
                for j, db in enumerate(domains):
                    if db in sim_df.columns:
                        S_cons[i, j] = float(sim_df.loc[da, db])
    else:
        S_cons = np.ones((K, K), dtype=np.float64)
    np.fill_diagonal(S_cons, 0.0)

    # PCA centroid cosine similarity & distance
    if use_rep in adata.obsm:
        X_rep = np.asarray(adata.obsm[use_rep], dtype=np.float64)
        centroids = np.zeros((K, X_rep.shape[1]), dtype=np.float64)
        for i, d in enumerate(domains):
            m = labels == d
            if np.any(m):
                centroids[i] = X_rep[m].mean(axis=0)
        centroids = centroids - centroids.mean(axis=0, keepdims=True)
        norms = np.linalg.norm(centroids, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        c_unit = centroids / norms
        cos_mat = np.clip(c_unit @ c_unit.T, -1.0, 1.0)
        S_pca = np.clip(cos_mat, 0.0, 1.0)
        np.fill_diagonal(S_pca, 0.0)
        up = S_pca[np.triu_indices(K, k=1)]
        if up.size > 0 and up.max() > 0:
            S_pca = S_pca / float(up.max())
        D_expr = np.linalg.norm(centroids[:, None, :] - centroids[None, :, :], axis=2)
    else:
        S_pca = S_cons.copy()
        D_expr = np.clip(1.0 - S_cons, 0.0, 1.0)
    np.fill_diagonal(D_expr, 0.0)

    # Spatial adjacency contact counts & boundary strength
    E_cnt = np.zeros((K, K), dtype=np.int64)
    B_str = np.full((K, K), 0.5, dtype=np.float64)
    if isinstance(bdf, pd.DataFrame) and len(bdf) > 0:
        for _, row in bdf.iterrows():
            a, b = str(row["domain_a"]), str(row["domain_b"])
            if a in dom2i and b in dom2i:
                i, j = dom2i[a], dom2i[b]
                cnt = int(row.get("n_edges", 1))
                val = float(row.get("strength", 0.5))
                E_cnt[i, j] = E_cnt[j, i] = cnt
                B_str[i, j] = B_str[j, i] = val

    pw = float(pca_weight)
    S_blend = (1.0 - pw) * S_cons + pw * S_pca
    W = np.where(E_cnt >= int(min_edges), S_blend * np.exp(-float(boundary_gamma) * B_str), 0.0)
    np.fill_diagonal(W, 0.0)

    # DTI per domain
    dti_key = f"{domain_key}_DTI"
    dti_vec = np.full(K, np.nan, dtype=np.float64)
    if dti_key in adata.obs:
        dti_obs = np.asarray(adata.obs[dti_key], dtype=np.float64)
        for i, d in enumerate(domains):
            m = labels == d
            if np.any(m):
                dti_vec[i] = float(np.nanmean(dti_obs[m]))

    # Pruned adjacency list (top max_branch neighbors per domain by transition weight)
    adj_list = {}
    for i in range(K):
        nbrs = [j for j in range(K) if W[i, j] > 0.0]
        nbrs.sort(key=lambda j: W[i, j], reverse=True)
        adj_list[i] = nbrs[: int(max_branch)]

    start_i = dom2i.get(str(start_domain)) if start_domain is not None else None
    end_i = dom2i.get(str(end_domain)) if end_domain is not None else None
    if start_domain is not None and start_i is None:
        raise ValueError(f"start_domain={start_domain!r} not found in adata.obs[{domain_key!r}].")
    if end_domain is not None and end_i is None:
        raise ValueError(f"end_domain={end_domain!r} not found in adata.obs[{domain_key!r}].")

    min_len = max(2, int(min_length))
    max_len = max(min_len, min(int(max_length), K))

    candidates = []
    start_nodes = [start_i] if start_i is not None else list(range(K))

    def _dfs(path, visited):
        L = len(path)
        if L >= min_len and (end_i is None or path[-1] == end_i):
            candidates.append(tuple(path))
        if L >= max_len or (end_i is not None and path[-1] == end_i):
            return
        u = path[-1]
        for v in adj_list[u]:
            if v not in visited:
                visited.add(v)
                path.append(v)
                _dfs(path, visited)
                path.pop()
                visited.remove(v)

    for s in start_nodes:
        _dfs([s], {s})

    scored = []
    seen_canonical = set()
    for p in candidates:
        canon = p if (start_i is not None or end_i is not None or p[0] < p[-1]) else p[::-1]
        if canon in seen_canonical:
            continue
        seen_canonical.add(canon)
        L = len(p)
        step_w = [W[p[t], p[t + 1]] for t in range(L - 1)]
        step_b = [B_str[p[t], p[t + 1]] for t in range(L - 1)]
        step_e = [int(E_cnt[p[t], p[t + 1]]) for t in range(L - 1)]
        mean_aff = float(np.mean(step_w))

        # Global transcriptional monotonicity: step distance vs expression distance
        step_dists = []
        expr_dists = []
        shortcut_edges = 0
        non_adj_pairs = 0
        mean_step_e = max(1.0, float(np.mean(step_e)))
        for i in range(L):
            for j in range(i + 1, L):
                step_dists.append(j - i)
                expr_dists.append(D_expr[p[i], p[j]])
                if j - i >= 2:
                    non_adj_pairs += 1
                    if E_cnt[p[i], p[j]] >= 0.5 * mean_step_e:
                        shortcut_edges += 1

        if len(step_dists) >= 3 and np.std(expr_dists) > 1e-12:
            rho, _ = spearmanr(step_dists, expr_dists)
            mono = float(rho) if np.isfinite(rho) else 0.0
        else:
            mono = 1.0 if D_expr[p[0], p[-1]] >= max(D_expr[p[0], p[1]], 1e-12) else 0.0

        non_shortcut = 1.0 - (shortcut_edges / max(1, non_adj_pairs))
        # Direct end-to-end boundary shouldn't dominate the series (avoid closed rings posing as linear axes)
        if L >= 4 and E_cnt[p[0], p[-1]] >= 0.5 * mean_step_e:
            non_shortcut *= 0.6

        score = mean_aff * max(0.0, mono) * (0.25 + 0.75 * non_shortcut) * np.sqrt(L - 1)
        path_dti = [float(dti_vec[idx]) for idx in p]
        scored.append({
            "path": [domains[idx] for idx in p],
            "score": float(score),
            "length": int(L),
            "mean_affinity": mean_aff,
            "mono_corr": float(mono),
            "non_shortcut": float(non_shortcut),
            "mean_dti": float(np.nanmean(path_dti)) if np.any(np.isfinite(path_dti)) else float("nan"),
            "path_dti": path_dti,
            "step_boundary_strength": step_b,
            "step_n_edges": step_e,
        })

    scored.sort(key=lambda x: x["score"], reverse=True)

    # Deduplicate heavily overlapping paths (Jaccard > 0.7) unless endpoints are fixed
    selected = []
    for item in scored:
        pset = set(item["path"])
        if start_i is None and end_i is None:
            too_close = any(
                len(pset & set(prev["path"])) / max(1, len(pset | set(prev["path"]))) > 0.7
                for prev in selected
            )
            if too_close:
                continue
        selected.append(item)
        if len(selected) >= int(top_k):
            break

    adata.uns[f"{domain_key}_transition_series"] = selected
    return selected


def extract_domain_foci(
    adata,
    domain_id,
    domain_key: str = "domain",
    n_neighbors: int = 10,
    max_dist: float = None,
    min_focus_size: int = 30,
    out_key: str = None,
):
    """Extract spatially discrete connected foci within a target domain.

    Splits ``adata.obs[domain_key] == domain_id`` into spatially connected
    foci using a distance-capped spatial kNN graph, filters out fragments below
    ``min_focus_size``, and computes per-focus compactness (same-domain
    neighbor fraction), mean ``TS`` / ``DTI`` / ``p_edge``, and centroids.
    """
    from scipy.spatial import cKDTree

    coords = np.asarray(adata.obsm["spatial"], dtype=np.float64)
    labels = adata.obs[domain_key].astype(str).to_numpy()
    target_str = str(domain_id)
    idx_dom = np.flatnonzero(labels == target_str)
    if out_key is None:
        out_key = f"{domain_key}_{target_str}_foci"

    foci_labels = np.full(adata.n_obs, "other", dtype=object)
    if idx_dom.size < int(min_focus_size):
        adata.obs[out_key] = pd.Categorical(foci_labels)
        df_empty = pd.DataFrame(
            columns=["focus_id", "n_spots", "compactness", "mean_ts", "mean_dti", "mean_p_edge", "centroid_x", "centroid_y"]
        )
        adata.uns[f"{out_key}_summary"] = df_empty
        return df_empty

    sub_coords = coords[idx_dom]
    k_sub = min(int(n_neighbors), max(1, idx_dom.size - 1))
    tree_sub = cKDTree(sub_coords)
    dists_sub, nbrs_sub = tree_sub.query(sub_coords, k=k_sub + 1)
    dists_sub = np.atleast_2d(dists_sub)[:, 1:]
    nbrs_sub = np.atleast_2d(nbrs_sub)[:, 1:]

    if max_dist is None:
        nn1 = dists_sub[:, 0]
        pos = nn1[nn1 > 1e-12]
        med_nn1 = float(np.median(pos)) if pos.size > 0 else 1.0
        max_dist_eff = 3.0 * med_nn1
    else:
        max_dist_eff = float(max_dist)

    rows_g = np.repeat(np.arange(idx_dom.size, dtype=np.int64), k_sub)
    cols_g = nbrs_sub.ravel()
    keep_e = dists_sub.ravel() <= max_dist_eff
    adj = csr_matrix(
        (np.ones(int(np.sum(keep_e)), dtype=np.int8), (rows_g[keep_e], cols_g[keep_e])),
        shape=(idx_dom.size, idx_dom.size),
    )
    adj = adj + adj.T
    n_comp, comp_ids = connected_components(adj, directed=False)

    # Full-tissue kNN for compactness calculation (same-domain neighbor fraction)
    k_full = min(int(n_neighbors), max(1, adata.n_obs - 1))
    tree_all = cKDTree(coords)
    _, nbrs_all = tree_all.query(sub_coords, k=k_full + 1)
    nbrs_all = np.atleast_2d(nbrs_all)[:, 1:]
    same_dom_frac = (labels[nbrs_all] == target_str).mean(axis=1)

    ts_vals = np.asarray(adata.obs[f"{domain_key}_TS"], dtype=np.float64) if f"{domain_key}_TS" in adata.obs else None
    dti_vals = np.asarray(adata.obs[f"{domain_key}_DTI"], dtype=np.float64) if f"{domain_key}_DTI" in adata.obs else None
    pe_vals = np.asarray(adata.obs["p_edge"], dtype=np.float64) if "p_edge" in adata.obs else None

    comp_sizes = [(c, int(np.sum(comp_ids == c))) for c in range(n_comp)]
    comp_sizes = [(c, sz) for c, sz in comp_sizes if sz >= int(min_focus_size)]
    comp_sizes.sort(key=lambda x: x[1], reverse=True)

    summary_rows = []
    for rank_i, (c_id, sz) in enumerate(comp_sizes, 1):
        fid = f"Focus_{rank_i}"
        loc_mask = comp_ids == c_id
        glob_idx = idx_dom[loc_mask]
        foci_labels[glob_idx] = fid
        cen = coords[glob_idx].mean(axis=0)
        summary_rows.append({
            "focus_id": fid,
            "n_spots": int(sz),
            "compactness": float(same_dom_frac[loc_mask].mean()),
            "mean_ts": float(np.nanmean(ts_vals[glob_idx])) if ts_vals is not None else float("nan"),
            "mean_dti": float(np.nanmean(dti_vals[glob_idx])) if dti_vals is not None else float("nan"),
            "mean_p_edge": float(np.nanmean(pe_vals[glob_idx])) if pe_vals is not None else float("nan"),
            "centroid_x": float(cen[0]),
            "centroid_y": float(cen[1]),
        })

    adata.obs[out_key] = pd.Categorical(foci_labels)
    df_sum = pd.DataFrame(summary_rows)
    adata.uns[f"{out_key}_summary"] = df_sum
    return df_sum


def analyze_focus_rings(
    adata,
    foci_key: str,
    domain_key: str = "domain",
    n_neighbors: int = 10,
    max_hops: int = 5,
    genes=None,
    gene_sets: dict = None,
    use_raw: bool = False,
):
    """Graph-based concentric ring topology analysis around discrete domain foci.

    Expands outward from each focus core (``ring=0``) by ``1..max_hops`` steps
    on the full-tissue spatial kNN graph, quantifying radial profiles of
    transition entropy (``{domain_key}_TS``), boundary probability (``p_edge``),
    surrounding domain composition, and optional gene/signature scores.
    """
    from scipy.spatial import cKDTree

    if foci_key not in adata.obs:
        raise KeyError(f"{foci_key!r} not found in adata.obs. Run extract_domain_foci first.")

    coords = np.asarray(adata.obsm["spatial"], dtype=np.float64)
    n_obs = coords.shape[0]
    foci_series = adata.obs[foci_key].astype(str).to_numpy()
    focus_ids = sorted(
        [f for f in set(foci_series.tolist()) if f not in ("other", "nan", "None", "")],
        key=lambda s: int(s.split("_")[-1]) if "_" in s and s.split("_")[-1].isdigit() else s,
    )

    # Build symmetric spatial kNN adjacency matrix once
    k_eff = min(int(n_neighbors), max(1, n_obs - 1))
    tree = cKDTree(coords)
    _, nbrs = tree.query(coords, k=k_eff + 1)
    nbrs = np.atleast_2d(nbrs)[:, 1:]
    src = np.repeat(np.arange(n_obs, dtype=np.int64), k_eff)
    dst = nbrs.ravel()
    G = csr_matrix((np.ones(src.size, dtype=np.int8), (src, dst)), shape=(n_obs, n_obs))
    G = ((G + G.T) > 0).astype(np.int8).tocsr()

    ts_vals = np.asarray(adata.obs[f"{domain_key}_TS"], dtype=np.float64) if f"{domain_key}_TS" in adata.obs else np.full(n_obs, np.nan)
    pe_vals = np.asarray(adata.obs["p_edge"], dtype=np.float64) if "p_edge" in adata.obs else np.full(n_obs, np.nan)
    dom_vals = adata.obs[domain_key].astype(str).to_numpy() if domain_key in adata.obs else None

    # Pre-extract requested gene / signature vectors
    expr_src = adata.raw if (use_raw and adata.raw is not None) else adata
    feature_vecs = {}
    if genes is not None:
        for g in genes:
            if g in expr_src.var_names:
                col = expr_src[:, g].X
                feature_vecs[g] = np.asarray(col.toarray() if sparse.issparse(col) else col, dtype=np.float64).ravel()
    if gene_sets is not None:
        for sname, glist in gene_sets.items():
            valid_g = [g for g in glist if g in expr_src.var_names]
            if valid_g:
                sub = expr_src[:, valid_g].X
                arr = np.asarray(sub.toarray() if sparse.issparse(sub) else sub, dtype=np.float64)
                feature_vecs[sname] = arr.mean(axis=1)

    ring_map = np.full(n_obs, -1, dtype=np.int32)
    per_focus_rows = []
    focus_contrast_rows = []

    for fid in focus_ids:
        visited = (foci_series == fid)
        frontier = visited.copy()
        ring_indices = {0: np.flatnonzero(frontier)}
        ring_map[ring_indices[0]] = 0

        for h in range(1, int(max_hops) + 1):
            nxt = (G @ frontier.astype(np.int8)) > 0
            nxt = nxt & (~visited)
            idx_h = np.flatnonzero(nxt)
            ring_indices[h] = idx_h
            # Record nearest ring for global spatial visualization
            unassigned_ring = (ring_map[idx_h] < 0) | (ring_map[idx_h] > h)
            ring_map[idx_h[unassigned_ring]] = h
            visited |= nxt
            frontier = nxt
            if idx_h.size == 0:
                break

        r0_ts = float(np.nanmean(ts_vals[ring_indices[0]])) if ring_indices[0].size > 0 else float("nan")
        r1_idx = ring_indices.get(1, np.array([], dtype=np.int64))
        r1_ts = float(np.nanmean(ts_vals[r1_idx])) if r1_idx.size > 0 else float("nan")
        r0_pe = float(np.nanmean(pe_vals[ring_indices[0]])) if ring_indices[0].size > 0 else float("nan")
        r1_pe = float(np.nanmean(pe_vals[r1_idx])) if r1_idx.size > 0 else float("nan")

        outer_dom = "none"
        if dom_vals is not None and r1_idx.size > 0:
            vals_r1, cnts_r1 = np.unique(dom_vals[r1_idx], return_counts=True)
            outer_dom = str(vals_r1[int(np.argmax(cnts_r1))])

        focus_contrast_rows.append({
            "focus_id": fid,
            "n_core": int(ring_indices[0].size),
            "n_ring1": int(r1_idx.size),
            "ring0_ts": r0_ts,
            "ring1_ts": r1_ts,
            "ts_contrast_r1_minus_r0": r1_ts - r0_ts,
            "ring0_p_edge": r0_pe,
            "ring1_p_edge": r1_pe,
            "p_edge_contrast_r1_minus_r0": r1_pe - r0_pe,
            "dominant_ring1_domain": outer_dom,
        })

        for h in range(0, int(max_hops) + 1):
            idx_h = ring_indices.get(h, np.array([], dtype=np.int64))
            if idx_h.size == 0:
                continue
            row = {
                "focus_id": fid,
                "ring": int(h),
                "n_spots": int(idx_h.size),
                "mean_ts": float(np.nanmean(ts_vals[idx_h])),
                "mean_p_edge": float(np.nanmean(pe_vals[idx_h])),
            }
            for fname, vec in feature_vecs.items():
                row[fname] = float(np.nanmean(vec[idx_h]))
            per_focus_rows.append(row)

    df_per_focus = pd.DataFrame(per_focus_rows)
    df_contrast = pd.DataFrame(focus_contrast_rows)

    # Aggregate mean + SEM across foci per ring
    summary_rows = []
    if len(df_per_focus) > 0:
        feat_cols = ["mean_ts", "mean_p_edge"] + list(feature_vecs.keys())
        for h, grp in df_per_focus.groupby("ring"):
            row = {
                "ring": int(h),
                "n_foci": int(len(grp)),
                "total_spots": int(grp["n_spots"].sum()),
            }
            for col in feat_cols:
                vals = grp[col].dropna().to_numpy(dtype=np.float64)
                row[col] = float(np.mean(vals)) if vals.size > 0 else float("nan")
                row[f"{col}_sem"] = float(np.std(vals, ddof=1) / np.sqrt(vals.size)) if vals.size > 1 else 0.0
            summary_rows.append(row)
    df_summary = pd.DataFrame(summary_rows)

    ring_col = f"{foci_key}_ring"
    adata.obs[ring_col] = ring_map
    res = {
        "summary": df_summary,
        "per_focus": df_per_focus,
        "focus_contrast": df_contrast,
        "ring_col": ring_col,
        "foci_key": foci_key,
    }
    adata.uns[f"{foci_key}_rings"] = res
    return res
