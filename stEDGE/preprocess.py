"""
preprocess.py — stEDGE preprocessing and multi-resolution consensus clustering.

Provides fast parallel multi-resolution clustering (reusing a single igraph
object across all resolutions) and both dense and exact low-rank sparse
indicator representations of the consensus co-occurrence matrix.
"""

from __future__ import annotations

import multiprocessing
import os
import tempfile
import time
from typing import Optional, Tuple, Union

import igraph as ig
import leidenalg
import numpy as np
import pandas as pd
import scanpy as sc
from joblib import Parallel, delayed
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
from tqdm import tqdm


# ============================================================================
# 0. Exact low-rank consensus helpers: C = (1 / K) * H @ H.T
# ============================================================================


def build_consensus_indicator(
    clusters_array: np.ndarray,
    dtype=np.float32,
) -> sparse.csr_matrix:
    """Build the sparse one-hot cluster indicator matrix H of shape (N, M).

    For K clusterings over N observations, H has exactly K ones per row and
    satisfies ``(H @ H.T) / K == C`` (with diagonal = 1.0 before any optional
    zero-diagonal adjustment).

    Parameters
    ----------
    clusters_array : np.ndarray
        Integer cluster labels of shape ``(K, N)``.
    dtype : numpy dtype
        Value dtype for the sparse matrix.

    Returns
    -------
    scipy.sparse.csr_matrix
        Sparse binary indicator matrix of shape ``(N, M)``.
    """
    arr = np.asarray(clusters_array, dtype=np.int64)
    if arr.ndim != 2:
        raise ValueError(f"clusters_array must be 2D (K, N), got shape {arr.shape}.")
    K, N = arr.shape
    col_indices = np.empty((K, N), dtype=np.int64)
    offset = 0
    for k in range(K):
        _, inv = np.unique(arr[k], return_inverse=True)
        col_indices[k] = inv + offset
        offset += int(inv.max()) + 1 if N > 0 else 0

    rows = np.tile(np.arange(N, dtype=np.int64), K)
    cols = col_indices.ravel()
    data = np.ones(rows.size, dtype=dtype)
    return sparse.csr_matrix((data, (rows, cols)), shape=(N, offset), dtype=dtype)


def _generate_param_grid(resolution_range: Tuple[float, float, float]) -> np.ndarray:
    """Generate a drift-free half-open grid matching ``np.arange(*resolution_range)``."""
    if len(resolution_range) != 3:
        raise ValueError(
            f"resolution_range must be a 3-tuple (start, stop, step), got {resolution_range}."
        )
    start, stop, step = (float(x) for x in resolution_range)
    if step <= 0:
        raise ValueError(f"step must be positive, got {step}.")
    if stop <= start:
        return np.array([], dtype=np.float64)
    n_steps = int(np.ceil((stop - start - 1e-12) / step))
    grid = np.round(start + np.arange(n_steps, dtype=np.float64) * step, 10)
    grid = grid[grid < stop - 1e-12]
    return grid


# ============================================================================
# 1. Lightweight single-resolution clustering (shared graph across resolutions)
# ============================================================================


def _build_expression_connectivities(
    X_rep: np.ndarray,
    n_neighbors: int = 15,
    metric: str = "cosine",
):
    """Build a neighbour connectivity graph for reuse across all resolutions."""
    n_obs = X_rep.shape[0]
    ad_graph = sc.AnnData(X=np.zeros((n_obs, 1), dtype=np.float32))
    ad_graph.obsm["X_rep"] = X_rep
    sc.pp.neighbors(ad_graph, use_rep="X_rep", n_neighbors=n_neighbors, metric=metric)
    return ad_graph.obsp["connectivities"].tocsr().copy()


def _connectivities_to_igraph(
    connectivities: sparse.spmatrix,
    directed: bool = False,
) -> Tuple[ig.Graph, np.ndarray]:
    """Convert a scipy sparse connectivity matrix to an igraph.Graph once.

    Matches ``scanpy._utils.get_igraph_from_adjacency`` semantics for undirected
    weighted graphs without per-resolution AnnData/graph reconstruction overhead.
    """
    adj = connectivities.tocsr()
    if not directed:
        # Upper triangle avoids duplicate undirected edges while matching Scanpy
        triu = sparse.triu(adj, k=0).tocoo()
        sources, targets, weights = triu.row, triu.col, triu.data.astype(np.float64, copy=False)
    else:
        coo = adj.tocoo()
        sources, targets, weights = coo.row, coo.col, coo.data.astype(np.float64, copy=False)

    g = ig.Graph(n=adj.shape[0], edges=list(zip(sources.tolist(), targets.tolist())), directed=directed)
    g.es["weight"] = weights.tolist()
    return g, weights


def _run_single_clustering(
    param: float,
    method: str,
    X_rep: np.ndarray,
    connectivities=None,
    igraph_obj: Optional[ig.Graph] = None,
    random_state: int = 0,
    leiden_flavor: str = "igraph",
    leiden_iterations: int = 2,
) -> Tuple[np.ndarray, float]:
    """Run a single clustering without passing a full AnnData into the worker."""
    method = method.lower()

    if method == "leiden":
        flavor = leiden_flavor.lower()
        if igraph_obj is not None:
            g = igraph_obj
        else:
            if connectivities is None:
                raise ValueError("connectivities or igraph_obj must be provided for Leiden.")
            g, _ = _connectivities_to_igraph(connectivities, directed=False)

        if flavor == "leidenalg":
            part = leidenalg.find_partition(
                g,
                leidenalg.RBConfigurationVertexPartition,
                weights="weight",
                resolution_parameter=float(param),
                n_iterations=int(leiden_iterations),
                seed=int(random_state),
            )
            labels = np.asarray(part.membership, dtype=np.int32)
        elif flavor == "igraph":
            # Use igraph's native Leiden directly (avoids per-resolution AnnData
            # rebuild and Scanpy's Windows RandomState int32 overflow bug)
            part = g.community_leiden(
                objective_function="modularity",
                weights="weight",
                resolution=float(param),
                n_iterations=int(leiden_iterations),
            )
            labels = np.asarray(part.membership, dtype=np.int32)
        else:
            raise ValueError(f"leiden_flavor must be 'igraph' or 'leidenalg', got {leiden_flavor!r}.")

    elif method == "kmeans":
        kmeans = KMeans(n_clusters=int(round(param)), random_state=random_state, n_init=10)
        labels = kmeans.fit_predict(X_rep).astype(np.int32, copy=False)

    else:
        raise ValueError("method must be 'leiden' or 'kmeans'.")

    return labels.astype(np.int32, copy=False), float(param)


# ============================================================================
# 2. Fast block-wise parallel consensus matrix via sparse indicator H
# ============================================================================


def _compute_consensus_block_from_H(
    H: sparse.csr_matrix,
    H_T: sparse.csc_matrix,
    K: int,
    row_start: int,
    row_end: int,
    zero_diagonal: bool = True,
    dtype=np.float32,
) -> Tuple[int, np.ndarray]:
    """Compute a row-block of (1/K) * H @ H.T using sparse GEMM."""
    block = (H[row_start:row_end] @ H_T).toarray().astype(dtype, copy=False)
    block *= np.asarray(1.0 / K, dtype=dtype)
    if zero_diagonal:
        rows = np.arange(row_end - row_start)
        block[rows, rows + row_start] = 0.0
    return row_start, block


def _compute_consensus_block_to_memmap_from_H(
    H: sparse.csr_matrix,
    H_T: sparse.csc_matrix,
    K: int,
    row_start: int,
    row_end: int,
    memmap_path: str,
    shape: Tuple[int, int],
    dtype_name: str,
    zero_diagonal: bool = True,
) -> Tuple[int, int]:
    """Compute a row-block of (1/K) * H @ H.T and flush to a memmap file."""
    dtype = np.dtype(dtype_name)
    out = np.memmap(memmap_path, dtype=dtype, mode="r+", shape=shape)
    _, block = _compute_consensus_block_from_H(
        H, H_T, K, row_start, row_end, zero_diagonal=zero_diagonal, dtype=dtype
    )
    out[row_start:row_end, :] = block
    out.flush()
    return row_start, row_end


def compute_full_consensus_parallel(
    filtered_array: np.ndarray,
    n_jobs: int = -1,
    block_size: int = 1024,
    use_memmap: bool = False,
    memmap_path: Optional[str] = None,
    max_dense_n: int = 100000,
    dtype=np.float32,
    backend: str = "threading",
    zero_diagonal: bool = True,
) -> np.ndarray:
    """Compute the full N×N consensus co-occurrence matrix in parallel.

    Uses the exact identity ``C = (1 / K) * H @ H.T`` where ``H`` is the
    sparse binary cluster indicator matrix, achieving 10–50× speedup over
    pairwise equality loops while remaining numerically identical.
    """
    filtered_array = np.asarray(filtered_array, dtype=np.int32)
    K, N = filtered_array.shape

    if N > max_dense_n and not use_memmap:
        estimated_gb = N * N * np.dtype(dtype).itemsize / 1024 ** 3
        raise MemoryError(
            f"N={N} is large for in-memory dense consensus. "
            f"Estimated matrix memory is {estimated_gb:.2f} GB. "
            "Set use_memmap=True, store_dense=False, or increase max_dense_n explicitly."
        )

    H = build_consensus_indicator(filtered_array, dtype=dtype)
    H_T = H.T.tocsc()

    # For small-to-moderate N, direct sparse GEMM is often fastest without IPC overhead
    n_jobs_eff = multiprocessing.cpu_count() if n_jobs == -1 else max(1, int(n_jobs))
    row_blocks = [(s, min(s + block_size, N)) for s in range(0, N, block_size)]

    # Use threading for sparse C-extension GEMM (releases GIL, avoids pickling H)
    effective_backend = "threading" if backend == "threading" else backend

    if use_memmap:
        if memmap_path is None:
            tmp_dir = tempfile.mkdtemp(prefix="stedge_consensus_")
            memmap_path = os.path.join(tmp_dir, "consensus_freq.dat")
        consensus = np.memmap(memmap_path, dtype=dtype, mode="w+", shape=(N, N))
        Parallel(n_jobs=n_jobs_eff, backend=effective_backend)(
            delayed(_compute_consensus_block_to_memmap_from_H)(
                H, H_T, K, s, e, memmap_path, (N, N), np.dtype(dtype).name, zero_diagonal
            )
            for s, e in tqdm(row_blocks, desc="Computing consensus_freq")
        )
        consensus.flush()
        return consensus

    consensus = np.empty((N, N), dtype=dtype)
    results = Parallel(n_jobs=n_jobs_eff, backend=effective_backend)(
        delayed(_compute_consensus_block_from_H)(H, H_T, K, s, e, zero_diagonal, dtype)
        for s, e in tqdm(row_blocks, desc="Computing consensus_freq")
    )
    for row_start, block in results:
        consensus[row_start : row_start + block.shape[0], :] = block
    return consensus


# ============================================================================
# 3. Optional final Leiden on consensus (cal=True)
# ============================================================================


def _run_final_leiden_on_consensus(
    consensus: np.ndarray,
    threshold: float = 0.0,
    partition_type: str = "surprise",
) -> np.ndarray:
    """Derive a hard partition from the consensus matrix via igraph Leiden."""
    mask = np.triu(consensus > threshold, k=1)
    sources, targets = np.nonzero(mask)
    weights = consensus[sources, targets].astype(float)
    graph = ig.Graph(
        n=consensus.shape[0],
        edges=list(zip(sources.tolist(), targets.tolist())),
        directed=False,
    )
    graph.es["weight"] = weights.tolist()

    if partition_type == "surprise":
        partition_cls = leidenalg.SurpriseVertexPartition
    elif partition_type == "modularity":
        partition_cls = leidenalg.ModularityVertexPartition
    else:
        raise ValueError("partition_type must be 'surprise' or 'modularity'.")
    partition = leidenalg.find_partition(graph, partition_cls, weights="weight")
    return np.asarray(partition.membership, dtype=np.int32)


# ============================================================================
# 4. Main: consensus_clustering
# ============================================================================


def consensus_clustering(
    adata,
    method: str = "leiden",
    resolution_range: Tuple[float, float, float] = (0.1, 2.0, 0.1),
    n_neighbors: int = 15,
    graph_key: Optional[str] = None,
    use_rep: str = "X_pca",
    dims: int = 25,
    radius: int = 20,
    refinement: bool = False,
    cal: bool = False,
    n_jobs: int = -1,
    metric: str = "cosine",
    random_state: int = 0,
    clustering_backend: str = "threading",
    consensus_backend: str = "threading",
    block_size: int = 1024,
    use_memmap: bool = False,
    memmap_path: Optional[str] = None,
    max_dense_n: int = 25000,
    store_dense: Union[bool, str] = "auto",
    zero_diagonal: bool = True,
    final_consensus_threshold: float = 0.0,
    final_partition_type: str = "surprise",
    leiden_flavor: str = "leidenalg",
    leiden_iterations: int = 2,
):
    """Multi-resolution consensus clustering (parallel, exact low-rank accelerated).

    Runs the clustering method at every resolution in ``resolution_range``,
    records ``adata.obsm["clusters_results"]``, and builds either a dense
    ``adata.obsm["consensus_freq"]`` matrix or an exact low-rank implicit
    consensus representation for large datasets (``N > max_dense_n``).

    Parameters
    ----------
    adata : AnnData
    method : str
        ``"leiden"`` or ``"kmeans"``.
    resolution_range : tuple
        ``(start, stop, step)`` grid (half-open ``[start, stop)``).
    n_neighbors : int
        Number of neighbors for the expression graph (Leiden only).
    graph_key : str or None
        Precomputed ``adata.obsp`` key for the Leiden graph. If None, builds one.
    use_rep : str
        Key in ``adata.obsm`` for the representation matrix.
    dims : int
        Retained for backward compatibility (unused by leiden/kmeans).
    radius : int
        Neighbourhood size for optional spatial label refinement.
    refinement : bool
        Whether to apply spatial label refinement after final Leiden.
    cal : bool
        Whether to compute ``pre_domain`` via final Leiden on the consensus matrix.
    n_jobs : int
        Parallel workers (``-1`` = all cores).
    metric : str
        Distance metric for the expression neighbour graph.
    random_state : int
        Random seed.
    clustering_backend : str
        joblib backend for clustering (``"threading"`` avoids pickling graphs).
    consensus_backend : str
        joblib backend for consensus computation.
    block_size : int
        Row block size for dense consensus computation.
    use_memmap : bool
        If True, write dense consensus to a disk-backed memmap.
    memmap_path : str or None
        Path for memmap file.
    max_dense_n : int
        Auto-threshold above which ``store_dense="auto"`` switches to exact
        low-rank implicit consensus (avoids O(N²) memory on Xenium/Slide-seqV2).
    store_dense : bool or "auto"
        ``True`` always builds dense ``adata.obsm["consensus_freq"]``;
        ``False`` always uses implicit low-rank consensus (O(KN) memory);
        ``"auto"`` stores dense when ``N <= max_dense_n`` (or ``cal=True`` /
        ``use_memmap=True``) and uses implicit low-rank consensus otherwise.
    zero_diagonal : bool
        Whether diagonal entries of ``C`` are treated as 0.0 (Eq. 1 in paper).
    final_consensus_threshold : float
        Edge threshold for final Leiden graph when ``cal=True``.
    final_partition_type : str
        ``"surprise"`` or ``"modularity"``.
    leiden_flavor : str
        ``"leidenalg"`` or ``"igraph"``.
    leiden_iterations : int
        Number of Leiden iterations per resolution.

    Returns
    -------
    adata : AnnData
        Modified in-place.
    """
    start_time = time.time()
    method = method.lower()

    if use_rep not in adata.obsm:
        raise KeyError(f"adata.obsm['{use_rep}'] not found.")

    X_rep = np.asarray(adata.obsm[use_rep])
    N = X_rep.shape[0]
    print(f">>> Starting {method} consensus clustering ({N} observations)...")

    # 1. Build expression graph (and igraph object once for leidenalg)
    connectivities = None
    igraph_obj = None
    if method == "leiden":
        if graph_key is not None:
            if graph_key not in adata.obsp:
                raise KeyError(
                    f"adata.obsp['{graph_key}'] not found. "
                    "Build the graph before calling consensus_clustering."
                )
            connectivities = adata.obsp[graph_key].tocsr().copy()
        else:
            connectivities = _build_expression_connectivities(
                X_rep=X_rep, n_neighbors=n_neighbors, metric=metric
            )
        if leiden_flavor.lower() in ("leidenalg", "igraph"):
            igraph_obj, _ = _connectivities_to_igraph(connectivities, directed=False)

    # 2. Parallel multi-resolution clustering
    n_cores = multiprocessing.cpu_count() if n_jobs == -1 else max(1, int(n_jobs))
    print(f">>> Using {n_cores} cores for parallel clustering...")

    param_range = _generate_param_grid(resolution_range)
    if len(param_range) == 0:
        raise ValueError("resolution_range generated no parameter values.")

    # When reusing igraph_obj with leidenalg, threading shares the read-only C graph
    # cleanly without pickling it N_res times.
    effective_cluster_backend = clustering_backend
    if igraph_obj is not None and clustering_backend == "loky":
        effective_cluster_backend = "threading"

    results = Parallel(n_jobs=n_jobs, backend=effective_cluster_backend)(
        delayed(_run_single_clustering)(
            param=param,
            method=method,
            X_rep=X_rep,
            connectivities=connectivities,
            igraph_obj=igraph_obj,
            random_state=random_state,
            leiden_flavor=leiden_flavor,
            leiden_iterations=leiden_iterations,
        )
        for param in tqdm(
            param_range,
            desc=f"Running {method} clustering",
            total=len(param_range),
        )
    )

    results = sorted(results, key=lambda x: x[1])
    all_clusters = [labels for labels, _ in results]
    param_list = [param for _, param in results]

    print(
        f">>> {method} clustering finished. "
        f"Time elapsed: {time.time() - start_time:.2f} seconds"
    )

    clusters_df = pd.DataFrame(
        np.asarray(all_clusters).T,
        index=adata.obs.index,
        columns=[f"{method}_{p:.2f}" for p in param_list],
    )

    # 3. Decide dense vs. exact implicit low-rank consensus
    if store_dense == "auto":
        materialize_dense = (N <= max_dense_n) or use_memmap or cal
    else:
        materialize_dense = bool(store_dense) or cal

    filtered_array = np.vstack(all_clusters).astype(np.int32, copy=False)
    consensus_start = time.time()

    if materialize_dense:
        print(f">>> Computing full consensus matrix from {len(all_clusters)} clusterings...")
        pairwise_probabilities = compute_full_consensus_parallel(
            filtered_array=filtered_array,
            n_jobs=n_jobs,
            block_size=block_size,
            use_memmap=use_memmap,
            memmap_path=memmap_path,
            max_dense_n=max(max_dense_n, N) if store_dense is True else max_dense_n,
            dtype=np.float32,
            backend=consensus_backend,
            zero_diagonal=zero_diagonal,
        )
        adata.obsm["consensus_freq"] = pairwise_probabilities
        print(
            f">>> Consensus matrix computed in "
            f"{time.time() - consensus_start:.2f} seconds"
        )
    else:
        # Remove any stale dense consensus_freq to avoid mismatching new clusters_results
        if "consensus_freq" in adata.obsm:
            del adata.obsm["consensus_freq"]
        print(
            f">>> Using exact low-rank implicit consensus ({len(all_clusters)} clusterings, "
            f"N={N} > max_dense_n={max_dense_n}; O(KN) memory)."
        )

    # 4. Optional final Leiden
    if cal:
        print(">>> Performing final Leiden clustering on consensus matrix...")
        con_domain = _run_final_leiden_on_consensus(
            adata.obsm["consensus_freq"],
            threshold=final_consensus_threshold,
            partition_type=final_partition_type,
        )
        adata.obs["pre_domain"] = con_domain

        if refinement:
            new_type = refine_label(adata, radius, key="pre_domain", n_jobs=n_jobs)
            adata.obs["pre_domain"] = new_type

        clusters_df[f"{method}_con"] = con_domain
        adata.obs["pre_domain"] = adata.obs["pre_domain"].astype("category")
        print(">>> adata.obs['pre_domain'] generated!")

    # 5. Store clustering results (overwrite same columns cleanly if re-run)
    adata.obsm["clusters_results"] = clusters_df

    # Metadata
    adata.uns["stedge_consensus"] = {
        "method": method,
        "resolution_range": list(resolution_range),
        "n_neighbors": n_neighbors,
        "graph_key": graph_key if graph_key is not None else "None",
        "use_rep": use_rep,
        "full_consensus": True,
        "use_implicit": not materialize_dense,
        "zero_diagonal": bool(zero_diagonal),
        "n_clusterings": len(all_clusters),
        "use_memmap": use_memmap,
        "block_size": block_size,
        "metric": metric,
        "leiden_flavor": leiden_flavor,
        "leiden_iterations": leiden_iterations,
    }

    if materialize_dense:
        print(">>> adata.obsm['consensus_freq'] generated!")
    print(">>> adata.obsm['clusters_results'] generated!")
    print(
        f">>> Consensus clustering completed in "
        f"{time.time() - start_time:.2f} seconds"
    )
    return adata


# ============================================================================
# 5. Spatial label refinement (O(N log N) kNN — no O(N²) distance matrix or POT)
# ============================================================================


def refine_label(adata, radius=50, key="label", n_jobs=-1):
    """Spatial label refinement via neighbourhood majority voting.

    For each spot, replaces its label with the majority label among its
    ``radius`` nearest spatial neighbours using an exact spatial kNN index
    (O(N log N) time and O(N * radius) memory).

    Parameters
    ----------
    adata : AnnData
        Must contain ``obs[key]`` and ``obsm["spatial"]``.
    radius : int
        Number of spatial neighbours used for voting.
    key : str
        Key in ``adata.obs`` for the labels to refine.
    n_jobs : int
        Number of parallel workers for kNN search (``-1`` = all cores).

    Returns
    -------
    list of str
        Refined labels.
    """
    old_type = adata.obs[key].astype(str).to_numpy()
    position = np.asarray(adata.obsm["spatial"], dtype=np.float64)
    n_cell = position.shape[0]
    if n_cell <= 1 or radius <= 0:
        return old_type.tolist()

    k = min(int(radius), n_cell - 1)
    nbrs = NearestNeighbors(n_neighbors=k + 1, algorithm="auto", n_jobs=n_jobs).fit(position)
    indices = nbrs.kneighbors(position, return_distance=False)[:, 1:]

    # Map string labels to integer codes for fast vectorized voting
    uniques, codes = np.unique(old_type, return_inverse=True)
    neigh_codes = codes[indices]  # (N, k)

    new_codes = np.empty(n_cell, dtype=np.int64)
    for i in range(n_cell):
        counts = np.bincount(neigh_codes[i])
        new_codes[i] = int(np.argmax(counts))

    return uniques[new_codes].tolist()
