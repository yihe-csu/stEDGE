import time
from typing import Union

import anndata as ad
import numpy as np
import scanpy as sc
from scipy import sparse
from sklearn.neighbors import NearestNeighbors


def radius_representation(
    adata,
    use_rep: str = "leiden",
    n_scales: int = 4,
    nn_para: float = 15,
    include_self: bool = True,
    group_norm: Union[bool, str] = "auto",
    auto_min_inner_cells: float = 3.0,
    dtype=np.float32,
):
    """Matrix-based multi-scale cell-type neighborhood representation.

    For each scale ``i``, constructs a spatial radius graph at
    ``radius = nn_para * (i + 1)`` using ``sklearn.neighbors.NearestNeighbors``
    (zero ``squidpy`` dependency) and computes the concentric ring composition::

        cur_X = (ring_adjacency @ cell_type_one_hot)

    Stores each scale in ``adata.obsm[f"scale{i}"]`` and calls
    :func:`generate_ct_representation_matrix` to assemble ``adata.obsm["whole"]``
    and PCA embedding ``adata.obsm["X_pca"]``.

    Parameters
    ----------
    adata : AnnData
        Must contain ``obs[use_rep]`` (categorical labels) and
        ``obsm["spatial"]``.
    use_rep : str
        Column in ``obs`` containing categorical cell/cluster labels.
    n_scales : int
        Number of concentric radius scales (default 4).
    nn_para : int or float
        Base radius; scale ``i`` covers ``(nn_para * i, nn_para * (i + 1)]``.
    include_self : bool
        Whether to include the center cell in scale 0 (default True).
    group_norm : bool or "auto", default "auto"
        Whether to row-normalize each concentric ring independently so outer
        rings (larger area) do not drown out fine inner-scale structure.
        When ``"auto"``, enables per-ring normalization automatically when the
        innermost shell has median cell count ``>= auto_min_inner_cells``
        (dense single-cell tissues such as Xenium), and disables it when
        ``scale0`` is predominantly self-only (sparse bead platforms such as
        Slide-seqV2).
    auto_min_inner_cells : float, default 3.0
        Median cell-count threshold in ``scale0`` used when ``group_norm="auto"``.
    dtype : numpy dtype
        Floating-point dtype for computed matrices.
    """
    if not hasattr(adata.obs[use_rep], "cat"):
        adata.obs[use_rep] = adata.obs[use_rep].astype("category")

    cls = adata.obs[use_rep].cat
    labels = cls.codes.to_numpy()
    cell_types = np.array(cls.categories)

    n_cells = adata.n_obs
    n_types = len(cell_types)

    print(f">>> n_cells = {n_cells}")
    print(f">>> n_types = {n_types}")

    valid = labels >= 0
    one_hot = sparse.csr_matrix(
        (
            np.ones(int(np.sum(valid)), dtype=dtype),
            (np.where(valid)[0], labels[valid]),
        ),
        shape=(n_cells, n_types),
        dtype=dtype,
    )

    coords = np.asarray(adata.obsm["spatial"], dtype=np.float64)
    nn = NearestNeighbors(algorithm="ball_tree").fit(coords)

    raw_shells = []
    scale0_median = 0.0
    prev_adj = None

    for cur_scale in range(int(n_scales)):
        actual_r = nn_para * (cur_scale + 1)
        print(f"\nscale {cur_scale}, radius={actual_r}")
        t0 = time.time()

        adj = nn.radius_neighbors_graph(coords, radius=actual_r, mode="connectivity").tocsr().astype(dtype)
        if include_self:
            adj.setdiag(1.0)
        else:
            adj.setdiag(0.0)
            adj.eliminate_zeros()

        if prev_adj is None:
            shell = adj
        else:
            shell = (adj - prev_adj).tocsr()
            shell.eliminate_zeros()
        prev_adj = adj

        cur_X = shell @ one_hot
        if sparse.issparse(cur_X):
            cur_X = cur_X.toarray()
        cur_X = np.asarray(cur_X, dtype=dtype)
        # Guard against floating-point negatives on boundary subtraction
        np.maximum(cur_X, 0.0, out=cur_X)

        med_cells = float(np.median(np.sum(cur_X, axis=1)))
        if cur_scale == 0:
            scale0_median = med_cells

        print(f"scale {cur_scale}, median #cells per radius shell: {med_cells}")
        print(f">>> matrix computation completed in {time.time() - t0:.2f} seconds")
        raw_shells.append(cur_X)

    if isinstance(group_norm, str):
        if group_norm.lower() != "auto":
            raise ValueError(f"group_norm must be bool or 'auto', got {group_norm!r}.")
        use_group_norm = scale0_median >= float(auto_min_inner_cells)
        print(
            f">>> group_norm='auto' -> {use_group_norm} "
            f"(scale0 median={scale0_median:.1f}, threshold={auto_min_inner_cells:.1f})"
        )
    else:
        use_group_norm = bool(group_norm)
    adata.uns["stedge_multiscale_group_norm"] = bool(use_group_norm)

    for cur_scale, cur_X in enumerate(raw_shells):
        if use_group_norm:
            denom = np.sum(cur_X, axis=1, keepdims=True)
            cur_X = np.divide(
                cur_X,
                denom,
                out=np.zeros_like(cur_X, dtype=dtype),
                where=denom > 0,
            )
        adata.obsm[f"scale{cur_scale}"] = cur_X.copy()

    generate_ct_representation_matrix(
        adata,
        use_rep=use_rep,
        n_scales=int(n_scales),
        normalize_total=not use_group_norm,
    )


def generate_ct_representation_matrix(
    adata,
    use_rep: str = "leiden",
    n_scales: int = 4,
    normalize_total: bool = True,
):
    """Assemble a multi-scale cell-type representation matrix and compute PCA.

    Concatenates per-scale, per-cell-type neighbourhood composition vectors
    into ``adata.obsm["whole"]``, applies optional ``normalize_total`` +
    ``log1p`` + PCA, and stores the resulting PCs in ``adata.obsm["X_pca"]``.
    """
    if not hasattr(adata.obs[use_rep], "cat"):
        adata.obs[use_rep] = adata.obs[use_rep].astype("category")

    cell_types = np.array(adata.obs[use_rep].cat.categories)
    n_types = len(cell_types)

    for ct_idx in range(n_types):
        adata.obsm[f"ct{ct_idx}"] = np.column_stack(
            [adata.obsm[f"scale{i}"][:, ct_idx] for i in range(n_scales)]
        )

    # Assemble whole matrix (scale-major when per-ring normalized, ct-major otherwise
    # — note PCA is invariant to column permutation!)
    whole_feature_list = []
    whole_cols = []
    for ct_idx in range(n_types):
        for i in range(n_scales):
            whole_feature_list.append(f"ct{ct_idx}scale{i}")
            whole_cols.append(adata.obsm[f"scale{i}"][:, ct_idx])

    whole_X = np.column_stack(whole_cols).astype(np.float32, copy=False)
    adata.obsm["whole"] = whole_X

    adata_feature = ad.AnnData(X=whole_X)
    adata_feature.obs_names = adata.obs_names
    adata_feature.var_names = whole_feature_list
    adata_feature.obsm["spatial"] = adata.obsm["spatial"].copy()

    if normalize_total:
        row_sums = np.asarray(adata_feature.X.sum(axis=1)).ravel()
        if np.any(row_sums > 0):
            sc.pp.normalize_total(adata_feature, exclude_highly_expressed=False)
    sc.pp.log1p(adata_feature)

    n_comps = min(50, adata_feature.n_obs - 1, adata_feature.n_vars - 1)
    if n_comps < 1:
        raise ValueError(
            f"Insufficient dimensions for PCA on multiscale representation: shape={adata_feature.shape}"
        )
    sc.pp.pca(adata_feature, n_comps=n_comps)

    adata.obsm["X_pca"] = adata_feature.obsm["X_pca"].copy()

    print(">>> adata.obsm['whole'] generated!")
    print(">>> adata.obsm['X_pca'] generated from adata.obsm['whole']!")
