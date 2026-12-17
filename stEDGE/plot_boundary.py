from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
import scipy.interpolate as interpolate
import seaborn as sns
from sklearn.decomposition import PCA


def prepare_interface_data(adata, belt_indices, gene_name):
    """Extract coordinates and gene expression for an interface belt.

    Parameters
    ----------
    adata : AnnData
    belt_indices : np.ndarray
        Indices of spots in the interface belt.
    gene_name : str
        Gene name to extract.

    Returns
    -------
    coords : np.ndarray
    expr : np.ndarray
    """
    coords = adata.obsm["spatial"][belt_indices]
    sub_X = adata[belt_indices, gene_name].X
    if hasattr(sub_X, "toarray"):
        expr = sub_X.toarray().flatten()
    else:
        expr = np.asarray(sub_X).flatten()
    return coords, expr


def sort_points_by_main_axis(coords):
    """Sort points by their PCA projection onto the first principal axis.

    Parameters
    ----------
    coords : np.ndarray
        Spatial coordinates, shape (N, 2).

    Returns
    -------
    sorted_coords : np.ndarray
    sort_idx : np.ndarray
    """
    pca = PCA(n_components=1)
    projected_vals = pca.fit_transform(coords)
    sort_idx = np.argsort(projected_vals.flatten())
    return coords[sort_idx], sort_idx


def fit_interface_spline(sorted_coords, s=None, k=3):
    """Fit a parametric spline to sorted interface coordinates.

    Parameters
    ----------
    sorted_coords : np.ndarray
        Coordinates sorted along the main axis, shape (N, 2).
    s : float or None
        Smoothing parameter (larger = smoother).
    k : int
        Spline order (3 = cubic).

    Returns
    -------
    tck : tuple
        Spline representation.
    midline_points : np.ndarray
        Dense midline coordinates, shape (100, 2).
    """
    x = sorted_coords[:, 0]
    y = sorted_coords[:, 1]

    tck, _ = interpolate.splprep([x, y], s=s, k=k)

    u_new = np.linspace(0, 1, 100)
    midline_coords = interpolate.splev(u_new, tck)
    return tck, np.array(midline_coords).T


def plot_cross_boundary_gradient(distances, expr, gene_name, label_a, label_b, save_path=None):
    """Plot gene expression as a smoothed profile across a boundary interface.

    Parameters
    ----------
    distances : np.ndarray
        Signed distances from the interface midline (negative = side A).
    expr : np.ndarray
        Expression values for the gene.
    gene_name : str
        Gene name (used in the plot title).
    label_a : str
        Label for side A.
    label_b : str
        Label for side B.
    save_path : str or None
        If set, save the figure to this path.
    """
    df_plot = pd.DataFrame({'Distance': distances, 'Expression': expr})

    plt.rcParams["font.family"] = "Arial"
    fig, ax = plt.subplots(figsize=(4.5, 3.5), dpi=300)

    # light scatter of raw data
    sns.scatterplot(data=df_plot, x='Distance', y='Expression',
                    color='gray', s=6, alpha=0.1, edgecolor=None, ax=ax)

    # LOWESS smoothed cross-boundary profile
    sns.regplot(data=df_plot, x='Distance', y='Expression',
                scatter=False, lowess=True, color='#2878B5',
                line_kws={"linewidth": 2.5, "alpha": 0.9}, ax=ax)

    # interface centre line at x=0
    ax.axvline(0, color='black', linestyle='--', linewidth=0.8, alpha=0.6)

    ax.set_title(f"$\\it{{{gene_name}}}$ Expression Profile", fontsize=11, pad=12)
    ax.set_ylabel("Normalized Expression", fontsize=9)
    ax.set_xlabel(
        f"Distance to Interface ($\\mu m$)\n"
        f" $\\longleftarrow$ {label_a} | {label_b} $\\longrightarrow$",
        fontsize=9,
    )

    sns.despine(trim=False)
    ax.tick_params(labelsize=8)
    ax.grid(False)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
    plt.show()


def plot_interface_skeleton(
    adata,
    tck,
    midline_points,
    side_a,
    side_b,
    label_a,
    label_b,
    save_path=None,
):
    """Debug visualisation of the interface spline skeleton.

    Shows the fitted midline, side-A and side-B spots, and spline
    start/end markers for verifying sort direction.

    Parameters
    ----------
    adata : AnnData
    tck : tuple
        Spline representation from ``fit_interface_spline``.
    midline_points : np.ndarray
    side_a, side_b : np.ndarray
        Boolean masks for each side of the interface.
    label_a, label_b : str
        Domain labels for annotation.
    save_path : str or None
    """
    n_obs = adata.n_obs
    mask_a = np.zeros(n_obs, dtype=bool)
    mask_b = np.zeros(n_obs, dtype=bool)

    idx_a = np.where(side_a)[0] if side_a.dtype == bool else side_a
    idx_b = np.where(side_b)[0] if side_b.dtype == bool else side_b
    mask_a[idx_a] = True
    mask_b[idx_b] = True

    coords_all = adata.obsm["spatial"]

    plt.rcParams["font.family"] = "Arial"
    fig, ax = plt.subplots(figsize=(6, 6), dpi=150)

    # background: all spots
    ax.scatter(coords_all[:, 0], coords_all[:, 1], c='lightgray', s=1, alpha=0.1)

    # side A (blue) and side B (orange)
    ax.scatter(coords_all[mask_a, 0], coords_all[mask_a, 1],
               c='#1f77b4', s=15, alpha=0.6, label=f'{label_a} (Dist < 0)')
    ax.scatter(coords_all[mask_b, 0], coords_all[mask_b, 1],
               c='#ff7f0e', s=15, alpha=0.6, label=f'{label_b} (Dist > 0)')

    # spline midline
    ax.plot(
        midline_points[:, 0],
        midline_points[:, 1],
        color='black',
        linewidth=2.5,
        linestyle='-',
        label='Interface Baseline (0)',
        zorder=10,
    )

    # spline start / end markers
    ax.scatter(
        midline_points[0, 0],
        midline_points[0, 1],
        c='green',
        s=50,
        marker='D',
        label='Spline Start',
        zorder=11,
    )
    ax.scatter(
        midline_points[-1, 0],
        midline_points[-1, 1],
        c='red',
        s=50,
        marker='X',
        label='Spline End',
        zorder=11,
    )

    ax.invert_yaxis()

    ax.legend(loc='upper left', bbox_to_anchor=(1, 1), frameon=False)
    ax.set_aspect('equal')
    ax.set_title(f"Debug: {label_a} | {label_b} Interface Skeleton", fontsize=12)
    ax.set_xlabel("Spatial X")
    ax.set_ylabel("Spatial Y (Inverted)")

    pos_a = coords_all[mask_a].mean(axis=0)
    pos_b = coords_all[mask_b].mean(axis=0)
    ax.text(pos_a[0], pos_a[1], label_a, weight='bold', color='#1f77b4', ha='center')
    ax.text(pos_b[0], pos_b[1], label_b, weight='bold', color='#ff7f0e', ha='center')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
    plt.show()


def get_interface_skeleton(adata, side_a, side_b, seeds_a, seeds_b, s_para=30):
    """Fit a spline skeleton along the interface between two domains.

    Parameters
    ----------
    adata : AnnData
    side_a, side_b : np.ndarray
        Indices or boolean masks for spots on each side of the interface.
    seeds_a, seeds_b : np.ndarray
        Seed indices for each side.
    s_para : float
        Smoothing factor multiplier (larger = smoother spline).

    Returns
    -------
    tck : tuple
        Spline representation.
    midline_points : np.ndarray
        Dense midline coordinates.
    belt_indices_global : np.ndarray
        Global indices of spots in the interface belt.
    """
    def to_idx(s):
        return np.where(s)[0] if (isinstance(s, np.ndarray) and s.dtype == bool) else s

    idx_side_a = to_idx(side_a)
    idx_side_b = to_idx(side_b)
    idx_seeds_a = to_idx(seeds_a)
    idx_seeds_b = to_idx(seeds_b)

    belt_indices_global = np.union1d(idx_side_a, idx_side_b)
    fit_coords = adata.obsm["spatial"][belt_indices_global]

    sorted_coords, _ = sort_points_by_main_axis(fit_coords)
    tck, midline_points = fit_interface_spline(sorted_coords, s=len(fit_coords) * s_para)

    all_interface_indices = np.unique(np.concatenate([
        idx_side_a, idx_side_b, idx_seeds_a, idx_seeds_b
    ]))
    mask_debug = np.isin(np.arange(adata.n_obs), all_interface_indices)
    adata_debug = adata[mask_debug].copy()

    local_side_a = np.isin(all_interface_indices, idx_side_a)
    local_side_b = np.isin(all_interface_indices, idx_side_b)

    plot_interface_skeleton(
        adata_debug, tck, midline_points,
        side_a=local_side_a,
        side_b=local_side_b,
        label_a="Side A", label_b="Side B"
    )

    return tck, midline_points, belt_indices_global


def plot_gene_interface_gradient(
    adata,
    tck,
    side_a,
    side_b,
    seeds_a,
    seeds_b,
    gene_name,
    label_a,
    label_b,
    save_path=None,
):
    """Plot the cross-boundary expression profile of a gene along an interface."""
    all_interface_indices = np.unique(np.concatenate([
        np.where(side_a)[0] if side_a.dtype == bool else side_a,
        np.where(side_b)[0] if side_b.dtype == bool else side_b,
        np.where(seeds_a)[0] if seeds_a.dtype == bool else seeds_a,
        np.where(seeds_b)[0] if seeds_b.dtype == bool else seeds_b
    ]))

    mask_debug = np.isin(np.arange(adata.n_obs), all_interface_indices)
    adata_debug = adata[mask_debug].copy()

    idx_a_global = np.where(side_a)[0] if side_a.dtype == bool else side_a
    local_mask_a = np.isin(all_interface_indices, idx_a_global)

    coords = adata_debug.obsm["spatial"]

    if hasattr(adata_debug[:, gene_name].X, "toarray"):
        expr = adata_debug[:, gene_name].X.toarray().flatten()
    else:
        expr = adata_debug[:, gene_name].X.flatten()

    u_fine = np.linspace(0, 1, 2000)
    line_points = np.array(interpolate.splev(u_fine, tck)).T

    signed_distances = []
    for i, point in enumerate(coords):
        dists = np.linalg.norm(line_points - point, axis=1)
        min_dist = np.min(dists)
        val = -min_dist if local_mask_a[i] else min_dist
        signed_distances.append(val)

    signed_distances = np.array(signed_distances)

    plot_cross_boundary_gradient(
        signed_distances, expr, gene_name, label_a, label_b, save_path=save_path
    )

    return signed_distances, expr


def compute_transition_breadth(
    signed_distances,
    expr,
    low_q: float = 0.1,
    high_q: float = 0.9,
    frac: float = 0.25,
):
    """Quantify spatial transition breadth across a domain interface.

    Fits a LOWESS curve of expression (or soft probability) against signed
    distance from the interface midline and measures the spatial distance over
    which the smoothed profile traverses from ``low_q`` to ``high_q`` of its
    dynamic range.

    Parameters
    ----------
    signed_distances : array-like
        Signed distances from the interface midline.
    expr : array-like
        Corresponding expression or score values.
    low_q, high_q : float
        Lower and upper fractional transition thresholds in ``(0, 1)``.
    frac : float
        LOWESS smoothing window fraction.

    Returns
    -------
    dict
        Contains ``breadth``, ``x_low``, ``x_high``, ``y_min``, ``y_max``,
        ``direction`` (``+1`` rising, ``-1`` falling), and smoothed ``grid_x`` / ``grid_y``.
    """
    from statsmodels.nonparametric.smoothers_lowess import lowess

    x = np.asarray(signed_distances, dtype=np.float64).ravel()
    y = np.asarray(expr, dtype=np.float64).ravel()
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if x.size < 5:
        return {
            "breadth": float("nan"),
            "x_low": float("nan"),
            "x_high": float("nan"),
            "y_min": float("nan"),
            "y_max": float("nan"),
            "direction": 0,
            "grid_x": x,
            "grid_y": y,
        }

    order = np.argsort(x)
    x_s, y_s = x[order], y[order]
    sm = lowess(y_s, x_s, frac=float(frac), return_sorted=True)
    gx, gy = sm[:, 0], sm[:, 1]

    y_min = float(np.min(gy))
    y_max = float(np.max(gy))
    span = y_max - y_min
    if span <= 1e-12:
        return {
            "breadth": 0.0,
            "x_low": float(gx[0]),
            "x_high": float(gx[-1]),
            "y_min": y_min,
            "y_max": y_max,
            "direction": 0,
            "grid_x": gx,
            "grid_y": gy,
        }

    # Determine dominant trend direction between negative and positive sides
    neg_mean = float(np.mean(gy[gx <= 0])) if np.any(gx <= 0) else float(gy[0])
    pos_mean = float(np.mean(gy[gx > 0])) if np.any(gx > 0) else float(gy[-1])
    direction = 1 if pos_mean >= neg_mean else -1

    y_norm = (gy - y_min) / span if direction == 1 else (y_max - gy) / span
    idx_low = np.flatnonzero(y_norm >= low_q)
    idx_high = np.flatnonzero(y_norm >= high_q)
    if idx_low.size == 0 or idx_high.size == 0:
        breadth = float("nan")
        x_low = float("nan")
        x_high = float("nan")
    else:
        x_low = float(gx[idx_low[0]])
        x_high = float(gx[idx_high[0]])
        breadth = float(abs(x_high - x_low))

    return {
        "breadth": breadth,
        "x_low": x_low,
        "x_high": x_high,
        "y_min": y_min,
        "y_max": y_max,
        "direction": direction,
        "grid_x": gx,
        "grid_y": gy,
    }


# ============================================================================
# Spline-free universal interface engine (supports open, curved, and closed
# ring interfaces without 1D PCA spline ordering artifacts)
# ============================================================================


def _extract_expr_vector(adata, gene_name, use_raw: bool = False):
    """Extract a 1D float64 expression vector for ``gene_name`` (sparse-safe)."""
    src = adata.raw if (use_raw and adata.raw is not None) else adata
    if gene_name not in src.var_names:
        raise KeyError(f"Gene {gene_name!r} not found in AnnData.")
    col = src[:, gene_name].X
    if hasattr(col, "toarray"):
        return np.asarray(col.toarray(), dtype=np.float64).ravel()
    return np.asarray(col, dtype=np.float64).ravel()


def _estimate_spot_spacing(coords: np.ndarray) -> float:
    """Estimate median nearest-neighbor spatial distance (scale-invariant unit)."""
    from scipy.spatial import cKDTree

    if coords.shape[0] < 2:
        return 1.0
    tree = cKDTree(coords)
    dists, _ = tree.query(coords, k=2)
    nn1 = dists[:, 1]
    pos = nn1[nn1 > 1e-12]
    return float(np.median(pos)) if pos.size > 0 else 1.0


def compute_interface_signed_distance(
    adata,
    domain_a,
    domain_b,
    domain_key: str = "domain",
    n_neighbors: int = 6,
    max_dist="auto",
    max_dist_factor: float = 10.0,
):
    """Compute geometry-agnostic signed distances across the interface between two domains.

    Uses exact Euclidean distance to cross-domain spatial contact midpoints
    (negative on ``domain_a``, positive on ``domain_b``). Works identically on
    open boundaries, U-shaped/curved compartments, bifurcating interfaces, and
    closed concentric rings where 1D PCA spline sorting fails.

    Parameters
    ----------
    adata : AnnData
        Must contain ``obsm["spatial"]`` and ``obs[domain_key]``.
    domain_a, domain_b : str or int
        Pair of adjacent domain labels.
    domain_key : str, default "domain"
        Column in ``adata.obs`` containing domain labels.
    n_neighbors : int, default 6
        Spatial kNN neighbors used to extract cross-domain contact edges.
    max_dist : float, "auto", or None, default "auto"
        Maximum absolute distance from the interface to retain. ``"auto"`` uses
        ``max_dist_factor * spot_spacing`` so distant disconnected fragments of
        a domain do not distort local cross-interface profiles; ``None`` keeps
        all spots in ``domain_a`` and ``domain_b``.
    max_dist_factor : float, default 10.0
        Multiplier of median spot spacing used when ``max_dist="auto"``.

    Returns
    -------
    dict
        ``indices`` (spot indices in ``adata``), ``signed_distances``,
        ``side`` (``-1`` for A, ``+1`` for B), ``midpoints`` (contact midpoints),
        ``contact_a``, ``contact_b``, ``n_edges``, and ``spot_spacing``.
    """
    from scipy.spatial import cKDTree

    coords = np.asarray(adata.obsm["spatial"], dtype=np.float64)
    labels = adata.obs[domain_key].astype(str).to_numpy()
    da, db = str(domain_a), str(domain_b)

    idx_a = np.flatnonzero(labels == da)
    idx_b = np.flatnonzero(labels == db)
    if idx_a.size == 0 or idx_b.size == 0:
        raise ValueError(f"Domain(s) not found in adata.obs[{domain_key!r}]: {da!r}, {db!r}.")

    spot_spacing = _estimate_spot_spacing(coords)
    k_eff = min(int(n_neighbors), max(1, coords.shape[0] - 1))
    tree_all = cKDTree(coords)
    _, nbrs = tree_all.query(coords[idx_a], k=k_eff + 1)
    nbrs = np.atleast_2d(nbrs)[:, 1:]

    src = np.repeat(idx_a, k_eff)
    dst = nbrs.ravel()
    cross = labels[dst] == db
    contact_a = src[cross]
    contact_b = dst[cross]

    # Also check symmetric B -> A contacts so directed kNN asymmetry never misses edges
    _, nbrs_b = tree_all.query(coords[idx_b], k=k_eff + 1)
    nbrs_b = np.atleast_2d(nbrs_b)[:, 1:]
    src_b = np.repeat(idx_b, k_eff)
    dst_b = nbrs_b.ravel()
    cross_b = labels[dst_b] == da
    if np.any(cross_b):
        contact_a = np.concatenate([contact_a, dst_b[cross_b]])
        contact_b = np.concatenate([contact_b, src_b[cross_b]])
        pairs = np.unique(np.column_stack([contact_a, contact_b]), axis=0)
        contact_a, contact_b = pairs[:, 0], pairs[:, 1]

    if contact_a.size == 0:
        raise ValueError(
            f"Domains {da!r} and {db!r} have no spatial contacts at n_neighbors={n_neighbors}."
        )

    midpoints = 0.5 * (coords[contact_a] + coords[contact_b])
    tree_mid = cKDTree(midpoints)

    sub_idx = np.concatenate([idx_a, idx_b])
    side = np.concatenate([
        -np.ones(idx_a.size, dtype=np.int8),
        np.ones(idx_b.size, dtype=np.int8),
    ])
    dists, _ = tree_mid.query(coords[sub_idx], k=1)
    signed = side.astype(np.float64) * dists

    if isinstance(max_dist, str):
        if max_dist.lower() != "auto":
            raise ValueError(f"max_dist must be a float, 'auto', or None, got {max_dist!r}.")
        max_dist_val = float(max_dist_factor) * spot_spacing
    elif max_dist is not None:
        max_dist_val = float(max_dist)
    else:
        max_dist_val = None

    if max_dist_val is not None:
        keep = np.abs(signed) <= max_dist_val
        if np.any(keep & (side < 0)) and np.any(keep & (side > 0)):
            sub_idx = sub_idx[keep]
            signed = signed[keep]
            side = side[keep]

    return {
        "domain_a": da,
        "domain_b": db,
        "indices": sub_idx,
        "signed_distances": signed,
        "side": side,
        "midpoints": midpoints,
        "contact_a": contact_a,
        "contact_b": contact_b,
        "n_edges": int(contact_a.size),
        "spot_spacing": float(spot_spacing),
    }


def summarize_interfaces(
    adata,
    domain_key: str = "domain",
    n_neighbors: int = 6,
    min_edges: int = 10,
    max_dist_factor: float = 10.0,
    low_q: float = 0.15,
    high_q: float = 0.85,
    frac: float = 0.3,
):
    """Catalog and classify all spatially adjacent domain interfaces tissue-wide.

    Computes for every adjacent pair ``(domain_a, domain_b)``:
    - contact edge count ``n_edges`` and mean ``boundary_strength`` (from ``p_edge``)
    - interface transition entropy ``interface_ts`` and adjacent ``mean_dti``
    - ``p_edge_contrast`` (contact ``p_edge`` minus interior baseline)
    - scale-invariant soft-probability transition breadth ``prob_breadth_norm``
      (in units of median spot spacing, computed via spline-free signed distance)
    - standardized ``sharpness_score`` and classification into
      ``"sharp_boundary"``, ``"intermediate"``, or ``"transition_zone"``.

    Stores the resulting DataFrame in ``adata.uns[f"{domain_key}_interfaces"]``.
    """
    from scipy.spatial import cKDTree

    coords = np.asarray(adata.obsm["spatial"], dtype=np.float64)
    labels = adata.obs[domain_key].astype(str).to_numpy()
    n_obs = coords.shape[0]
    spot_spacing = _estimate_spot_spacing(coords)

    p_edge = (
        np.asarray(adata.obs["p_edge"], dtype=np.float64)
        if "p_edge" in adata.obs
        else np.full(n_obs, 0.5, dtype=np.float64)
    )
    ts_key = f"{domain_key}_TS"
    ts_vals = (
        np.asarray(adata.obs[ts_key], dtype=np.float64)
        if ts_key in adata.obs
        else np.full(n_obs, np.nan, dtype=np.float64)
    )
    dti_key = f"{domain_key}_DTI"
    dti_vals = (
        np.asarray(adata.obs[dti_key], dtype=np.float64)
        if dti_key in adata.obs
        else np.full(n_obs, np.nan, dtype=np.float64)
    )

    soft_prob = adata.obsm.get(f"{domain_key}_soft_prob", None)
    soft_doms = adata.uns.get(f"{domain_key}_soft_domains", None)
    dom_to_col = (
        {str(d): i for i, d in enumerate(soft_doms)}
        if (soft_prob is not None and soft_doms is not None)
        else {}
    )

    k_eff = min(int(n_neighbors), max(1, n_obs - 1))
    tree = cKDTree(coords)
    _, nbrs = tree.query(coords, k=k_eff + 1)
    nbrs = np.atleast_2d(nbrs)[:, 1:]

    src = np.repeat(np.arange(n_obs, dtype=np.int64), k_eff)
    dst = nbrs.ravel()
    cross = labels[src] != labels[dst]
    src_c, dst_c = src[cross], dst[cross]

    # Canonicalize undirected edges per unordered domain pair
    pair_edges = {}
    if src_c.size > 0:
        la = labels[src_c]
        lb = labels[dst_c]
        swap = la > lb
        da_arr = np.where(swap, lb, la)
        db_arr = np.where(swap, la, lb)
        u_arr = np.where(swap, dst_c, src_c)
        v_arr = np.where(swap, src_c, dst_c)
        for da_v, db_v, u_v, v_v in zip(da_arr.tolist(), db_arr.tolist(), u_arr.tolist(), v_arr.tolist()):
            pair_edges.setdefault((da_v, db_v), set()).add((u_v, v_v))

    max_dist = float(max_dist_factor) * spot_spacing if max_dist_factor is not None else None
    rows = []
    for (da, db), edge_set in sorted(pair_edges.items()):
        if len(edge_set) < int(min_edges):
            continue
        edges = np.array(sorted(edge_set), dtype=np.int64)
        ca, cb = edges[:, 0], edges[:, 1]
        b_strength = float(np.mean(0.5 * (p_edge[ca] + p_edge[cb])))

        idx_a = np.flatnonzero(labels == da)
        idx_b = np.flatnonzero(labels == db)
        contact_nodes = np.unique(np.concatenate([ca, cb]))
        interior_nodes = np.setdiff1d(np.concatenate([idx_a, idx_b]), contact_nodes)
        p_peak = float(np.mean(p_edge[contact_nodes]))
        p_int = float(np.mean(p_edge[interior_nodes])) if interior_nodes.size > 0 else p_peak
        p_contrast = p_peak - p_int

        iface_ts = float(np.nanmean(ts_vals[contact_nodes])) if np.any(np.isfinite(ts_vals[contact_nodes])) else float("nan")
        dti_a = float(np.nanmean(dti_vals[idx_a])) if np.any(np.isfinite(dti_vals[idx_a])) else float("nan")
        dti_b = float(np.nanmean(dti_vals[idx_b])) if np.any(np.isfinite(dti_vals[idx_b])) else float("nan")
        mean_dti = float(np.nanmean([dti_a, dti_b]))

        # Compute signed-distance transition breadth of soft-probability margin P_B / (P_A + P_B)
        prob_breadth = float("nan")
        prob_breadth_norm = float("nan")
        if da in dom_to_col and db in dom_to_col:
            mids = 0.5 * (coords[ca] + coords[cb])
            t_mid = cKDTree(mids)
            sub_idx = np.concatenate([idx_a, idx_b])
            side = np.concatenate([-np.ones(idx_a.size), np.ones(idx_b.size)])
            d_sub, _ = t_mid.query(coords[sub_idx], k=1)
            s_dist = side * d_sub
            if max_dist is not None:
                keep = np.abs(s_dist) <= max_dist
                sub_idx, s_dist = sub_idx[keep], s_dist[keep]
            if sub_idx.size >= 15:
                # Subsample deterministically if huge so LOWESS stays sub-second
                if sub_idx.size > 1500:
                    rng = np.random.default_rng(0)
                    sel = rng.choice(sub_idx.size, size=1500, replace=False)
                    sub_idx, s_dist = sub_idx[sel], s_dist[sel]
                pa = soft_prob[sub_idx, dom_to_col[da]]
                pb = soft_prob[sub_idx, dom_to_col[db]]
                margin = pb / np.maximum(pa + pb, 1e-12)
                br = compute_transition_breadth(s_dist, margin, low_q=low_q, high_q=high_q, frac=frac)
                prob_breadth = float(br["breadth"])
                if np.isfinite(prob_breadth):
                    prob_breadth_norm = prob_breadth / max(spot_spacing, 1e-12)

        rows.append({
            "domain_a": da,
            "domain_b": db,
            "n_edges": int(len(edge_set)),
            "boundary_strength": b_strength,
            "p_edge_contrast": p_contrast,
            "interface_ts": iface_ts,
            "mean_dti": mean_dti,
            "prob_breadth": prob_breadth,
            "prob_breadth_norm": prob_breadth_norm,
        })

    df = pd.DataFrame(rows)
    if len(df) == 0:
        df = pd.DataFrame(
            columns=[
                "domain_a", "domain_b", "n_edges", "boundary_strength",
                "p_edge_contrast", "interface_ts", "mean_dti",
                "prob_breadth", "prob_breadth_norm", "sharpness_score", "interface_type",
            ]
        )
        adata.uns[f"{domain_key}_interfaces"] = df
        return df

    def _z(arr):
        a = np.asarray(arr, dtype=np.float64)
        fin = np.isfinite(a)
        if fin.sum() < 2 or np.nanstd(a[fin]) < 1e-12:
            return np.zeros_like(a)
        z = np.zeros_like(a)
        z[fin] = (a[fin] - np.nanmean(a[fin])) / np.nanstd(a[fin])
        return z

    # Sharp boundary = strong boundary_strength + high p_edge_contrast - wide breadth - high interface TS
    sharpness = (
        _z(df["boundary_strength"])
        + 0.5 * _z(df["p_edge_contrast"])
        - 0.75 * _z(df["prob_breadth_norm"])
        - 0.5 * _z(df["interface_ts"])
    )
    df["sharpness_score"] = sharpness
    q_hi = float(np.quantile(sharpness, 0.67)) if len(df) >= 3 else 0.25
    q_lo = float(np.quantile(sharpness, 0.33)) if len(df) >= 3 else -0.25
    df["interface_type"] = np.where(
        sharpness >= q_hi,
        "sharp_boundary",
        np.where(sharpness <= q_lo, "transition_zone", "intermediate"),
    )
    df = df.sort_values("sharpness_score", ascending=False).reset_index(drop=True)
    adata.uns[f"{domain_key}_interfaces"] = df
    return df


def find_interface_gradient_genes(
    adata,
    domain_a,
    domain_b,
    domain_key: str = "domain",
    genes=None,
    max_dist="auto",
    n_neighbors: int = 6,
    min_expr_frac: float = 0.05,
    top_n: int = 30,
    compute_breadth: bool = True,
    use_raw: bool = False,
):
    """Identify genes varying monotonically across a domain interface.

    Computes vectorized Spearman rank correlation between gene expression and
    spline-free signed interface distance, with Benjamini–Hochberg FDR control
    and LOWESS transition breadth for top candidate genes.
    """
    from scipy import sparse, stats

    geom = compute_interface_signed_distance(
        adata, domain_a, domain_b, domain_key=domain_key,
        n_neighbors=n_neighbors, max_dist=max_dist,
    )
    sub_idx = geom["indices"]
    s_dist = geom["signed_distances"]
    side = geom["side"]
    spacing = geom["spot_spacing"]

    src = adata.raw if (use_raw and adata.raw is not None) else adata
    if genes is None:
        gene_names = np.asarray(src.var_names, dtype=str)
        X_sub = src.X[sub_idx]
    else:
        gene_names = np.array([g for g in genes if g in src.var_names], dtype=str)
        X_sub = src[sub_idx, gene_names].X

    if sparse.issparse(X_sub):
        X_sub = X_sub.tocsc()
        nnz_frac = np.asarray((X_sub > 0).mean(axis=0)).ravel()
        keep_g = nnz_frac >= float(min_expr_frac)
        gene_names = gene_names[keep_g]
        X_dense = X_sub[:, keep_g].toarray().astype(np.float64, copy=False)
    else:
        X_dense = np.asarray(X_sub, dtype=np.float64)
        keep_g = (X_dense > 0).mean(axis=0) >= float(min_expr_frac)
        gene_names = gene_names[keep_g]
        X_dense = X_dense[:, keep_g]

    if gene_names.size == 0 or sub_idx.size < 6:
        return pd.DataFrame(
            columns=["gene", "spearman_r", "pval", "fdr", "mean_a", "mean_b", "log2fc", "direction", "breadth", "breadth_norm"]
        )

    # Vectorized exact Spearman rank correlation across all genes
    r_s = stats.rankdata(s_dist)
    r_s = r_s - r_s.mean()
    norm_s = float(np.linalg.norm(r_s))

    n_pts, n_g = X_dense.shape
    r_X = np.apply_along_axis(stats.rankdata, 0, X_dense)
    r_X -= r_X.mean(axis=0, keepdims=True)
    norms_X = np.linalg.norm(r_X, axis=0)
    valid = norms_X > 1e-12
    rho = np.zeros(n_g, dtype=np.float64)
    if norm_s > 1e-12:
        rho[valid] = (r_s @ r_X[:, valid]) / (norm_s * norms_X[valid])
    rho = np.clip(rho, -1.0, 1.0)

    # Two-sided t-approximation for Spearman p-values (exact for n >= 20)
    df_t = max(1, n_pts - 2)
    t_stat = rho * np.sqrt(df_t / np.maximum(1.0 - rho * rho, 1e-15))
    pvals = 2.0 * stats.t.sf(np.abs(t_stat), df=df_t)
    pvals[~valid] = 1.0

    # Benjamini-Hochberg FDR
    order = np.argsort(pvals)
    ranks = np.arange(1, n_g + 1, dtype=np.float64)
    fdr_sorted = np.minimum.accumulate((pvals[order] * n_g / ranks)[::-1])[::-1]
    fdr = np.empty_like(pvals)
    fdr[order] = np.clip(fdr_sorted, 0.0, 1.0)

    mask_a = side < 0
    mask_b = side > 0
    mean_a = X_dense[mask_a].mean(axis=0)
    mean_b = X_dense[mask_b].mean(axis=0)
    log2fc = np.log2((mean_b + 1e-6) / (mean_a + 1e-6))

    df_out = pd.DataFrame({
        "gene": gene_names,
        "spearman_r": rho,
        "abs_r": np.abs(rho),
        "pval": pvals,
        "fdr": fdr,
        "mean_a": mean_a,
        "mean_b": mean_b,
        "log2fc": log2fc,
        "direction": np.where(rho >= 0, f"{domain_a}->{domain_b}", f"{domain_b}->{domain_a}"),
    }).sort_values("abs_r", ascending=False).head(int(top_n)).drop(columns=["abs_r"]).reset_index(drop=True)

    breadths = np.full(len(df_out), np.nan, dtype=np.float64)
    if compute_breadth and len(df_out) > 0:
        g_to_col = {g: i for i, g in enumerate(gene_names)}
        # Subsample points for LOWESS if very large
        if n_pts > 1500:
            rng = np.random.default_rng(0)
            sel = rng.choice(n_pts, size=1500, replace=False)
        else:
            sel = np.arange(n_pts)
        s_sel = s_dist[sel]
        for row_i, g in enumerate(df_out["gene"]):
            br = compute_transition_breadth(s_sel, X_dense[sel, g_to_col[g]], low_q=0.1, high_q=0.9, frac=0.25)
            breadths[row_i] = br["breadth"]

    df_out["breadth"] = breadths
    df_out["breadth_norm"] = breadths / max(spacing, 1e-12)
    return df_out


def plot_interface_map(
    adata,
    domain_key: str = "domain",
    interfaces_df: pd.DataFrame = None,
    n_neighbors: int = 6,
    spot_size: float = None,
    figsize=(6.5, 5.5),
    ax=None,
    save_path=None,
    show: bool = True,
):
    """Spatial map distinguishing sharp boundaries vs gradual transition zones tissue-wide."""
    from scipy.spatial import cKDTree

    if interfaces_df is None:
        key = f"{domain_key}_interfaces"
        interfaces_df = adata.uns[key] if key in adata.uns else summarize_interfaces(
            adata, domain_key=domain_key, n_neighbors=n_neighbors
        )

    coords = np.asarray(adata.obsm["spatial"], dtype=np.float64)
    labels = adata.obs[domain_key].astype(str).to_numpy()
    n_obs = coords.shape[0]
    if spot_size is None:
        spot_size = max(1.5, min(28.0, 22000.0 / max(n_obs, 1)))

    created = ax is None
    if created:
        fig, ax = plt.subplots(figsize=figsize, dpi=200)
    else:
        fig = ax.get_figure()

    # Background tissue colored lightly by p_edge (or light gray)
    if "p_edge" in adata.obs:
        ax.scatter(
            coords[:, 0], coords[:, 1],
            c=adata.obs["p_edge"].to_numpy(), cmap="Greys",
            s=spot_size, alpha=0.35, edgecolors="none", vmin=0, vmax=1,
        )
    else:
        ax.scatter(coords[:, 0], coords[:, 1], c="#dddddd", s=spot_size, alpha=0.4, edgecolors="none")

    # Overlay contact midpoints colored by interface_type
    type_style = {
        "sharp_boundary": ("#d62728", "Sharp boundary", spot_size * 1.4, 3),
        "intermediate": ("#ff9f1c", "Intermediate interface", spot_size * 1.1, 2),
        "transition_zone": ("#0096c7", "Transition zone", spot_size * 1.4, 3),
    }

    k_eff = min(int(n_neighbors), max(1, n_obs - 1))
    tree = cKDTree(coords)
    _, nbrs = tree.query(coords, k=k_eff + 1)
    nbrs = np.atleast_2d(nbrs)[:, 1:]
    src = np.repeat(np.arange(n_obs, dtype=np.int64), k_eff)
    dst = nbrs.ravel()
    cross = labels[src] != labels[dst]
    src_c, dst_c = src[cross], dst[cross]

    type_map = {}
    for _, r in interfaces_df.iterrows():
        pair = tuple(sorted([str(r["domain_a"]), str(r["domain_b"])]))
        type_map[pair] = str(r["interface_type"])

    mids_by_type = {k: [] for k in type_style}
    if src_c.size > 0:
        for u, v in zip(src_c.tolist(), dst_c.tolist()):
            pair = (labels[u], labels[v]) if labels[u] < labels[v] else (labels[v], labels[u])
            t = type_map.get(pair)
            if t in mids_by_type:
                mids_by_type[t].append(0.5 * (coords[u] + coords[v]))

    for t, (color, lbl, sz, zord) in type_style.items():
        pts = mids_by_type[t]
        if pts:
            arr = np.asarray(pts)
            ax.scatter(arr[:, 0], arr[:, 1], c=color, s=sz, alpha=0.85, edgecolors="none", label=lbl, zorder=zord)

    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.set_title(f"Tissue-Wide Interface Classification ({domain_key})", fontsize=11)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp_name in ("top", "right", "bottom", "left"):
        ax.spines[sp_name].set_visible(False)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0), markerscale=2.0, fontsize=9)

    if created:
        plt.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=200)
    if show and created:
        plt.show()
    return fig, ax


def plot_signed_interface_gradient(
    adata,
    domain_a,
    domain_b,
    gene_name: str,
    domain_key: str = "domain",
    max_dist="auto",
    n_neighbors: int = 6,
    spot_size: float = None,
    use_raw: bool = False,
    figsize=(10.5, 4.2),
    save_path=None,
    show: bool = True,
):
    """Two-panel spline-free interface verification plot: signed distance field + gene gradient."""
    from scipy import stats

    geom = compute_interface_signed_distance(
        adata, domain_a, domain_b, domain_key=domain_key,
        n_neighbors=n_neighbors, max_dist=max_dist,
    )
    coords_all = np.asarray(adata.obsm["spatial"], dtype=np.float64)
    sub_idx = geom["indices"]
    s_dist = geom["signed_distances"]
    mids = geom["midpoints"]
    expr_all = _extract_expr_vector(adata, gene_name, use_raw=use_raw)
    expr = expr_all[sub_idx]

    if spot_size is None:
        spot_size = max(2.0, min(30.0, 22000.0 / max(coords_all.shape[0], 1)))

    rho, pval = stats.spearmanr(s_dist, expr)
    if sub_idx.size > 1500:
        rng = np.random.default_rng(0)
        sel = rng.choice(sub_idx.size, size=1500, replace=False)
        br = compute_transition_breadth(s_dist[sel], expr[sel], low_q=0.1, high_q=0.9, frac=0.25)
    else:
        br = compute_transition_breadth(s_dist, expr, low_q=0.1, high_q=0.9, frac=0.25)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize, dpi=200)

    # Panel 1: Spatial signed distance field
    ax1.scatter(coords_all[:, 0], coords_all[:, 1], c="#e6e6e6", s=spot_size * 0.6, alpha=0.35, edgecolors="none")
    vmax = float(np.quantile(np.abs(s_dist), 0.98)) if s_dist.size > 0 else 1.0
    vmax = max(vmax, 1e-6)
    sc_plot = ax1.scatter(
        coords_all[sub_idx, 0], coords_all[sub_idx, 1],
        c=s_dist, cmap="RdBu_r", vmin=-vmax, vmax=vmax,
        s=spot_size * 1.1, alpha=0.9, edgecolors="none",
    )
    ax1.scatter(mids[:, 0], mids[:, 1], c="black", s=max(1.5, spot_size * 0.5), alpha=0.85, label="Interface contacts")
    ax1.invert_yaxis()
    ax1.set_aspect("equal")
    ax1.set_xticks([])
    ax1.set_yticks([])
    for sp_name in ("top", "right", "bottom", "left"):
        ax1.spines[sp_name].set_visible(False)
    ax1.set_title(f"Signed Distance Field: {domain_a} (-) | {domain_b} (+)", fontsize=10)
    cbar = fig.colorbar(sc_plot, ax=ax1, fraction=0.046, pad=0.03)
    cbar.set_label("Signed distance", fontsize=8)

    # Panel 2: Cross-interface LOWESS gradient
    ax2.scatter(s_dist, expr, c="gray", s=6, alpha=0.15, edgecolors="none")
    if br["grid_x"].size > 1:
        ax2.plot(br["grid_x"], br["grid_y"], color="#1f77b4", lw=2.5)
    ax2.axvline(0.0, color="black", ls="--", lw=1.0, alpha=0.7)
    if np.isfinite(br["x_low"]) and np.isfinite(br["x_high"]):
        ax2.axvspan(min(br["x_low"], br["x_high"]), max(br["x_low"], br["x_high"]), color="#1f77b4", alpha=0.10)
    ax2.set_title(
        f"$\\it{{{gene_name}}}$  (Spearman r={rho:.2f}, breadth={br['breadth']:.1f})",
        fontsize=10,
    )
    ax2.set_xlabel(f"Signed Distance  ({domain_a}  <-- 0 -->  {domain_b})", fontsize=9)
    ax2.set_ylabel("Expression", fontsize=9)
    sns.despine(ax=ax2)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=200)
    if show:
        plt.show()
    return fig, (ax1, ax2), {"geom": geom, "breadth": br, "spearman_r": float(rho), "pval": float(pval)}
