import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import KDTree

from data_generator import generate_sloped_plot
from day1_ground_hag import compute_hag_and_slope
from day2_wood_and_dbh import classify_wood_vs_leaf, detect_trunks_and_dbh


def segment_individual_trees(
    veg_pts: np.ndarray,
    trunks: list[dict],
    radius: float = 0.65,
    xy_penalty: float = 2.5,
) -> tuple[np.ndarray, np.ndarray]:
    
    # Neighbors: Build 3D neighborhood to graph edges without self loops
    tree = KDTree(veg_pts)
    coo = tree.sparse_distance_matrix(
        tree, max_distance=radius, output_type="coo_matrix"
    )
    mask = coo.row != coo.col
    rows = coo.row[mask]
    cols = coo.col[mask]
    
    # Measure: Compute horizontal (d_xy) and vertical (d_z) edge distances
    diffs = veg_pts[cols] - veg_pts[rows]
    d_xy = np.hypot(diffs[:, 0], diffs[:, 1])
    d_z = np.abs(diffs[:, 2])

    # Weights: compute anisotropic weight and build CSR graph
    weights = np.hypot(xy_penalty * d_xy, d_z) + 1e-8
    n_pts = len(veg_pts)
    graph = csr_matrix((weights, (rows, cols)), shape=(n_pts, n_pts))

    # Propogate: map trunk seed points -> global indices and run multi-source djikstra
    seed_to_tree_id: dict[int, int] = {}
    all_seeds_list: list[np.ndarray] = []

    for trunk in trunks:
        dists, seed_indices = tree.query(trunk["points"], k=1, distance_upper_bound=1e-6)
        valid_seeds = seed_indices[np.isfinite(dists)]
        for idx in valid_seeds:
            seed_to_tree_id[int(idx)] = trunk["id"]
        all_seeds_list.append(valid_seeds)

    all_seeds = np.unique(np.concatenate(all_seeds_list))
    if len(all_seeds) == 0:
        return np.full(n_pts, -1, dtype=np.int32), np.full(n_pts, np.inf, dtype=np.float64)
    
    # min-only=True returns 1D arrays (dist_matrix, predecessors, sources) of length n_pts
    dist_matrix, _, sources = dijkstra(
        csgraph=graph,
        directed=False,
        indices=all_seeds,
        return_predecessors=True,
        min_only=True,
    )

    # Map winning seed indices back to trunk["id"] (-1 for unreachable points where sources == -9999)
    tree_labels = np.full(n_pts, -1, dtype=np.int32)
    reachable = sources >= 0
    for seed_idx, t_id in seed_to_tree_id.items():
        tree_labels[reachable & (sources == seed_idx)] = t_id

    return tree_labels, dist_matrix

def visualise_segmented_trees(
    veg_pts: np.ndarray, tree_labels: np.ndarray, path_costs: np.ndarray
) -> None:
    fig = plt.figure(figsize=(16, 7))
    ax1 = fig.add_subplot(121, projection="3d")
    ax2 = fig.add_subplot(122, projection="3d")

    # Compute exact max heights on full cloud before any display subsampling
    unique_ids = sorted(tid for tid in np.unique(tree_labels) if tid >= 0)
    tree_heights = {
        tid: float(veg_pts[tree_labels == tid, 2].max()) for tid in unique_ids
    }

    # Subsample for responsive 3D rotation on dense clouds
    max_pts = 35_000
    if len(veg_pts) > max_pts:
        rng = np.random.default_rng(42)
        sub_idx = rng.choice(len(veg_pts), size=max_pts, replace=False)
        plot_pts = veg_pts[sub_idx]
        plot_labels = tree_labels[sub_idx]
        plot_costs = path_costs[sub_idx]
    else:
        plot_pts = veg_pts
        plot_labels = tree_labels
        plot_costs = path_costs

    # --- LEFT PANEL: Distinct Tree IDs + Max HAG Height in Legend ---
    unassigned = plot_pts[plot_labels < 0]
    if len(unassigned) > 0:
        ax1.scatter(
            unassigned[:, 0],
            unassigned[:, 1],
            unassigned[:, 2],
            c="#B0B0B0",
            s=1.0,
            alpha=0.15,
            label=f"Unreachable ({np.sum(tree_labels < 0)} pts)",
        )

    cmap = plt.get_cmap("tab10")
    for i, tid in enumerate(unique_ids):
        t_pts = plot_pts[plot_labels == tid]
        if len(t_pts) == 0:
            continue
        ax1.scatter(
            t_pts[:, 0],
            t_pts[:, 1],
            t_pts[:, 2],
            color=cmap(i % 10),
            s=2.5,
            alpha=0.75,
            label=f"Tree {tid} (H = {tree_heights[tid]:.2f} m)",
        )

    ax1.set_title(f"Individual Tree Segmentation (n = {len(unique_ids)})")
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Y (m)")
    ax1.set_zlabel("HAG (m)")
    ax1.legend(loc="upper right", markerscale=4)

    # --- RIGHT PANEL: Anisotropic Dijkstra Path Costs ---
    finite_mask = np.isfinite(plot_costs)
    inf_pts = plot_pts[~finite_mask]
    reach_pts = plot_pts[finite_mask]
    reach_costs = plot_costs[finite_mask]

    if len(inf_pts) > 0:
        ax2.scatter(
            inf_pts[:, 0],
            inf_pts[:, 1],
            inf_pts[:, 2],
            c="#B0B0B0",
            s=1.0,
            alpha=0.15,
        )

    if len(reach_pts) > 0:
        sc = ax2.scatter(
            reach_pts[:, 0],
            reach_pts[:, 1],
            reach_pts[:, 2],
            c=reach_costs,
            cmap="plasma",
            s=2.5,
            alpha=0.8,
        )
        cbar = fig.colorbar(sc, ax=ax2, shrink=0.65, pad=0.08)
        cbar.set_label("Anisotropic Path Cost")

    ax2.set_title("Dijkstra Shortest-Path Cost from Trunk Bases")
    ax2.set_xlabel("X (m)")
    ax2.set_ylabel("Y (m)")
    ax2.set_zlabel("HAG (m)")

    # Match camera perspective and true 3D proportions across both panels
    for ax in (ax1, ax2):
        ax.view_init(elev=22, azim=-60)
        ax.set_box_aspect(np.ptp(veg_pts, axis=0))

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    raw_cloud = generate_sloped_plot()
    hag, is_ground, _ = compute_hag_and_slope(raw_cloud)

    norm_pts = np.column_stack([raw_cloud[:, :2], hag])
    veg_pts = norm_pts[~is_ground]

    is_wood = classify_wood_vs_leaf(veg_pts)
    trunks = detect_trunks_and_dbh(veg_pts, is_wood)

    tree_labels, path_costs = segment_individual_trees(veg_pts, trunks)
    for t_id in np.unique(tree_labels):
        if t_id == -1:
            continue
        t_pts = veg_pts[tree_labels == t_id]
        print(f"Tree {t_id}: {len(t_pts)} pts | Max Height (HAG) = {t_pts[:, 2].max():.2f} m")
    visualise_segmented_trees(veg_pts, tree_labels, path_costs)
