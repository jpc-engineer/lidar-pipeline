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
    seed_to_tree_id = dict[int, int] = {}
    all_seeds_list = list[np.ndarray] = []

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
    """
    TODO 5 (VISUAL QC): Create a 2-panel 3D matplotlib figure:
                        Left: Segmented individual trees colored distinctly by `tree_labels`
                              (plus print each tree's max HAG height in the legend!).
                        Right: Same cloud colored by `path_costs` (showing smooth upward growth
                               from 0 at the trunk bases to highest cost at outer branch tips).
    """
    # Your implementation here
    pass


if __name__ == "__main__":
    raw_cloud = generate_sloped_plot()
    hag, is_ground, _ = compute_hag_and_slope(raw_cloud)

    norm_pts = np.column_stack([raw_cloud[:, :2], hag])
    veg_pts = norm_pts[~is_ground]

    is_wood = classify_wood_vs_leaf(veg_pts)
    trunks = detect_trunks_and_dbh(veg_pts, is_wood)

    # tree_labels, path_costs = segment_individual_trees(veg_pts, trunks)
    # for t_id in np.unique(tree_labels):
    #     if t_id == -1:
    #         continue
    #     t_pts = veg_pts[tree_labels == t_id]
    #     print(f"Tree {t_id}: {len(t_pts)} pts | Max Height (HAG) = {t_pts[:, 2].max():.2f} m")
    # visualise_segmented_trees(veg_pts, tree_labels, path_costs)
