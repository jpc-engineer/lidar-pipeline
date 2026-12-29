import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import KDTree

from data_generator import generate_sloped_plot
from day1_ground_hag import compute_hag_and_slope

def classify_wood_vs_leaf(
        veg_pts: np.ndarray, radius: float = 0.45, linearity_thresh: float = 0.55
) -> np.ndarray:
    # 1. QUERY: Build tree and find spherical neighborhoods
    tree = KDTree(veg_pts)
    # Query spherical neighborhoods (Euclidean distance, p=2.0) across all CPU cores
    neighborhoods = tree.query_ball_point(veg_pts, r=radius, workers=-1)

    # 2. MEASURE: Compute 3x3 covariance and eigenvalues for neighborhoods >= 5 pts
    # Pre allocate output arrays (NaN for neighborhoods with < 5 points)
    n_pts = len(veg_pts)
    eigenvalues = np.full((n_pts, 3), np.nan, dtype=np.float64)

    for i, idx in enumerate(neighborhoods):
        if len(idx) >= 5:
            cov = np.cov(veg_pts[idx], rowvar=False)
            # Eigh is optimised for symmetric matrices and returns eigenvalues in ascending order
            eigenvalues[i] = np.linalg.eigh(cov)[0][::-1]

    # 3. FILTER: Compute linearity safely (guarding against l1 == 0 and NaNs)
    # Compute linearity = (l1 - l2) / l1 (guard against l1 == 0) and return a boolean mask 'is_wood' where linearity > linearity_thresh
    l1 = eigenvalues[:, 0]
    l2 = eigenvalues[:, 1]

    linearity = np.zeros(n_pts, dtype=np.float64)
    valid = np.isfinite(l1) & (l1 > 0)
    linearity[valid] = (l1[valid] - l2[valid]) / l1[valid]

    is_wood = linearity > linearity_thresh

    return is_wood

def detect_trunks_and_dbh(
        veg_pts: np.ndarray,
        is_wood: np.ndarray,
        z_min: float = 1.0,
        z_max: float = 1.6,
        cluster_radius: float = 0.45,
) -> list[dict]:
    
    # SLICE AND GROUP
    # Assumes veg_pts[:, 2] already stores Height above ground (HAG)
    # If veg_pts[:, 2] is raw Z, replace ve_pts[:, 2] with 'hag' array
    slice_mask = is_wood & (veg_pts[:, 2] >= z_min) & (veg_pts[:, 2] <= z_max)
    slice_pts = veg_pts[slice_mask]

    if len(slice_pts) == 0:
        return []

    tree_2d = KDTree(slice_pts[:, :2])
    adj_coo = tree_2d.sparse_distance_matrix(
        tree_2d, max_distance=cluster_radius, output_type="coo_matrix"
    ) 
    n_clusters, labels = connected_components(
        csgraph=adj_coo, directed=False, return_labels=True
    )

    # MEASURE
    # DBH
    trunks = []
    for cluster_id in range(n_clusters):
        cluster_pts = slice_pts[labels == cluster_id]
        if len(cluster_pts) < 4:
            continue

        center_xy = cluster_pts[:, :2].mean(axis=0)
        radial_dists = np.linalg.norm(cluster_pts[:, :2] - center_xy, axis=1)
        dbh_cm = float(2.0 * radial_dists.mean() * 100.0)

        trunks.append(
            {
                "id": len(trunks),
                "center_xy": center_xy,
                "dbh_cm": dbh_cm,
                "points": cluster_pts,
            }
        )
    
    return trunks

def visualise_wood_and_dbh(
    veg_pts: np.ndarray, is_wood: np.ndarray, trunks: list[dict]
) -> None:
    """
    TODO 6 (VISUAL QC): Create a 2-panel 3D matplotlib figure:
                        Left: Above-ground cloud showing Wood (brown) vs. Leaves (green).
                        Right: Faint vegetation cloud with detected 1.3m trunk rings
                               highlighted in distinct colors and labeled with DBH (cm).
    """
    fig = plt.figure(figsize=(16, 7))
    ax1 = fig.add_subplot(121, projection="3d")
    ax2 = fig.add_subplot(122, projection="3d")

    # Optional subsampling helper to keep interactive 3D rendering responsive
    max_bg_pts = 30_000
    if len(veg_pts) > max_bg_pts:
        rng = np.random.default_rng(42)
        sub_idx = rng.choice(len(veg_pts), size=max_bg_pts, replace=False)
        plot_pts = veg_pts[sub_idx]
        plot_wood = is_wood[sub_idx]
    else:
        plot_pts = veg_pts
        plot_wood = is_wood

    # --- LEFT PANEL: Wood (brown) vs. Leaves (green) ---
    leaf_pts = plot_pts[~plot_wood]
    wood_pts = plot_pts[plot_wood]

    if len(leaf_pts) > 0:
        ax1.scatter(
            leaf_pts[:, 0],
            leaf_pts[:, 1],
            leaf_pts[:, 2],
            c="#2E8B57",
            s=1.5,
            alpha=0.35,
            label="Leaves",
        )
    if len(wood_pts) > 0:
        ax1.scatter(
            wood_pts[:, 0],
            wood_pts[:, 1],
            wood_pts[:, 2],
            c="#8B4513",
            s=3.0,
            alpha=0.85,
            label="Wood",
        )

    ax1.set_title("Wood vs. Leaf Classification")
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Y (m)")
    ax1.set_zlabel("HAG (m)")
    ax1.legend(loc="upper right", markerscale=4)

    # --- RIGHT PANEL: Faint vegetation + highlighted 1.3m trunk rings & DBH labels ---
    ax2.scatter(
        plot_pts[:, 0],
        plot_pts[:, 1],
        plot_pts[:, 2],
        c="#A9A9A9",
        s=1.0,
        alpha=0.12,
        label="Vegetation",
    )

    cmap = plt.get_cmap("tab10")
    theta = np.linspace(0, 2 * np.pi, 64)

    for i, trunk in enumerate(trunks):
        color = cmap(i % 10)
        t_pts = trunk["points"]
        cx, cy = trunk["center_xy"]
        radius_m = (trunk["dbh_cm"] / 100.0) / 2.0
        z_ring = float(t_pts[:, 2].mean()) if len(t_pts) > 0 else 1.3

        # Plot clustered slice points
        ax2.scatter(
            t_pts[:, 0],
            t_pts[:, 1],
            t_pts[:, 2],
            color=color,
            s=14,
            alpha=0.95,
        )

        # Draw fitted DBH circle at breast height
        ring_x = cx + radius_m * np.cos(theta)
        ring_y = cy + radius_m * np.sin(theta)
        ring_z = np.full_like(theta, z_ring)
        ax2.plot(ring_x, ring_y, ring_z, color=color, linewidth=2.2)

        # Annotate with tree ID and DBH
        ax2.text(
            cx,
            cy,
            z_ring + 0.35,
            f"ID {trunk['id']}: {trunk['dbh_cm']:.1f} cm",
            color="black",
            fontsize=9,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor=color, alpha=0.85),
        )

    ax2.set_title(f"Detected Trunks & DBH (n = {len(trunks)})")
    ax2.set_xlabel("X (m)")
    ax2.set_ylabel("Y (m)")
    ax2.set_zlabel("HAG (m)")

    # Match spatial proportions and view angle across both panels
    for ax in (ax1, ax2):
        ax.view_init(elev=22, azim=-60)
        ax.set_box_aspect(np.ptp(veg_pts, axis=0))

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    raw_cloud = generate_sloped_plot()
    hag, is_ground, _ = compute_hag_and_slope(raw_cloud)

    # Combine raw X, Y with normalised HAG as Z, then filter out ground
    norm_pts = np.column_stack([raw_cloud[:, :2], hag])
    veg_pts = norm_pts[~is_ground]

    is_wood = classify_wood_vs_leaf(veg_pts)
    trunks = detect_trunks_and_dbh(veg_pts, is_wood)

    for t in trunks:
        cx, cy = t["center_xy"]
        print(f"Tree {t['id']}: Location=({cx:.2f}m, {cy:.2f}m) | Est. DBH={t['dbh_cm']:.1f}cm")

    visualise_wood_and_dbh(veg_pts, is_wood, trunks)
