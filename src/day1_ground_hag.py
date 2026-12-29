from src.data_generator import generate_sloped_plot
import matplotlib.pyplot as plt
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from scipy.spatial import KDTree
import numpy as np


def compute_hag_and_slope(
        pts: np.ndarray, grid_res: float = 0.75, ground_thresh: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, float]:
    
    # Compute integer grid indices to avoid floating point comparison issues
    # Snap X and Y coordinates into 75cm grid squares
    grid_idx = np.floor(pts[:, :2] / grid_res).astype(np.int64)

    # find unique cells and get the inverse mapping index for every point
    unique_cells, inverse_idx = np.unique(grid_idx, axis=0, return_inverse=True)

    # Initialize an output array with infinity and compute minZ per cell
    min_z = np.full(len(unique_cells), np.inf, dtype=pts.dtype)
    np.minimum.at(min_z, inverse_idx, pts[:, 2])

    # compute cell centers from the unique integer grid indices
    cell_centers = (unique_cells + 0.5) * grid_res

    # build the TIN-based linear interpolator and predict terrain Z for all points
    lin_interp = LinearNDInterpolator(cell_centers, min_z)
    terrain_z = lin_interp(pts[:, :2])

    # Handle NaN edge points (points falling outside the convex hull of cell_centers)
    nan_mask = np.isnan(terrain_z)
    if np.any(nan_mask):
        nearest_interp = NearestNDInterpolator(cell_centers, min_z)
        terrain_z[nan_mask] = nearest_interp(pts[nan_mask, :2])    

    # compute height above ground
    hag = pts[:, 2] - terrain_z

    # classify ground points using height threshold
    is_ground = hag <= ground_thresh

    # Query all pairs of neighboring cells within 1 grid step
    tree = KDTree(unique_cells)
    pairs = tree.query_pairs(r=1.5, output_type="ndarray")

    if len(pairs) > 0:
        # Compute horizontal grid distance (1.0 for cardinal, sqrt(2) for diagonal)
        cell_dist = np.linalg.norm(
            unique_cells[pairs[:, 0]] - unique_cells[pairs[:, 1]], axis=1
        )
        horizontal_dist = cell_dist * grid_res

        # compute absolute elevation difference and slope in degrees
        dz = np.abs(min_z[pairs[:, 0]] - min_z[pairs[:, 1]])
        slopes_deg = np.degrees(np.arctan(dz / horizontal_dist))
        max_slope_deg = np.max(slopes_deg)
    else:
        max_slope_deg = 0.0

    return hag, is_ground, max_slope_deg

def visualise_hag_results(
        pts: np.ndarray,
        hag: np.ndarray,
        is_ground: np.ndarray,
        max_slope_deg: float,
        max_points: int = 50_000,
) -> None:
    # Create a 2-Panel 3D figure comparing raw sloped Z vs normalized HAG with brown ground points
    # Subsample if point cloud is large so matplotlib 3D rendering stays responsive
    n_pts = len(pts)
    if n_pts > max_points:
        rng = np.random.default_rng(42)
        idx = rng.choice(n_pts, size=max_points, replace=False)
        pts = pts[idx]
        hag = hag[idx]
        is_ground = is_ground[idx]

    fig = plt.figure(figsize=(14, 6))

    # Left panel: Raw sloped plot colored by raw Z
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    sc1 = ax1.scatter(
        pts[:, 0],
        pts[:, 1],
        pts[:, 2],
        c=pts[:, 2],
        cmap="viridis",
        s=1.5,
        alpha=0.8,
    )
    ax1.set_title(f"Raw Point Cloud (Max slope: {max_slope_deg:.1f}degrees)")
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Y (m)")
    ax1.set_zlabel("Z (m)")
    fig.colorbar(sc1, ax=ax1, shrink=0.6, pad=0.1, label="Elevation Z (m)")

    # Right panel: Normalised plot (Brown ground + HAG colored trees)
    ax2 = fig.add_subplot(1, 2, 2, projection="3d")

    # Plot ground points in brown at normalized height Z = 0
    ax2.scatter(
        pts[is_ground, 0],
        pts[is_ground, 1],
        hag[is_ground],
        c="saddlebrown",
        s=1.5,
        alpha=0.6,
        label="Ground (z = 0)",
    )

    # Plot non-ground (trees/vegetation) colored by HAG
    sc2 = ax2.scatter(
        pts[~is_ground, 0],
        pts[~is_ground, 1],
        hag[~is_ground],
        c=hag[~is_ground],
        cmap="YlGn",
        s=1.5,
        alpha=0.9,
    )

    ax2.set_title("Normalized Point Cloud (HAG)")
    ax2.set_xlabel("X (m)")
    ax2.set_ylabel("Y (m)")
    ax2.set_zlabel("Height Above Ground (m)")
    ax2.legend(loc="upper right")
    fig.colorbar(sc2, ax=ax2, shrink=0.6, pad=0.1, label="HAG (m)")

    # Keep Z aspect realistic so trees arent overly squashed or stretched
    for ax in (ax1, ax2):
        ax.set_box_aspect([1, 1, 0.6])

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    raw_cloud = generate_sloped_plot()
    hag_cloud, ground_mask, max_slope_deg = compute_hag_and_slope(raw_cloud)
    print(f"Max detected terrain slope: {max_slope_deg:.1f} degrees")
    visualise_hag_results(raw_cloud, hag_cloud, ground_mask, max_slope_deg)
