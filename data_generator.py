import numpy as np


def generate_sloped_plot(seed: int = 7) -> np.ndarray:
    """Generates a 15m x 15m sloped forest plot with ground + 3 trees."""
    rng = np.random.default_rng(seed)
    gx, gy = np.meshgrid(np.linspace(0, 15, 60), np.linspace(0, 15, 60))
    gx, gy = gx.ravel(), gy.ravel()
    # Gentle hill rising along X and Y + small gully dip
    gz = 0.30 * gx + 0.15 * gy - 0.6 * np.exp(-((gx - 7.5) ** 2 + (gy - 7.5) ** 2) / 8.0)
    gz += rng.normal(0, 0.02, size=gx.shape)
    ground = np.column_stack([gx, gy, gz])

    trees = []
    for cx, cy, h in [(4.0, 4.0, 6.0), (10.0, 5.0, 7.5), (7.5, 11.0, 5.0)]:
        base_z = 0.30 * cx + 0.15 * cy - 0.6 * np.exp(-((cx - 7.5) ** 2 + (cy - 7.5) ** 2) / 8.0)
        z_vals = np.linspace(0.1, h, 250)
        theta = rng.uniform(0, 2 * np.pi, size=z_vals.shape)
        r = np.where(z_vals < h * 0.5, 0.22, rng.uniform(0.1, 1.4, size=z_vals.shape))
        trees.append(np.column_stack([cx + r * np.cos(theta), cy + r * np.sin(theta), base_z + z_vals]))

    return np.vstack([ground, *trees])
