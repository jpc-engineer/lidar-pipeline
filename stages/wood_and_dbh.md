# Stage 2:
# Leaf vs. Wood Separation & Trunk DBH Extraction

Scenario: Yesterday, we flattened the hillside to Height Above Ground (HAG = 0.0 m). Today, the ecology team needs an automated script that takes the above-ground vegetation points, separates woody stems from leafy canopies, locates every tree trunk, and calculates Diameter at Breast Height (DBH) at 1.3 m.

## The Big Picture 

If you slice a forest point cloud at 1.3 m height without filtering out leaves first, low-hanging branches and understory shrubs get mixed in with tree trunks. By looking inside a small 3D sphere around each point and measuring its shape (3D PCA eigenvalues), straight woody trunks stand out like pencils (1 dominant direction), while leafy clusters look like fluffy cotton balls (3 roughly equal directions).

## Today's Blocks

• Block 1 (Neighbors): Use cKDTree.query_ball_point(veg_pts, r=search_radius) to grab all points inside a small sphere around every vegetation point.
• Block 2 (Measure Shape via 3D PCA): Compute the 3 × 3 covariance matrix (np.cov) of each neighborhood and extract its sorted eigenvalues (np.linalg.eigh) to compute Linearity \(=\frac{\lambda _{1}-\lambda _{2}}{\lambda _{1}}\).
• Block 3 (Filter & Group Trunks): Keep woody points (linearity > thresh) inside the breast-height slice (1.0 m <= HAG <= 1.6 m), then group touching trunk rings in 2D XY using connected_components.
• Block 4 (Measure DBH & Visual QC): For each trunk cluster, find its (X, Y) center, calculate DBH = 2 × mean radial distance, and plot a 2-panel 3D visual check.

![Plot comparison](/outputs/day2_visual.png)

# Review
Why Tree 2 gave 43.2 cm while Tree 0 (26.6 cm) and Tree 1 (14.4 cm) read smaller:

    • Look at generate_sloped_plot: all three trees were generated with a radius of 0.22 m (44.0 cm DBH).
    • Why did Tree 1 only keep a partial arc of points (14.4 cm apparent radius)? Because at the top of the trunk (around 1.6 m HAG on the shorter/mid trees, or near where canopy points begin), the 0.45 m PCA sphere overlapped the bottom of the canopy (r = 0.1 to 1.4 m), lowering the linearity score on one side of the trunk and clipping part of the ring!
    • When a circle fit only sees one side of a trunk (just like a single-scan TLS shadow occlusion in the field!), the simple mean centroid shifts toward the visible bark, shrinking the estimated DBH. In production pipelines, we solve this with Algebraic/RANSAC Circle Fitting (which recovers the full 44 cm diameter even from a 120° arc!).
