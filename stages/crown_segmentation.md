# Stage 3:
# Individual Tree Crown Segmentation (Multi-Source Dijkstra)

## Scenario: 
You have already flattened the hillside on day 1 and detected all 3 trunk bases with DBH (yesterday). Today, the ecology team needs every upper branch and leaf point assigned to its parent tree (Tree 0, Tree 1, or Tree 2) so they can compute individual tree heights and crown spreads—even where neighboring canopies touch.

## The Big Picture 

Imagine placing a drop of colored dye at the base of each detected trunk (Blue at Tree 0, Red at Tree 1, Green at Tree 2) and letting it wick upward through the point cloud. Because branches climb steeply upward from their own trunk while touching crowns only brush sideways at the outer leaves, penalizing horizontal steps makes the dye climb each tree's own branches rather than jumping across to a neighbor.

## Today's Blocks

• **Block 1** (Neighbors): Build a 3D cKDTree on veg_pts and link nearby points within radius (sparse_distance_matrix(..., output_type="coo_matrix")).
• **Block 2** (Measure Anisotropic Distance): Split each neighbor step into horizontal distance d_xy = np.hypot(dx, dy) and vertical step d_z = np.abs(dz).
• **Block 3** (Weight Edges): Penalize lateral jumps using weights = np.hypot(xy_penalty * d_xy, d_z) + 1e-8 and assemble a sparse csr_matrix.
• **Block 4** (Propagate & Visual QC): Extract the trunk slice seed indices from yesterday, run Multi-Source dijkstra(..., min_only=True), map sources back to tree_id, and render a 2-panel 3D visual check.

![Plot comparison](/outputs/day3_visual.png)
