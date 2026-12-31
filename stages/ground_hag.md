# Stage 1: 
# Plot-Level Ground Normalization & Terrain Slope QC

## Scenario: 
A field crew just uploaded a raw terrestrial LiDAR scan of a sloped eucalypt plot. Before the ecology team can measure tree heights or Diameter at Breast Height (DBH), they need the sloped terrain flattened to Height Above Ground (HAG) (Z = 0.0 m) and a quick terrain slope check to flag steep gullies where scanner occlusion might happen.

## The Big Picture 

On a hillside, a tree's raw GPS Z coordinate mixes how tall the tree is with how high up the hill it stands. To measure true tree height, you drape a digital blanket over the lowest ground points (DTM) and subtract that blanket's height from every laser point above it.

## Today's Blocks

• **Block 1** (Spatial Grid): Snap (X, Y) coordinates into uniform 2D grid cells using np.floor(pts[:, :2] / grid_res).

• **Block 2** (Measure): Find the minimum Z in each cell (np.minimum.at) and compute terrain slope angles between adjacent grid cells (np.arctan2(dz, dxy)).

• **Block 3** (Filter / Interpolate): Interpolate the terrain surface (LinearNDInterpolator) and separate ground (HAG <= 0.25 m) from vegetation (HAG > 0.25 m).

• **Block 4** (Visual Verify): Plot a 2-panel 3D matplotlib comparison (Raw Sloped Plot vs. Flattened HAG Plot colored by height).

![Plot comparison](/outputs/day1_visual.png)
