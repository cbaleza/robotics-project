import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

DATA_DIR = Path.home() / (
    "CPMR3/ros2_ws/experiment_data/run_20261129_131935"
)

CALIBRATION_DIR = Path.home() / (
    "CPMR3/ros2_ws/experiment_data/baseline/view_A_retest"
)

depth = np.load(DATA_DIR / "depth" / "frame_000001.npy")

with open(CALIBRATION_DIR / "metadata.json", "r") as file:
    metadata = json.load(file)

camera = metadata["camera_info"]
fx = camera["k"][0]
fy = camera["k"][4]
cx = camera["k"][2]
cy = camera["k"][5]

height, width = depth.shape
v, u = np.indices((height, width))

valid = np.isfinite(depth) & (depth > 0)

d = depth[valid]
u = u[valid]
v = v[valid]

# Reconstruct points in the verified optical-frame convention.
x = d
y = -(u - cx) * d / fx
z = -(v - cy) * d / fy

points = np.column_stack((x, y, z))

print(f"Valid 3D points: {len(points)}")
print("Coordinate ranges (metres):")
print(f"X: {x.min():.3f} to {x.max():.3f}")
print(f"Y: {y.min():.3f} to {y.max():.3f}")
print(f"Z: {z.min():.3f} to {z.max():.3f}")

# Subsample only for efficient RANSAC plane fitting.
ransac_points = points[::8]

# RANSAC: estimate the dominant horizontal floor plane.
rng = np.random.default_rng(42)

iterations = 300
distance_threshold = 0.025
best_inliers = None
best_count = 0
best_plane = None

for _ in range(iterations):
    sample_indices = rng.choice(
        len(ransac_points), size=3, replace=False
    )
    sample = ransac_points[sample_indices]

    matrix = np.column_stack((
        sample[:, 0],
        sample[:, 1],
        np.ones(3),
    ))

    if abs(np.linalg.det(matrix)) < 1e-8:
        continue

    a, b, c = np.linalg.solve(matrix, sample[:, 2])
    denominator = np.sqrt(a**2 + b**2 + 1)

    distances = np.abs(
        ransac_points[:, 2]
        - (a * ransac_points[:, 0]
           + b * ransac_points[:, 1] + c)
    ) / denominator

    inliers = distances <= distance_threshold
    count = np.count_nonzero(inliers)

    if count > best_count:
        best_count = count
        best_inliers = inliers
        best_plane = (a, b, c)

if best_inliers is None:
    raise RuntimeError("RANSAC could not find a floor plane.")

# Apply the estimated floor plane to the full-resolution point cloud.
a, b, c = best_plane
denominator = np.sqrt(a**2 + b**2 + 1)

full_distances = np.abs(
    points[:, 2]
    - (a * points[:, 0] + b * points[:, 1] + c)
) / denominator

full_inliers = full_distances <= distance_threshold

floor_points = points[full_inliers]
obstacle_points = points[~full_inliers]

print("\\nRANSAC floor-plane results:")
print(f"  RANSAC sample points: {len(ransac_points)}")
print(f"  Full-resolution points: {len(points)}")
print(f"  Floor inliers: {len(floor_points)}")
print(f"  Remaining points: {len(obstacle_points)}")
print(f"  Floor support: {100 * len(floor_points) / len(points):.1f}%")
print(f"  Plane coefficients (a, b, c): {np.round(best_plane, 4)}")

# Cluster voxel-downsampled obstacle points to limit memory usage.
cluster_voxel_size = 0.02

voxel_indices = np.floor(
    obstacle_points / cluster_voxel_size
).astype(np.int64)

unique_voxels, inverse = np.unique(
    voxel_indices,
    axis=0,
    return_inverse=True
)

voxel_counts = np.bincount(inverse)

cluster_points = np.column_stack([
    np.bincount(
        inverse,
        weights=obstacle_points[:, axis]
    ) / voxel_counts
    for axis in range(3)
])

print("\nObstacle clustering preparation:")
print(f"  Full-resolution obstacle points: {len(obstacle_points)}")
print(f"  Occupied voxels: {len(cluster_points)}")
print(f"  Voxel resolution: {cluster_voxel_size:.3f} m")

tree = cKDTree(cluster_points)
pairs = tree.query_pairs(0.06)

parent = np.arange(len(cluster_points))


def find(i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


for a, b in pairs:
    root_a = find(a)
    root_b = find(b)

    if root_a != root_b:
        parent[root_b] = root_a


groups = {}

for i in range(len(cluster_points)):
    root = find(i)
    groups.setdefault(root, []).append(i)


clusters = [
    cluster_points[indices]
    for indices in groups.values()
    if len(indices) >= 12
]

clusters.sort(key=len, reverse=True)


# Associate visible clusters that may belong to one object.
# Keep the original clusters unchanged for comparison.

association_parent = list(range(len(clusters)))

def association_find(i):
    while association_parent[i] != i:
        association_parent[i] = association_parent[association_parent[i]]
        i = association_parent[i]
    return i

def vertical_overlap_ratio(first, second):
    first_low, first_high = first[:, 2].min(), first[:, 2].max()
    second_low, second_high = second[:, 2].min(), second[:, 2].max()

    overlap = max(
        0.0,
        min(first_high, second_high) - max(first_low, second_low)
    )
    shorter_height = min(
        first_high - first_low,
        second_high - second_low
    )

    if shorter_height <= 0:
        return 0.0

    return overlap / shorter_height

for i in range(len(clusters)):
    for j in range(i + 1, len(clusters)):
        first = clusters[i]
        second = clusters[j]

        depth_difference = abs(
            np.mean(first[:, 0]) - np.mean(second[:, 0])
        )

        first_y_min, first_y_max = first[:, 1].min(), first[:, 1].max()
        second_y_min, second_y_max = second[:, 1].min(), second[:, 1].max()

        lateral_gap = max(
            0.0,
            max(first_y_min, second_y_min)
            - min(first_y_max, second_y_max)
        )

        vertical_overlap = vertical_overlap_ratio(first, second)

        # Candidate fragments must be at similar depth, overlap
        # vertically, and have a sufficiently small lateral gap.
        if (
            depth_difference <= 0.08
            and vertical_overlap >= 0.80
            and lateral_gap <= 0.35
        ):
            root_i = association_find(i)
            root_j = association_find(j)

            if root_i != root_j:
                association_parent[root_j] = root_i

object_groups = {}

for i, cluster in enumerate(clusters):
    root = association_find(i)
    object_groups.setdefault(root, []).append(cluster)

print("\\nAssociated object candidates:")

for group_number, group in enumerate(object_groups.values(), start=1):
    combined = np.vstack(group)
    minimum = combined.min(axis=0)
    maximum = combined.max(axis=0)

    print(f"\\nObject candidate {group_number}:")
    print(f"  Source clusters: {len(group)}")
    print(f"  Combined points: {len(combined)}")
    print(f"  Centre (X, Y, Z): {np.round((minimum + maximum) / 2, 3)} m")
    print(f"  Visible dimensions (X, Y, Z): {np.round(maximum - minimum, 3)} m")

# Validate associated candidates against the SDF in world coordinates.
view2_validation_transform = np.array([
    [0.9800666, 0.1986693, 0.0, -0.011],
    [-0.1986693, 0.9800666, 0.0, -0.054],
    [0.0, 0.0, 1.0, 1.474],
    [0.0, 0.0, 0.0, 1.0],
])

expected_objects = [
    {"name": "rgbd_occluder", "front_x": 0.925,
     "width_y": 0.150, "height_z": 0.400},
    {"name": "rgbd_validation_box", "front_x": 1.800,
     "width_y": 0.400, "height_z": 0.400},
]

candidate_bounds = []
for group in object_groups.values():
    candidate = np.vstack(group)
    homogeneous = np.column_stack((candidate, np.ones(len(candidate))))
    world_candidate = (view2_validation_transform @ homogeneous.T).T[:, :3]
    candidate_bounds.append((
        world_candidate.min(axis=0),
        world_candidate.max(axis=0)
    ))

candidate_bounds.sort(key=lambda bounds: bounds[0][0])

print("\\nSDF validation (world coordinates):")
if len(candidate_bounds) != len(expected_objects):
    print(f"WARNING: expected {len(expected_objects)} candidates; "
          f"found {len(candidate_bounds)}")

for (minimum, maximum), expected in zip(candidate_bounds, expected_objects):
    width = maximum[1] - minimum[1]
    height = maximum[2] - minimum[2]

    print(f"\\n  {expected['name']}:")
    print(f"    Detected world bounds: {np.round(minimum, 3)} to "
          f"{np.round(maximum, 3)} m")
    print(f"    Front-face X error: "
          f"{(minimum[0] - expected['front_x']) * 1000:+.1f} mm")
    print(f"    Visible Y-width difference: "
          f"{(width - expected['width_y']) * 1000:+.1f} mm")
    print(f"    Visible Z-height difference: "
          f"{(height - expected['height_z']) * 1000:+.1f} mm")

# Report cluster geometry.
print("\\nObstacle cluster results:")

for i, cluster in enumerate(clusters, start=1):
    minimum = cluster.min(axis=0)
    maximum = cluster.max(axis=0)
    centre = (minimum + maximum) / 2
    dimensions = maximum - minimum

    print(f"\\nCluster {i}:")
    print(f"  Points: {len(cluster)}")
    print(f"  Centre (X, Y, Z): {np.round(centre, 3)} m")
    print(f"  Dimensions (X, Y, Z): {np.round(dimensions, 3)} m")

# Visualize the scene and detected clusters.
fig = plt.figure(figsize=(12, 9))
ax = fig.add_subplot(111, projection="3d")

background = points[::20]
ax.scatter(
    background[:, 0],
    background[:, 1],
    background[:, 2],
    s=1,
    alpha=0.12,
    label="Scene"
)

for i, cluster in enumerate(clusters, start=1):
    ax.scatter(
        cluster[:, 0],
        cluster[:, 1],
        cluster[:, 2],
        s=3,
        label=f"Cluster {i}"
    )

    minimum = cluster.min(axis=0)
    maximum = cluster.max(axis=0)

    corners = np.array([
        [minimum[0], minimum[1], minimum[2]],
        [maximum[0], minimum[1], minimum[2]],
        [maximum[0], maximum[1], minimum[2]],
        [minimum[0], maximum[1], minimum[2]],
        [minimum[0], minimum[1], maximum[2]],
        [maximum[0], minimum[1], maximum[2]],
        [maximum[0], maximum[1], maximum[2]],
        [minimum[0], maximum[1], maximum[2]]
    ])

    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7)
    ]

    for start, end in edges:
        ax.plot(
            corners[[start, end], 0],
            corners[[start, end], 1],
            corners[[start, end], 2]
        )

ax.set_xlabel("X (forward, m)")
ax.set_ylabel("Y (lateral, m)")
ax.set_zlabel("Z (vertical, m)")
ax.set_title("RGB-D Obstacle Clusters")
ax.legend()

output_path = DATA_DIR / "obstacle_clusters.png"
plt.savefig(output_path, dpi=150, bbox_inches="tight")
print(f"\\nVisualization saved to: {output_path}")

plt.show()

# Visualize associated object candidates.
fig = plt.figure(figsize=(12, 9))
ax = fig.add_subplot(111, projection="3d")

ax.scatter(
    points[::20, 0],
    points[::20, 1],
    points[::20, 2],
    s=1,
    alpha=0.08,
    label="Scene"
)

for i, group in enumerate(object_groups.values(), start=1):
    combined = np.vstack(group)

    ax.scatter(
        combined[:, 0],
        combined[:, 1],
        combined[:, 2],
        s=3,
        label=f"Object candidate {i}"
    )

    minimum = combined.min(axis=0)
    maximum = combined.max(axis=0)

    ax.set_xlabel("X (forward, m)")
    ax.set_ylabel("Y (lateral, m)")
    ax.set_zlabel("Z (vertical, m)")

ax.set_title("Associated Object Candidates")
ax.legend()

output_path = DATA_DIR / "associated_objects.png"
plt.savefig(output_path, dpi=150, bbox_inches="tight")
print(f"Associated-object visualization saved to: {output_path}")
plt.show()




# Compare both viewpoints after transforming their points into world coordinates.
view_transforms = {
    "View 1": np.array([
        [1.0, 0.0, 0.0, 0.000],
        [0.0, 1.0, 0.0, -0.055],
        [0.0, 0.0, 1.0, 1.474],
        [0.0, 0.0, 0.0, 1.0],
    ]),
    "View 2": np.array([
        [0.9800666, 0.1986693, 0.0, -0.011],
        [-0.1986693, 0.9800666, 0.0, -0.054],
        [0.0, 0.0, 1.0, 1.474],
        [0.0, 0.0, 0.0, 1.0],
    ]),
}

world_clouds = {}

for view_name, filename in [
    ("View 1", "frame_000000.npy"),
    ("View 2", "frame_000001.npy"),
]:
    view_depth = np.load(DATA_DIR / "depth" / filename)
    view_height, view_width = view_depth.shape
    vv, uu = np.indices((view_height, view_width))
    mask = np.isfinite(view_depth) & (view_depth > 0)

    distance = view_depth[mask]
    camera_points = np.column_stack((
        distance,
        -(uu[mask] - cx) * distance / fx,
        -(vv[mask] - cy) * distance / fy,
    ))

    homogeneous = np.column_stack((
        camera_points,
        np.ones(len(camera_points)),
    ))

    world_points = (
        view_transforms[view_name] @ homogeneous.T
    ).T[:, :3]

    world_clouds[view_name] = world_points

    minimum = world_points.min(axis=0)
    maximum = world_points.max(axis=0)

    print(f"\\n{view_name} world-frame results:")
    print(f"  Valid points: {len(world_points)}")
    print(f"  X bounds: {minimum[0]:.3f} to {maximum[0]:.3f} m")
    print(f"  Y bounds: {minimum[1]:.3f} to {maximum[1]:.3f} m")
    print(f"  Z bounds: {minimum[2]:.3f} to {maximum[2]:.3f} m")

fig = plt.figure(figsize=(12, 9))
ax = fig.add_subplot(111, projection="3d")

for view_name, world_points in world_clouds.items():
    sample = world_points[::20]
    ax.scatter(
        sample[:, 0],
        sample[:, 1],
        sample[:, 2],
        s=2,
        alpha=0.35,
        label=view_name,
    )

ax.set_xlabel("World X (m)")
ax.set_ylabel("World Y (m)")
ax.set_zlabel("World Z (m)")
ax.set_title("RGB-D Point Clouds Registered in World Coordinates")
ax.legend()

output_path = DATA_DIR / "world_viewpoint_comparison.png"
plt.savefig(output_path, dpi=150, bbox_inches="tight")
print(f"\\nWorld-frame comparison saved to: {output_path}")
plt.show()


# Fuse both registered point clouds in the world coordinate frame.
voxel_size = 0.02  # metres

def voxel_indices(points, size):
    return np.floor(points / size).astype(np.int64)

view_voxels = {
    name: set(map(tuple, voxel_indices(cloud, voxel_size)))
    for name, cloud in world_clouds.items()
}

view1_voxels = view_voxels["View 1"]
view2_voxels = view_voxels["View 2"]
fused_voxels = view1_voxels | view2_voxels
new_view2_voxels = view2_voxels - view1_voxels

print("\\nMulti-view fusion results:")
print(f"  Voxel resolution: {voxel_size:.3f} m")
print(f"  View 1 occupied voxels: {len(view1_voxels)}")
print(f"  View 2 occupied voxels: {len(view2_voxels)}")
print(f"  Combined occupied voxels: {len(fused_voxels)}")
print(f"  Additional voxels from View 2: {len(new_view2_voxels)}")
print(
    "  New spatial coverage from View 2: "
    f"{100 * len(new_view2_voxels) / max(len(fused_voxels), 1):.1f}% "
    "of the fused voxel set"
)

# Represent each occupied voxel by the mean of its observed points.
all_points = np.vstack(list(world_clouds.values()))
all_voxel_indices = voxel_indices(all_points, voxel_size)

unique_voxels, inverse = np.unique(
    all_voxel_indices,
    axis=0,
    return_inverse=True,
)

point_counts = np.bincount(inverse)
fused_points = np.column_stack([
    np.bincount(inverse, weights=all_points[:, axis]) / point_counts
    for axis in range(3)
])

print(f"  Fused points after voxel deduplication: {len(fused_points)}")

# ---------------------------------------------------------
# Per-view contribution to passage observations
# ---------------------------------------------------------

comparison_x_min = 0.80
comparison_x_max = 2.40
comparison_center_y = -0.055
comparison_width = 0.80
comparison_z_min = 0.15
comparison_z_max = 2.00
comparison_margin = 0.02

def passage_voxels(points):
    points = points[np.all(np.isfinite(points), axis=1)]

    half_width = comparison_width / 2.0 + comparison_margin

    mask = (
        (points[:, 0] >= comparison_x_min) &
        (points[:, 0] <= comparison_x_max) &
        (points[:, 1] >= comparison_center_y - half_width) &
        (points[:, 1] <= comparison_center_y + half_width) &
        (points[:, 2] >= comparison_z_min) &
        (points[:, 2] <= comparison_z_max)
    )

    passage_points = points[mask]

    if len(passage_points) == 0:
        return passage_points, set()

    occupied = np.unique(
        voxel_indices(passage_points, voxel_size),
        axis=0
    )

    return passage_points, set(map(tuple, occupied))


view1_points, view1_passage_voxels = passage_voxels(
    world_clouds["View 1"]
)

view2_points, view2_passage_voxels = passage_voxels(
    world_clouds["View 2"]
)

new_view2_voxels = (
    view2_passage_voxels - view1_passage_voxels
)

print("\nPer-view passage observation comparison:")
print(
    f"  View 1: {len(view1_points)} points, "
    f"{len(view1_passage_voxels)} occupied voxels"
)
print(
    f"  View 2: {len(view2_points)} points, "
    f"{len(view2_passage_voxels)} occupied voxels"
)
print(
    f"  Additional occupied passage voxels from View 2: "
    f"{len(new_view2_voxels)}"
)

# Save the fused point cloud. Per-view voxel counts above are
# experimental measurements; no threshold-based viewpoint decision
# or provisional passage-clearance classification is applied.

fusion_path = DATA_DIR / "fused_world_point_cloud.npz"
np.savez_compressed(
    fusion_path,
    view1=world_clouds["View 1"],
    view2=world_clouds["View 2"],
    fused=fused_points,
    voxel_size=np.array(voxel_size),
)

print(f"  Fused point cloud saved to: {fusion_path}")


# Display the two views and their combined observations.
fig = plt.figure(figsize=(12, 9))
ax = fig.add_subplot(111, projection="3d")

for name, cloud in world_clouds.items():
    sample = cloud[::20]
    ax.scatter(
        sample[:, 0],
        sample[:, 1],
        sample[:, 2],
        s=2,
        alpha=0.25,
        label=name,
    )

ax.set_xlabel("World X (m)")
ax.set_ylabel("World Y (m)")
ax.set_zlabel("World Z (m)")
ax.set_title("Fused Multi-View RGB-D Point Cloud")
ax.legend()

fusion_plot = DATA_DIR / "fused_world_point_cloud.png"
plt.savefig(fusion_plot, dpi=150, bbox_inches="tight")
print(f"  Fusion visualization saved to: {fusion_plot}")
plt.show()
