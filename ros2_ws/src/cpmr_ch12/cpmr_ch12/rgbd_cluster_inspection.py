
#!/usr/bin/env python3

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


FX = 554.25469
FY = 554.25469
CX = 320.5
CY = 240.5

WIDTH = 640
HEIGHT = 480

# Established camera-to-world transforms.
VIEW_TRANSFORMS = {
    "view_1": np.array([
        [1.0, 0.0, 0.0, 0.000],
        [0.0, 1.0, 0.0, -0.055],
        [0.0, 0.0, 1.0, 1.474],
        [0.0, 0.0, 0.0, 1.0],
    ]),
    "view_2": np.array([
        [0.9800666, 0.1986693, 0.0, -0.011],
        [-0.1986693, 0.9800666, 0.0, -0.054],
        [0.0, 0.0, 1.0, 1.474],
        [0.0, 0.0, 0.0, 1.0],
    ]),
}

# Reference corridor.
CORRIDOR = {
    "x_min": 0.5,
    "x_max": 3.0,
    "y_min": -0.55,
    "y_max": 0.55,
    "z_min": 0.006,
    "z_max": 1.98,
}

# Spatial clustering parameters. These are segmentation parameters,
# not clearance or safety thresholds.
VOXEL_SIZE = 0.02
CLUSTER_RADIUS = 0.06
FLOOR_EXCLUSION = 0.05
MIN_CLUSTER_VOXELS = 5


def reconstruct_world_points(depth, viewpoint):
    if depth.shape != (HEIGHT, WIDTH):
        raise ValueError(f"Unexpected depth shape: {depth.shape}")

    if viewpoint not in VIEW_TRANSFORMS:
        raise ValueError(f"Unknown viewpoint: {viewpoint}")

    valid = (
        np.isfinite(depth)
        & (depth >= 0.25)
        & (depth <= 5.0)
    )

    v, u = np.nonzero(valid)
    d = depth[v, u].astype(np.float64)

    camera_points = np.column_stack((
        d,
        -(u - CX) * d / FX,
        -(v - CY) * d / FY,
        np.ones_like(d),
    ))

    world_points = camera_points @ VIEW_TRANSFORMS[viewpoint].T
    return world_points[:, :3]


def voxelize(points):
    """Represent each occupied voxel by its mean point."""
    voxel_indices = np.floor(points / VOXEL_SIZE).astype(np.int32)

    unique_voxels, inverse = np.unique(
        voxel_indices,
        axis=0,
        return_inverse=True,
    )

    sums = np.zeros((len(unique_voxels), 3), dtype=np.float64)
    counts = np.bincount(inverse)

    np.add.at(sums, inverse, points)

    centers = sums / counts[:, None]
    return centers, counts


def cluster_points(points):
    """Cluster voxel centers using spatial connectivity."""
    if len(points) == 0:
        return [], 0

    centers, raw_counts = voxelize(points)

    if len(centers) == 1:
        return [{
            "centers": centers,
            "raw_count": int(raw_counts[0]),
            "voxel_count": 1,
        }], 1

    tree = cKDTree(centers)
    pairs = tree.query_pairs(CLUSTER_RADIUS, output_type="ndarray")

    if len(pairs):
        rows = np.concatenate((pairs[:, 0], pairs[:, 1]))
        cols = np.concatenate((pairs[:, 1], pairs[:, 0]))

        adjacency = coo_matrix(
            (
                np.ones(len(rows), dtype=np.uint8),
                (rows, cols),
            ),
            shape=(len(centers), len(centers)),
        ).tocsr()
    else:
        adjacency = coo_matrix(
            (len(centers), len(centers)),
            dtype=np.uint8,
        ).tocsr()

    component_count, labels = connected_components(
        adjacency,
        directed=False,
        return_labels=True,
    )

    clusters = []

    for component_id in range(component_count):
        indices = np.flatnonzero(labels == component_id)

        if len(indices) < MIN_CLUSTER_VOXELS:
            continue

        cluster_centers = centers[indices]

        clusters.append({
            "centers": cluster_centers,
            "raw_count": int(raw_counts[indices].sum()),
            "voxel_count": len(indices),
        })

    clusters.sort(
        key=lambda cluster: cluster["voxel_count"],
        reverse=True,
    )

    return clusters, len(centers)


def cluster_bounds(points):
    return {
        "x_min": float(points[:, 0].min()),
        "x_max": float(points[:, 0].max()),
        "y_min": float(points[:, 1].min()),
        "y_max": float(points[:, 1].max()),
        "z_min": float(points[:, 2].min()),
        "z_max": float(points[:, 2].max()),
    }


def intersects_corridor(bounds):
    return (
        bounds["x_min"] <= CORRIDOR["x_max"]
        and bounds["x_max"] >= CORRIDOR["x_min"]
        and bounds["y_min"] <= CORRIDOR["y_max"]
        and bounds["y_max"] >= CORRIDOR["y_min"]
        and bounds["z_min"] <= CORRIDOR["z_max"]
        and bounds["z_max"] >= CORRIDOR["z_min"]
    )


def inspect_capture(run_dir, capture):
    capture_id = capture["capture_id"]
    viewpoint = capture["viewpoint_id"]

    depth_path = Path(capture["depth_path"])

    if not depth_path.is_file():
        depth_path = run_dir / "depth" / depth_path.name

    if not depth_path.is_file():
        raise FileNotFoundError(f"Missing depth file: {depth_path}")

    depth = np.load(depth_path)

    points = reconstruct_world_points(depth, viewpoint)

    # Remove points immediately adjacent to the floor.
    points = points[points[:, 2] > FLOOR_EXCLUSION]

    # Limit processing to the useful camera workspace, not to the
    # expected hazard's SDF dimensions.
    workspace_mask = (
        (points[:, 0] >= 0.25)
        & (points[:, 0] <= 5.0)
        & (points[:, 1] >= -2.0)
        & (points[:, 1] <= 2.0)
        & (points[:, 2] <= 3.0)
    )
    points = points[workspace_mask]

    clusters, voxel_count = cluster_points(points)

    print(f"\nCapture: {capture_id}")
    print(f"Viewpoint: {viewpoint}")
    print(f"Valid world points after floor/workspace filtering: {len(points)}")
    print(f"Occupied voxels: {voxel_count}")
    print(f"Reported clusters (at least {MIN_CLUSTER_VOXELS} voxels): {len(clusters)}")

    for index, cluster in enumerate(clusters, start=1):
        bounds = cluster_bounds(cluster["centers"])
        intersection = intersects_corridor(bounds)

        dimensions = (
            bounds["x_max"] - bounds["x_min"],
            bounds["y_max"] - bounds["y_min"],
            bounds["z_max"] - bounds["z_min"],
        )

        print(f"\n  Cluster {index}")
        print(f"    Voxels: {cluster['voxel_count']}")
        print(f"    Source depth points: {cluster['raw_count']}")
        print(f"    Bounds: {bounds}")
        print(
            "    Dimensions XYZ (m): "
            f"({dimensions[0]:.3f}, {dimensions[1]:.3f}, "
            f"{dimensions[2]:.3f})"
        )
        print(
            "    Cluster bounding box intersects corridor: "
            f"{'YES' if intersection else 'NO'}"
        )

    if not clusters:
        print("\nNo clusters met the reporting minimum.")

    print(
        "\nNOTE: Cluster intersection is a candidate geometric observation, "
        "not a final clearance decision."
    )


def main():
    parser = argparse.ArgumentParser(
        description="Inspect connected 3D clusters in captured RGB-D data."
    )
    parser.add_argument(
        "--run-dir",
        required=True,
        help="Experiment directory containing captures.csv and depth/",
    )
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    captures_file = run_dir / "captures.csv"

    if not captures_file.is_file():
        print(f"ERROR: Missing {captures_file}")
        return 1

    try:
        with captures_file.open(newline="") as file:
            captures = list(csv.DictReader(file))

        for capture in captures:
            inspect_capture(run_dir, capture)

    except (OSError, ValueError, KeyError) as error:
        print(f"ERROR: {error}")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

