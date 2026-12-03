
#!/usr/bin/env python3

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


FX = 554.25469
FY = 554.25469
CX = 320.5
CY = 240.5

WIDTH = 640
HEIGHT = 480

DEPTH_MIN = 0.25
DEPTH_MAX = 5.0

# Adjacent pixels are connected only when their depth values are close.
# This controls image segmentation, not obstacle clearance.
DEPTH_CONTINUITY_M = 0.08

# Ignore very small components when displaying results.
MIN_COMPONENT_PIXELS = 100

CORRIDOR = {
    "x_min": 0.5,
    "x_max": 3.0,
    "y_min": -0.55,
    "y_max": 0.55,
    "z_min": 0.006,
    "z_max": 1.98,
}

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


def reconstruct_points(depth, viewpoint):
    if depth.shape != (HEIGHT, WIDTH):
        raise ValueError(f"Unexpected depth shape: {depth.shape}")

    if viewpoint not in VIEW_TRANSFORMS:
        raise ValueError(f"Unknown viewpoint: {viewpoint}")

    valid = (
        np.isfinite(depth)
        & (depth >= DEPTH_MIN)
        & (depth <= DEPTH_MAX)
    )

    v, u = np.nonzero(valid)
    d = depth[v, u].astype(np.float64)

    camera_points = np.column_stack((
        d,
        -(u - CX) * d / FX,
        -(v - CY) * d / FY,
        np.ones_like(d),
    ))

    world = camera_points @ VIEW_TRANSFORMS[viewpoint].T
    return valid, v, u, world[:, :3]


def segment_depth_image(depth, valid):
    """Find components connected by depth-continuous image neighbours."""

    height, width = depth.shape

    # Each valid pixel receives a compact graph-node index.
    node_map = np.full((height, width), -1, dtype=np.int32)
    valid_flat = np.flatnonzero(valid)
    node_map.flat[valid_flat] = np.arange(len(valid_flat), dtype=np.int32)

    rows = []
    cols = []

    # Horizontal neighbouring pixels.
    horizontal = (
        valid[:, :-1]
        & valid[:, 1:]
        & (
            np.abs(depth[:, :-1] - depth[:, 1:])
            <= DEPTH_CONTINUITY_M
        )
    )

    y, x = np.nonzero(horizontal)
    left = node_map[y, x]
    right = node_map[y, x + 1]

    rows.extend((left, right))
    cols.extend((right, left))

    # Vertical neighbouring pixels.
    vertical = (
        valid[:-1, :]
        & valid[1:, :]
        & (
            np.abs(depth[:-1, :] - depth[1:, :])
            <= DEPTH_CONTINUITY_M
        )
    )

    y, x = np.nonzero(vertical)
    upper = node_map[y, x]
    lower = node_map[y + 1, x]

    rows.extend((upper, lower))
    cols.extend((lower, upper))

    if rows:
        row_indices = np.concatenate(rows)
        col_indices = np.concatenate(cols)
    else:
        row_indices = np.array([], dtype=np.int32)
        col_indices = np.array([], dtype=np.int32)

    adjacency = coo_matrix(
        (
            np.ones(len(row_indices), dtype=np.uint8),
            (row_indices, col_indices),
        ),
        shape=(len(valid_flat), len(valid_flat)),
    ).tocsr()

    count, labels = connected_components(
        adjacency,
        directed=False,
        return_labels=True,
    )

    return valid_flat, labels, count


def intersects_corridor(bounds):
    return (
        bounds[0][0] <= CORRIDOR["x_max"]
        and bounds[1][0] <= CORRIDOR["y_max"]
        and bounds[2][0] <= CORRIDOR["z_max"]
        and bounds[0][1] >= CORRIDOR["x_min"]
        and bounds[1][1] >= CORRIDOR["y_min"]
        and bounds[2][1] >= CORRIDOR["z_min"]
    )


def inspect_capture(run_dir, capture):
    capture_id = capture["capture_id"]
    viewpoint = capture["viewpoint_id"]

    depth_path = Path(capture["depth_path"])
    if not depth_path.is_file():
        depth_path = run_dir / "depth" / depth_path.name

    if not depth_path.is_file():
        raise FileNotFoundError(depth_path)

    depth = np.load(depth_path)

    valid, v, u, world_points = reconstruct_points(depth, viewpoint)

    # Exclude points immediately adjacent to the floor.
    above_floor = world_points[:, 2] > (
        CORRIDOR["z_min"] + 0.05
    )

    world_points = world_points[above_floor]
    v = v[above_floor]
    u = u[above_floor]

    # Rebuild the valid image mask for the retained pixels.
    retained = np.zeros_like(valid)
    retained[v, u] = True

    flat_indices, labels, component_count = segment_depth_image(
        depth,
        retained,
    )

    # Map each retained graph node to its world-coordinate point.
    point_lookup = np.full(depth.size, -1, dtype=np.int32)
    point_lookup[retained.ravel()] = np.arange(len(world_points))

    component_sizes = np.bincount(labels, minlength=component_count)
    order = np.argsort(component_sizes)[::-1]

    print(f"\nCapture: {capture_id}")
    print(f"Viewpoint: {viewpoint}")
    print(f"Retained depth points: {len(world_points)}")
    print(f"Depth-connected components: {component_count}")

    reported = 0

    for component_id in order:
        pixel_count = int(component_sizes[component_id])

        if pixel_count < MIN_COMPONENT_PIXELS:
            continue

        node_indices = np.flatnonzero(labels == component_id)
        image_indices = flat_indices[node_indices]
        point_indices = point_lookup[image_indices]

        point_indices = point_indices[point_indices >= 0]
        if len(point_indices) == 0:
            continue

        points = world_points[point_indices]

        minimum = points.min(axis=0)
        maximum = points.max(axis=0)
        dimensions = maximum - minimum

        bounds = (
            (minimum[0], maximum[0]),
            (minimum[1], maximum[1]),
            (minimum[2], maximum[2]),
        )

        reported += 1

        print(f"\n  Component {reported}")
        print(f"    Pixels: {pixel_count}")
        print(f"    Bounds XYZ: {bounds}")
        print(
            "    Dimensions XYZ (m): "
            f"({dimensions[0]:.3f}, {dimensions[1]:.3f}, "
            f"{dimensions[2]:.3f})"
        )
        print(
            "    Bounding box intersects corridor: "
            f"{'YES' if intersects_corridor(bounds) else 'NO'}"
        )

    print(f"\nReported components: {reported}")
    print("No final clearance classification is made by this diagnostic.")


def main():
    parser = argparse.ArgumentParser(
        description="Segment RGB-D depth images by local depth continuity."
    )
    parser.add_argument("--run-dir", required=True)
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

