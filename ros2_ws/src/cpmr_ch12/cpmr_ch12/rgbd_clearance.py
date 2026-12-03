
#!/usr/bin/env python3

import argparse
import csv
from pathlib import Path

import numpy as np


# Camera intrinsics established during the earlier calibration.
FX = 554.25469
FY = 554.25469
CX = 320.5
CY = 240.5

IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480

# Reference corridor in world coordinates.
CORRIDOR = {
    "x_min": 0.5,
    "x_max": 3.0,
    "y_min": -0.55,
    "y_max": 0.55,
    "z_min": 0.006,
    "z_max": 1.98,
}

# Exclude the floor surface and a small region immediately above it.
# This is floor-return rejection, not an obstacle-clearance threshold.
FLOOR_EXCLUSION_M = 0.05

# Established camera-to-world transforms for the two viewpoints.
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


def reconstruct_world_points(depth, viewpoint):
    """Reconstruct valid depth pixels and transform them into world coordinates."""

    if depth.shape != (IMAGE_HEIGHT, IMAGE_WIDTH):
        raise ValueError(
            f"Unexpected depth shape {depth.shape}; "
            f"expected {(IMAGE_HEIGHT, IMAGE_WIDTH)}"
        )

    if viewpoint not in VIEW_TRANSFORMS:
        raise ValueError(f"Unsupported viewpoint: {viewpoint}")

    valid = (
        np.isfinite(depth)
        & (depth >= 0.25)
        & (depth <= 5.0)
    )

    v, u = np.nonzero(valid)
    d = depth[v, u].astype(np.float64)

    # This reconstruction follows the verified Gazebo point-cloud
    # coordinate convention used in the earlier project analysis.
    camera_points = np.column_stack((
        d,
        -(u - CX) * d / FX,
        -(v - CY) * d / FY,
        np.ones_like(d),
    ))

    transform = VIEW_TRANSFORMS[viewpoint]
    world_points = camera_points @ transform.T

    return world_points[:, :3]


def assess_points(points):
    """Conservatively test observed points against the reference corridor."""

    if points.size == 0:
        return "UNRESOLVED", 0, None, None

    above_floor = points[:, 2] > (
        CORRIDOR["z_min"] + FLOOR_EXCLUSION_M
    )

    inside = (
        above_floor
        & (points[:, 0] >= CORRIDOR["x_min"])
        & (points[:, 0] <= CORRIDOR["x_max"])
        & (points[:, 1] >= CORRIDOR["y_min"])
        & (points[:, 1] <= CORRIDOR["y_max"])
        & (points[:, 2] <= CORRIDOR["z_max"])
    )

    intersecting_points = points[inside]

    if len(intersecting_points) > 0:
        return (
            "BLOCKED",
            len(intersecting_points),
            intersecting_points.min(axis=0),
            intersecting_points.max(axis=0),
        )

    # An empty observed intersection cannot establish clearance:
    # occlusion or missing depth may conceal an obstacle.
    return "UNRESOLVED", 0, None, None


def process_run(run_dir):
    run_dir = Path(run_dir)
    captures_file = run_dir / "captures.csv"

    if not captures_file.is_file():
        raise FileNotFoundError(f"Missing file: {captures_file}")

    results = []

    with captures_file.open(newline="") as file:
        captures = csv.DictReader(file)

        for capture in captures:
            capture_id = capture["capture_id"]
            viewpoint = capture["viewpoint_id"]

            depth_path = Path(capture["depth_path"])
            if not depth_path.is_file():
                depth_path = run_dir / "depth" / depth_path.name

            if not depth_path.is_file():
                raise FileNotFoundError(
                    f"Depth file missing for {capture_id}: {depth_path}"
                )

            depth = np.load(depth_path)

            points = reconstruct_world_points(depth, viewpoint)
            status, count, minimum, maximum = assess_points(points)

            results.append({
                "capture_id": capture_id,
                "viewpoint": viewpoint,
                "status": status,
                "valid_points": len(points),
                "corridor_points": count,
                "minimum": minimum,
                "maximum": maximum,
            })

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Conservative RGB-D reference-corridor assessment."
    )
    parser.add_argument(
        "--run-dir",
        required=True,
        help="Experiment run directory containing captures.csv and depth/",
    )
    args = parser.parse_args()

    try:
        results = process_run(args.run_dir)
    except (OSError, ValueError, KeyError) as error:
        print(f"ASSESSMENT ERROR: {error}")
        return 1

    print(f"\nRun: {args.run_dir}")
    print("Assessment uses observed depth points, not SDF obstacle dimensions.")

    for result in results:
        print(f"\nCapture: {result['capture_id']}")
        print(f"  Viewpoint: {result['viewpoint']}")
        print(f"  Valid reconstructed points: {result['valid_points']}")
        print(f"  Points inside corridor: {result['corridor_points']}")

        if result["minimum"] is not None:
            print(f"  Intersection minimum XYZ: {result['minimum']}")
            print(f"  Intersection maximum XYZ: {result['maximum']}")

        print(f"  RGB-D CLEARANCE RESULT: {result['status']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

