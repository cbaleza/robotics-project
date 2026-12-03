#!/usr/bin/env python3

import argparse
import math
import xml.etree.ElementTree as ET
from pathlib import Path


# Reference pedestrian corridor in world coordinates.
# These are project reference dimensions, not a claim of code compliance.
CORRIDOR = {
    "x_min": 0.5,
    "x_max": 3.0,
    "y_min": -0.55,
    "y_max": 0.55,
    "z_min": 0.006,
    "z_max": 1.98,
}

SUPPORTED_ROTATION_TOLERANCE = 1e-6


def parse_pose(pose_text):
    """Parse an SDF pose: x y z roll pitch yaw."""
    if not pose_text:
        return [0.0] * 6

    values = [float(value) for value in pose_text.split()]

    if len(values) != 6:
        raise ValueError(f"Expected 6 pose values, received: {pose_text}")

    return values


def has_rotation(pose):
    """Return True if the pose contains a non-zero rotation."""
    return any(
        abs(angle) > SUPPORTED_ROTATION_TOLERANCE
        for angle in pose[3:]
    )


def calculate_box_bounds(center, size):
    """Calculate axis-aligned bounds for an unrotated box."""
    half = [dimension / 2.0 for dimension in size]

    return {
        "x_min": center[0] - half[0],
        "x_max": center[0] + half[0],
        "y_min": center[1] - half[1],
        "y_max": center[1] + half[1],
        "z_min": center[2] - half[2],
        "z_max": center[2] + half[2],
    }


def intervals_overlap(a_min, a_max, b_min, b_max):
    """Check whether two closed intervals overlap."""
    return a_min <= b_max and a_max >= b_min


def boxes_intersect(first, second):
    """Check whether two axis-aligned 3D boxes intersect."""
    return (
        intervals_overlap(
            first["x_min"], first["x_max"],
            second["x_min"], second["x_max"]
        )
        and intervals_overlap(
            first["y_min"], first["y_max"],
            second["y_min"], second["y_max"]
        )
        and intervals_overlap(
            first["z_min"], first["z_max"],
            second["z_min"], second["z_max"]
        )
    )


def assess_sdf(sdf_path):
    """Assess SDF collision boxes against the reference corridor."""
    path = Path(sdf_path)

    if not path.is_file():
        raise FileNotFoundError(f"SDF file not found: {path}")

    root = ET.parse(path).getroot()
    world = root.find("world")

    if world is None:
        raise ValueError("SDF file does not contain a world element.")

    results = []
    unresolved = []

    for model in world.findall("model"):
        model_name = model.get("name", "unnamed_model")

        # The ground plane is not a projecting obstacle.
        if model_name == "ground_plane":
            continue

        model_pose = parse_pose(model.findtext("pose"))

        for link in model.findall("link"):
            link_name = link.get("name", "unnamed_link")

            for collision in link.findall("collision"):
                collision_name = collision.get("name", "unnamed_collision")
                geometry = collision.find("geometry")

                if geometry is None:
                    unresolved.append(
                        f"{model_name}/{link_name}/{collision_name}: "
                        "missing geometry"
                    )
                    continue

                box = geometry.find("box")

                if box is None:
                    # This implementation intentionally supports boxes only.
                    unresolved.append(
                        f"{model_name}/{link_name}/{collision_name}: "
                        "unsupported collision geometry"
                    )
                    continue

                size_text = box.findtext("size")

                if not size_text:
                    unresolved.append(
                        f"{model_name}/{link_name}/{collision_name}: "
                        "box has no size"
                    )
                    continue

                size = [float(value) for value in size_text.split()]

                if len(size) != 3 or any(value <= 0 for value in size):
                    unresolved.append(
                        f"{model_name}/{link_name}/{collision_name}: "
                        "invalid box dimensions"
                    )
                    continue

                collision_pose = parse_pose(collision.findtext("pose"))

                # This implementation supports unrotated model and collision
                # poses. It does not approximate rotated boxes.
                if has_rotation(model_pose) or has_rotation(collision_pose):
                    unresolved.append(
                        f"{model_name}/{link_name}/{collision_name}: "
                        "rotated box is not supported"
                    )
                    continue

                center = [
                    model_pose[i] + collision_pose[i]
                    for i in range(3)
                ]

                bounds = calculate_box_bounds(center, size)
                intersects = boxes_intersect(bounds, CORRIDOR)

                results.append({
                    "model": model_name,
                    "link": link_name,
                    "collision": collision_name,
                    "center": center,
                    "size": size,
                    "bounds": bounds,
                    "intersects": intersects,
                })

    if unresolved:
        status = "UNRESOLVED"
    elif any(result["intersects"] for result in results):
        status = "BLOCKED"
    elif results:
        status = "CLEAR"
    else:
        status = "UNRESOLVED"

    return status, results, unresolved


def main():
    parser = argparse.ArgumentParser(
        description="Assess SDF collision geometry against the reference corridor."
    )
    parser.add_argument(
        "--sdf",
        required=True,
        help="Path to the SDF world file."
    )
    args = parser.parse_args()

    try:
        status, results, unresolved = assess_sdf(args.sdf)
    except (OSError, ValueError, ET.ParseError) as error:
        print(f"ASSESSMENT ERROR: {error}")
        return 1

    print(f"\nSDF: {args.sdf}")
    print("Reference corridor:")
    print(f"  X: {CORRIDOR['x_min']} to {CORRIDOR['x_max']} m")
    print(f"  Y: {CORRIDOR['y_min']} to {CORRIDOR['y_max']} m")
    print(f"  Z: {CORRIDOR['z_min']} to {CORRIDOR['z_max']} m")

    for result in results:
        print(f"\nCollision: {result['model']}/{result['link']}/{result['collision']}")
        print(f"  Center: {result['center']}")
        print(f"  Size:   {result['size']}")
        print(f"  Bounds: {result['bounds']}")
        print(f"  Corridor intersection: {'YES' if result['intersects'] else 'NO'}")

    for item in unresolved:
        print(f"\nUNRESOLVED GEOMETRY: {item}")

    print(f"\nCLEARANCE RESULT: {status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
