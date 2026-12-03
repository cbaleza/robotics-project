import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np


VALID_LABELS = {
    "SUFFICIENT_VIEW",
    "ADDITIONAL_VIEW_REQUIRED",
}

POSE_TOLERANCE_RAD = 1e-3


def read_csv(path):
    with open(path, newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows, fields):
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_joint_pose(row):
    names = json.loads(row["joint_names"])
    positions = json.loads(row["joint_positions_rad"])

    if len(names) != len(positions):
        raise ValueError("Joint names and positions have different lengths.")

    pose = dict(zip(names, positions))

    required = [f"joint_{i}" for i in range(1, 7)]

    if any(name not in pose for name in required):
        raise ValueError("Missing one or more of the six arm joints.")

    values = np.array([pose[name] for name in required], dtype=float)

    if not np.all(np.isfinite(values)):
        raise ValueError("Joint pose contains non-finite values.")

    return values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run-dir",
        required=True,
        help="Directory containing captures.csv, rgb/, and depth/.",
    )
    args = parser.parse_args()

    run_dir = Path(args.run_dir).expanduser().resolve()
    captures_path = run_dir / "captures.csv"
    labels_path = run_dir / "labels.csv"

    if not captures_path.is_file():
        raise FileNotFoundError(captures_path)

    captures = read_csv(captures_path)

    if not captures:
        raise RuntimeError("No capture records found.")

    template_path = run_dir / "labels_template.csv"

    if not template_path.exists():
        template = [
            {
                "capture_id": row["capture_id"],
                "verified_label": "",
                "reviewer_notes": "",
            }
            for row in captures
        ]

        write_csv(
            template_path,
            template,
            ["capture_id", "verified_label", "reviewer_notes"],
        )

        print(f"Created annotation template: {template_path}")

    labels = {}

    if labels_path.exists():
        for row in read_csv(labels_path):
            capture_id = row["capture_id"]
            label = row["verified_label"].strip()

            if capture_id in labels:
                raise ValueError(
                    f"Duplicate annotation for {capture_id}."
                )

            if label and label not in VALID_LABELS:
                raise ValueError(
                    f"Invalid label for {capture_id}: {label}"
                )

            if label:
                labels[capture_id] = label

    audit = []
    manifest = []
    accepted_poses = {}

    for row in captures:
        capture_id = row["capture_id"]
        reasons = []

        rgb_path = Path(row["rgb_path"])
        depth_path = Path(row["depth_path"])

        if not rgb_path.is_absolute():
            rgb_path = run_dir / rgb_path

        if not depth_path.is_absolute():
            depth_path = run_dir / depth_path

        rgb = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)

        if rgb is None:
            reasons.append("RGB_FILE_MISSING_OR_UNREADABLE")

        try:
            depth = np.load(depth_path, allow_pickle=False)
        except Exception:
            depth = None
            reasons.append("DEPTH_FILE_MISSING_OR_UNREADABLE")

        if depth is not None:
            if depth.ndim != 2:
                reasons.append("DEPTH_NOT_SINGLE_CHANNEL")
            elif rgb is not None and rgb.shape[:2] != depth.shape:
                reasons.append("RGB_DEPTH_DIMENSION_MISMATCH")
            else:
                valid = np.isfinite(depth) & (depth > 0)

                if not np.any(valid):
                    reasons.append("NO_VALID_DEPTH_PIXELS")

        try:
            pose = load_joint_pose(row)
        except Exception as error:
            pose = None
            reasons.append(f"INVALID_JOINT_METADATA: {error}")

        label = labels.get(capture_id)

        if label is None:
            reasons.append("LABEL_NOT_VERIFIED")

        duplicate_of = ""

        if pose is not None:
            scene_id = row["scene_id"]

            for previous_id, previous_pose in accepted_poses.get(
                scene_id, []
            ):
                if np.max(np.abs(pose - previous_pose)) <= POSE_TOLERANCE_RAD:
                    duplicate_of = previous_id
                    reasons.append(f"DUPLICATE_POSE_OF_{previous_id}")
                    break

        if not reasons and pose is not None:
            accepted_poses.setdefault(row["scene_id"], []).append(
                (capture_id, pose)
            )

            manifest.append({
                "capture_id": capture_id,
                "scene_id": row["scene_id"],
                "viewpoint_id": row["viewpoint_id"],
                "object_id": row["object_id"],
                "label": label,
                "rgb_path": str(rgb_path),
                "depth_path": str(depth_path),
                "joint_positions_rad": json.dumps(pose.tolist()),
            })

        audit.append({
            "capture_id": capture_id,
            "scene_id": row["scene_id"],
            "viewpoint_id": row["viewpoint_id"],
            "verified_label": label or "",
            "duplicate_of": duplicate_of,
            "status": "ACCEPTED" if not reasons else "EXCLUDED",
            "reasons": "; ".join(reasons),
        })

    write_csv(
        run_dir / "dataset_audit.csv",
        audit,
        [
            "capture_id",
            "scene_id",
            "viewpoint_id",
            "verified_label",
            "duplicate_of",
            "status",
            "reasons",
        ],
    )

    write_csv(
        run_dir / "manifest.csv",
        manifest,
        [
            "capture_id",
            "scene_id",
            "viewpoint_id",
            "object_id",
            "label",
            "rgb_path",
            "depth_path",
            "joint_positions_rad",
        ],
    )

    print("\nDATASET AUDIT")
    print(f"Run directory: {run_dir}")
    print(f"Total captures: {len(captures)}")
    print(f"Verified labels: {len(labels)}")
    print(f"Accepted captures: {len(manifest)}")
    print(f"Excluded captures: {len(captures) - len(manifest)}")

    scenes = sorted({row["scene_id"] for row in manifest})
    classes = sorted({row["label"] for row in manifest})

    print(f"Scenes represented: {len(scenes)}")
    print(f"Labels represented: {classes}")

    for label in sorted(VALID_LABELS):
        count = sum(row["label"] == label for row in manifest)
        print(f"  {label}: {count}")

    print("\nGenerated:")
    print(f"  {run_dir / 'labels_template.csv'}")
    print(f"  {run_dir / 'dataset_audit.csv'}")
    print(f"  {run_dir / 'manifest.csv'}")

    if len(scenes) < 3:
        print(
            "\nTRAINING BLOCKED: at least three distinct scenes "
            "are needed for scene-based train/validation/test splits."
        )

    if len(classes) < 2:
        print(
            "TRAINING BLOCKED: both classification labels "
            "must be represented."
        )


if __name__ == "__main__":
    main()
