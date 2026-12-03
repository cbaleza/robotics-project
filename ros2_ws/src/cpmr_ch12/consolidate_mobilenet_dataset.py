#!/usr/bin/env python3

import csv
import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path("~/CPMR3/ros2_ws/experiment_data").expanduser()

OUTPUT = ROOT / "mobilenet_consolidated_001"

VALID_LABELS = {
    "SUFFICIENT_VIEW",
    "ADDITIONAL_VIEW_REQUIRED",
}

# Explicit correction supplied by the user.
LABEL_OVERRIDES = {
    ("mobilenet_dataset_001", "frame_000002"):
        "ADDITIONAL_VIEW_REQUIRED",
}


def read_csv(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows, fields):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def resolve_path(run_dir, value):
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = run_dir / path
    return path.resolve()


def validate_capture(run_dir, capture):
    rgb_path = resolve_path(run_dir, capture["rgb_path"])
    depth_path = resolve_path(run_dir, capture["depth_path"])

    if not rgb_path.is_file():
        raise ValueError(f"Missing RGB file: {rgb_path}")

    if not depth_path.is_file():
        raise ValueError(f"Missing depth file: {depth_path}")

    rgb = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
    if rgb is None:
        raise ValueError(f"Unreadable RGB file: {rgb_path}")

    depth = np.load(depth_path, allow_pickle=False)

    if depth.ndim != 2:
        raise ValueError(f"Depth is not single-channel: {depth_path}")

    if rgb.shape[:2] != depth.shape:
        raise ValueError(
            f"RGB/depth dimensions differ for {capture['capture_id']}"
        )

    valid = np.isfinite(depth) & (depth > 0)
    if not np.any(valid):
        raise ValueError(f"No valid depth pixels: {depth_path}")

    json.loads(capture["joint_names"])
    positions = json.loads(capture["joint_positions_rad"])

    if len(positions) != 6 or not np.all(np.isfinite(positions)):
        raise ValueError(
            f"Invalid six-joint metadata: {capture['capture_id']}"
        )

    return rgb_path, depth_path


def main():
    if OUTPUT.exists():
        raise FileExistsError(
            f"Output already exists; refusing to overwrite: {OUTPUT}"
        )

    records = []
    audit_rows = []
    errors = []

    source_dirs = sorted(
        p for p in ROOT.glob("mobilenet_*")
        if p.is_dir() and p != OUTPUT
    )

    for run_dir in source_dirs:
        captures_path = run_dir / "captures.csv"
        audit_path = run_dir / "dataset_audit.csv"

        if not captures_path.is_file() or not audit_path.is_file():
            continue

        captures = read_csv(captures_path)
        audit = read_csv(audit_path)

        capture_map = {
            row["capture_id"]: row for row in captures
        }

        for audit_row in audit:
            capture_id = audit_row["capture_id"]
            key = (run_dir.name, capture_id)

            if audit_row["status"] != "ACCEPTED":
                audit_rows.append({
                    "source_run": run_dir.name,
                    "capture_id": capture_id,
                    "status": "EXCLUDED",
                    "label": "",
                    "reason": audit_row.get("reasons", ""),
                })
                continue

            if capture_id not in capture_map:
                errors.append(
                    f"{run_dir.name}/{capture_id}: "
                    "accepted audit record has no capture record"
                )
                continue

            capture = capture_map[capture_id]

            label = LABEL_OVERRIDES.get(
                key,
                audit_row.get("verified_label", "").strip()
            )

            if label not in VALID_LABELS:
                errors.append(
                    f"{run_dir.name}/{capture_id}: invalid or missing label"
                )
                continue

            try:
                rgb_path, depth_path = validate_capture(
                    run_dir, capture
                )
            except Exception as error:
                errors.append(
                    f"{run_dir.name}/{capture_id}: {error}"
                )
                continue

            records.append({
                "source_run": run_dir.name,
                "capture_id": capture_id,
                "scene_id": capture["scene_id"],
                "scene_group": capture["scene_id"],
                "viewpoint_id": capture["viewpoint_id"],
                "object_id": capture.get("object_id", ""),
                "label": label,
                "rgb_path": str(rgb_path),
                "depth_path": str(depth_path),
                "valid_depth_fraction":
                    capture.get("valid_depth_fraction", ""),
                "joint_positions_rad":
                    capture["joint_positions_rad"],
            })

            audit_rows.append({
                "source_run": run_dir.name,
                "capture_id": capture_id,
                "status": "ACCEPTED",
                "label": label,
                "reason": (
                    "USER_LABEL_CORRECTION"
                    if key in LABEL_OVERRIDES
                    else "SOURCE_AUDIT_ACCEPTED"
                ),
            })

    if errors:
        print("CONSOLIDATION STOPPED. No output was created.")
        for error in errors:
            print("ERROR:", error)
        return 1

    if not records:
        print("No accepted captures were found.")
        return 1

    OUTPUT.mkdir(parents=True)

    manifest_fields = [
        "source_run",
        "capture_id",
        "scene_id",
        "scene_group",
        "viewpoint_id",
        "object_id",
        "label",
        "rgb_path",
        "depth_path",
        "valid_depth_fraction",
        "joint_positions_rad",
    ]

    write_csv(
        OUTPUT / "manifest.csv",
        records,
        manifest_fields,
    )

    write_csv(
        OUTPUT / "consolidation_audit.csv",
        audit_rows,
        ["source_run", "capture_id", "status", "label", "reason"],
    )

    scenes = sorted({r["scene_group"] for r in records})
    classes = sorted({r["label"] for r in records})

    print("\nCONSOLIDATED DATASET")
    print("Output:", OUTPUT)
    print("Accepted captures:", len(records))
    print("Distinct scenes:", len(scenes))
    print("Scenes:", ", ".join(scenes))

    for label in sorted(VALID_LABELS):
        count = sum(r["label"] == label for r in records)
        print(f"{label}: {count}")

    print("\nRecords by scene:")
    for scene in scenes:
        subset = [r for r in records if r["scene_group"] == scene]
        counts = {
            label: sum(r["label"] == label for r in subset)
            for label in sorted(VALID_LABELS)
        }
        print(f"  {scene}: {len(subset)} captures, {counts}")

    print("\nCreated:")
    print(" ", OUTPUT / "manifest.csv")
    print(" ", OUTPUT / "consolidation_audit.csv")
    print("\nOriginal experiment directories were not modified.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
