"""Extract fetal head biometry landmarks from ellipse mask annotations."""

import csv
import math
import os
import random
import re
from pathlib import Path

import cv2
import numpy as np


def get_project_root() -> Path:
    """Return Muhammed_Anas_Research root (three levels above Assets/)."""
    return Path(__file__).resolve().parents[3]


def image_stem_to_mask_name(image_filename: str) -> str:
    """Map image filename to expected mask filename."""
    stem = Path(image_filename).stem
    return f"{stem}_Annotation.png"


def extract_landmarks_from_mask(mask_path: str) -> tuple:
    """
    Extract ellipse center, axes, angle and four landmark points A,B,C,D.

    Returns (cx, cy, minor, major, angle, Ax, Ay, Bx, By, Cx, Cy, Dx, Dy).
    """
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"Cannot read mask: {mask_path}")

    _, binary = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(
        binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    if not contours:
        raise ValueError(f"No contours found in {mask_path}")

    contour = max(contours, key=cv2.contourArea)
    if len(contour) < 5:
        raise ValueError(f"Contour too small for fitEllipse in {mask_path}")

    (cx, cy), (axis1, axis2), angle = cv2.fitEllipse(contour)
    minor = min(axis1, axis2)
    major = max(axis1, axis2)

    theta = math.radians(angle)
    a = major / 2.0
    b = minor / 2.0

    ax = cx + b * math.cos(theta + math.pi / 2)
    ay = cy + b * math.sin(theta + math.pi / 2)
    cx_pt = cx - b * math.cos(theta + math.pi / 2)
    cy_pt = cy - b * math.sin(theta + math.pi / 2)
    bx = cx + a * math.cos(theta)
    by = cy + a * math.sin(theta)
    dx = cx - a * math.cos(theta)
    dy = cy - a * math.sin(theta)

    return (cx, cy, minor, major, angle, ax, ay, bx, by, cx_pt, cy_pt, dx, dy)


def draw_ellipse_from_params(img, cx, cy, minor, major, angle, color=(0, 255, 0)):
    """Draw fitted ellipse on image."""
    center = (int(round(cx)), int(round(cy)))
    axes = (int(round(minor / 2)), int(round(major / 2)))
    if axes[0] > axes[1]:
        axes = (axes[1], axes[0])
        angle = angle + 90
    cv2.ellipse(img, center, axes, angle, 0, 360, color, 2)


def visualize_sample(
    image_path: str,
    landmarks: dict,
    ellipse_params: tuple,
    output_path: str,
) -> None:
    """Save visualization with ellipse and colored landmark dots."""
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return

    vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    cx, cy, minor, major, angle = ellipse_params
    draw_ellipse_from_params(vis, cx, cy, minor, major, angle)

    colors = {
        "A": (0, 0, 255),
        "B": (0, 255, 0),
        "C": (255, 0, 0),
        "D": (0, 255, 255),
    }
    for name, (x, y) in landmarks.items():
        cv2.circle(vis, (int(round(x)), int(round(y))), 6, colors[name], -1)
        cv2.putText(
            vis, name, (int(round(x)) + 8, int(round(y)) - 8),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, colors[name], 2,
        )

    cv2.imwrite(output_path, vis)


def is_primary_hc_image(filename: str) -> bool:
    """Accept only {id}_HC.png (exclude _2HC, _3HC, _4HC variants)."""
    stem = Path(filename).stem
    return bool(re.match(r"^\d+_HC$", stem))


def match_image_mask_pairs(images_dir: Path, masks_dir: Path) -> list:
    """Match image/mask pairs by HC annotation naming convention."""
    image_files = sorted(
        f for f in os.listdir(images_dir)
        if f.lower().endswith(".png")
        and f.lower() != "desktop.ini"
        and is_primary_hc_image(f)
    )
    mask_set = {
        f for f in os.listdir(masks_dir)
        if f.lower().endswith(".png") and f.lower() != "desktop.ini"
    }

    pairs = []
    for img_name in image_files:
        mask_name = image_stem_to_mask_name(img_name)
        if mask_name not in mask_set:
            continue
        img_path = images_dir / img_name
        mask_path = masks_dir / mask_name
        image_id = Path(img_name).stem
        pairs.append((image_id, str(img_path), str(mask_path)))

    return pairs


def main() -> None:
    """Scan images/masks, extract landmarks, save CSV and visualizations."""
    project_root = get_project_root()
    images_dir = project_root / "data" / "images"
    masks_dir = project_root / "data" / "masks"
    output_csv = project_root / "data" / "landmarks.csv"
    viz_dir = project_root / "data" / "viz_check"

    if not images_dir.exists():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")
    if not masks_dir.exists():
        raise FileNotFoundError(f"Masks directory not found: {masks_dir}")

    viz_dir.mkdir(parents=True, exist_ok=True)

    pairs = match_image_mask_pairs(images_dir, masks_dir)
    print(f"Found {len(pairs)} valid image-mask pairs.")

    rows = []
    viz_samples = []

    for image_id, img_path, mask_path in pairs:
        try:
            result = extract_landmarks_from_mask(mask_path)
            cx, cy, minor, major, angle = result[:5]
            ax, ay, bx, by, cx_pt, cy_pt, dx, dy = result[5:]
            rows.append({
                "image_id": image_id,
                "image_path": img_path,
                "mask_path": mask_path,
                "Ax": round(ax, 2),
                "Ay": round(ay, 2),
                "Bx": round(bx, 2),
                "By": round(by, 2),
                "Cx": round(cx_pt, 2),
                "Cy": round(cy_pt, 2),
                "Dx": round(dx, 2),
                "Dy": round(dy, 2),
            })
            viz_samples.append({
                "image_id": image_id,
                "image_path": img_path,
                "landmarks": {
                    "A": (ax, ay), "B": (bx, by),
                    "C": (cx_pt, cy_pt), "D": (dx, dy),
                },
                "ellipse": (cx, cy, minor, major, angle),
            })
        except ValueError as exc:
            print(f"Skipping {image_id}: {exc}")

    fieldnames = [
        "image_id", "image_path", "mask_path",
        "Ax", "Ay", "Bx", "By", "Cx", "Cy", "Dx", "Dy",
    ]
    with open(output_csv, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved {len(rows)} rows to {output_csv}")

    random.seed(42)
    sample_count = min(5, len(viz_samples))
    for sample in random.sample(viz_samples, sample_count):
        out_name = f"{sample['image_id']}_viz.png"
        visualize_sample(
            sample["image_path"],
            sample["landmarks"],
            sample["ellipse"],
            str(viz_dir / out_name),
        )
        print(f"Saved visualization: {viz_dir / out_name}")

    if rows:
        sample_029 = next((r for r in rows if r["image_id"] == "029_HC"), None)
        if sample_029:
            print("\nSample landmarks for 029_HC.png:")
            for key in ["Ax", "Ay", "Bx", "By", "Cx", "Cy", "Dx", "Dy"]:
                print(f"  {key}: {sample_029[key]}")


if __name__ == "__main__":
    main()
