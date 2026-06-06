"""Evaluate heatmap-based landmark detection models (Part A)."""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from Trainer import (
    NUM_LANDMARKS,
    ORIG_H,
    ORIG_W,
    TARGET_SIZE,
    build_model,
    compute_mre_metrics,
    compute_sdr,
    get_device,
    heatmap_to_coord,
    unscale_coords,
)


def get_project_root() -> Path:
    """Return Muhammed_Anas_Research root."""
    return Path(__file__).resolve().parents[2]


class EvalDataset(Dataset):
    """Minimal dataset for inference without heatmap generation."""

    def __init__(self, dataframe):
        self.df = dataframe.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = cv2.imread(row["image_path"], cv2.IMREAD_GRAYSCALE)
        image = cv2.resize(image, (TARGET_SIZE, TARGET_SIZE))
        image = image.astype(np.float32) / 255.0
        gt = [
            (row["Ax"], row["Ay"]),
            (row["Bx"], row["By"]),
            (row["Cx"], row["Cy"]),
            (row["Dx"], row["Dy"]),
        ]
        return (
            torch.from_numpy(image).unsqueeze(0),
            gt,
            row["image_id"],
            row["image_path"],
        )


def eval_collate(batch):
    """Collate batch without transposing landmark coordinate tuples."""
    images = torch.stack([item[0] for item in batch])
    gts = [item[1] for item in batch]
    image_ids = [item[2] for item in batch]
    image_paths = [item[3] for item in batch]
    return images, gts, image_ids, image_paths


def load_checkpoint(hypothesis, weights_dir, device):
    """Load model weights for given hypothesis."""
    if hypothesis == "final":
        ckpt_path = weights_dir / "hypothesis_final_full_saved_model.pth"
    else:
        ckpt_path = weights_dir / f"hypothesis_{hypothesis}_full_saved_model.pth"

    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    if "hypothesis" in checkpoint:
        model_h = checkpoint["hypothesis"]
    else:
        model_h = int(hypothesis) if hypothesis != "final" else 1

    model = build_model(model_h).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, model_h


def draw_overlay(image_path, pred_coords, gt_coords, output_path):
    """Save ultrasound overlay with predicted and GT landmarks."""
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    names = ["A", "B", "C", "D"]
    pred_colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255)]
    for i, name in enumerate(names):
        px, py = pred_coords[i]
        gx, gy = gt_coords[i]
        cv2.circle(vis, (int(px), int(py)), 7, pred_colors[i], 2)
        cv2.circle(vis, (int(gx), int(gy)), 5, (255, 255, 255), 1)
        cv2.putText(
            vis, f"P{name}", (int(px) + 5, int(py) - 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, pred_colors[i], 1,
        )
    cv2.imwrite(str(output_path), vis)


def print_metrics_table(per_lm_mre, overall_mre, sdr_dict):
    """Print formatted metrics table."""
    print("\n" + "=" * 60)
    print("LANDMARK DETECTION METRICS (Part A)")
    print("=" * 60)
    print(f"{'Landmark':<12} {'MRE (px)':<12}")
    print("-" * 24)
    for name in ["A", "B", "C", "D"]:
        print(f"{name:<12} {per_lm_mre[name]:<12.3f}")
    print("-" * 24)
    print(f"{'Overall':<12} {overall_mre:<12.3f}")
    print("\nSuccess Detection Rate (SDR):")
    for thresh, val in sorted(sdr_dict.items()):
        print(f"  SDR@{thresh}px: {val:.2f}%")
    print("=" * 60)


def run_evaluation(hypothesis, split):
    """Run inference and compute metrics for specified split."""
    project_root = get_project_root()
    weights_dir = project_root / "task_1_landmark" / "Model_Weights"
    csv_path = project_root / "data" / "landmarks.csv"
    splits_path = project_root / "data" / "splits.json"

    with open(splits_path, "r", encoding="utf-8") as f:
        splits = json.load(f)

    df = pd.read_csv(csv_path)
    eval_df = df[df["image_id"].isin(splits[split])]
    loader = DataLoader(
        EvalDataset(eval_df), batch_size=1, shuffle=False, collate_fn=eval_collate
    )

    device = get_device()
    model, model_h = load_checkpoint(hypothesis, weights_dir, device)

    out_dir = project_root / "outputs" / "part_a" / f"hypothesis_{hypothesis}"
    out_dir.mkdir(parents=True, exist_ok=True)

    per_lm = {"A": [], "B": [], "C": [], "D": []}
    all_errors = []

    with torch.no_grad():
        for images, gt, image_ids, image_paths in tqdm(loader, desc="Testing"):
            images = images.to(device)
            preds = model(images).cpu().numpy()[0]

            pred_coords = []
            for i in range(NUM_LANDMARKS):
                px, py = heatmap_to_coord(preds[i])
                px, py = unscale_coords(px, py)
                pred_coords.append((px, py))

            errs = compute_mre_metrics(pred_coords, gt[0])
            for name in ["A", "B", "C", "D"]:
                per_lm[name].append(errs[name])
                all_errors.append(errs[name])

            draw_overlay(
                image_paths[0], pred_coords, gt[0],
                out_dir / f"{image_ids[0]}_overlay.png"
            )

    per_lm_mre = {k: float(np.mean(v)) for k, v in per_lm.items()}
    overall_mre = float(np.mean(all_errors))
    sdr_dict = compute_sdr(all_errors)

    print_metrics_table(per_lm_mre, overall_mre, sdr_dict)
    print(f"\nOverlays saved to: {out_dir}")
    print(f"Model hypothesis used: {model_h}")


def main():
    """Entry point for landmark testing."""
    parser = argparse.ArgumentParser(description="Test landmark detection model")
    parser.add_argument(
        "--hypothesis", type=str, choices=["1", "2", "3", "final"], required=True
    )
    parser.add_argument(
        "--split", type=str, choices=["val", "test"], default="test"
    )
    args = parser.parse_args()
    run_evaluation(args.hypothesis, args.split)


if __name__ == "__main__":
    main()
