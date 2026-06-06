"""Evaluate segmentation-based landmark extraction (Part B)."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from Trainer import (
    ORIG_H,
    ORIG_W,
    TARGET_SIZE,
    build_model,
    compute_mre_metrics,
    extract_landmarks_from_mask_array,
    get_device,
    scale_coords,
    unscale_coords,
)


def get_project_root() -> Path:
    """Return Muhammed_Anas_Research root."""
    return Path(__file__).resolve().parents[2]


def compute_sdr(all_errors, thresholds=(2, 2.5, 3, 4)):
    """Compute Success Detection Rate at given pixel thresholds."""
    flat = np.array(all_errors).flatten()
    return {t: float(100.0 * np.mean(flat < t)) for t in thresholds}


def compute_dice(pred, target):
    """Compute Dice coefficient between binary masks."""
    pred = pred.astype(bool).flatten()
    target = target.astype(bool).flatten()
    intersection = np.logical_and(pred, target).sum()
    return float(2.0 * intersection / (pred.sum() + target.sum() + 1e-6))


class EvalDataset(Dataset):
    """Dataset for segmentation inference."""

    def __init__(self, dataframe):
        self.df = dataframe.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = cv2.imread(row["image_path"], cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(row["mask_path"], cv2.IMREAD_GRAYSCALE)
        image = cv2.resize(image, (TARGET_SIZE, TARGET_SIZE))
        mask = cv2.resize(mask, (TARGET_SIZE, TARGET_SIZE))
        image = image.astype(np.float32) / 255.0
        gt_mask = (mask > 127).astype(np.float32)
        gt_lm = [
            (row["Ax"], row["Ay"]),
            (row["Bx"], row["By"]),
            (row["Cx"], row["Cy"]),
            (row["Dx"], row["Dy"]),
        ]
        return (
            torch.from_numpy(image).unsqueeze(0),
            gt_mask,
            gt_lm,
            row["image_id"],
            row["image_path"],
        )


def eval_collate(batch):
    """Collate batch without transposing landmark coordinate tuples."""
    images = torch.stack([item[0] for item in batch])
    gt_masks = torch.stack([torch.from_numpy(item[1]) for item in batch])
    gt_lms = [item[2] for item in batch]
    image_ids = [item[3] for item in batch]
    image_paths = [item[4] for item in batch]
    return images, gt_masks, gt_lms, image_ids, image_paths


def load_checkpoint(hypothesis, weights_dir, device):
    """Load segmentation model checkpoint."""
    weights_dir = Path(weights_dir)
    if hypothesis == "final":
        ckpt_path = weights_dir / "hypothesis_final_full_saved_model.pth"
    else:
        ckpt_path = weights_dir / f"hypothesis_{hypothesis}_full_saved_model.pth"

    if not ckpt_path.exists():
        available = sorted([p.name for p in weights_dir.glob("*.pth")]) if weights_dir.exists() else []
        msg = [
            f"Segmentation checkpoint not found: {ckpt_path}",
            f"Expected to find weights in: {weights_dir}",
        ]
        if available:
            msg.append("Available .pth files:")
            msg.extend([f"  - {name}" for name in available])
        else:
            msg.append("No .pth files were found in the weights directory.")
        raise FileNotFoundError("\n".join(msg))

    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_h = checkpoint.get("hypothesis", int(hypothesis) if hypothesis != "final" else 1)
    model = build_model(model_h).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, model_h


def draw_overlays(image_path, pred_mask, pred_lm, gt_lm, out_mask, out_lm):
    """Save mask and landmark overlay images."""
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    h, w = img.shape

    mask_vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    pred_resized = cv2.resize(pred_mask, (w, h))
    overlay = mask_vis.copy()
    overlay[pred_resized > 127] = [0, 255, 0]
    mask_out = cv2.addWeighted(mask_vis, 0.7, overlay, 0.3, 0)
    cv2.imwrite(str(out_mask), mask_out)

    lm_vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255)]
    names = ["A", "B", "C", "D"]
    for i, name in enumerate(names):
        if pred_lm:
            px, py = pred_lm[i]
            cv2.circle(lm_vis, (int(px), int(py)), 7, colors[i], 2)
        gx, gy = gt_lm[i]
        cv2.circle(lm_vis, (int(gx), int(gy)), 5, (255, 255, 255), 1)
    cv2.imwrite(str(out_lm), lm_vis)


def print_metrics_table(per_lm_mre, overall_mre, sdr_dict, mean_dice):
    """Print formatted metrics table."""
    print("\n" + "=" * 60)
    print("SEGMENTATION + LANDMARK METRICS (Part B)")
    print("=" * 60)
    print(f"Mean Dice (segmentation): {mean_dice:.4f}")
    print(f"\n{'Landmark':<12} {'MRE (px)':<12}")
    print("-" * 24)
    for name in ["A", "B", "C", "D"]:
        print(f"{name:<12} {per_lm_mre[name]:<12.3f}")
    print("-" * 24)
    print(f"{'Overall':<12} {overall_mre:<12.3f}")
    print("\nSuccess Detection Rate (SDR):")
    for thresh, val in sorted(sdr_dict.items()):
        print(f"  SDR@{thresh}px: {val:.2f}%")
    print("=" * 60)


def run_evaluation(hypothesis, split, weights_dir=None):
    """Run segmentation inference and landmark extraction."""
    project_root = get_project_root()
    weights_dir = (
        Path(weights_dir)
        if weights_dir is not None
        else project_root / "task_1_segmentation" / "Model_Weights"
    )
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

    out_dir = project_root / "outputs" / "part_b" / f"hypothesis_{hypothesis}"
    out_dir.mkdir(parents=True, exist_ok=True)

    per_lm = {"A": [], "B": [], "C": [], "D": []}
    all_errors = []
    dice_scores = []

    with torch.no_grad():
        for images, gt_masks, gt_lm, image_ids, image_paths in tqdm(loader, desc="Testing"):
            images = images.to(device)
            pred = model(images).cpu().numpy()[0, 0]
            pred_bin = (pred > 0.5).astype(np.uint8) * 255

            dice_scores.append(compute_dice(pred > 0.5, gt_masks.numpy()[0]))

            pred_mask_full = cv2.resize(pred_bin, (ORIG_W, ORIG_H))
            lm = extract_landmarks_from_mask_array(pred_mask_full)
            pred_lm = lm if lm else None

            if pred_lm:
                errs = compute_mre_metrics(pred_lm, gt_lm[0])
                for name in ["A", "B", "C", "D"]:
                    per_lm[name].append(errs[name])
                    all_errors.append(errs[name])

            draw_overlays(
                image_paths[0], pred_bin, pred_lm, gt_lm[0],
                out_dir / f"{image_ids[0]}_mask.png",
                out_dir / f"{image_ids[0]}_landmarks.png",
            )

    per_lm_mre = {k: float(np.mean(v)) if v else float("nan") for k, v in per_lm.items()}
    overall_mre = float(np.mean(all_errors)) if all_errors else float("nan")
    sdr_dict = compute_sdr(all_errors) if all_errors else {}
    mean_dice = float(np.mean(dice_scores))

    print_metrics_table(per_lm_mre, overall_mre, sdr_dict, mean_dice)
    print(f"\nOutputs saved to: {out_dir}")
    print(f"Model hypothesis used: {model_h}")


def main():
    """Entry point for segmentation testing."""
    parser = argparse.ArgumentParser(description="Test segmentation model")
    parser.add_argument(
        "--hypothesis", type=str, choices=["1", "2", "final"], required=True
    )
    parser.add_argument(
        "--split", type=str, choices=["val", "test"], default="test"
    )
    parser.add_argument(
        "--weights-dir", type=str, default=None,
        help="Optional directory containing segmentation checkpoint .pth files",
    )
    args = parser.parse_args()
    run_evaluation(args.hypothesis, args.split, args.weights_dir)


if __name__ == "__main__":
    main()
