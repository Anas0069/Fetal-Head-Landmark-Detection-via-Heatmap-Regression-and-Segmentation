"""Train heatmap-based fetal head landmark detection models (Part A)."""

import argparse
import copy
import json
import math
import os
import shutil
import sys
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from tqdm import tqdm

torch.manual_seed(42)
np.random.seed(42)

ORIG_W, ORIG_H = 800, 540
TARGET_SIZE = 256
SIGMA = 10
NUM_LANDMARKS = 4
BATCH_SIZE = 4
EPOCHS = 100
LR = 1e-3
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 4
PIN_MEMORY = True


def get_project_root() -> Path:
    """Return Muhammed_Anas_Research root."""
    return Path(__file__).resolve().parents[2]


def scale_coords(x, y):
    """Scale landmark from original image size to TARGET_SIZE."""
    sx = TARGET_SIZE / ORIG_W
    sy = TARGET_SIZE / ORIG_H
    return x * sx, y * sy


def unscale_coords(x, y):
    """Scale landmark from TARGET_SIZE back to original image size."""
    sx = ORIG_W / TARGET_SIZE
    sy = ORIG_H / TARGET_SIZE
    return x * sx, y * sy


def generate_gaussian_heatmap(h, w, cx, cy, sigma=SIGMA):
    """Generate a 2D Gaussian heatmap centered at (cx, cy)."""
    x = np.arange(0, w, dtype=np.float32)
    y = np.arange(0, h, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)
    heatmap = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2))
    return heatmap


def heatmap_to_coord(heatmap):
    """Extract (x, y) from heatmap via argmax."""
    flat_idx = int(np.argmax(heatmap))
    y, x = divmod(flat_idx, heatmap.shape[1])
    return float(x), float(y)


def compute_mre_metrics(pred_coords, gt_coords):
    """Compute per-landmark and overall MRE."""
    names = ["A", "B", "C", "D"]
    errors = {}
    all_errs = []
    for i, name in enumerate(names):
        px, py = pred_coords[i]
        gx, gy = gt_coords[i]
        err = math.sqrt((px - gx) ** 2 + (py - gy) ** 2)
        errors[name] = err
        all_errs.append(err)
    errors["overall"] = float(np.mean(all_errs))
    return errors


def compute_sdr(all_errors, thresholds=(2, 2.5, 3, 4)):
    """Compute Success Detection Rate at given pixel thresholds."""
    flat = np.array(all_errors).flatten()
    return {t: float(100.0 * np.mean(flat < t)) for t in thresholds}


class LandmarkDataset(Dataset):
    """Dataset for heatmap regression landmark detection."""

    def __init__(self, dataframe, augment=False):
        self.df = dataframe.reset_index(drop=True)
        self.augment = augment
        self.train_transform = A.Compose(
            [
                A.HorizontalFlip(p=0.5),
                A.Rotate(limit=15, border_mode=cv2.BORDER_CONSTANT, p=0.5),
                A.RandomBrightnessContrast(
                    brightness_limit=0.2, contrast_limit=0.2, p=0.5
                ),
            ],
            keypoint_params=A.KeypointParams(format="xy", remove_invisible=False),
        )

    def __len__(self):
        return len(self.df)

    def _load_landmarks(self, row):
        return [
            (row["Ax"], row["Ay"]),
            (row["Bx"], row["By"]),
            (row["Cx"], row["Cy"]),
            (row["Dx"], row["Dy"]),
        ]

    def _apply_augmentations(self, image, landmarks):
        keypoints = np.array(
            [scale_coords(x, y) for x, y in landmarks], dtype=np.float32
        )
        transformed = self.train_transform(
            image=image, keypoints=keypoints
        )
        aug_image = transformed["image"]
        aug_kps = transformed["keypoints"]
        aug_landmarks = [
            unscale_coords(float(kp[0]), float(kp[1])) for kp in aug_kps
        ]
        return aug_image, aug_landmarks

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = cv2.imread(row["image_path"], cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(row["image_path"])

        image = cv2.resize(image, (TARGET_SIZE, TARGET_SIZE))
        landmarks = self._load_landmarks(row)

        if self.augment:
            image, landmarks = self._apply_augmentations(image, landmarks)

        image = image.astype(np.float32) / 255.0
        heatmaps = np.zeros((NUM_LANDMARKS, TARGET_SIZE, TARGET_SIZE), dtype=np.float32)
        for i, (lx, ly) in enumerate(landmarks):
            sx, sy = scale_coords(lx, ly)
            heatmaps[i] = generate_gaussian_heatmap(
                TARGET_SIZE, TARGET_SIZE, sx, sy, SIGMA
            )

        image_tensor = torch.from_numpy(image).unsqueeze(0)
        heatmap_tensor = torch.from_numpy(heatmaps)
        return image_tensor, heatmap_tensor, row["image_id"]


def create_splits(csv_path, splits_path, seed=42):
    """Create fixed 70/15/15 train/val/test split."""
    if splits_path.exists():
        with open(splits_path, "r", encoding="utf-8") as f:
            return json.load(f)

    df = pd.read_csv(csv_path)
    ids = df["image_id"].tolist()
    rng = np.random.RandomState(seed)
    rng.shuffle(ids)

    n = len(ids)
    n_train = int(0.70 * n)
    n_val = int(0.15 * n)

    splits = {
        "train": ids[:n_train],
        "val": ids[n_train:n_train + n_val],
        "test": ids[n_train + n_val:],
    }
    splits_path.parent.mkdir(parents=True, exist_ok=True)
    with open(splits_path, "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2)
    return splits


class ConvBlock(nn.Module):
    """Conv-BN-ReLU block."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UpBlock(nn.Module):
    """Bilinear upsample + conv block for U-Net decoder."""

    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch + skip_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class UNetHeatmapResNet34(nn.Module):
    """Hypothesis 1: U-Net heatmap regression with ResNet34 encoder."""

    def __init__(self, num_landmarks=NUM_LANDMARKS):
        super().__init__()
        resnet = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
        old_conv = resnet.conv1
        resnet.conv1 = nn.Conv2d(
            1, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        with torch.no_grad():
            resnet.conv1.weight.copy_(old_conv.weight.mean(dim=1, keepdim=True))

        self.enc0 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu)
        self.enc1 = nn.Sequential(resnet.maxpool, resnet.layer1)
        self.enc2 = resnet.layer2
        self.enc3 = resnet.layer3
        self.enc4 = resnet.layer4

        self.up3 = UpBlock(512, 256, 256)
        self.up2 = UpBlock(256, 128, 128)
        self.up1 = UpBlock(128, 64, 64)
        self.up0 = UpBlock(64, 64, 32)
        self.out_conv = nn.Conv2d(32, num_landmarks, kernel_size=1)

    def forward(self, x):
        s0 = self.enc0(x)
        s1 = self.enc1(s0)
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        s4 = self.enc4(s3)

        x = self.up3(s4, s3)
        x = self.up2(x, s2)
        x = self.up1(x, s1)
        x = self.up0(x, s0)
        x = F.interpolate(
            x, size=(TARGET_SIZE, TARGET_SIZE),
            mode="bilinear", align_corners=False
        )
        return self.out_conv(x)


class SpatialConfigurationNet(nn.Module):
    """Hypothesis 2: Spatial Configuration Network (Payer et al., MICCAI 2016)."""

    def __init__(self, num_landmarks=NUM_LANDMARKS):
        super().__init__()
        self.num_landmarks = num_landmarks
        self.appearance = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, num_landmarks, 3, padding=1),
        )
        self.spatial_kernels = nn.ModuleList([
            nn.ModuleList([
                nn.Conv2d(1, 1, 11, padding=5, bias=False)
                for _ in range(num_landmarks)
            ])
            for _ in range(num_landmarks)
        ])

    def forward(self, x):
        h_app = self.appearance(x)
        h_final = []
        for i in range(self.num_landmarks):
            h_acc = 0
            for j in range(self.num_landmarks):
                h_j = h_app[:, j:j + 1, :, :]
                h_trans = self.spatial_kernels[i][j](h_j)
                h_acc = h_acc + h_trans
            h_final.append(h_app[:, i:i + 1, :, :] * h_acc)
        return torch.cat(h_final, dim=1)


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention."""

    def __init__(self, channels, reduction=16):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.shape
        w = self.pool(x).view(b, c)
        w = self.fc(w).view(b, c, 1, 1)
        return x * w


class AttentiveFPN(nn.Module):
    """Hypothesis 3: Attentive Feature Pyramid Network (MICCAI 2019 style)."""

    def __init__(self, num_landmarks=NUM_LANDMARKS):
        super().__init__()
        resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        self.stem = nn.Sequential(
            resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool
        )
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4

        self.lat2 = nn.Conv2d(256, 256, 1)
        self.lat3 = nn.Conv2d(512, 256, 1)
        self.lat4 = nn.Conv2d(1024, 256, 1)
        self.lat5 = nn.Conv2d(2048, 256, 1)

        self.se2 = SEBlock(256)
        self.se3 = SEBlock(256)
        self.se4 = SEBlock(256)
        self.se5 = SEBlock(256)

        self.head = nn.Sequential(
            nn.Conv2d(256, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, num_landmarks, 1),
        )

    def forward(self, x):
        x = x.repeat(1, 3, 1, 1)
        x = self.stem(x)
        c2 = self.layer1(x)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)

        p5 = self.se5(self.lat5(c5))
        p4 = self.se4(self.lat4(c4) + F.interpolate(
            p5, size=c4.shape[2:], mode="nearest"
        ))
        p3 = self.se3(self.lat3(c3) + F.interpolate(
            p4, size=c3.shape[2:], mode="nearest"
        ))
        p2 = self.se2(self.lat2(c2) + F.interpolate(
            p3, size=c2.shape[2:], mode="nearest"
        ))

        p3_up = F.interpolate(p3, size=p2.shape[2:], mode="nearest")
        p4_up = F.interpolate(p4, size=p2.shape[2:], mode="nearest")
        p5_up = F.interpolate(p5, size=p2.shape[2:], mode="nearest")
        fused = F.interpolate(
            p2 + p3_up + p4_up + p5_up, size=(TARGET_SIZE, TARGET_SIZE),
            mode="bilinear", align_corners=False
        )
        return self.head(fused)


def build_model(hypothesis):
    """Instantiate model for given hypothesis number."""
    if hypothesis == 1:
        return UNetHeatmapResNet34()
    if hypothesis == 2:
        return SpatialConfigurationNet()
    if hypothesis == 3:
        return AttentiveFPN()
    raise ValueError(f"Unknown hypothesis: {hypothesis}")


def get_device():
    """Return CUDA device if available."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def evaluate_mre(model, loader, device, dataframe):
    """Evaluate model MRE on a dataloader."""
    model.eval()
    id_to_gt = {}
    for _, row in dataframe.iterrows():
        id_to_gt[row["image_id"]] = [
            (row["Ax"], row["Ay"]),
            (row["Bx"], row["By"]),
            (row["Cx"], row["Cy"]),
            (row["Dx"], row["Dy"]),
        ]

    all_errors = []
    per_lm = {"A": [], "B": [], "C": [], "D": []}

    with torch.no_grad():
        for images, _, image_ids in loader:
            images = images.to(device)
            preds = model(images).cpu().numpy()
            for b in range(preds.shape[0]):
                pred_coords = []
                gt = id_to_gt[image_ids[b]]
                for i in range(NUM_LANDMARKS):
                    px, py = heatmap_to_coord(preds[b, i])
                    px, py = unscale_coords(px, py)
                    pred_coords.append((px, py))
                errs = compute_mre_metrics(pred_coords, gt)
                for name in ["A", "B", "C", "D"]:
                    per_lm[name].append(errs[name])
                    all_errors.append(errs[name])

    result = {k: float(np.mean(v)) for k, v in per_lm.items()}
    result["overall"] = float(np.mean(all_errors))
    return result, all_errors


def train_one_hypothesis(
    hypothesis,
    project_root,
    device,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    num_workers=NUM_WORKERS,
    pin_memory=PIN_MEMORY,
    use_amp=False,
    early_stopping_patience=0,
):
    """Train a single hypothesis and save best checkpoint."""
    csv_path = project_root / "data" / "landmarks.csv"
    splits_path = project_root / "data" / "splits.json"
    weights_dir = project_root / "task_1_landmark" / "Model_Weights"
    weights_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)
    splits = create_splits(csv_path, splits_path)

    train_df = df[df["image_id"].isin(splits["train"])]
    val_df = df[df["image_id"].isin(splits["val"])]

    train_ds = LandmarkDataset(train_df, augment=True)
    val_ds = LandmarkDataset(val_df, augment=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        prefetch_factor=2,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        prefetch_factor=2,
    )

    model = build_model(hypothesis).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs
    )
    criterion = nn.MSELoss()
    scaler = torch.cuda.amp.GradScaler() if use_amp else None

    best_val_loss = float("inf")
    best_state = None
    epochs_no_improve = 0
    ckpt_path = weights_dir / f"hypothesis_{hypothesis}_full_saved_model.pth"

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for images, heatmaps, _ in tqdm(
            train_loader, desc=f"H{hypothesis} Epoch {epoch}/{epochs} [train]"
        ):
            images = images.to(device, non_blocking=pin_memory)
            heatmaps = heatmaps.to(device, non_blocking=pin_memory)
            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=use_amp):
                outputs = model(images)
                loss = criterion(outputs, heatmaps)
            if use_amp:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            train_loss += loss.item() * images.size(0)

        scheduler.step()
        train_loss /= len(train_ds)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for images, heatmaps, _ in val_loader:
                images = images.to(device, non_blocking=pin_memory)
                heatmaps = heatmaps.to(device, non_blocking=pin_memory)
                with torch.cuda.amp.autocast(enabled=use_amp):
                    outputs = model(images)
                    val_loss += criterion(outputs, heatmaps).item() * images.size(0)
        val_loss /= len(val_ds)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        print(
            f"H{hypothesis} Epoch {epoch}: train_loss={train_loss:.6f} "
            f"val_loss={val_loss:.6f}"
        )

        if early_stopping_patience > 0 and epochs_no_improve >= early_stopping_patience:
            print(
                f"Early stopping at epoch {epoch} "
                f"(no improvement in {epochs_no_improve} epochs)."
            )
            break

    model.load_state_dict(best_state)
    torch.save({
        "model_state_dict": best_state,
        "hypothesis": hypothesis,
        "best_val_loss": best_val_loss,
    }, ckpt_path)
    print(f"Saved best model to {ckpt_path}")

    mre, _ = evaluate_mre(model, val_loader, device, val_df)
    metrics_path = weights_dir / f"hypothesis_{hypothesis}_val_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(mre, f, indent=2)
    return mre["overall"]


def compare_and_save_final(project_root):
    """Compare val MRE of hypotheses 1-3 and copy best to final checkpoint."""
    weights_dir = project_root / "task_1_landmark" / "Model_Weights"
    results = {}
    for h in [1, 2, 3]:
        metrics_file = weights_dir / f"hypothesis_{h}_val_metrics.json"
        if metrics_file.exists():
            with open(metrics_file, "r", encoding="utf-8") as f:
                results[h] = json.load(f)["overall"]
        else:
            print(f"Warning: metrics not found for hypothesis {h}")

    if not results:
        print("No hypothesis metrics available for comparison.")
        return

    best_h = min(results, key=results.get)
    src = weights_dir / f"hypothesis_{best_h}_full_saved_model.pth"
    dst = weights_dir / "hypothesis_final_full_saved_model.pth"
    shutil.copy2(src, dst)
    print(
        f"Best hypothesis: {best_h} (val MRE={results[best_h]:.3f}px). "
        f"Copied to {dst}"
    )


def main():
    """Entry point for landmark training."""
    parser = argparse.ArgumentParser(description="Train landmark detection model")
    parser.add_argument(
        "--hypothesis", type=int, choices=[1, 2, 3, 0], default=0,
        help="Hypothesis to train (0 = train all and compare)"
    )
    parser.add_argument(
        "--epochs", type=int, default=EPOCHS,
        help="Number of epochs for training (default from file)"
    )
    parser.add_argument(
        "--batch-size", type=int, default=BATCH_SIZE,
        help="Batch size for training and validation"
    )
    parser.add_argument(
        "--num-workers", type=int, default=NUM_WORKERS,
        help="Number of DataLoader workers"
    )
    parser.add_argument(
        "--pin-memory", action="store_true",
        help="Enable pin_memory for DataLoader"
    )
    parser.add_argument(
        "--amp", action="store_true",
        help="Enable mixed precision training when CUDA is available"
    )
    parser.add_argument(
        "--early-stopping-patience", type=int, default=0,
        help="Stop training when validation does not improve for this many epochs (0 disables)"
    )
    args = parser.parse_args()

    project_root = get_project_root()
    device = get_device()
    print(f"Using device: {device}")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    if args.hypothesis == 0:
        for h in [1, 2, 3]:
            train_one_hypothesis(
                h,
                project_root,
                device,
                epochs=args.epochs,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                pin_memory=args.pin_memory,
                use_amp=args.amp and device.type == "cuda",
                early_stopping_patience=args.early_stopping_patience,
            )
        compare_and_save_final(project_root)
    else:
        train_one_hypothesis(
            args.hypothesis,
            project_root,
            device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            pin_memory=args.pin_memory,
            use_amp=args.amp and device.type == "cuda",
            early_stopping_patience=args.early_stopping_patience,
        )
        if args.hypothesis == 3:
            compare_and_save_final(project_root)


if __name__ == "__main__":
    main()
