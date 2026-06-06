"""Train segmentation-based fetal head ellipse models (Part B)."""

import argparse
import copy
import json
import math
import shutil
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

torch.manual_seed(42)
np.random.seed(42)

ORIG_W, ORIG_H = 800, 540
TARGET_SIZE = 256
BATCH_SIZE = 4
EPOCHS = 100
LR = 1e-3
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


def extract_landmarks_from_mask_array(mask_uint8):
    """Extract A,B,C,D landmarks from binary mask via fitEllipse."""
    _, binary = cv2.threshold(mask_uint8, 127, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(
        binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    if not contours:
        return None

    contour = max(contours, key=cv2.contourArea)
    if len(contour) < 5:
        return None

    (cx, cy), (axis1, axis2), angle = cv2.fitEllipse(contour)
    minor = min(axis1, axis2)
    major = max(axis1, axis2)
    theta = math.radians(angle)
    a = major / 2.0
    b = minor / 2.0

    landmarks = [
        (cx + b * math.cos(theta + math.pi / 2),
         cy + b * math.sin(theta + math.pi / 2)),
        (cx + a * math.cos(theta),
         cy + a * math.sin(theta)),
        (cx - b * math.cos(theta + math.pi / 2),
         cy - b * math.sin(theta + math.pi / 2)),
        (cx - a * math.cos(theta),
         cy - a * math.sin(theta)),
    ]
    return landmarks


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


class SegDataset(Dataset):
    """Dataset for ellipse segmentation."""

    def __init__(self, dataframe, augment=False):
        self.df = dataframe.reset_index(drop=True)
        self.augment = augment
        self.transform = A.Compose([
            A.HorizontalFlip(p=0.5),
            A.Rotate(limit=15, border_mode=cv2.BORDER_CONSTANT, p=0.5),
            A.RandomBrightnessContrast(
                brightness_limit=0.2, contrast_limit=0.2, p=0.5
            ),
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = cv2.imread(row["image_path"], cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(row["mask_path"], cv2.IMREAD_GRAYSCALE)

        image = cv2.resize(image, (TARGET_SIZE, TARGET_SIZE))
        mask = cv2.resize(mask, (TARGET_SIZE, TARGET_SIZE))

        if self.augment:
            transformed = self.transform(image=image, mask=mask)
            image = transformed["image"]
            mask = transformed["mask"]

        image = image.astype(np.float32) / 255.0
        mask = (mask > 127).astype(np.float32)

        return (
            torch.from_numpy(image).unsqueeze(0),
            torch.from_numpy(mask).unsqueeze(0),
            row["image_id"],
        )


class DoubleConv(nn.Module):
    """Two consecutive conv-bn-relu blocks."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class DownBlock(nn.Module):
    """Encoder down-block with max pooling."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = DoubleConv(in_ch, out_ch)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        skip = self.conv(x)
        return self.pool(skip), skip


class UpBlock(nn.Module):
    """Decoder up-block with skip concatenation."""

    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.conv = DoubleConv(in_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class UNetSeg(nn.Module):
    """Hypothesis 1: Standard U-Net for binary segmentation."""

    def __init__(self):
        super().__init__()
        self.down1 = DownBlock(1, 64)
        self.down2 = DownBlock(64, 128)
        self.down3 = DownBlock(128, 256)
        self.down4 = DownBlock(256, 512)
        self.bottleneck = DoubleConv(512, 1024)
        self.up4 = UpBlock(1024, 512, 512)
        self.up3 = UpBlock(512, 256, 256)
        self.up2 = UpBlock(256, 128, 128)
        self.up1 = UpBlock(128, 64, 64)
        self.out_conv = nn.Sequential(
            nn.Conv2d(64, 1, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        x, s1 = self.down1(x)
        x, s2 = self.down2(x)
        x, s3 = self.down3(x)
        x, s4 = self.down4(x)
        x = self.bottleneck(x)
        x = self.up4(x, s4)
        x = self.up3(x, s3)
        x = self.up2(x, s2)
        x = self.up1(x, s1)
        x = F.interpolate(
            x, size=(TARGET_SIZE, TARGET_SIZE),
            mode="bilinear", align_corners=False
        )
        return self.out_conv(x)


class UNetPlusPlus(nn.Module):
    """Hypothesis 2: U-Net++ with nested dense skip connections."""

    def __init__(self):
        super().__init__()
        self.conv0_0 = DoubleConv(1, 64)
        self.pool = nn.MaxPool2d(2)

        self.conv1_0 = DoubleConv(64, 128)
        self.conv0_1 = DoubleConv(64 + 128, 64)

        self.conv2_0 = DoubleConv(128, 256)
        self.conv1_1 = DoubleConv(128 + 256, 128)
        self.conv0_2 = DoubleConv(64 * 2 + 128, 64)

        self.conv3_0 = DoubleConv(256, 512)
        self.conv2_1 = DoubleConv(256 + 512, 256)
        self.conv1_2 = DoubleConv(128 * 2 + 256, 128)
        self.conv0_3 = DoubleConv(64 * 3 + 128, 64)

        self.conv4_0 = DoubleConv(512, 1024)
        self.conv3_1 = DoubleConv(512 + 1024, 512)
        self.conv2_2 = DoubleConv(256 * 2 + 512, 256)
        self.conv1_3 = DoubleConv(128 * 3 + 256, 128)
        self.conv0_4 = DoubleConv(64 * 4 + 128, 64)

        self.out_conv = nn.Sequential(
            nn.Conv2d(64, 1, kernel_size=1),
            nn.Sigmoid(),
        )

    def _up(self, x, ref):
        return F.interpolate(x, size=ref.shape[2:], mode="bilinear", align_corners=False)

    def forward(self, x):
        x0_0 = self.conv0_0(x)
        x1_0 = self.conv1_0(self.pool(x0_0))
        x0_1 = self.conv0_1(torch.cat([x0_0, self._up(x1_0, x0_0)], dim=1))

        x2_0 = self.conv2_0(self.pool(x1_0))
        x1_1 = self.conv1_1(torch.cat([x1_0, self._up(x2_0, x1_0)], dim=1))
        x0_2 = self.conv0_2(torch.cat([x0_0, x0_1, self._up(x1_1, x0_0)], dim=1))

        x3_0 = self.conv3_0(self.pool(x2_0))
        x2_1 = self.conv2_1(torch.cat([x2_0, self._up(x3_0, x2_0)], dim=1))
        x1_2 = self.conv1_2(torch.cat([x1_0, x1_1, self._up(x2_1, x1_0)], dim=1))
        x0_3 = self.conv0_3(torch.cat([x0_0, x0_1, x0_2, self._up(x1_2, x0_0)], dim=1))

        x4_0 = self.conv4_0(self.pool(x3_0))
        x3_1 = self.conv3_1(torch.cat([x3_0, self._up(x4_0, x3_0)], dim=1))
        x2_2 = self.conv2_2(torch.cat([x2_0, x2_1, self._up(x3_1, x2_0)], dim=1))
        x1_3 = self.conv1_3(torch.cat([x1_0, x1_1, x1_2, self._up(x2_2, x1_0)], dim=1))
        x0_4 = self.conv0_4(torch.cat([
            x0_0, x0_1, x0_2, x0_3, self._up(x1_3, x0_0)
        ], dim=1))

        out = F.interpolate(
            x0_4, size=(TARGET_SIZE, TARGET_SIZE),
            mode="bilinear", align_corners=False
        )
        return self.out_conv(out)


def dice_loss(pred, target, smooth=1e-6):
    """Soft Dice loss."""
    pred = pred.view(pred.size(0), -1)
    target = target.view(target.size(0), -1)
    intersection = (pred * target).sum(dim=1)
    union = pred.sum(dim=1) + target.sum(dim=1)
    dice = (2 * intersection + smooth) / (union + smooth)
    return 1 - dice.mean()


def build_model(hypothesis):
    """Instantiate segmentation model."""
    if hypothesis == 1:
        return UNetSeg()
    if hypothesis == 2:
        return UNetPlusPlus()
    raise ValueError(f"Unknown hypothesis: {hypothesis}")


def get_device():
    """Return CUDA device if available."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def create_splits(csv_path, splits_path, seed=42):
    """Load or create fixed train/val/test split."""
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
    with open(splits_path, "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2)
    return splits


def evaluate_landmark_mre(model, loader, device, dataframe):
    """Evaluate landmark MRE via segmentation post-processing."""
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
    with torch.no_grad():
        for images, _, image_ids in loader:
            images = images.to(device)
            preds = model(images).cpu().numpy()
            for b in range(preds.shape[0]):
                mask_pred = (preds[b, 0] > 0.5).astype(np.uint8) * 255
                mask_pred = cv2.resize(mask_pred, (ORIG_W, ORIG_H))
                lm = extract_landmarks_from_mask_array(mask_pred)
                if lm is None:
                    continue
                gt = id_to_gt[image_ids[b]]
                errs = compute_mre_metrics(lm, gt)
                all_errors.append(errs["overall"])

    if not all_errors:
        return float("inf")
    return float(np.mean(all_errors))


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
    """Train segmentation hypothesis and save best checkpoint."""
    csv_path = project_root / "data" / "landmarks.csv"
    splits_path = project_root / "data" / "splits.json"
    weights_dir = project_root / "task_1_segmentation" / "Model_Weights"
    weights_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)
    splits = create_splits(csv_path, splits_path)

    train_df = df[df["image_id"].isin(splits["train"])]
    val_df = df[df["image_id"].isin(splits["val"])]

    train_ds = SegDataset(train_df, augment=True)
    val_ds = SegDataset(val_df, augment=False)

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
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs
    )
    bce_fn = nn.BCELoss()
    scaler = torch.cuda.amp.GradScaler() if use_amp else None

    best_val_loss = float("inf")
    best_state = None
    epochs_no_improve = 0
    ckpt_path = weights_dir / f"hypothesis_{hypothesis}_full_saved_model.pth"

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for images, masks, _ in tqdm(
            train_loader, desc=f"H{hypothesis} Epoch {epoch}/{epochs} [train]"
        ):
            images = images.to(device, non_blocking=pin_memory)
            masks = masks.to(device, non_blocking=pin_memory)
            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=use_amp):
                outputs = model(images)
                dice = dice_loss(outputs, masks)
            bce = bce_fn(outputs.float(), masks)
            loss = 0.5 * dice + 0.5 * bce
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
            for images, masks, _ in val_loader:
                images = images.to(device, non_blocking=pin_memory)
                masks = masks.to(device, non_blocking=pin_memory)
                with torch.cuda.amp.autocast(enabled=use_amp):
                    outputs = model(images)
                    dice = dice_loss(outputs, masks)
                bce = bce_fn(outputs.float(), masks)
                loss = 0.5 * dice + 0.5 * bce
                val_loss += loss.item() * images.size(0)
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

    val_mre = evaluate_landmark_mre(model, val_loader, device, val_df)
    metrics_path = weights_dir / f"hypothesis_{hypothesis}_val_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump({"overall_mre": val_mre}, f, indent=2)
    return val_mre


def compare_and_save_final(project_root):
    """Compare val MRE and copy best segmentation model to final checkpoint."""
    weights_dir = project_root / "task_1_segmentation" / "Model_Weights"
    results = {}
    for h in [1, 2]:
        metrics_file = weights_dir / f"hypothesis_{h}_val_metrics.json"
        if metrics_file.exists():
            with open(metrics_file, "r", encoding="utf-8") as f:
                results[h] = json.load(f)["overall_mre"]

    if not results:
        print("No hypothesis metrics available.")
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
    """Entry point for segmentation training."""
    parser = argparse.ArgumentParser(description="Train segmentation model")
    parser.add_argument(
        "--hypothesis", type=int, choices=[1, 2, 0], default=0,
        help="Hypothesis to train (0 = train all and compare)"
    )
    parser.add_argument(
        "--epochs", type=int, default=EPOCHS,
        help="Number of epochs for training (default from file)"
    )
    parser.add_argument(
        "--h2-epochs", type=int, default=None,
        help="Optional number of epochs specifically for hypothesis 2"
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
        for h in [1, 2]:
            use_epochs = args.h2_epochs if (h == 2 and args.h2_epochs is not None) else args.epochs
            train_one_hypothesis(
                h,
                project_root,
                device,
                epochs=use_epochs,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                pin_memory=args.pin_memory,
                use_amp=args.amp and device.type == "cuda",
                early_stopping_patience=args.early_stopping_patience,
            )
        compare_and_save_final(project_root)
    else:
        use_epochs = args.h2_epochs if (args.hypothesis == 2 and args.h2_epochs is not None) else args.epochs
        train_one_hypothesis(
            args.hypothesis,
            project_root,
            device,
            epochs=use_epochs,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            pin_memory=args.pin_memory,
            use_amp=args.amp and device.type == "cuda",
            early_stopping_patience=args.early_stopping_patience,
        )
        if args.hypothesis == 2:
            compare_and_save_final(project_root)


if __name__ == "__main__":
    main()
