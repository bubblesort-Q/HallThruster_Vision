#!/usr/bin/env python3
"""Train U-Net or frozen DINOv2 segmentation for test1 side-view plume."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hallvision.models.dinov2 import DinoSeg  # noqa: E402
from hallvision.models.unet import UNet2  # noqa: E402


IMAGE_MEAN = np.asarray([0.485, 0.456, 0.406], np.float32)
IMAGE_STD = np.asarray([0.229, 0.224, 0.225], np.float32)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["unet", "dinov2"], required=True)
    parser.add_argument(
        "--data",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "test1_plume",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "models" / "test1_plume",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=8e-4)
    parser.add_argument("--plume-pos-weight", type=float, default=4.0)
    parser.add_argument("--cathode-pos-weight", type=float, default=20.0)
    parser.add_argument("--cathode-oversample", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--evaluate-only",
        action="store_true",
        help="reuse model_best.pt without training",
    )
    parser.add_argument(
        "--dinov2-repo",
        type=Path,
        default=Path(
            os.environ.get(
                "HALLVISION_DINOV2_REPO",
                PROJECT_ROOT / "models" / "upstream" / "dinov2",
            )
        ),
    )
    parser.add_argument(
        "--dinov2-weights",
        type=Path,
        default=Path(
            os.environ.get(
                "HALLVISION_DINOV2_PRETRAIN",
                PROJECT_ROOT
                / "models"
                / "pretrained"
                / "dinov2_vits14_pretrain.pth",
            )
        ),
    )
    return parser.parse_args()


def frame_id(path: Path) -> int:
    return int(path.stem.split("_")[-1])


def read_manifest(data_dir: Path) -> list[dict]:
    path = data_dir / "split_manifest.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return [
        row
        for row in rows
        if row["valid"] == "true" and row["split"] != "ignore"
    ]


def rasterize(
    json_path: Path,
    shape: tuple[int, int],
) -> np.ndarray:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    height, width = shape
    target = np.zeros((2, height, width), np.float32)
    for item in data.get("shapes", []):
        label = item.get("label")
        if label not in {"plume", "cathode"}:
            continue
        points = np.asarray(item.get("points", []), np.float32)
        if len(points) < 3:
            continue
        channel = 0 if label == "plume" else 1
        cv2.fillPoly(
            target[channel],
            [np.rint(points).astype(np.int32)],
            1.0,
        )
    return target


def augment(
    image: np.ndarray,
    target: np.ndarray,
    rng: random.Random,
) -> tuple[np.ndarray, np.ndarray]:
    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D(
        (width / 2.0, height / 2.0),
        rng.uniform(-2.5, 2.5),
        rng.uniform(0.96, 1.04),
    )
    matrix[0, 2] += rng.uniform(-10.0, 10.0)
    matrix[1, 2] += rng.uniform(-10.0, 10.0)
    image = cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT,
    )
    transformed_target = np.stack(
        [
            cv2.warpAffine(
                target[channel],
                matrix,
                (width, height),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            for channel in range(target.shape[0])
        ],
        axis=0,
    )
    image = np.clip(
        image.astype(np.float32) * rng.uniform(0.82, 1.18)
        + rng.uniform(-14.0, 14.0),
        0,
        255,
    )
    image = np.clip(
        np.power(image / 255.0, rng.uniform(0.88, 1.12)) * 255.0,
        0,
        255,
    )
    return image, transformed_target


class Test1Dataset(Dataset):
    def __init__(
        self,
        rows: list[dict],
        data_dir: Path,
        model_name: str,
        size: int,
        training: bool,
    ) -> None:
        self.rows = rows
        self.images_dir = data_dir / "images"
        self.model_name = model_name
        self.size = size
        self.training = training
        self.rng = random.Random(42)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        fid = int(row["frame_id"])
        image_path = self.images_dir / f"frame_{fid:06d}.png"
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Could not read {image_path}")
        target = rasterize(
            image_path.with_suffix(".json"),
            image.shape[:2],
        )
        image = cv2.resize(
            image,
            (self.size, self.size),
            interpolation=cv2.INTER_AREA,
        )
        target = np.stack(
            [
                cv2.resize(
                    channel,
                    (self.size, self.size),
                    interpolation=cv2.INTER_NEAREST,
                )
                for channel in target
            ],
            axis=0,
        )
        if self.training:
            image, target = augment(image, target, self.rng)

        if self.model_name == "dinov2":
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            normalized = (
                rgb.astype(np.float32) / 255.0 - IMAGE_MEAN
            ) / IMAGE_STD
        else:
            normalized = image.astype(np.float32) / 255.0
            normalized = (
                normalized - normalized.mean()
            ) / (normalized.std() + 1e-6)
        normalized = np.ascontiguousarray(normalized.transpose(2, 0, 1))
        return (
            torch.from_numpy(normalized),
            torch.from_numpy(target),
            row,
        )


def collate(batch):
    images = torch.stack([item[0] for item in batch])
    targets = torch.stack([item[1] for item in batch])
    rows = [item[2] for item in batch]
    return images, targets, rows


def dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    probability = torch.sigmoid(logits)
    numerator = 2.0 * (probability * target).sum((0, 2, 3)) + 1.0
    denominator = probability.sum((0, 2, 3)) + target.sum((0, 2, 3)) + 1.0
    return 1.0 - (numerator / denominator).mean()


def score_masks(
    logits: torch.Tensor,
    target: torch.Tensor,
    thresholds: tuple[float, float],
) -> tuple[float, float]:
    probability = torch.sigmoid(logits)
    threshold = torch.tensor(
        thresholds,
        device=probability.device,
        dtype=probability.dtype,
    ).view(1, 2, 1, 1)
    prediction = (probability >= threshold).float()
    numerator = 2.0 * (prediction * target).sum((0, 2, 3)) + 1.0
    denominator = prediction.sum((0, 2, 3)) + target.sum((0, 2, 3)) + 1.0
    dice = numerator / denominator
    return float(dice[0]), float(dice[1])


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    thresholds: tuple[float, float] = (0.5, 0.5),
) -> tuple[float, float, dict[str, float]]:
    model.eval()
    dice_plume = []
    dice_cathode = []
    tp = np.zeros(2, np.float64)
    fp = np.zeros(2, np.float64)
    fn = np.zeros(2, np.float64)
    with torch.inference_mode():
        for image, target, _ in loader:
            image = image.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            logits = torch.cat(model(image), dim=1)
            probability = torch.sigmoid(logits)
            prediction = probability >= torch.tensor(
                thresholds, device=device
            ).view(1, 2, 1, 1)
            truth = target >= 0.5
            for channel, values in enumerate(
                (dice_plume, dice_cathode)
            ):
                frame_numerator = (
                    2.0
                    * (prediction[:, channel] & truth[:, channel])
                    .sum((1, 2))
                    .float()
                    + 1.0
                )
                frame_denominator = (
                    prediction[:, channel].sum((1, 2)).float()
                    + truth[:, channel].sum((1, 2)).float()
                    + 1.0
                )
                frame_dice = frame_numerator / frame_denominator
                positive = truth[:, channel].sum((1, 2)) > 0
                values.extend(
                    frame_dice[positive].cpu().numpy().tolist()
                )
            tp += (
                (prediction & truth).sum((0, 2, 3)).cpu().numpy()
            )
            fp += (
                (prediction & ~truth).sum((0, 2, 3)).cpu().numpy()
            )
            fn += (
                (~prediction & truth).sum((0, 2, 3)).cpu().numpy()
            )
    global_dice = (2 * tp + 1.0) / (2 * tp + fp + fn + 1.0)
    global_iou = (tp + 1.0) / (tp + fp + fn + 1.0)
    details = {
        "plume_dice_mean": float(np.mean(dice_plume)) if dice_plume else 0.0,
        "cathode_dice_mean": (
            float(np.mean(dice_cathode)) if dice_cathode else 0.0
        ),
        "plume_dice_global": float(global_dice[0]),
        "cathode_dice_global": float(global_dice[1]),
        "plume_iou_global": float(global_iou[0]),
        "cathode_iou_global": float(global_iou[1]),
        "plume_frames": len(dice_plume),
        "cathode_frames": len(dice_cathode),
    }
    return details["plume_dice_mean"], details["cathode_dice_mean"], details


def make_model(args: argparse.Namespace, device: torch.device) -> nn.Module:
    if args.model == "unet":
        return UNet2().to(device)
    model = DinoSeg(
        args.dinov2_repo,
        args.dinov2_weights,
        input_size=518,
    )
    for parameter in model.backbone.parameters():
        parameter.requires_grad = False
    return model.to(device)


def save_checkpoint(
    path: Path,
    model: nn.Module,
    model_name: str,
    epoch: int,
    metrics: dict[str, float],
    thresholds: tuple[float, float],
) -> None:
    state = model.state_dict()
    if model_name == "dinov2":
        state = {
            key: value
            for key, value in state.items()
            if not key.startswith("backbone.")
        }
        payload = {
            "decoder": state,
            "kind": "dinov2",
            "epoch": epoch,
            "metrics": metrics,
            "thresholds": list(thresholds),
        }
    else:
        payload = {
            "model": state,
            "kind": "unet",
            "epoch": epoch,
            "metrics": metrics,
            "thresholds": list(thresholds),
        }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def choose_thresholds(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[tuple[float, float], dict]:
    best = ((0.5, 0.5), -1.0, {})
    search_rows = []
    for plume_threshold in np.arange(0.25, 0.76, 0.05):
        for cathode_threshold in np.arange(0.25, 0.76, 0.1):
            plume, cathode, details = evaluate(
                model,
                loader,
                device,
                (float(plume_threshold), float(cathode_threshold)),
            )
            score = plume + cathode
            search_rows.append(
                {
                    "plume_threshold": round(float(plume_threshold), 3),
                    "cathode_threshold": round(float(cathode_threshold), 3),
                    **details,
                }
            )
            if score > best[1]:
                best = (
                    (float(plume_threshold), float(cathode_threshold)),
                    score,
                    details,
                )
    return best[0], {
        "thresholds": best[0],
        "validation": best[2],
        "search": search_rows,
    }


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    data_dir = args.data.resolve()
    output_dir = args.output / args.model
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = read_manifest(data_dir)
    train_rows = [row for row in rows if row["split"] == "train"]
    val_rows = [row for row in rows if row["split"] == "val"]
    test_rows = [row for row in rows if row["split"] == "test"]
    if not train_rows or not val_rows or not test_rows:
        raise SystemExit("train, val and test splits must all be non-empty")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_size = 512 if args.model == "unet" else 518
    train_dataset = Test1Dataset(
        train_rows, data_dir, args.model, input_size, True
    )
    val_dataset = Test1Dataset(
        val_rows, data_dir, args.model, input_size, False
    )
    test_dataset = Test1Dataset(
        test_rows, data_dir, args.model, input_size, False
    )
    sample_weights = [
        args.cathode_oversample if int(row["cathode"]) else 1
        for row in train_rows
    ]
    sampler = WeightedRandomSampler(
        sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate,
    )

    print(
        json.dumps(
            {
                "model": args.model,
                "device": str(device),
                "train": len(train_rows),
                "val": len(val_rows),
                "test": len(test_rows),
                "input_size": input_size,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    model = make_model(args, device)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.learning_rate,
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(args.epochs, 1),
        eta_min=1e-5,
    )
    bce = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(
            [args.plume_pos_weight, args.cathode_pos_weight],
            device=device,
        ).view(1, 2, 1, 1)
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=device.type == "cuda"
    )

    checkpoint_path = output_dir / "model_best.pt"
    history = []

    if args.evaluate_only:
        if not checkpoint_path.exists():
            raise SystemExit(f"Checkpoint not found: {checkpoint_path}")
        payload = torch.load(
            checkpoint_path, map_location=device, weights_only=True
        )
        if args.model == "dinov2":
            model.load_state_dict(payload["decoder"], strict=False)
        else:
            model.load_state_dict(payload["model"])
        print(f"evaluating existing checkpoint: {checkpoint_path}", flush=True)
    else:
        best_score = -1.0
        stale = 0
        for epoch in range(1, args.epochs + 1):
            started = time.time()
            model.train()
            if args.model == "dinov2":
                model.backbone.eval()
            loss_sum = 0.0
            for image, target, _ in train_loader:
                image = image.to(device, non_blocking=True)
                target = target.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(
                    "cuda", enabled=device.type == "cuda"
                ):
                    logits = torch.cat(model(image), dim=1)
                    loss = bce(logits, target) + dice_loss(logits, target)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                loss_sum += float(loss.detach())
            scheduler.step()
            plume_dice, cathode_dice, details = evaluate(
                model, val_loader, device
            )
            score = plume_dice + cathode_dice
            seconds = time.time() - started
            history.append(
                {
                    "epoch": epoch,
                    "loss": loss_sum / max(len(train_loader), 1),
                    "plume_dice": plume_dice,
                    "cathode_dice": cathode_dice,
                    "seconds": seconds,
                }
            )
            print(
                f"epoch {epoch:03d} loss={history[-1]['loss']:.4f} "
                f"val plume={plume_dice:.4f} "
                f"cathode={cathode_dice:.4f} "
                f"time={seconds:.1f}s",
                flush=True,
            )
            if score > best_score + 1e-5:
                best_score = score
                stale = 0
                save_checkpoint(
                    checkpoint_path,
                    model,
                    args.model,
                    epoch,
                    details,
                    (0.5, 0.5),
                )
                print("  saved best checkpoint", flush=True)
            else:
                stale += 1
            if stale >= args.patience:
                print(f"early stopping at epoch {epoch}", flush=True)
                break
        payload = torch.load(
            checkpoint_path, map_location=device, weights_only=True
        )

    if args.model == "dinov2":
        model.load_state_dict(payload["decoder"], strict=False)
    else:
        model.load_state_dict(payload["model"])
    thresholds, threshold_details = choose_thresholds(
        model, val_loader, device
    )
    plume_dice, cathode_dice, test_details = evaluate(
        model, test_loader, device, thresholds
    )
    metrics = {
        "model": args.model,
        "best_epoch": int(payload["epoch"]),
        "thresholds": {
            "plume": thresholds[0],
            "cathode": thresholds[1],
        },
        "validation": threshold_details["validation"],
        "test": test_details,
        "splits": {
            "train": len(train_rows),
            "val": len(val_rows),
            "test": len(test_rows),
        },
    }
    save_checkpoint(
        checkpoint_path,
        model,
        args.model,
        int(payload["epoch"]),
        metrics,
        thresholds,
    )
    (output_dir / "test_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "threshold_search.json").write_text(
        json.dumps(threshold_details, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if history:
        with (output_dir / "history.csv").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
    print(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
