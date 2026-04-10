import argparse
from typing import Dict, List

import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


IMG_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff")


def load_gray(path: str) -> np.ndarray:
    return np.array(Image.open(path).convert("L"))


def load_rgb(path: str) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"))


def eval_mask(pred_dir: str, gt_dir: str) -> Dict[str, float]:
    from pathlib import Path

    preds: List[int] = []
    gts: List[int] = []
    pred_paths = sorted([p for p in Path(pred_dir).iterdir() if p.suffix.lower() in IMG_EXTS])
    for pred_path in pred_paths:
        gt_path = Path(gt_dir) / pred_path.name
        if not gt_path.exists():
            continue
        pred = (load_gray(str(pred_path)) > 127).astype(np.uint8).flatten()
        gt = (load_gray(str(gt_path)) > 127).astype(np.uint8).flatten()
        preds.append(pred)
        gts.append(gt)

    if not preds:
        raise RuntimeError("No matching prediction/ground-truth mask files found.")

    preds_arr = np.concatenate(preds)
    gts_arr = np.concatenate(gts)

    return {
        "accuracy": float(accuracy_score(gts_arr, preds_arr)),
        "precision": float(precision_score(gts_arr, preds_arr, zero_division=0)),
        "recall": float(recall_score(gts_arr, preds_arr, zero_division=0)),
        "f1": float(f1_score(gts_arr, preds_arr, zero_division=0)),
    }


def eval_rgb(pred_dir: str, gt_dir: str) -> Dict[str, float]:
    from pathlib import Path

    ssims = []
    psnrs = []
    pred_paths = sorted([p for p in Path(pred_dir).iterdir() if p.suffix.lower() in IMG_EXTS])
    for pred_path in pred_paths:
        gt_path = Path(gt_dir) / pred_path.name
        if not gt_path.exists():
            continue
        pred = load_rgb(str(pred_path))
        gt = load_rgb(str(gt_path))
        if pred.shape != gt.shape:
            raise ValueError(f"Shape mismatch for {pred_path.name}: {pred.shape} vs {gt.shape}")

        psnrs.append(peak_signal_noise_ratio(gt, pred, data_range=255))
        ssims.append(structural_similarity(gt, pred, channel_axis=2, data_range=255))

    if not ssims:
        raise RuntimeError("No matching prediction/ground-truth RGB files found.")

    return {
        "ssim": float(np.mean(ssims)),
        "psnr": float(np.mean(psnrs)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Pix2Pix outputs.")
    parser.add_argument("--task", type=str, choices=["rgb", "mask"], required=True)
    parser.add_argument("--pred_dir", type=str, required=True)
    parser.add_argument("--gt_dir", type=str, required=True)
    args = parser.parse_args()

    if args.task == "mask":
        metrics = eval_mask(args.pred_dir, args.gt_dir)
    else:
        metrics = eval_rgb(args.pred_dir, args.gt_dir)

    for k, v in metrics.items():
        print(f"{k}: {v:.6f}")
