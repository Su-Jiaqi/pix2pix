import json
import os
import random
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
from PIL import Image
from torchvision.utils import save_image


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def ensure_dir(path: str) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def tensor_to_image_range(t: torch.Tensor) -> torch.Tensor:
    return (t * 0.5 + 0.5).clamp(0, 1)


def save_rgb_tensor(t: torch.Tensor, out_path: str) -> None:
    ensure_dir(str(Path(out_path).parent))
    save_image(tensor_to_image_range(t), out_path)


def save_mask_tensor(t: torch.Tensor, out_path: str) -> None:
    ensure_dir(str(Path(out_path).parent))
    # t expected shape [1,H,W] or [H,W]
    if t.ndim == 3:
        t = t.squeeze(0)
    binary = (t > 0).float().cpu().numpy() * 255.0
    Image.fromarray(binary.astype(np.uint8), mode="L").save(out_path)


def save_checkpoint(checkpoint_path: str, payload: Dict[str, Any]) -> None:
    ensure_dir(str(Path(checkpoint_path).parent))
    torch.save(payload, checkpoint_path)


def load_checkpoint(checkpoint_path: str, device: str = "cpu") -> Dict[str, Any]:
    return torch.load(checkpoint_path, map_location=device)


def write_json(path: str, payload: Dict[str, Any]) -> None:
    ensure_dir(str(Path(path).parent))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
