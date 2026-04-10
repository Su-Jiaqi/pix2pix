import os
from pathlib import Path
from typing import Dict, List

from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
from torchvision.transforms import InterpolationMode


IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


class XBDPix2PixDataset(Dataset):
    """Paired dataset for pre->post RGB or pre->mask tasks.

    Assumes matching filenames across pre_dir and target_dir.
    """

    def __init__(
        self,
        pre_dir: str,
        target_dir: str,
        image_size: int = 256,
        target_mode: str = "rgb",
    ):
        if target_mode not in {"rgb", "mask"}:
            raise ValueError("target_mode must be 'rgb' or 'mask'")

        self.pre_dir = Path(pre_dir)
        self.target_dir = Path(target_dir)
        self.target_mode = target_mode
        self.image_size = image_size

        if not self.pre_dir.exists():
            raise FileNotFoundError(f"pre_dir not found: {self.pre_dir}")
        if not self.target_dir.exists():
            raise FileNotFoundError(f"target_dir not found: {self.target_dir}")

        self.names: List[str] = sorted(
            [p.name for p in self.pre_dir.iterdir() if p.suffix.lower() in IMG_EXTS]
        )
        if not self.names:
            raise RuntimeError(f"No images found in {self.pre_dir}")

        missing = [name for name in self.names if not (self.target_dir / name).exists()]
        if missing:
            preview = ", ".join(missing[:5])
            raise RuntimeError(f"Missing target files for {len(missing)} images. Examples: {preview}")

        self.input_tf = T.Compose([
            T.Resize((image_size, image_size), interpolation=InterpolationMode.BILINEAR),
            T.ToTensor(),
            T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])

        if target_mode == "rgb":
            self.target_tf = T.Compose([
                T.Resize((image_size, image_size), interpolation=InterpolationMode.BILINEAR),
                T.ToTensor(),
                T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            ])
        else:
            self.target_tf = T.Compose([
                T.Resize((image_size, image_size), interpolation=InterpolationMode.NEAREST),
                T.ToTensor(),
            ])

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        name = self.names[idx]
        pre_path = self.pre_dir / name
        target_path = self.target_dir / name

        x = Image.open(pre_path).convert("RGB")
        if self.target_mode == "rgb":
            y = Image.open(target_path).convert("RGB")
        else:
            y = Image.open(target_path).convert("L")

        x = self.input_tf(x)
        y = self.target_tf(y)

        if self.target_mode == "mask":
            # Expect masks encoded as 0 or 255. Threshold to {0,1} then remap to [-1,1] for Tanh generator compatibility.
            y = (y > 0.5).float() * 2.0 - 1.0

        return {"name": name, "input": x, "target": y}
