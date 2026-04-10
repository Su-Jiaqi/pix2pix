import argparse
from pathlib import Path

from PIL import Image
import torch
import torchvision.transforms as T

from models.pix2pix import UNetGenerator
from utils import ensure_dir, load_checkpoint, save_mask_tensor, save_rgb_tensor


@torch.no_grad()
def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = load_checkpoint(args.ckpt, device=device)
    task = args.task or checkpoint.get("task", "rgb")
    out_channels = 3 if task == "rgb" else 1

    model = UNetGenerator(in_channels=3, out_channels=out_channels).to(device)
    model.load_state_dict(checkpoint["generator_state"])
    model.eval()

    tf = T.Compose([
        T.Resize((args.image_size, args.image_size)),
        T.ToTensor(),
        T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    x = Image.open(args.input).convert("RGB")
    x_tensor = tf(x).unsqueeze(0).to(device)
    pred = model(x_tensor)[0].cpu()

    ensure_dir(str(Path(args.output).parent))
    if task == "rgb":
        save_rgb_tensor(pred, args.output)
    else:
        save_mask_tensor(pred, args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Pix2Pix inference on one image.")
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--task", type=str, choices=["rgb", "mask"], default="")
    main(parser.parse_args())
