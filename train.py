import argparse
from pathlib import Path
from typing import Dict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.utils import make_grid, save_image

from datasets.xbd_dataset import XBDPix2PixDataset
from models.pix2pix import PatchDiscriminator, UNetGenerator, init_weights
from utils import ensure_dir, save_checkpoint, seed_everything, tensor_to_image_range


@torch.no_grad()
def save_preview(generator, batch: Dict[str, torch.Tensor], task: str, out_path: str, device: str):
    generator.eval()
    x = batch["input"].to(device)
    y = batch["target"].to(device)
    fake = generator(x)

    if task == "rgb":
        vis_x = tensor_to_image_range(x)
        vis_y = tensor_to_image_range(y)
        vis_fake = tensor_to_image_range(fake)
    else:
        vis_x = tensor_to_image_range(x)
        vis_y = ((y > 0).float())
        vis_fake = ((fake > 0).float())
        vis_y = vis_y.repeat(1, 3, 1, 1)
        vis_fake = vis_fake.repeat(1, 3, 1, 1)

    grid = make_grid(torch.cat([vis_x.cpu(), vis_y.cpu(), vis_fake.cpu()], dim=0), nrow=x.shape[0])
    ensure_dir(str(Path(out_path).parent))
    save_image(grid, out_path)
    generator.train()


def train(args):
    seed_everything(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_channels = 3 if args.task == "rgb" else 1

    train_set = XBDPix2PixDataset(args.train_pre_dir, args.train_target_dir, args.image_size, args.task)
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )

    val_loader = None
    first_val_batch = None
    if args.val_pre_dir and args.val_target_dir:
        val_set = XBDPix2PixDataset(args.val_pre_dir, args.val_target_dir, args.image_size, args.task)
        val_loader = DataLoader(
            val_set,
            batch_size=min(args.batch_size, 4),
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=torch.cuda.is_available(),
        )
        first_val_batch = next(iter(val_loader))
    else:
        first_val_batch = next(iter(train_loader))

    G = UNetGenerator(in_channels=3, out_channels=out_channels, norm_type=args.norm_type).to(device)
    D = PatchDiscriminator(in_channels=3, out_channels=out_channels, norm_type=args.norm_type).to(device)
    G.apply(init_weights)
    D.apply(init_weights)

    adv_criterion = nn.BCEWithLogitsLoss()
    l1_criterion = nn.L1Loss()

    opt_G = torch.optim.Adam(G.parameters(), lr=args.lr, betas=(0.5, 0.999))
    opt_D = torch.optim.Adam(D.parameters(), lr=args.lr, betas=(0.5, 0.999))

    ensure_dir(args.output_dir)
    ensure_dir(f"{args.output_dir}/checkpoints")
    ensure_dir(f"{args.output_dir}/previews")

    for epoch in range(1, args.epochs + 1):
        G.train()
        D.train()
        running = {"D": 0.0, "G": 0.0, "G_adv": 0.0, "G_l1": 0.0}

        for batch_idx, batch in enumerate(train_loader, start=1):
            x = batch["input"].to(device)
            y = batch["target"].to(device)

            # Train D
            fake_y = G(x).detach()
            pred_real = D(x, y)
            pred_fake = D(x, fake_y)
            real_label = torch.ones_like(pred_real, device=device)
            fake_label = torch.zeros_like(pred_fake, device=device)

            loss_D_real = adv_criterion(pred_real, real_label)
            loss_D_fake = adv_criterion(pred_fake, fake_label)
            loss_D = 0.5 * (loss_D_real + loss_D_fake)

            opt_D.zero_grad(set_to_none=True)
            loss_D.backward()
            opt_D.step()

            # Train G
            fake_y = G(x)
            pred_fake = D(x, fake_y)
            loss_G_adv = adv_criterion(pred_fake, real_label)
            loss_G_l1 = l1_criterion(fake_y, y)
            loss_G = loss_G_adv + args.lambda_l1 * loss_G_l1

            opt_G.zero_grad(set_to_none=True)
            loss_G.backward()
            opt_G.step()

            running["D"] += loss_D.item()
            running["G"] += loss_G.item()
            running["G_adv"] += loss_G_adv.item()
            running["G_l1"] += loss_G_l1.item()

            if batch_idx % args.log_every == 0:
                print(
                    f"Epoch {epoch}/{args.epochs} | Step {batch_idx}/{len(train_loader)} | "
                    f"D {loss_D.item():.4f} | G {loss_G.item():.4f} | "
                    f"G_adv {loss_G_adv.item():.4f} | G_l1 {loss_G_l1.item():.4f}"
                )

        n = len(train_loader)
        print(
            f"[Epoch {epoch}] avg_D={running['D']/n:.4f} avg_G={running['G']/n:.4f} "
            f"avg_G_adv={running['G_adv']/n:.4f} avg_G_l1={running['G_l1']/n:.4f}"
        )

        if epoch % args.preview_every == 0:
            save_preview(G, first_val_batch, args.task, f"{args.output_dir}/previews/epoch_{epoch:04d}.png", device)

        if epoch % args.save_every == 0 or epoch == args.epochs:
            save_checkpoint(
                f"{args.output_dir}/checkpoints/epoch_{epoch:04d}.pth",
                {
                    "epoch": epoch,
                    "task": args.task,
                    "image_size": args.image_size,
                    "generator_state": G.state_dict(),
                    "discriminator_state": D.state_dict(),
                    "opt_G_state": opt_G.state_dict(),
                    "opt_D_state": opt_D.state_dict(),
                    "args": vars(args),
                },
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Pix2Pix on xBD-style paired data.")
    parser.add_argument("--task", type=str, choices=["rgb", "mask"], required=True)
    parser.add_argument("--train_pre_dir", type=str, required=True)
    parser.add_argument("--train_target_dir", type=str, required=True)
    parser.add_argument("--val_pre_dir", type=str, default="")
    parser.add_argument("--val_target_dir", type=str, default="")
    parser.add_argument("--output_dir", type=str, default="runs/default")
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lambda_l1", type=float, default=100.0)
    parser.add_argument("--norm_type", type=str, default="batch", choices=["batch", "instance"])
    parser.add_argument("--save_every", type=int, default=10)
    parser.add_argument("--preview_every", type=int, default=5)
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    train(parser.parse_args())
