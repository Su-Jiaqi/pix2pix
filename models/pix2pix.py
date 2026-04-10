import torch
import torch.nn as nn


def _norm(norm_type: str, channels: int):
    if norm_type == "batch":
        return nn.BatchNorm2d(channels)
    if norm_type == "instance":
        return nn.InstanceNorm2d(channels)
    raise ValueError(f"Unsupported norm_type: {norm_type}")


class DownBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, normalize: bool = True, norm_type: str = "batch"):
        super().__init__()
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1, bias=False)]
        if normalize:
            layers.append(_norm(norm_type, out_channels))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UpBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dropout: bool = False, norm_type: str = "batch"):
        super().__init__()
        layers = [
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1, bias=False),
            _norm(norm_type, out_channels),
            nn.ReLU(inplace=True),
        ]
        if dropout:
            layers.append(nn.Dropout(0.5))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNetGenerator(nn.Module):
    """U-Net generator for 256x256 Pix2Pix inputs."""

    def __init__(self, in_channels: int = 3, out_channels: int = 3, norm_type: str = "batch"):
        super().__init__()

        self.d1 = DownBlock(in_channels, 64, normalize=False, norm_type=norm_type)
        self.d2 = DownBlock(64, 128, norm_type=norm_type)
        self.d3 = DownBlock(128, 256, norm_type=norm_type)
        self.d4 = DownBlock(256, 512, norm_type=norm_type)
        self.d5 = DownBlock(512, 512, norm_type=norm_type)
        self.d6 = DownBlock(512, 512, norm_type=norm_type)
        self.d7 = DownBlock(512, 512, norm_type=norm_type)
        self.d8 = DownBlock(512, 512, normalize=False, norm_type=norm_type)

        self.u1 = UpBlock(512, 512, dropout=True, norm_type=norm_type)
        self.u2 = UpBlock(1024, 512, dropout=True, norm_type=norm_type)
        self.u3 = UpBlock(1024, 512, dropout=True, norm_type=norm_type)
        self.u4 = UpBlock(1024, 512, norm_type=norm_type)
        self.u5 = UpBlock(1024, 256, norm_type=norm_type)
        self.u6 = UpBlock(512, 128, norm_type=norm_type)
        self.u7 = UpBlock(256, 64, norm_type=norm_type)
        self.final = nn.Sequential(
            nn.ConvTranspose2d(128, out_channels, kernel_size=4, stride=2, padding=1),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d1 = self.d1(x)
        d2 = self.d2(d1)
        d3 = self.d3(d2)
        d4 = self.d4(d3)
        d5 = self.d5(d4)
        d6 = self.d6(d5)
        d7 = self.d7(d6)
        d8 = self.d8(d7)

        u1 = self.u1(d8)
        u2 = self.u2(torch.cat([u1, d7], dim=1))
        u3 = self.u3(torch.cat([u2, d6], dim=1))
        u4 = self.u4(torch.cat([u3, d5], dim=1))
        u5 = self.u5(torch.cat([u4, d4], dim=1))
        u6 = self.u6(torch.cat([u5, d3], dim=1))
        u7 = self.u7(torch.cat([u6, d2], dim=1))
        return self.final(torch.cat([u7, d1], dim=1))


class PatchDiscriminator(nn.Module):
    """70x70 PatchGAN discriminator."""

    def __init__(self, in_channels: int = 3, out_channels: int = 3, norm_type: str = "batch"):
        super().__init__()
        combined_channels = in_channels + out_channels
        self.model = nn.Sequential(
            nn.Conv2d(combined_channels, 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1, bias=False),
            _norm(norm_type, 128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1, bias=False),
            _norm(norm_type, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(256, 512, kernel_size=4, stride=1, padding=1, bias=False),
            _norm(norm_type, 512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(512, 1, kernel_size=4, stride=1, padding=1),
        )

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self.model(torch.cat([x, y], dim=1))


def init_weights(module: nn.Module) -> None:
    """Pix2Pix-style weight init."""
    classname = module.__class__.__name__
    if classname.find("Conv") != -1:
        nn.init.normal_(module.weight.data, 0.0, 0.02)
        if getattr(module, "bias", None) is not None:
            nn.init.constant_(module.bias.data, 0.0)
    elif classname.find("BatchNorm") != -1 or classname.find("InstanceNorm") != -1:
        if getattr(module, "weight", None) is not None:
            nn.init.normal_(module.weight.data, 1.0, 0.02)
        if getattr(module, "bias", None) is not None:
            nn.init.constant_(module.bias.data, 0.0)
