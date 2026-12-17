"""Study-owned U-Net and padding-aware loss for Phase 2 review."""
import torch
from torch import nn
from torch.nn import functional as F


def block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.GroupNorm(8, out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.GroupNorm(8, out_channels),
        nn.ReLU(inplace=True),
    )


class StandardUNet(nn.Module):
    def __init__(self, base_channels=32):
        super().__init__()
        widths = [base_channels * (2 ** i) for i in range(5)]
        self.down = nn.ModuleList(block(a, b) for a, b in zip([3, *widths], widths))
        self.up = nn.ModuleList(
            nn.ConvTranspose2d(wide, narrow, 2, stride=2)
            for wide, narrow in zip(widths[:0:-1], widths[-2::-1]))
        self.decode = nn.ModuleList(block(2 * w, w) for w in widths[-2::-1])
        self.head = nn.Conv2d(widths[0], 1, 1)

    def forward(self, rgb):
        activations = []
        x = rgb
        for encoder in self.down:
            if activations:
                x = F.max_pool2d(x, 2)
            x = encoder(x)
            activations.append(x)
        for up, decode, skip in zip(self.up, self.decode, activations[-2::-1]):
            x = decode(torch.cat((up(x), skip), dim=1))
        return self.head(x)


def masked_dice_bce(logits, target, valid):
    if logits.shape != target.shape or target.shape != valid.shape:
        raise ValueError("Logits, target and valid canvas must align")
    dims = (1, 2, 3)
    bce = (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * valid)
    bce = bce.sum(dim=dims) / valid.sum(dim=dims)
    probability = logits.sigmoid() * valid
    positive = target * valid
    dice = (2 * (probability * positive).sum(dim=dims) + 1)
    dice = dice / (probability.sum(dim=dims) + positive.sum(dim=dims) + 1)
    return (.5 * bce + .5 * (1 - dice)).mean()
