"""Plain U-Net (Ronneberger et al., 2015) for binary lung segmentation, 1-channel input."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, base=32, depth=4):
        super().__init__()
        w = [base * 2 ** i for i in range(depth + 1)]
        self.inc = DoubleConv(in_ch, w[0])
        self.downs = nn.ModuleList(DoubleConv(w[i], w[i + 1]) for i in range(depth))
        self.ups = nn.ModuleList(nn.ConvTranspose2d(w[i + 1], w[i], 2, stride=2) for i in reversed(range(depth)))
        self.dec = nn.ModuleList(DoubleConv(2 * w[i], w[i]) for i in reversed(range(depth)))
        self.out = nn.Conv2d(w[0], out_ch, 1)

    def forward(self, x):
        skips = [self.inc(x)]
        for d in self.downs:
            skips.append(d(F.max_pool2d(skips[-1], 2)))
        x = skips.pop()
        for up, dec in zip(self.ups, self.dec):
            x = up(x)
            s = skips.pop()
            if x.shape[-2:] != s.shape[-2:]:
                x = F.interpolate(x, size=s.shape[-2:], mode="bilinear", align_corners=False)
            x = dec(torch.cat([s, x], 1))
        return self.out(x)


def dice_loss(logits, target, eps=1.0):
    p = torch.sigmoid(logits)
    inter = (p * target).sum((1, 2, 3))
    union = p.sum((1, 2, 3)) + target.sum((1, 2, 3))
    return (1 - (2 * inter + eps) / (union + eps)).mean()


def postprocess(mask_np, keep=2):
    """Keep the `keep` largest connected components and fill holes (numpy, one image)."""
    import numpy as np
    from scipy import ndimage
    lab, n = ndimage.label(mask_np)
    if n > keep:
        sizes = ndimage.sum(mask_np, lab, range(1, n + 1))
        keep_ids = 1 + np.argsort(sizes)[-keep:]
        mask_np = np.isin(lab, keep_ids)
    return ndimage.binary_fill_holes(mask_np).astype(np.uint8)
