"""Segmentation-guided classifier.

One backbone (any timm model) and four ways of using the lung mask:
  none       - the mask is not used (baseline)
  crop       - the image is cropped to the bounding box of the lungs (+5% margin) and resized
  channel    - the mask is added as a 4th input channel (timm adapts the pretrained first conv)
  attention  - the final feature map is re-weighted: f * (b + (1-b) * mask), with b in (0,1)
               learned (b -> 1 means the model chose to ignore the mask; its value is logged)

All variants share the same pooling and linear head so the comparison is controlled.
"""
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

GUIDANCE = ["none", "crop", "channel", "attention",
            # revision controls
            "boxmask",     # zero everything outside the crop box, keep the original scale (crop without rescaling)
            "croplung",    # crop + rescale as 'crop', then zero non-lung pixels inside the box
            "attnfix0", "attnfix25", "attnfix75"]   # attention with b fixed at 0, 0.25, 0.75 (not learned)
FIXED_B = {"attnfix0": 0.0, "attnfix25": 0.25, "attnfix75": 0.75}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def mask_bbox_theta(m, margin=0.05, min_frac=0.01):
    """Affine theta (B,2,3) that maps the output grid onto each mask's bounding box.
    Images whose mask covers less than `min_frac` keep the full frame."""
    b, _, h, w = m.shape
    theta = torch.zeros(b, 2, 3, device=m.device, dtype=torch.float32)
    theta[:, 0, 0] = 1
    theta[:, 1, 1] = 1
    rows = m[:, 0].amax(2) > 0.5     # (B,H)
    cols = m[:, 0].amax(1) > 0.5     # (B,W)
    ar = torch.arange(h, device=m.device)
    ac = torch.arange(w, device=m.device)
    for i in range(b):
        if m[i].mean() < min_frac:
            continue
        r = ar[rows[i]]
        c = ac[cols[i]]
        y0, y1 = r.min().item() / h, (r.max().item() + 1) / h
        x0, x1 = c.min().item() / w, (c.max().item() + 1) / w
        y0, x0 = max(0.0, y0 - margin), max(0.0, x0 - margin)
        y1, x1 = min(1.0, y1 + margin), min(1.0, x1 + margin)
        theta[i, 0, 0] = x1 - x0
        theta[i, 0, 2] = x0 + x1 - 1
        theta[i, 1, 1] = y1 - y0
        theta[i, 1, 2] = y0 + y1 - 1
    return theta


def box_mask(m, margin=0.05, min_frac=0.01):
    """1 inside each mask's bounding box (+margin, same box as mask_bbox_theta), 0 outside."""
    b, _, h, w = m.shape
    th = mask_bbox_theta(m, margin, min_frac)
    x0 = ((th[:, 0, 2] - th[:, 0, 0] + 1) / 2 * w).floor().long()
    x1 = ((th[:, 0, 2] + th[:, 0, 0] + 1) / 2 * w).ceil().long()
    y0 = ((th[:, 1, 2] - th[:, 1, 1] + 1) / 2 * h).floor().long()
    y1 = ((th[:, 1, 2] + th[:, 1, 1] + 1) / 2 * h).ceil().long()
    ys = torch.arange(h, device=m.device)[None, :, None]
    xs = torch.arange(w, device=m.device)[None, None, :]
    box = (ys >= y0[:, None, None]) & (ys < y1[:, None, None]) & (xs >= x0[:, None, None]) & (xs < x1[:, None, None])
    return box[:, None].float()


def uncrop(cam, theta, out_hw):
    """Map maps computed in crop space back to the original image frame."""
    inv = torch.zeros_like(theta)
    sx, sy = theta[:, 0, 0], theta[:, 1, 1]
    inv[:, 0, 0] = 1 / sx
    inv[:, 1, 1] = 1 / sy
    inv[:, 0, 2] = -theta[:, 0, 2] / sx
    inv[:, 1, 2] = -theta[:, 1, 2] / sy
    grid = F.affine_grid(inv, (cam.shape[0], cam.shape[1]) + tuple(out_hw), align_corners=False)
    return F.grid_sample(cam, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


class GuidedClassifier(nn.Module):
    def __init__(self, backbone="efficientnet_b0", guidance="none", num_classes=3,
                 pretrained=True, drop=0.2, input_size=None):
        super().__init__()
        assert guidance in GUIDANCE, guidance
        self.guidance = guidance
        in_chans = 4 if guidance == "channel" else 3
        kw = {}
        self.input_size = input_size
        if input_size is None and "patch" in backbone and "224" in backbone:
            self.input_size = 224           # e.g. Swin/ViT checkpoints with a fixed grid
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0,
                                          global_pool="", in_chans=in_chans, **kw)
        self.nf = self.backbone.num_features
        self.prefix_tokens = getattr(self.backbone, "num_prefix_tokens", 0)
        if guidance == "attention":
            self.att_logit = nn.Parameter(torch.zeros(1))   # b = sigmoid(0) = 0.5 at start
        self.fixed_b = FIXED_B.get(guidance)
        self.drop = nn.Dropout(drop)
        self.head = nn.Linear(self.nf, num_classes)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
        self.last_theta = None
        self.feat = None
        self.feat_pre = None

    @property
    def attention_b(self):
        if self.guidance == "attention":
            return torch.sigmoid(self.att_logit).item()
        return self.fixed_b

    def _to_map(self, f):
        if f.ndim == 4:
            if f.shape[1] == self.nf:
                return f
            if f.shape[-1] == self.nf:                    # NHWC (Swin)
                return f.permute(0, 3, 1, 2)
        if f.ndim == 3:                                   # tokens (ViT)
            f = f[:, self.prefix_tokens:]
            s = int(round(f.shape[1] ** 0.5))
            return f.transpose(1, 2).reshape(f.shape[0], self.nf, s, s)
        raise ValueError(f"Unsupported feature shape {tuple(f.shape)}")

    def forward(self, x, m, keep_feat=False):
        """x: (B,1,H,W) in [0,1]; m: (B,1,H,W) lung mask {0,1}."""
        self.last_theta = None
        if self.guidance == "boxmask":
            x = x * box_mask(m)
        if self.guidance in ("crop", "croplung"):
            theta = mask_bbox_theta(m)
            self.last_theta = theta
            grid = F.affine_grid(theta, x.shape, align_corners=False)
            x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
            m = (F.grid_sample(m, grid, mode="bilinear", align_corners=False) > 0.5).float()
            if self.guidance == "croplung":
                x = x * m
        if self.input_size and x.shape[-1] != self.input_size:
            x = F.interpolate(x, size=(self.input_size,) * 2, mode="bilinear", align_corners=False)
            m = F.interpolate(m, size=(self.input_size,) * 2, mode="nearest")
        z = (x.expand(-1, 3, -1, -1) - self.mean) / self.std
        if self.guidance == "channel":
            z = torch.cat([z, (m - 0.5) / 0.5], 1)
        f = self._to_map(self.backbone.forward_features(z))
        if keep_feat:                                     # features before any mask re-weighting
            f.retain_grad()
            self.feat_pre = f
        if self.guidance == "attention" or self.fixed_b is not None:
            md = F.adaptive_avg_pool2d(m, f.shape[-2:])
            b = torch.sigmoid(self.att_logit) if self.guidance == "attention" else self.fixed_b
            f = f * (b + (1 - b) * md)
        if keep_feat:
            if f is not self.feat_pre:
                f.retain_grad()
            self.feat = f
        return self.head(self.drop(f.mean((2, 3))))


def count_params(model):
    return sum(p.numel() for p in model.parameters())
