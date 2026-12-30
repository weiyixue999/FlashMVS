"""Inference adapter for the public Depth Anything V2 Small checkpoint.

Original model: Yang et al., Depth Anything V2 (2024).
https://github.com/DepthAnything/Depth-Anything-V2
https://huggingface.co/depth-anything/Depth-Anything-V2-Small

This inference-only implementation works on RGB already on the GPU. It
returns relative inverse depth. No distance unit or camera scale is assumed.
"""

import hashlib
from pathlib import Path

import torch
from torch.nn import functional as F

from .weights import SHA256


def weights(path, dtype=torch.float16):
    path = Path(path)
    with path.open("rb") as f:
        check = hashlib.sha256()
        for b in iter(lambda: f.read(2**20), b""):
            check.update(b)
    if check.hexdigest() != SHA256:
        raise ValueError(
            "Unexpected Depth Anything V2 Small weights. Reinstall the verified model."
        )
    state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    result = {}
    for name, a in state.items():
        if a.ndim == 4:
            a = a.contiguous(memory_format=torch.channels_last)
        result[name] = a.to("cuda", dtype, non_blocking=True)
    return result


def size(h, w, target):
    k = target / (14 * max(h, w))
    return tuple(max(10, round(s * k)) * 14 for s in (h, w))


class Predictor:
    def __init__(self, state, shape):
        self.s = state
        self.shape = shape
        self.H, self.W = (k // 14 for k in shape)
        pos = state["pretrained.pos_embed"]
        self.dtype = pos.dtype
        self.mean = pos.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
        self.inv = 1 / pos.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        p = pos[:, 1:].view(1, 37, 37, -1).permute(0, 3, 1, 2).float()
        if (self.H, self.W) != (37, 37):
            p = F.interpolate(
                p,
                scale_factor=((self.H + 0.1) / 37, (self.W + 0.1) / 37),
                mode="bicubic",
                align_corners=False,
            )
        self.pos = p.flatten(2).transpose(1, 2).to(self.dtype)
        self.cls = state["pretrained.cls_token"] + pos[:, :1]

    def conv(self, x, key, stride=1, padding=0, transpose=False):
        fn = F.conv_transpose2d if transpose else F.conv2d
        return fn(x, self.s[key + ".weight"], self.s.get(key + ".bias"), stride, padding)

    def linear(self, x, key):
        return F.linear(x, self.s[key + ".weight"], self.s[key + ".bias"])

    def norm(self, x, key):
        return F.layer_norm(
            x, (x.shape[-1],), self.s[key + ".weight"], self.s[key + ".bias"], 1.0e-6
        )

    def features(self, x):
        n = len(x)
        x = self.conv(x, "pretrained.patch_embed.proj", 14)
        x = x.flatten(2).transpose(1, 2) + self.pos
        x = torch.cat((self.cls.expand(n, -1, -1), x), dim=1)
        taps = []
        for i in range(12):
            key = "pretrained.blocks." + str(i) + "."
            q = self.linear(self.norm(x, key + "norm1"), key + "attn.qkv")
            q, k, v = q.reshape(n, -1, 3, x.shape[-1] // 64, 64).permute(2, 0, 3, 1, 4).unbind()
            attended = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape_as(x)
            x = x + self.linear(attended, key + "attn.proj") * self.s[key + "ls1.gamma"]
            y = self.linear(self.norm(x, key + "norm2"), key + "mlp.fc1")
            x = x + self.linear(F.gelu(y), key + "mlp.fc2") * self.s[key + "ls2.gamma"]
            if i in (2, 5, 8, 11):
                taps.append(
                    self.norm(x[:, 1:], "pretrained.norm")
                    .transpose(1, 2)
                    .reshape(n, -1, self.H, self.W)
                )
        return taps

    def residual(self, x, key):
        y = self.conv(F.relu(x), key + ".conv1", padding=1)
        return x + self.conv(F.relu(y), key + ".conv2", padding=1)

    def dense(self, taps):
        def up(x, size):
            return F.interpolate(x, size=size, mode="bilinear", align_corners=True)

        prefix = "depth_head.scratch."
        pyramid = []
        for i, x in enumerate(taps):
            x = self.conv(x, "depth_head.projects." + str(i))
            if i < 2:
                x = self.conv(x, "depth_head.resize_layers." + str(i), 4 >> i, transpose=True)
            if i == 3:
                x = self.conv(x, "depth_head.resize_layers.3", 2, 1)
            pyramid.append(self.conv(x, prefix + "layer" + str(i + 1) + "_rn", padding=1))
        y = pyramid[-1]
        for j in reversed(range(4)):
            key = prefix + "refinenet" + str(j + 1)
            if j < 3:
                y = y + self.residual(pyramid[j], key + ".resConfUnit1")
            y = self.residual(y, key + ".resConfUnit2")
            target = pyramid[j - 1].shape[-2:] if j else (self.H * 8, self.W * 8)
            y = self.conv(up(y, target), key + ".out_conv")
        y = self.conv(y, prefix + "output_conv1", padding=1)
        y = self.conv(up(y, self.shape), prefix + "output_conv2.0", padding=1)
        return self.conv(F.relu(y), prefix + "output_conv2.2")[:, 0].float().clamp_min_(0)

    def __call__(self, images):
        images = images.to(dtype=self.dtype, memory_format=torch.channels_last)
        if images.shape[-2:] != self.shape:
            images = F.interpolate(images, size=self.shape, mode="bilinear", align_corners=False)
        x = images / 255
        return self.dense(self.features((x - self.mean) * self.inv))


@torch.inference_mode()
def infer(rgb, path, side=518, batch_size=12):
    state = weights(path)
    net = Predictor(state, size(*rgb.shape[-2:], side))
    pred = []
    for batch in rgb.split(batch_size):
        pred.append(net(batch))
    return torch.cat(pred)
