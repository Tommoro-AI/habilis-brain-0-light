"""DINOv3 vision backbone + simple per-camera projection (HSG-v2).

The legacy visual frontend (obs_kv_mode "shared"/"per_block_linear"): a frozen
DINOv3 ViT emits a per-camera patch-grid feature map, and a single 1×1
convolution (+ GroupNorm) projects each camera's channels to
``vision_proj_dim``. The v2 task encoder ("transformer") consumes the raw
DINOv3 tokens and skips this projection entirely.

HSG-v2 carries NO BatchNorm anywhere: every norm is LayerNorm/GroupNorm
(per-sample, no running stats), so the weight-EMA needs to track parameters
only and DDP needs no buffer synchronisation.
"""

from __future__ import annotations

from typing import Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F


def make_norm2d(num_features: int, norm_type: str = "group", num_groups: int = 32) -> nn.Module:
    """Return a 2-D normalisation layer (GroupNorm only).

    ``"group"`` → GroupNorm with a group count reduced to the largest divisor of
    ``num_features`` not exceeding ``num_groups`` (so small-channel layers stay valid).
    GroupNorm has no running stats → weight-EMA tracks parameters only and DDP needs no
    buffer sync. The old ``"batch"`` (BatchNorm2d) option was REMOVED from HSG-v2 — this
    applies to OUR modules only; the frozen HF DINOv3 backbone is never touched.
    """
    if norm_type == "group":
        g = max(1, min(int(num_groups), int(num_features)))
        while num_features % g != 0:
            g -= 1
        return nn.GroupNorm(g, num_features)
    raise ValueError(f"Unknown norm_type: {norm_type!r} (HSG-v2 supports 'group' only)")


# ---------------------------------------------------------------------------
# Backbone
# ---------------------------------------------------------------------------


class DinoBackbone(nn.Module):
    """Frozen DINOv3 ViT, returning per-camera feature maps shaped like a CNN's output.

    Input:  (B, 3, H, W) — images in [0, 1] (ImageNet normalisation is applied inside).
    Output: (B, D, h, w) — 4-D feature map so the downstream code (positional
            embeddings, projection, ``einops.rearrange``) works on a familiar layout.

    Args:
        model_id: Hugging Face id of the DINOv3 checkpoint.
        input_size: Side length of the square image fed into the ViT. Must be a
            multiple of the ViT patch size; the model interpolates positional
            embeddings internally if it differs from the pretraining size.
        freeze: When True (default) the backbone has ``requires_grad=False`` and stays
            in eval mode regardless of outer ``.train()`` calls.
    """

    def __init__(
        self,
        model_id: str = "facebook/dinov3-vits16-pretrain-lvd1689m",
        input_size: int = 224,
        freeze: bool = True,
    ):
        super().__init__()
        from transformers import AutoModel

        # Uses the local Hugging Face cache when the weights are there, otherwise downloads
        # them from the Hub. DINOv3 is a gated model: the download needs a Hub login whose
        # account has accepted the DINOv3 License on the model page.
        try:
            self.model = AutoModel.from_pretrained(model_id)
        except OSError as e:
            raise OSError(
                f"Could not load the vision backbone '{model_id}' from the Hugging Face cache "
                "or the Hub. DINOv3 weights are gated: accept the DINOv3 License on the model "
                f"page (https://huggingface.co/{model_id}) and run `huggingface-cli login`, "
                "or point HF_HOME at a cache that already holds the weights."
            ) from e
        self.input_size = int(input_size)
        patch_size = int(getattr(self.model.config, "patch_size", 16))
        self.patch_size = patch_size
        if self.input_size % patch_size != 0:
            raise ValueError(
                f"DINOv3 input_size={input_size} must be divisible by patch_size={patch_size}"
            )
        self.num_patches_side = self.input_size // patch_size
        self.feature_dim = int(getattr(self.model.config, "hidden_size", 384))

        # ImageNet stats — DINOv3 was pretrained with these. The dataset's per-feature
        # normaliser is set to IDENTITY for VISUAL (see HSGConfig), so images arrive in
        # [0, 1] and normalisation happens here.
        self.register_buffer("imagenet_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("imagenet_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        self._frozen = False
        self.set_frozen(freeze)

    def set_frozen(self, frozen: bool) -> None:
        """Freeze (requires_grad=False, eval mode, no_grad forward) or unfreeze the ViT.
        Unfreezing restores the module's outer train/eval mode."""
        self._frozen = bool(frozen)
        for p in self.model.parameters():
            p.requires_grad = not self._frozen
        if self._frozen:
            self.model.eval()
        else:
            self.model.train(self.training)

    @property
    def output_spatial_shape(self) -> Tuple[int, int]:
        return (self.num_patches_side, self.num_patches_side)

    def train(self, mode: bool = True):
        # Keep the frozen backbone in eval mode regardless of outer .train() calls.
        super().train(mode)
        if self._frozen:
            self.model.eval()
        return self

    def forward(self, img: Tensor) -> Tensor:
        # Resize to the ViT's native square input.
        if img.shape[-2] != self.input_size or img.shape[-1] != self.input_size:
            img = F.interpolate(
                img, size=(self.input_size, self.input_size), mode="bilinear", align_corners=False
            )
        # ImageNet normalisation.
        img = (img - self.imagenet_mean) / self.imagenet_std

        ctx = torch.no_grad() if self._frozen else torch.enable_grad()
        with ctx:
            out = self.model(pixel_values=img)

        # ViT returns (B, N_total, D) where N_total = N_special + N_patches. DINOv3 has CLS
        # plus a small number of register tokens, so we derive the special-token count from
        # how many extra tokens precede the expected patch grid.
        tokens_full = out.last_hidden_state
        n_patches = self.num_patches_side * self.num_patches_side
        n_special = tokens_full.size(1) - n_patches
        if n_special < 0:
            raise RuntimeError(
                f"DINOv3 returned {tokens_full.size(1)} tokens but expected at least "
                f"{n_patches} patch tokens (grid {self.num_patches_side}x{self.num_patches_side})."
            )
        tokens = tokens_full[:, n_special:]  # drop CLS + register tokens
        h = w = self.num_patches_side
        return tokens.transpose(1, 2).reshape(tokens.size(0), self.feature_dim, h, w).contiguous()


# ---------------------------------------------------------------------------
# Simple per-camera projection
# ---------------------------------------------------------------------------


class SimpleProjection(nn.Module):
    """1×1 channel projection (+ GroupNorm) over a patch-grid feature map.

    Legacy obs_kv_mode "shared"/"per_block_linear" only (the v2 task encoder consumes
    raw DINOv3 tokens). 1×1 conv → no patch-to-patch mixing, so DINOv3's per-patch
    representation is preserved almost verbatim; the norm absorbs per-camera /
    per-episode magnitude variance of the frozen features. GroupNorm replaced the old
    BatchNorm (HSG-v2 carries no BN — no running stats, EMA/DDP need no buffer
    handling). NOT weight-compatible with old BN checkpoints of these legacy modes.
    """

    def __init__(self, dim_in: int, dim_out: int):
        super().__init__()
        self.proj = nn.Conv2d(dim_in, dim_out, kernel_size=1, bias=False)
        self.norm = make_norm2d(dim_out, "group")
        self.dim_out = int(dim_out)

    def forward(self, x: Tensor) -> Tensor:
        # x: (B, D_in, h, w) → (B, D_out, h, w)
        return self.norm(self.proj(x))
