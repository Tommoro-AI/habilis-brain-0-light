#!/usr/bin/env python

# Copyright 2024 Tony Z. Zhao and The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""DINOv3 + DiT action policy (HSG-v2).

v2: the visual transformer is a TASK ENCODER — it fuses the DINOv3 tokens with
the proprioceptive state (joint + gripper tokens) and its per-layer outputs are
the DiT's cross-attention K/V. The pipeline is:

    images ─► DINOv3 (frozen) ─────────► ┐
    task ─► LanguageEncoder ─► lang_proj ┤  [v3, optional]
                                         ├─► Task Encoder (L layers) ─► per-layer K/V ─► DiT
    state ─► StateTokenizer ────────────┘         │ (final tokens)   (AdaLN: timestep only)
                                          ├─► heatmap aux head(s)  [optional]
                                          └─► discrete gripper head
                                                                     ▼
                                            rectified-flow velocity → action chunk

There is no VAE and no encoder-decoder action transformer. A learnable
per-camera id embedding (+ a shared 2-D sinusoidal position embedding) lets the
encoder distinguish which token came from which view. Token order inside the task
encoder is [image tokens, language token (v3), (optional word tokens), state tokens]:
image offsets stay valid for the heatmap heads and the gripper state token stays LAST for the
gripper head's mask. Word tokens are dropped again after the encoder.
"""

import math
from collections import deque

import einops
import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE

from .pretrained import PreTrainedPolicy

from .components import VISION_ENCODER, apply_frozen_components, parse_components
from .configuration import HSGConfig
from .dinov3_backbone import DinoBackbone, SimpleProjection, make_norm2d
from .dit_action_expert import DiTActionExpert
from .language_encoder import LanguageEncoder


class HSGPolicy(PreTrainedPolicy):
    """DINOv3 + DiT (rectified-flow) action-chunking policy."""

    config_class = HSGConfig
    name = "hbzl"

    def __init__(self, config: HSGConfig, **kwargs):
        super().__init__(config)
        config.validate_features()
        self.config = config

        self.model = HSGModel(config)
        # Components absent from this model (e.g. heatmap_head with heatmap aux off) are
        # ignored here; hsg.train reports them.
        self.set_frozen_components(config.frozen_components)

        self.reset()

    def set_frozen_components(self, frozen) -> list[str]:
        """Freeze exactly ``frozen`` (unfreeze everything else) and record it in the config.
        Returns requested components that this model does not have."""
        frozen = parse_components(frozen)
        missing = apply_frozen_components(self.model, frozen)
        self.config.frozen_components = frozen
        self.config.dinov3_freeze = VISION_ENCODER in frozen
        return missing

    def get_optim_params(self) -> dict:
        # Groups: DINOv3 backbone (own small lr), the DiT (task encoder + action expert;
        # optional own lr) and everything else. Frozen components (requires_grad=False)
        # never enter the optimiser; empty groups are dropped.
        backbone_params = [
            p for n, p in self.named_parameters() if n.startswith("model.backbone") and p.requires_grad
        ]
        dit_params = [
            p for n, p in self.named_parameters() if n.startswith("model.dit") and p.requires_grad
        ]
        other_params = [
            p
            for n, p in self.named_parameters()
            if p.requires_grad
            and not n.startswith("model.backbone")
            and not n.startswith("model.dit")
        ]
        groups = [{"params": other_params}] if other_params else []
        if backbone_params:
            groups.append({"params": backbone_params, "lr": self.config.optimizer_lr_backbone})
        if dit_params:
            lr_dit = self.config.optimizer_lr_dit
            if lr_dit is None:
                lr_dit = self.config.optimizer_lr
            groups.append({"params": dit_params, "lr": lr_dit})
        return groups

    def reset(self):
        """This should be called whenever the environment is reset."""
        self._action_queue = deque([], maxlen=self.config.n_action_steps)

    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor]) -> Tensor:
        """Select a single action given environment observations.

        Wraps ``predict_action_chunk`` with an action queue so the policy is only
        queried when the queue is empty.
        """
        self.eval()

        if len(self._action_queue) == 0:
            actions = self.predict_action_chunk(batch)[:, : self.config.n_action_steps]
            # (B, n_action_steps, action_dim) → queue holds (n_action_steps, B, *).
            self._action_queue.extend(actions.transpose(0, 1))
        return self._action_queue.popleft()

    def build_rtc_guide_weights(self, delay: int | None = None) -> Tensor:
        """RTC guidance weights, shaped (chunk, action_dim).

        The per-index ramp (frozen d / soft / free) is applied ONLY to the smoothly-varying
        joints — the arm dims (``delta_action_dims``). The gripper / base dims are left FREE
        (weight 0) so grasp commands follow the fresh model prediction: smoothing a
        near-binary gripper toward the previous plan delays/attenuates the close and makes it
        oscillate (close↔open) across re-plans.
        """
        from .dit_action_expert import build_rtc_weights

        w1d = build_rtc_weights(
            self.config.chunk_size,
            self.config.rtc_delay if delay is None else delay,
            self.config.rtc_soft_steps,
            self.config.rtc_guidance_weight,
            self.config.rtc_decay,
        )  # (chunk,)
        action_dim = self.config.action_feature.shape[0]
        # RTC guides the flow, whose dims are the NON-gripper (arm) dims when the discrete
        # gripper head is active. Build weights in the flow-dim space and guide the delta dims.
        gripper_dims = set(self.config.gripper_dims or [])
        flow_dims = [i for i in range(action_dim) if i not in gripper_dims]
        guide_dims = set(self.config.delta_action_dims) or set(flow_dims)
        guided_pos = [j for j, i in enumerate(flow_dims) if i in guide_dims]
        w2d = torch.zeros(self.config.chunk_size, len(flow_dims), dtype=w1d.dtype)
        w2d[:, guided_pos] = w1d[:, None]
        return w2d

    @torch.no_grad()
    def predict_action_chunk(
        self, batch: dict[str, Tensor], prev_actions: Tensor | None = None
    ) -> Tensor:
        """Predict a chunk of actions via N-step rectified-flow Euler integration.

        Real-Time Chunking: when ``prev_actions`` (the previous plan aligned to this chunk,
        in the model's normalized output space) is given and ``config.rtc_enabled``, the RF
        sampler is guided toward it via ``build_rtc_guide_weights`` for a smooth hand-off.
        """
        self.eval()

        batch = dict(batch)  # shallow copy so mutations don't touch the caller's dict
        if self.config.image_features:
            batch[OBS_IMAGES] = [batch[key] for key in self.config.image_features]
        # Removing GT actions routes HSGModel.forward through the RF sampler instead of the
        # velocity-prediction (training) path.
        batch.pop(ACTION, None)

        if prev_actions is not None and getattr(self.config, "trtc_inference", False):
            # TRTC: hard prefix conditioning (trained-in). No guide weights, no overhead.
            batch["trtc_prefix"] = prev_actions
        elif prev_actions is not None and getattr(self.config, "rtc_enabled", False):
            batch["rtc_prev_actions"] = prev_actions
            batch["rtc_guide_weights"] = self.build_rtc_guide_weights()

        actions, _, _ = self.model(batch)  # heatmap + gripper-logit aux unused at inference
        return actions

    def forward(self, batch: dict[str, Tensor], return_parts: bool = False):
        """Run one rectified-flow training step and return ``(loss, loss_dict)``.

        ``return_parts=True`` (PCGrad training) additionally returns the loss split
        ``(loss_act, loss_aux)``: loss_act = rf + weighted gripper BCE (the ACTION
        objective — the gripper head supervises actuation, so it belongs with the
        actions), loss_aux = weighted heatmap grounding loss (None when no heatmap
        term was computed this batch). loss == loss_act + loss_aux always.
        """
        if self.config.image_features:
            batch = dict(batch)  # shallow copy so adding a key doesn't modify the original
            batch[OBS_IMAGES] = [batch[key] for key in self.config.image_features]

        (v_pred, v_target, pad_mask, prefix_mask), heatmap_predictions, gripper_logits = self.model(batch)
        # loss_on_pad: keep the padded tail (episode-final-frame repeats) IN the rf and
        # gripper losses — teaches "hold the final pose + keep the flipped end-signal
        # trigger" instead of leaving post-episode rows unsupervised.
        if getattr(self.config, "loss_on_pad", False):
            pad_mask = None

        # TRTC prefix rows are clean CONDITIONING inputs, never targets — excluded from the
        # RF loss unconditionally (independent of loss_on_pad, which only governs the pad
        # tail: pad rows are real targets worth supervising, prefix rows are given answers).
        rf_invalid = prefix_mask
        if pad_mask is not None:
            rf_invalid = pad_mask if rf_invalid is None else (rf_invalid | pad_mask)

        # MSE over the non-masked action steps (the network outputs a velocity field).
        sq_err = (v_pred - v_target).pow(2)
        if rf_invalid is not None:
            valid = (~rf_invalid).unsqueeze(-1).to(dtype=sq_err.dtype)
            rf_loss = (sq_err * valid).sum() / valid.sum().clamp_min(1.0) / sq_err.shape[-1]
        else:
            rf_loss = sq_err.mean()

        loss_dict = {"rf_loss": rf_loss.item()}
        # Executed-window RF (logging only): rows [2, 14) are what serving actually runs
        # (delay 2-4, stride 8-10), so unlike the full-chunk mean this is comparable
        # across chunk sizes — the far rows that never execute stay out of it.
        lo, hi = 2, min(14, sq_err.shape[1])
        if hi > lo:
            ex = sq_err[:, lo:hi]
            if rf_invalid is not None:
                vex = (~rf_invalid[:, lo:hi]).unsqueeze(-1).to(dtype=ex.dtype)
                rf_exec = (ex * vex).sum() / vex.sum().clamp_min(1.0) / ex.shape[-1]
            else:
                rf_exec = ex.mean()
            loss_dict["rf_exec"] = rf_exec.item()
        loss_act = rf_loss  # the ACTION objective (rf + gripper); heatmap accrues to loss_aux
        loss_aux: Tensor | None = None

        # Heatmap aux loss (Hindsight Spatial Guidance). Per camera: interpolate the predicted
        # logits to the GT resolution, BCE-with-logits, masking out samples that carry no real
        # label (heatmap_valid == 0). Averaged over cameras, weighted by heatmap_aux_loss_weight.
        if heatmap_predictions:
            heatmap_loss = 0.0
            n_terms = 0
            skipped_logits: list[Tensor] = []
            for cam_key, pred_logits in heatmap_predictions.items():
                target = _normalize_heatmap_shape(batch[heatmap_input_key(cam_key)])
                pred_logits = F.interpolate(
                    pred_logits, size=target.shape[-2:], mode="bilinear", align_corners=False
                )
                valid = batch.get(heatmap_valid_key(cam_key))
                if valid is not None:
                    bsz = pred_logits.shape[0]
                    w = valid.reshape(bsz, 1, 1, 1).to(dtype=pred_logits.dtype)
                    valid_count = w.sum()
                    if valid_count.item() == 0.0:
                        skipped_logits.append(pred_logits)
                        continue  # no labelled samples for this cam in this batch → skip
                    per_elem = F.binary_cross_entropy_with_logits(
                        pred_logits, target, reduction="none"
                    )
                    px = per_elem.shape[-1] * per_elem.shape[-2]
                    cam_loss = (per_elem * w).sum() / (valid_count * px)
                else:
                    cam_loss = F.binary_cross_entropy_with_logits(pred_logits, target)
                heatmap_loss = heatmap_loss + cam_loss
                n_terms += 1
            if n_terms > 0:
                heatmap_loss = heatmap_loss / n_terms
                loss_dict["heatmap_loss"] = heatmap_loss.item()
                loss_aux = self.config.heatmap_aux_loss_weight * heatmap_loss
            if skipped_logits and torch.distributed.is_available() and torch.distributed.is_initialized():
                # DDP needs every trainable parameter in the graph on every rank: a skipped
                # head (no labelled frame in THIS rank's batch, e.g. --heatmap-skip-zero-frames)
                # would otherwise get no gradient and DDP aborts with "Expected to have finished
                # reduction in the prior iteration". A zero-weight term keeps the head in the
                # graph (zero local gradient; the all-reduce averages in the other ranks' real
                # gradients). Single-process runs are left untouched (no grad → AdamW skips it).
                keep = sum(p.sum() for p in skipped_logits) * 0.0
                loss_aux = keep if loss_aux is None else loss_aux + keep

        # Discrete gripper head BCE. Target = binarized GT gripper (dims carry raw [0,1] under
        # identity action stats). Masked over non-padded steps; weighted by gripper_loss_weight.
        # The TRTC prefix_mask is deliberately NOT applied here: the gripper head is obs-only
        # (it never sees the clean action prefix), so prefix rows are leak-free supervision.
        if gripper_logits is not None:
            gdims = self.model.gripper_dims
            g_gt = batch[ACTION][..., gdims]  # (B, H, n_gripper), raw [0,1]
            g_target = (g_gt > 0.5).to(gripper_logits.dtype)
            if pad_mask is not None:
                gmask = (~pad_mask).unsqueeze(-1).to(gripper_logits.dtype)
                per = F.binary_cross_entropy_with_logits(gripper_logits, g_target, reduction="none")
                gripper_loss = (per * gmask).sum() / gmask.sum().clamp_min(1.0) / gripper_logits.shape[-1]
            else:
                gripper_loss = F.binary_cross_entropy_with_logits(gripper_logits, g_target)
            loss_dict["gripper_loss"] = gripper_loss.item()
            loss_act = loss_act + self.config.gripper_loss_weight * gripper_loss

        loss = loss_act if loss_aux is None else loss_act + loss_aux
        if return_parts:
            return loss, loss_dict, (loss_act, loss_aux)
        return loss, loss_dict


class GripperHead(nn.Module):
    """Obs-only discrete gripper head.

    ``chunk_size`` learned query tokens cross-attend the task encoder's final-layer tokens,
    then a 2-layer MLP maps each query to ``n_gripper`` logits — a crisp per-chunk-step
    open/close decision (sigmoid + BCE), decoupled from the continuous flow-matching arm
    head. Timestep-INDEPENDENT (reads the same ``final_visual_tokens`` the heatmap aux head
    uses), so it is computed once per observation. Norm-free of running buffers
    (LayerNorm + MHA) → EMA-clean.

    v2 (state_to_encoder): state conditioning comes through the encoder tokens, so the head
    takes no direct state input (``dim_state=0``). Legacy (state_to_encoder=False): the head
    keeps its direct state projection added to the queries.
    """

    def __init__(self, dim: int, chunk_size: int, n_gripper: int, dim_state: int = 0,
                 num_heads: int = 4, mlp_ratio: float = 2.0):
        super().__init__()
        self.chunk_size = int(chunk_size)
        self.n_gripper = int(n_gripper)
        self.query = nn.Parameter(torch.randn(chunk_size, dim) * 0.02)  # H per-step queries
        self.state_proj = nn.Linear(dim_state, dim) if dim_state > 0 else None
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        hidden = max(1, int(dim * mlp_ratio))
        self.mlp = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, n_gripper)
        )

    def forward(self, visual_tokens: Tensor, state: Tensor | None = None) -> Tensor:
        """visual_tokens (B, N, dim), state (B, dim_state) | None → logits (B, chunk, n_gripper)."""
        b = visual_tokens.shape[0]
        q = self.query.unsqueeze(0).expand(b, -1, -1)  # (B, H, dim)
        if self.state_proj is not None and state is not None and state.shape[-1] > 0:
            q = q + self.state_proj(state).unsqueeze(1)
        attn_out, _ = self.attn(self.norm_q(q), self.norm_kv(visual_tokens), self.norm_kv(visual_tokens))
        return self.mlp(q + attn_out)  # (B, H, n_gripper)


class StateTokenizer(nn.Module):
    """v2 — proprioceptive state → task-encoder tokens.

    The state vector is split into the ARM-JOINT dims and the GRIPPER dims (the
    ``gripper_dims`` entries that fall inside the state; state layout ↔ action layout for
    j < dim_state, the same convention the gripper head's copycat mask used). Each group gets
    its own 2-layer MLP embedder → ONE token, so no extra modality embedding is needed (the
    per-group MLP bias already is one). Token order is [joint, gripper] — the gripper token is
    LAST, which lets the gripper head drop it from its K/V by slicing.

    State-token dropout (train only): each token is independently replaced by a learned null
    token with probability ``dropout`` — guards against the proprioception shortcut and keeps
    a well-defined "no state" input.
    """

    def __init__(self, dim_state: int, gripper_state_dims: list[int], dim: int,
                 dropout: float = 0.1):
        super().__init__()
        assert dim_state > 0, "StateTokenizer requires a non-empty state."
        self.dropout = float(dropout)
        gset = {int(i) for i in gripper_state_dims if 0 <= int(i) < dim_state}
        joint_dims = [i for i in range(dim_state) if i not in gset]
        self.group_names: list[str] = []
        dims_by_group: list[list[int]] = []
        if joint_dims:
            self.group_names.append("joint")
            dims_by_group.append(joint_dims)
        if gset:
            self.group_names.append("gripper")
            dims_by_group.append(sorted(gset))
        self.embedders = nn.ModuleDict(
            {
                name: nn.Sequential(nn.Linear(len(dims), dim), nn.SiLU(), nn.Linear(dim, dim))
                for name, dims in zip(self.group_names, dims_by_group, strict=True)
            }
        )
        for name, dims in zip(self.group_names, dims_by_group, strict=True):
            self.register_buffer(
                f"_dims_{name}", torch.tensor(dims, dtype=torch.long), persistent=False
            )
        self.null_tokens = nn.Parameter(torch.zeros(len(self.group_names), dim))

    @property
    def num_tokens(self) -> int:
        return len(self.group_names)

    @property
    def has_gripper_token(self) -> bool:
        return "gripper" in self.group_names

    def forward(self, state: Tensor) -> Tensor:
        """state (B, dim_state) → tokens (B, num_tokens, dim), gripper token last."""
        toks = [
            self.embedders[name](state.index_select(-1, getattr(self, f"_dims_{name}")))
            for name in self.group_names
        ]
        x = torch.stack(toks, dim=1)  # (B, G, dim)
        if self.training and self.dropout > 0.0:
            drop = torch.rand(x.shape[0], x.shape[1], 1, device=x.device) < self.dropout
            x = torch.where(drop, self.null_tokens.unsqueeze(0).to(dtype=x.dtype), x)
        return x


class HSGModel(nn.Module):
    """DINOv3 + DiT network underlying ``HSGPolicy``.

    Vision: each camera → frozen DINOv3. The patch grids get a shared 2-D sinusoidal
    position embedding plus a learnable per-camera id embedding, are flattened and
    concatenated into a single token bag.

    v2 task encoder (obs_kv_mode="transformer" + state_to_encoder): the image tokens and
    the state tokens (StateTokenizer, appended last) run through the visual transformer;
    its per-layer outputs are the DiT's cross-attention K/V, and its final-layer tokens
    feed the heatmap aux heads and the discrete gripper head.

    Action: the DiT action expert predicts a rectified-flow velocity field conditioned
    on the timestep (state rides in through the shared K/V; ``dit_state_condition``
    re-adds it to AdaLN as an ablation); an action chunk is produced by N-step Euler
    integration.
    """

    def __init__(self, config: HSGConfig):
        super().__init__()
        self.config = config

        assert config.image_features, "DINOv3 + DiT policy requires image inputs."

        self.backbone = DinoBackbone(
            model_id=config.dinov3_model_id,
            input_size=config.dinov3_input_size,
            freeze=config.dinov3_freeze,
        )
        # K/V source. In "transformer" the DiT's visual transformer replaces the
        # per-camera SimpleProjection and consumes raw DINOv3 tokens (obs width = backbone
        # hidden size). "shared"/"per_block_linear" keep the 1×1 projection.
        self.vision_proj = None
        if config.obs_kv_mode == "transformer":
            obs_dim = self.backbone.feature_dim
        else:
            obs_dim = config.vision_proj_dim
            self.vision_proj = SimpleProjection(dim_in=self.backbone.feature_dim, dim_out=obs_dim)

        # DiT observation-token positional signals (both live in obs_dim space, added to
        # the projected patches before DiT.obs_in_proj reduces them to dit_dim).
        #  (a) shared 2-D sinusoidal pos embed — depends on (H, W) only.
        self.dit_cam_pos_embed = SinusoidalPositionEmbedding2d(obs_dim // 2)
        #  (b) learnable per-camera id embed — distinguishes which view each token is from.
        #      Zero-init so it is inert at step 0 and gradient flow activates it.
        num_cams = len(config.image_features)
        self.dit_cam_id_embed: nn.Embedding | None = None
        if num_cams > 0:
            self.dit_cam_id_embed = nn.Embedding(num_cams, obs_dim)
            nn.init.zeros_(self.dit_cam_id_embed.weight)

        state_dim = config.robot_state_feature.shape[0] if config.robot_state_feature else 0

        # Discrete gripper head split: the flow models only the complementary (arm) dims;
        # the gripper/trigger dims are predicted by a separate binary head. Empty ⇒ legacy
        # (flow over all action dims). flow_dims/gripper_dims are indices into the full vector.
        action_dim_full = config.action_feature.shape[0]
        self.gripper_dims = sorted(int(i) for i in (config.gripper_dims or []))
        self.flow_dims = [i for i in range(action_dim_full) if i not in self.gripper_dims]
        flow_action_dim = len(self.flow_dims)

        # v2 — state → task-encoder tokens (joint token + gripper token, appended after the
        # image tokens inside the visual transformer). Tokens live at dit_dim (the encoder's
        # internal width), bypassing the encoder's in_proj.
        self.state_tokenizer: StateTokenizer | None = None
        if config.state_to_encoder and state_dim > 0:
            self.state_tokenizer = StateTokenizer(
                dim_state=state_dim,
                gripper_state_dims=self.gripper_dims,
                dim=config.dit_dim,
                dropout=config.state_token_dropout,
            )

        # v3 — language command → ONE task-encoder token. The frozen encoder's unit-norm
        # sentence embedding goes through LayerNorm + Linear to dit_dim (the shared per-token
        # projection, like the image tokens' in_proj); the Linear bias doubles as the
        # modality embedding, as for the state tokens.
        self.lang_encoder: LanguageEncoder | None = None
        self.lang_proj: nn.Module | None = None
        if config.language_encoder_id:
            self.lang_encoder = LanguageEncoder(
                config.language_encoder_id, max_length=config.language_max_length
            )
            d_lang = self.lang_encoder.feature_dim
            self.lang_proj = nn.Sequential(nn.LayerNorm(d_lang), nn.Linear(d_lang, config.dit_dim))
        # word tokens — the encoder's layer-L per-token hidden states as extra encoder tokens:
        # one shared LayerNorm + Linear for every word token (its own bias = the word-token
        # modality embedding, distinct from the sentence token's lang_proj bias).
        self.lang_token_layer = int(getattr(config, "language_token_layer", 0) or 0)
        self.lang_tok_proj: nn.Module | None = None
        if self.lang_encoder is not None and self.lang_token_layer > 0:
            if self.lang_token_layer > self.lang_encoder.num_layers:
                raise ValueError(
                    f"language_token_layer={self.lang_token_layer} but the encoder has "
                    f"{self.lang_encoder.num_layers} layers"
                )
            d_lang = self.lang_encoder.feature_dim
            self.lang_tok_proj = nn.Sequential(nn.LayerNorm(d_lang), nn.Linear(d_lang, config.dit_dim))

        self.dit = DiTActionExpert(
            action_dim=flow_action_dim,
            chunk_size=config.chunk_size,
            dim_obs=obs_dim,
            dim_state=state_dim,
            dim_z=1,  # unused: the baseline has no VAE latent
            dim_dit=config.dit_dim,
            num_layers=config.dit_num_layers,
            num_heads=config.dit_num_heads,
            mlp_ratio=config.dit_mlp_ratio,
            num_sample_steps=config.rf_num_sample_steps,
            use_z=False,
            beta_alpha=config.rf_beta_alpha,
            beta_beta=config.rf_beta_beta,
            obs_kv_mode=config.obs_kv_mode,
            vt_num_heads=config.visual_transformer_num_heads,
            vt_mlp_ratio=config.visual_transformer_mlp_ratio,
            vt_dropout=config.visual_transformer_dropout,
            use_state_condition=config.dit_state_condition,
            qk_norm=bool(getattr(config, "qk_norm", False)),
        )

        # Heatmap aux (Hindsight Spatial Guidance) — VT-only. Each head reads the visual
        # transformer's final-layer tokens (width = dit_dim), sliced back per camera and
        # reshaped to a grid. Config validation already forbids heatmap with non-transformer
        # obs_kv_mode, so this only ever populates in the transformer path.
        self.heatmap_aux_heads = nn.ModuleDict()
        if (
            config.obs_kv_mode == "transformer"
            and config.use_heatmap_aux_loss
            and config.heatmap_camera_keys
        ):
            for cam_key in config.heatmap_camera_keys:
                sk = _sanitize_module_key(cam_key)
                if config.heatmap_aux_head_type == "token_mlp":
                    self.heatmap_aux_heads[sk] = TokenMLPHeatmapHead(in_channels=config.dit_dim)
                else:
                    self.heatmap_aux_heads[sk] = HeatmapPredictionHead(
                        in_channels=config.dit_dim,
                        norm_type=config.norm_type,
                        num_groups=config.gn_num_groups,
                    )

        # Discrete gripper head (obs-only): reads the task encoder's final tokens →
        # H×n_gripper logits. Only built when gripper_dims is non-empty. With
        # state_to_encoder the head takes NO direct state input (state conditioning comes
        # through the encoder tokens); legacy keeps the direct state projection.
        self.gripper_head: GripperHead | None = None
        if self.gripper_dims:
            self.gripper_head = GripperHead(
                dim=config.dit_dim,
                chunk_size=config.chunk_size,
                n_gripper=len(self.gripper_dims),
                dim_state=0 if self.state_tokenizer is not None else state_dim,
                num_heads=config.gripper_head_num_heads,
                mlp_ratio=config.gripper_head_mlp_ratio,
            )

    def _build_image_tokens(
        self, batch: dict[str, Tensor]
    ) -> tuple[Tensor, list[tuple[str, str, int, int]]]:
        """Return the concatenated obs token bag and, for the VT aux path, the per-camera
        token spans ``(cam_key, sk, h, w)`` in concat order so a head can slice the
        transformer's final-layer output back per camera."""
        image_keys = list(self.config.image_features.keys())
        tokens_list: list[Tensor] = []
        spans: list[tuple[str, str, int, int]] = []
        for cam_key, img in zip(image_keys, batch[OBS_IMAGES], strict=True):
            feat = self.backbone(img)          # (B, D_dino, h, w)
            if self.vision_proj is not None:   # skipped in transformer mode (raw DINOv3 tokens)
                feat = self.vision_proj(feat)  # (B, obs_dim, h, w)
            pos = self.dit_cam_pos_embed(feat).to(dtype=feat.dtype)
            tok = feat + pos
            if self.dit_cam_id_embed is not None:
                cam_idx = image_keys.index(cam_key)
                cam_vec = self.dit_cam_id_embed.weight[cam_idx].to(dtype=feat.dtype)
                tok = tok + cam_vec.view(1, -1, 1, 1)  # broadcast over every patch
            h_c, w_c = int(feat.shape[-2]), int(feat.shape[-1])
            spans.append((cam_key, _sanitize_module_key(cam_key), h_c, w_c))
            tokens_list.append(einops.rearrange(tok, "b c h w -> b (h w) c"))
        return torch.cat(tokens_list, dim=1), spans  # (B, N_tokens, obs_dim), spans

    def _batch_tasks(self, batch: dict, batch_size: int) -> list[str]:
        tasks = batch.get("task")
        if tasks is None:
            raise ValueError(
                "this policy is language-conditioned (language_encoder_id="
                f"{self.config.language_encoder_id!r}) but the batch has no 'task' command"
            )
        if isinstance(tasks, str):
            tasks = [tasks]
        tasks = list(tasks)
        if len(tasks) == 1 and batch_size > 1:
            tasks = tasks * batch_size  # one command for the whole batch
        if len(tasks) != batch_size:
            raise ValueError(f"got {len(tasks)} task strings for a batch of {batch_size}")
        return tasks

    def _build_language_token(self, batch: dict, batch_size: int, device) -> Tensor:
        """``batch["task"]`` (one command string per sample) → (B, 1, dit_dim)."""
        tasks = self._batch_tasks(batch, batch_size)
        emb = self.lang_encoder(tasks, device=device)  # (B, D_lang), frozen + cached
        return self.lang_proj(emb).unsqueeze(1)  # (B, 1, dit_dim)

    def _build_language_word_tokens(self, batch: dict, batch_size: int, device) -> tuple[Tensor, Tensor]:
        """Word tokens: ``batch["task"]`` → ((B, T, dit_dim) word tokens, (B, T) pad mask)."""
        tasks = self._batch_tasks(batch, batch_size)
        hs, pad = self.lang_encoder.encode_tokens(tasks, self.lang_token_layer, device=device)
        return self.lang_tok_proj(hs), pad

    def forward(self, batch: dict[str, Tensor]):
        """Returns ``(action_output, heatmap_predictions)``.
        Training (GT actions present): action_output = ``(v_pred, v_target, pad_mask)``.
        Inference (no GT actions): action_output = a sampled chunk ``(B, S, action_dim)``.
        heatmap_predictions is a possibly-empty dict {cam_key → logit map (B, 1, h, w)}.
        """
        batch_size = batch[OBS_IMAGES][0].shape[0]
        image_tokens, spans = self._build_image_tokens(batch)

        if self.config.robot_state_feature:
            state = batch[OBS_STATE]
        else:
            state = torch.zeros(
                batch_size, 0, device=image_tokens.device, dtype=image_tokens.dtype
            )

        # v2 — state tokens for the task encoder (train-time per-token dropout happens
        # inside the tokenizer). None ⇒ legacy (state via the DiT AdaLN condition only).
        state_tokens = None
        if self.state_tokenizer is not None:
            state_tokens = self.state_tokenizer(state)

        # v3 — language token, placed BEFORE the state tokens so the gripper state token
        # stays last (gripper-head copycat mask) and image offsets are untouched.
        extra_tokens = state_tokens
        extra_pad = None  # (B, N_extra) key-padding mask, only with variable-length word tokens
        word_span = None  # (start, end) of the word tokens inside the encoder sequence
        if self.lang_encoder is not None:
            lang_tokens = self._build_language_token(batch, batch_size, image_tokens.device)
            parts = [lang_tokens]
            if self.lang_tok_proj is not None:
                word_tokens, word_pad = self._build_language_word_tokens(
                    batch, batch_size, image_tokens.device
                )
                parts.append(word_tokens.to(dtype=lang_tokens.dtype))
                start = image_tokens.shape[1] + 1
                word_span = (start, start + word_tokens.shape[1])
                n_state = 0 if state_tokens is None else state_tokens.shape[1]
                no_pad = torch.zeros(batch_size, 1, dtype=torch.bool, device=word_pad.device)
                extra_pad = torch.cat(
                    [no_pad, word_pad, no_pad.new_zeros(batch_size, n_state)], dim=1
                )
            if state_tokens is not None:
                parts.append(state_tokens)
                dtype = state_tokens.dtype
            else:
                dtype = lang_tokens.dtype
            extra_tokens = torch.cat([p.to(dtype=dtype) for p in parts], dim=1)

        # Encode observation K/V once (transformer/per_block_linear return a per-layer list;
        # shared returns a single tensor) plus the final-layer encoder tokens the aux heads
        # read (image tokens first, then language, state tokens last). The Euler sampler
        # reuses obs_kv.
        obs_kv, final_visual_tokens = self.dit.encode_obs(
            image_tokens, state_tokens=extra_tokens, state_pad=extra_pad
        )
        # Word tokens: the word tokens were task-encoder INPUTS only — drop them from every
        # per-layer K/V bag and from the final tokens, so the DiT / aux heads see exactly the
        # baseline layout [image | sentence | state] (no padded keys anywhere downstream).
        if word_span is not None:
            a, b = word_span

            def _drop(t: Tensor) -> Tensor:
                return torch.cat([t[:, :a], t[:, b:]], dim=1)

            obs_kv = [_drop(t) for t in obs_kv]
            final_visual_tokens = _drop(final_visual_tokens)

        # Heatmap aux: slice the encoder's final-layer tokens back per camera (concat order ==
        # spans order; state tokens sit AFTER every image span), reshape to a grid, and predict
        # the heatmap logits.
        heatmap_predictions: dict[str, Tensor] = {}
        if self.heatmap_aux_heads and final_visual_tokens is not None:
            offset = 0
            for cam_key, sk, h_c, w_c in spans:
                n = h_c * w_c
                slc = final_visual_tokens[:, offset : offset + n, :]
                offset += n
                if sk in self.heatmap_aux_heads:
                    feat = einops.rearrange(slc, "b (h w) c -> b c h w", h=h_c, w=w_c)
                    heatmap_predictions[cam_key] = self.heatmap_aux_heads[sk](feat)

        # Discrete gripper head (obs-only): H×n_gripper logits from the encoder final tokens.
        # Copycat fix (gripper_head_mask_gripper_state): the head must not see the gripper's
        # OWN current state or it shortcuts to "predict ≈ current gripper" instead of the
        # visual grasp cue. v2: drop the gripper state token (always LAST) from the head's
        # K/V; legacy: zero the gripper dims of the head's direct state input.
        gripper_logits = None
        if self.gripper_head is not None and final_visual_tokens is not None:
            if self.state_tokenizer is not None:
                kv = final_visual_tokens
                if (
                    self.config.gripper_head_mask_gripper_state
                    and self.state_tokenizer.has_gripper_token
                ):
                    kv = kv[:, :-1, :]
                gripper_logits = self.gripper_head(kv)  # (B, H, n_gripper)
            else:
                g_state = state
                if self.config.gripper_head_mask_gripper_state and self.gripper_dims and state.shape[-1] > 0:
                    g_state = state.clone()
                    gd = [i for i in self.gripper_dims if i < state.shape[-1]]
                    g_state[..., gd] = 0.0
                gripper_logits = self.gripper_head(final_visual_tokens, g_state)  # (B, H, n_gripper)

        if ACTION in batch:
            # Flow trains only on the arm (flow_dims); the gripper dims are the BCE head's job.
            gt = batch[ACTION]
            gt_flow = gt[..., self.flow_dims] if self.gripper_dims else gt
            action_output = self.dit.training_loss_inputs(
                obs_kv=obs_kv,
                state=state,
                z=None,
                gt_actions=gt_flow,
                action_pad=batch.get("action_is_pad"),
                trtc_max_delay=(
                    int(getattr(self.config, "trtc_max_delay", 0))
                    if getattr(self.config, "trtc", False)
                    else 0
                ),
                trtc_delay_decay=float(getattr(self.config, "trtc_delay_decay", 0.0) or 0.0),
            )
            return action_output, heatmap_predictions, gripper_logits
        # Real-Time Chunking guidance (optional): the caller may inject the previous plan
        # (normalized, aligned to this chunk) + per-index weights via the batch; dit.sample
        # treats both-None as a plain sample. prev_actions arrives in the FULL action space →
        # slice to the flow dims for the arm sampler.
        prev = batch.get("rtc_prev_actions")
        if prev is not None and self.gripper_dims:
            prev = prev[..., self.flow_dims]
        # TRTC hard prefix (trained-in conditioning): the previous plan aligned to this
        # chunk, of which the first rtc_delay rows are clamped clean during sampling.
        trtc_prefix = batch.get("trtc_prefix")
        if trtc_prefix is not None and self.gripper_dims:
            trtc_prefix = trtc_prefix[..., self.flow_dims]
        arm = self.dit.sample(
            obs_kv=obs_kv,
            state=state,
            z=None,
            prev_actions=prev,
            guide_weights=batch.get("rtc_guide_weights"),
            prefix_actions=trtc_prefix,
            prefix_len=(int(getattr(self.config, "rtc_delay", 0)) if trtc_prefix is not None else 0),
        )
        if not self.gripper_dims:
            return arm, heatmap_predictions, gripper_logits
        # Assemble the full action: arm (flow) into flow_dims, thresholded gripper into
        # gripper_dims. The full vector rides through the (identity) postprocessor unchanged;
        # the serving code reconstructs the delta dims (arm) and leaves the binary gripper as-is.
        full = arm.new_zeros(arm.shape[0], arm.shape[1], self.config.action_feature.shape[0])
        full[..., self.flow_dims] = arm
        if gripper_logits is not None:
            full[..., self.gripper_dims] = (torch.sigmoid(gripper_logits) > 0.5).to(arm.dtype)
        return full, heatmap_predictions, gripper_logits


class SinusoidalPositionEmbedding2d(nn.Module):
    """2D sinusoidal positional embeddings (as in DETR).

    Position indices are normalised to [0, 2π] along each axis. ``forward`` takes a
    (B, C, H, W) feature map and returns a (1, C, H, W) embedding with C = 2·dimension.
    """

    def __init__(self, dimension: int):
        super().__init__()
        self.dimension = dimension
        self._two_pi = 2 * math.pi
        self._eps = 1e-6
        self._temperature = 10000

    def forward(self, x: Tensor) -> Tensor:
        not_mask = torch.ones_like(x[0, :1])  # (1, H, W)
        y_range = not_mask.cumsum(1, dtype=torch.float32)
        x_range = not_mask.cumsum(2, dtype=torch.float32)

        # "Normalize" the position index such that it ranges in [0, 2π].
        y_range = y_range / (y_range[:, -1:, :] + self._eps) * self._two_pi
        x_range = x_range / (x_range[:, :, -1:] + self._eps) * self._two_pi

        inverse_frequency = self._temperature ** (
            2 * (torch.arange(self.dimension, dtype=torch.float32, device=x.device) // 2) / self.dimension
        )

        x_range = x_range.unsqueeze(-1) / inverse_frequency  # (1, H, W, dimension)
        y_range = y_range.unsqueeze(-1) / inverse_frequency  # (1, H, W, dimension)

        # Interleaved sine/cosine terms. pos_embed_x / pos_embed_y are (1, H, W, dimension).
        pos_embed_x = torch.stack((x_range[..., 0::2].sin(), x_range[..., 1::2].cos()), dim=-1).flatten(3)
        pos_embed_y = torch.stack((y_range[..., 0::2].sin(), y_range[..., 1::2].cos()), dim=-1).flatten(3)
        pos_embed = torch.cat((pos_embed_y, pos_embed_x), dim=3).permute(0, 3, 1, 2)  # (1, C, H, W)

        return pos_embed


# ---------------------------------------------------------------------------
# Heatmap aux (Hindsight Spatial Guidance) — VT-only heads + helpers
# ---------------------------------------------------------------------------


def _sanitize_module_key(key: str) -> str:
    """ModuleDict-safe variant of a feature key ('observation.images.wrist' → '...__wrist')."""
    return key.replace(".", "__")


def heatmap_input_key(image_key: str) -> str:
    """Convention: heatmap GT for image key X is at f'{X}.heatmap' in the batch."""
    return f"{image_key}.heatmap"


def heatmap_valid_key(image_key: str) -> str:
    """Per-sample 0/1 flag marking whether X carries a real heatmap label this sample.

    0.0 ⇒ no GT (e.g. an idle wrist / missing label file) → masked out of the aux loss;
    1.0 ⇒ a label file exists (all-zero frames included, trained as negatives).
    """
    return f"{image_key}.heatmap_valid"


def _normalize_heatmap_shape(heatmap: Tensor) -> Tensor:
    """Coerce a heatmap tensor to (B, 1, H, W) regardless of how it arrived.

      (B, H, W)   — DataLoader-collated batch                  → unsqueeze(1)
      (1, B, H, W)— preprocessor added an extra batch dim       → squeeze(0) + unsqueeze(1)
      (B, 1, H, W)/(1, 1, H, W) — already canonical             → no-op
    """
    if heatmap.dim() == 4 and heatmap.shape[0] == 1 and heatmap.shape[1] != 1:
        heatmap = heatmap.squeeze(0)
    if heatmap.dim() == 3:
        heatmap = heatmap.unsqueeze(1)
    return heatmap


class HeatmapPredictionHead(nn.Module):
    """Option A — ConvTranspose decoder that predicts a per-pixel heatmap (logits) from the
    visual transformer's per-camera token grid ``(B, C, h, w)``. The output is interpolated
    to the GT heatmap resolution at loss time, so the head can stay shallow.
    """

    def __init__(
        self,
        in_channels: int,
        hidden: tuple[int, ...] = (128, 64, 32),
        norm_type: str = "group",
        num_groups: int = 32,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        c_in = in_channels
        for c_out in hidden:
            layers += [
                nn.ConvTranspose2d(c_in, c_out, kernel_size=4, stride=2, padding=1, bias=False),
                make_norm2d(c_out, norm_type, num_groups),
                nn.ReLU(inplace=True),
            ]
            c_in = c_out
        self.deconv = nn.Sequential(*layers)
        self.head = nn.Conv2d(c_in, 1, kernel_size=1)

    def forward(self, feat: Tensor) -> Tensor:
        return self.head(self.deconv(feat))


class TokenMLPHeatmapHead(nn.Module):
    """Option B — norm-free per-patch MLP head. Applies 1×1 convolutions (a per-token MLP,
    no spatial mixing, no BatchNorm/GroupNorm) to the VT token grid ``(B, C, h, w)`` and
    emits a patch-resolution logit map (interpolated up at loss time). Being norm-free it
    inherits the transformer's LayerNorm cleanliness under weight-EMA.
    """

    def __init__(self, in_channels: int, hidden: int | None = None):
        super().__init__()
        h = int(hidden) if hidden is not None else max(in_channels // 2, 32)
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, h, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(h, 1, kernel_size=1),
        )

    def forward(self, feat: Tensor) -> Tensor:
        return self.net(feat)
