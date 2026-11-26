#!/usr/bin/env python
"""CPU unit verification for the HSG-v2 core (task encoder) changes.

No robot, no checkpoint, no DINOv3 download — the backbone is stubbed with a conv that
mimics DINOv3-S/16's (B, 384, 14, 14) output. Covers:

  1. config validation (state_to_encoder×obs_kv_mode, state-nowhere, dropout range)
  2. v2 model topology: no DiT state_embedder, StateTokenizer joint+gripper tokens,
     per-layer K/V carries the state tokens (N_img + 2)
  3. train forward: rf + heatmap + gripper losses finite, grads reach the StateTokenizer
  4. gripper-head copycat mask: K/V excludes the (last) gripper state token
  5. state-token dropout: p=1 ⇒ null tokens; eval ⇒ deterministic, no dropout
  6. inference forward: full 16-dim chunk, crisp binary gripper dims
  7. legacy ablation (--no-state-to-encoder --dit-state-condition): legacy wiring
  8. v2 without a gripper head: single joint token, full-dim flow

Run from the repo root:  python tests/check_core.py
"""
from __future__ import annotations

import sys

import torch
from torch import nn

import hsg.modeling as modeling
from hsg.configuration import HSGConfig
from hsg.modeling import HSGPolicy, StateTokenizer
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.utils.constants import ACTION, OBS_STATE

CAM_HEAD = "observation.images.cam_head"
CAM_WRIST = "observation.images.cam_wrist"
B, S, D_ACTION, D_STATE = 2, 30, 16, 16
GRIPPER_DIMS = [7, 15]
N_IMG = 2 * 14 * 14  # two cameras of 14x14 patches


class StubBackbone(nn.Module):
    """Deterministic, differentiable stand-in for DinoBackbone (no download)."""

    feature_dim = 384

    def __init__(self, model_id=None, input_size=224, freeze=True):
        super().__init__()
        self.proj = nn.Conv2d(3, self.feature_dim, kernel_size=16, stride=16)
        if freeze:
            for p in self.parameters():
                p.requires_grad_(False)

    def forward(self, x):
        x = nn.functional.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
        return self.proj(x)


def make_config(**overrides) -> HSGConfig:
    kwargs = dict(
        input_features={
            CAM_HEAD: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224)),
            CAM_WRIST: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224)),
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(D_STATE,)),
        },
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(D_ACTION,))},
        chunk_size=S,
        n_action_steps=S,
        obs_kv_mode="transformer",
        heatmap_camera_keys=[CAM_HEAD],
        gripper_dims=list(GRIPPER_DIMS),
    )
    kwargs.update(overrides)
    cfg = HSGConfig(**kwargs)
    cfg.device = "cpu"
    return cfg


def make_batch(with_action: bool = True) -> dict:
    g = torch.Generator().manual_seed(0)
    batch = {
        CAM_HEAD: torch.rand(B, 3, 224, 224, generator=g),
        CAM_WRIST: torch.rand(B, 3, 224, 224, generator=g),
        OBS_STATE: torch.randn(B, D_STATE, generator=g),
        f"{CAM_HEAD}.heatmap": torch.rand(B, 224, 224, generator=g),
        f"{CAM_HEAD}.heatmap_valid": torch.tensor([1.0, 0.0]),
    }
    if with_action:
        action = torch.randn(B, S, D_ACTION, generator=g)
        action[..., GRIPPER_DIMS] = (action[..., GRIPPER_DIMS] > 0).float()  # raw [0,1] gripper
        batch[ACTION] = action
        batch["action_is_pad"] = torch.zeros(B, S, dtype=torch.bool)
    return batch


def check(name: str, cond: bool):
    status = "ok " if cond else "FAIL"
    print(f"  [{status}] {name}")
    if not cond:
        raise SystemExit(f"verification failed: {name}")


def expect_value_error(name: str, fn):
    try:
        fn()
    except ValueError:
        check(name, True)
        return
    check(name, False)


def main() -> int:
    torch.manual_seed(0)
    modeling.DinoBackbone = StubBackbone  # patch before any HSGModel is built

    print("[1] config validation")
    expect_value_error(
        "state_to_encoder requires transformer",
        lambda: make_config(obs_kv_mode="shared", heatmap_camera_keys=[]),
    )
    expect_value_error(
        "state must enter somewhere",
        lambda: make_config(state_to_encoder=False, dit_state_condition=False),
    )
    expect_value_error(
        "state_token_dropout range",
        lambda: make_config(state_token_dropout=1.5),
    )

    print("[2] v2 topology")
    cfg = make_config()
    policy = HSGPolicy(cfg)
    model = policy.model
    check("DiT has no state_embedder (timestep-only AdaLN)", model.dit.state_embedder is None)
    check("StateTokenizer: joint + gripper tokens", model.state_tokenizer.num_tokens == 2)
    check("gripper token present and last", model.state_tokenizer.group_names[-1] == "gripper")
    check("gripper head has no direct state input", model.gripper_head.state_proj is None)

    batch = make_batch()
    image_tokens, spans = model._build_image_tokens(
        {**batch, "observation.images": [batch[CAM_HEAD], batch[CAM_WRIST]]}
    )
    state_tokens = model.state_tokenizer(batch[OBS_STATE])
    obs_kv, final_tokens = model.dit.encode_obs(image_tokens, state_tokens=state_tokens)
    check(f"final encoder tokens = N_img+2 ({N_IMG + 2})", final_tokens.shape[1] == N_IMG + 2)
    check(
        "per-layer K/V list carries state tokens",
        isinstance(obs_kv, list)
        and len(obs_kv) == cfg.dit_num_layers
        and all(kv.shape == (B, N_IMG + 2, cfg.dit_dim) for kv in obs_kv),
    )

    print("[3] train forward + grads")
    policy.train()
    seen_kv_widths: list[int] = []
    orig_gh_forward = model.gripper_head.forward

    def spy_gh_forward(tokens, state=None):
        seen_kv_widths.append(tokens.shape[1])
        return orig_gh_forward(tokens, state)

    model.gripper_head.forward = spy_gh_forward
    loss, loss_dict = policy.forward(make_batch())
    check(
        "loss terms present + finite",
        all(k in loss_dict for k in ("rf_loss", "heatmap_loss", "gripper_loss"))
        and torch.isfinite(loss).item(),
    )
    loss.backward()
    grads_ok = all(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in model.state_tokenizer.embedders.parameters()
    )
    check("grads reach StateTokenizer embedders", grads_ok)

    print("[4] gripper-head copycat mask (v2)")
    check(
        f"gripper head K/V excludes gripper token ({N_IMG + 1})",
        seen_kv_widths[-1] == N_IMG + 1,
    )
    cfg_nomask = make_config(gripper_head_mask_gripper_state=False)
    policy_nomask = HSGPolicy(cfg_nomask)
    seen2: list[int] = []
    orig2 = policy_nomask.model.gripper_head.forward
    policy_nomask.model.gripper_head.forward = lambda t, s=None: (seen2.append(t.shape[1]), orig2(t, s))[1]
    policy_nomask.train()
    policy_nomask.forward(make_batch())
    check(f"mask off ⇒ full K/V ({N_IMG + 2})", seen2[-1] == N_IMG + 2)

    print("[5] state-token dropout")
    tok = StateTokenizer(D_STATE, GRIPPER_DIMS, cfg.dit_dim, dropout=1.0)
    tok.train()
    out = tok(torch.randn(B, D_STATE))
    check(
        "p=1 ⇒ all tokens are the learned null tokens",
        torch.equal(out, tok.null_tokens.unsqueeze(0).expand(B, -1, -1)),
    )
    tok.eval()
    x = torch.randn(B, D_STATE)
    check("eval ⇒ deterministic (no dropout)", torch.equal(tok(x), tok(x)))

    print("[6] inference forward")
    policy.eval()
    model.gripper_head.forward = orig_gh_forward
    with torch.no_grad():
        actions = policy.predict_action_chunk(make_batch(with_action=False))
    check(f"chunk shape (B,{S},{D_ACTION})", tuple(actions.shape) == (B, S, D_ACTION))
    g_vals = actions[..., GRIPPER_DIMS]
    check("gripper dims crisp 0/1", bool(((g_vals == 0.0) | (g_vals == 1.0)).all()))

    print("[7] legacy ablation (state_to_encoder=False, dit_state_condition=True)")
    cfg_legacy = make_config(state_to_encoder=False, dit_state_condition=True)
    policy_legacy = HSGPolicy(cfg_legacy)
    m = policy_legacy.model
    check("no StateTokenizer", m.state_tokenizer is None)
    check("DiT has state_embedder", m.dit.state_embedder is not None)
    check("gripper head keeps direct state input", m.gripper_head.state_proj is not None)
    policy_legacy.train()
    loss_l, dict_l = policy_legacy.forward(make_batch())
    check("legacy train forward finite", torch.isfinite(loss_l).item() and "gripper_loss" in dict_l)
    policy_legacy.eval()
    with torch.no_grad():
        a_l = policy_legacy.predict_action_chunk(make_batch(with_action=False))
    check("legacy inference shape", tuple(a_l.shape) == (B, S, D_ACTION))

    print("[8] v2 without gripper head (full-dim flow, joint-only state token)")
    cfg_ng = make_config(gripper_dims=[])
    policy_ng = HSGPolicy(cfg_ng)
    check("single joint token", policy_ng.model.state_tokenizer.num_tokens == 1
          and not policy_ng.model.state_tokenizer.has_gripper_token)
    policy_ng.train()
    loss_ng, dict_ng = policy_ng.forward(make_batch())
    check("train forward finite, no gripper loss",
          torch.isfinite(loss_ng).item() and "gripper_loss" not in dict_ng)
    policy_ng.eval()
    with torch.no_grad():
        a_ng = policy_ng.predict_action_chunk(make_batch(with_action=False))
    check("inference shape", tuple(a_ng.shape) == (B, S, D_ACTION))

    print("\nall v2 core checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
