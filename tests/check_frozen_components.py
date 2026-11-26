#!/usr/bin/env python
"""CPU checks for per-component freezing and --init-from (hsg/components.py, hsg/train.py).

No dataset, no DINOv3 download: the backbone is stubbed (same pattern as
tests/check_core.py) and the real DinoBackbone is exercised against a tiny fake HF
model. Covers:

  1. component mapping covers every parameter, for v2 and the legacy obs_kv modes
  2. config: default / legacy dinov3_freeze / parsing / unknown names / save-load
  3. freezing each component: its weights stay bit-identical over AdamW steps, the
     rest move; optimizer groups never hold frozen or empty groups
  4. all-frozen is rejected; absent components are reported, not fatal
  5. DinoBackbone.set_frozen toggles grad + eval mode
  6. --init-from weight loading: exact fit, heatmap head add/drop, mismatch rejected
  7. hsg.train CLI resolution: --frozen-components / --unfreeze-dinov3 / resume base

Run from the repo root:  python tests/check_frozen_components.py
"""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import torch
from torch import nn

import hsg.modeling as modeling
from hsg.components import (
    COMPONENTS,
    assert_trainable,
    component_of,
    component_parameters,
    parse_components,
    present_components,
)
from hsg.modeling import HSGPolicy

import check_core as core  # tests/ sibling: stub backbone, config + batch factories


def check(name: str, cond: bool):
    core.check(name, bool(cond))


def expect_raises(name: str, exc, fn):
    try:
        fn()
    except exc:
        check(name, True)
        return
    check(name, False)


def step_n(policy: HSGPolicy, n: int = 3) -> None:
    opt = torch.optim.AdamW(policy.get_optim_params(), lr=1e-3)
    policy.train()
    for _ in range(n):
        loss, _ = policy.forward(core.make_batch())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()


def snapshot(policy: HSGPolicy) -> dict[str, torch.Tensor]:
    return {n: p.detach().clone() for n, p in policy.named_parameters()}


def main() -> int:
    torch.manual_seed(0)
    modeling.DinoBackbone = core.StubBackbone

    print("[1] component mapping")
    variants = {
        "v2 (heatmap + gripper)": dict(),
        "v2 no gripper": dict(gripper_dims=[]),
        "v2 token_mlp heatmap": dict(heatmap_aux_head_type="token_mlp"),
        "legacy shared": dict(
            obs_kv_mode="shared", heatmap_camera_keys=[], state_to_encoder=False,
            dit_state_condition=True,
        ),
        "legacy per_block_linear": dict(
            obs_kv_mode="per_block_linear", heatmap_camera_keys=[], state_to_encoder=False,
            dit_state_condition=True,
        ),
    }
    for label, kw in variants.items():
        pol = HSGPolicy(core.make_config(**kw))
        n_all = sum(1 for _ in pol.named_parameters())
        n_mapped = sum(len(v) for v in component_parameters(pol).values())
        check(f"{label}: every parameter maps to a component ({n_all})", n_all == n_mapped)
    pol = HSGPolicy(core.make_config())
    check(
        "v2: all six components present (language encoder only in v3 language models)",
        present_components(pol) == [c for c in COMPONENTS if c != "language_encoder"],
    )
    check("task encoder nested in dit", component_of("model.dit.visual.layers.0.attn.q_proj.weight") == "task_encoder")
    check("cam id embed → task encoder", component_of("model.dit_cam_id_embed.weight") == "task_encoder")
    check("dit blocks → action expert", component_of("model.dit.blocks.0.mlp.0.weight") == "action_expert")
    check("legacy dit.state_embedder → state encoder", component_of("dit.state_embedder.0.weight") == "state_encoder")
    expect_raises("unmapped name raises KeyError", KeyError, lambda: component_of("model.new_module.weight"))
    legacy = HSGPolicy(core.make_config(**variants["legacy shared"]))
    check(
        "legacy shared: no heatmap head, state via DiT",
        present_components(legacy)
        == ["vision_encoder", "state_encoder", "task_encoder", "action_expert", "gripper_head"],
    )

    print("[2] config")
    cfg = core.make_config()
    check("default frozen = [vision_encoder]", cfg.frozen_components == ["vision_encoder"])
    check("dinov3_freeze in sync (True)", cfg.dinov3_freeze is True)
    cfg = core.make_config(dinov3_freeze=False)
    check("legacy dinov3_freeze=False → []", cfg.frozen_components == [] and cfg.dinov3_freeze is False)
    cfg = core.make_config(frozen_components=["gripper_head", "vision_encoder"])
    check("canonical order", cfg.frozen_components == ["vision_encoder", "gripper_head"])
    cfg = core.make_config(frozen_components=["task_encoder"], dinov3_freeze=True)
    check("frozen_components wins over dinov3_freeze", cfg.dinov3_freeze is False)
    expect_raises("unknown component rejected", ValueError, lambda: core.make_config(frozen_components=["dino"]))
    check("parse 'a, b'", parse_components("vision_encoder, gripper_head") == ["vision_encoder", "gripper_head"])
    check("parse 'none'", parse_components("none") == [])
    check("parse ''", parse_components("") == [])
    with tempfile.TemporaryDirectory() as td:
        pol = HSGPolicy(core.make_config(frozen_components=["vision_encoder", "heatmap_head"]))
        pol.save_pretrained(Path(td))
        re = HSGPolicy.from_pretrained(Path(td))
        check("frozen_components round-trips via config.json", re.config.frozen_components == ["vision_encoder", "heatmap_head"])
        check(
            "loaded policy has heatmap head frozen",
            all(not p.requires_grad for _, p in component_parameters(re)["heatmap_head"]),
        )
        # A checkpoint written before frozen_components existed.
        import json

        cj = Path(td) / "config.json"
        d = json.loads(cj.read_text())
        d.pop("frozen_components")
        d["dinov3_freeze"] = True
        cj.write_text(json.dumps(d))
        old = HSGPolicy.from_pretrained(Path(td))
        check("pre-feature config decodes → [vision_encoder]", old.config.frozen_components == ["vision_encoder"])

    print("[3] freezing each component")
    for comp in COMPONENTS:
        frozen = ["vision_encoder"] if comp == "vision_encoder" else ["vision_encoder", comp]
        torch.manual_seed(0)
        pol = HSGPolicy(core.make_config(frozen_components=frozen))
        opt_ids = {id(p) for g in pol.get_optim_params() for p in g["params"]}
        groups = component_parameters(pol)
        check(
            f"{comp}: frozen params not in optimizer, no empty groups",
            all(id(p) not in opt_ids for c in frozen for _, p in groups[c])
            and all(len(g["params"]) > 0 for g in pol.get_optim_params()),
        )
        before = snapshot(pol)
        step_n(pol)
        after = snapshot(pol)
        frozen_same = all(
            torch.equal(before[f"model.{n}"], after[f"model.{n}"]) for c in frozen for n, _ in groups[c]
        )
        trainable_moved = all(
            any(not torch.equal(before[f"model.{n}"], after[f"model.{n}"]) for n, _ in groups[c])
            for c in COMPONENTS
            if c not in frozen and groups[c]  # absent components (language encoder in v2)
        )
        check(f"{comp}: frozen weights unchanged, every trainable component moved", frozen_same and trainable_moved)

    print("[4] all-frozen / absent components")
    pol = HSGPolicy(core.make_config(frozen_components=list(COMPONENTS)))
    expect_raises("all frozen → assert_trainable raises", ValueError, lambda: assert_trainable(pol))
    pol = HSGPolicy(core.make_config(gripper_dims=[]))
    missing = pol.set_frozen_components(["vision_encoder", "gripper_head"])
    check("absent gripper_head reported, not fatal", missing == ["gripper_head"])
    pol.set_frozen_components(["task_encoder"])
    check(
        "re-freezing replaces the set (vision encoder now trainable)",
        all(p.requires_grad for _, p in component_parameters(pol)["vision_encoder"])
        and not any(p.requires_grad for _, p in component_parameters(pol)["task_encoder"])
        and pol.config.frozen_components == ["task_encoder"]
        and pol.config.dinov3_freeze is False,
    )

    print("[5] DinoBackbone.set_frozen (fake HF model)")
    import transformers

    from hsg.dinov3_backbone import DinoBackbone

    class FakeViT(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = argparse.Namespace(patch_size=16, hidden_size=8)
            self.drop = nn.Dropout(0.1)
            self.lin = nn.Linear(3, 8)

    orig = transformers.AutoModel.from_pretrained
    transformers.AutoModel.from_pretrained = staticmethod(lambda *_a, **_k: FakeViT())
    try:
        bb = DinoBackbone(freeze=True)
        bb.train()
        check("frozen: no grad, eval under .train()", not bb.model.lin.weight.requires_grad and not bb.model.training)
        bb.set_frozen(False)
        check("unfrozen: grad on, follows outer train mode", bb.model.lin.weight.requires_grad and bb.model.training)
        bb.eval()
        bb.set_frozen(True)
        bb.set_frozen(False)
        check("unfrozen inside eval(): stays eval", not bb.model.training)
    finally:
        transformers.AutoModel.from_pretrained = orig

    print("[6] --init-from weight loading")
    from hsg import train

    with tempfile.TemporaryDirectory() as td:
        torch.manual_seed(1)
        src = HSGPolicy(core.make_config())
        step_n(src, 2)
        src.save_pretrained(Path(td))

        torch.manual_seed(2)
        dst = HSGPolicy(core.make_config())
        train.load_init_weights(dst, Path(td))
        check(
            "same architecture → every weight loaded",
            all(torch.equal(a, b) for a, b in zip(src.state_dict().values(), dst.state_dict().values())),
        )

        torch.manual_seed(2)
        no_hm = HSGPolicy(core.make_config(heatmap_camera_keys=[]))
        train.load_init_weights(no_hm, Path(td))
        check(
            "heatmap head dropped, rest loaded",
            torch.equal(no_hm.state_dict()["model.dit.blocks.0.mlp.0.weight"], src.state_dict()["model.dit.blocks.0.mlp.0.weight"]),
        )

        torch.manual_seed(2)
        two_hm = HSGPolicy(core.make_config(heatmap_camera_keys=[core.CAM_HEAD, core.CAM_WRIST]))
        fresh_before = {k: v.clone() for k, v in two_hm.state_dict().items() if "cam_wrist" in k}
        train.load_init_weights(two_hm, Path(td))
        check(
            "extra heatmap head stays freshly initialised",
            all(torch.equal(v, two_hm.state_dict()[k]) for k, v in fresh_before.items()),
        )

        wide = HSGPolicy(core.make_config(dit_dim=128))
        expect_raises("architecture mismatch → SystemExit", SystemExit, lambda: train.load_init_weights(wide, Path(td)))
        expect_raises("missing safetensors → SystemExit", SystemExit, lambda: train.load_init_weights(dst, Path(td) / "nope"))

        pinned = argparse.Namespace(chunk_size=50, dit_dim=999)
        train.pin_init_from_args(pinned, src.config)
        check("arch args pinned from checkpoint", pinned.chunk_size == core.S and pinned.dit_dim == src.config.dit_dim)

    print("[7] hsg.train CLI resolution")

    def ns(fc=None, unfreeze=False):
        return argparse.Namespace(frozen_components=fc, unfreeze_dinov3=unfreeze)

    r = train.resolve_frozen_components
    check("default", r(ns(), ["vision_encoder"]) == ["vision_encoder"])
    check("--unfreeze-dinov3", r(ns(unfreeze=True), ["vision_encoder"]) == [])
    check("absolute list", r(ns("task_encoder,gripper_head"), ["vision_encoder"]) == ["task_encoder", "gripper_head"])
    check("'none'", r(ns("none"), ["vision_encoder"]) == [])
    check("resume base kept", r(ns(), ["vision_encoder", "heatmap_head"]) == ["vision_encoder", "heatmap_head"])
    expect_raises("unknown → SystemExit", SystemExit, lambda: r(ns("dino"), []))
    expect_raises("conflict → SystemExit", SystemExit, lambda: r(ns("vision_encoder", True), []))

    print("\nall frozen-component checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
