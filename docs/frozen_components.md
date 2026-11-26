# Component freezing and fine-tuning (`--frozen-components`, `--init-from`)

HSG is exposed as named components (six, plus the v3 language encoder). Any subset can be frozen (its weights are
not updated during training). Fine-tuning from a trained checkpoint is done with
`--init-from`.

## Components

| Component        | What it is                                                   | Default |
|------------------|--------------------------------------------------------------|---------|
| `vision_encoder` | DINOv3 ViT backbone (pretrained, external weights)           | frozen  |
| `state_encoder`  | Proprioceptive state tokenizer (joint / gripper tokens)      | trained |
| `task_encoder`   | Visual transformer fusing image + state tokens, camera-id embedding | trained |
| `action_expert`  | DiT rectified-flow denoiser (action chunk generator)         | trained |
| `heatmap_head`   | Heatmap auxiliary head(s); only present with heatmap aux on  | trained |
| `gripper_head`   | Discrete gripper/trigger head; only present with gripper dims | trained |
| `language_encoder` | v3 frozen sentence encoder; only present with `--language-encoder` | always frozen |

`language_encoder` is frozen whatever `--frozen-components` says: its embeddings are
cached per command string. The language projection (`lang_proj`) is part of
`task_encoder`. See `docs/language_conditioning.md`.

Parameter membership is defined in `hsg/components.py` (`component_of`). Every
parameter belongs to exactly one component; `tests/check_frozen_components.py`
checks this.

## Semantics

- Freezing a component means **its weights are not updated**: no gradient, not in
  the optimizer, not tracked by EMA. Its forward pass is unchanged.
- Losses that read a frozen head are still computed and still train whatever
  trainable component lies upstream. For example, freezing `heatmap_head` while
  training `task_encoder` makes the heatmap loss shape the encoder through a
  fixed head.
- `vision_encoder` keeps the historical DINOv3 behavior. When frozen it runs in
  eval mode with `no_grad`. When trained it uses its own learning rate
  (`--lr-backbone`, default `1e-5`).
- Freezing is a training-time setting only. It does not change the architecture
  or inference, and a checkpoint trained with any frozen set loads and serves
  normally.
- The setting is stored in the checkpoint's `config.json` as `frozen_components`.
  The legacy field `dinov3_freeze` is kept in sync
  (`dinov3_freeze == "vision_encoder" in frozen_components`). Checkpoints written
  before this feature decode to `["vision_encoder"]`, or to `[]` if they had
  `dinov3_freeze: false`.

## Training CLI (`python -m hsg.train`)

```bash
# Default (same as before): only the vision encoder is frozen
python -m hsg.train --root ... 

# Train everything, including DINOv3
python -m hsg.train --root ... --frozen-components none

# Fine-tune from a trained checkpoint, training only the action expert + gripper head
python -m hsg.train --root dataset/new_task \
    --init-from outputs/train/base/final \
    --frozen-components vision_encoder,state_encoder,task_encoder,heatmap_head
```

- `--frozen-components LIST`: a comma-separated list, or `none`. It replaces the
  default set entirely, so include `vision_encoder` if DINOv3 should stay frozen.
  - Unknown names are an error.
  - Components the model does not have are ignored with a note. For example,
    `heatmap_head` is ignored when heatmap aux is off.
  - Freezing every component is an error.
- `--unfreeze-dinov3` is a legacy alias. It removes `vision_encoder` from the set
  and conflicts with a `--frozen-components` list that contains `vision_encoder`.
- `--init-from CKPT_DIR` starts a **new run** from that checkpoint's weights:
  step 0, a fresh optimizer, and normalization stats from this run's dataset.
  - **Pinned from the checkpoint:** architecture args such as dims, layers, chunk
    size, camera keys, state/action dims, gripper dims, delta-action dims and
    qk-norm. Every value that differs from the run args is printed.
  - **Heatmap heads follow this run's `--heatmap-cameras`:** heads in both are
    loaded, new heads start fresh, and checkpoint heads that are not requested are
    dropped (with a warning).
  - **Any other weight mismatch is an error** that lists the offending weights.
  - Mutually exclusive with `--resume`.
- `--resume` keeps the checkpoint's frozen set unless `--frozen-components` /
  `--unfreeze-dinov3` is given. If the set changes, the saved optimizer state no
  longer matches, so the optimizer restarts fresh (with a warning).
- At startup the trainer prints a table of every component with its state
  (TRAIN / FROZEN) and parameter count.

## Integration notes

- For a wrapper that turns a parameter dict into `python -m hsg.train` flags:
  - `frozen_components` → `--frozen-components`. Pass a comma-separated string;
    `str(list)` will not parse. Use `"none"` for nothing.
  - Fine-tuning needs `--init-from <checkpoint dir containing config.json + model.safetensors>`.
- Default behavior is unchanged when neither flag is passed. A default run trains
  the same as before this feature.
- `config.json` gains the `frozen_components` field. Any reader that decodes
  `HSGConfig` strictly, such as an older HSG checkout or another port of the
  config class, must know this field before it can load new checkpoints.
- Training `vision_encoder` changes the DINOv3 weights that ship inside the
  checkpoint. Check the DINOv3 license terms before distributing fine-tuned
  weights.
