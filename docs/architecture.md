# Architecture

This document describes the model behind Habilis Brain 0 Light: the HSG (Hindsight
Spatial Guidance) manipulation policy. It covers the network, the action
representation, the inference-time options and the training options, and it ends with
a table of the main configuration fields and the reasoning behind the key design
decisions.

The code is the reference. Every field named here lives in `hsg/configuration.py`
(`HSGConfig`), and every flag belongs to `python -m hsg.train`.

Related documents:

- [language_conditioning.md](language_conditioning.md): the optional language command.
- [frozen_components.md](frozen_components.md): per-component freezing and `--init-from`.

## 1. Overview

HSG is an action-chunking policy with three parts:

1. A **frozen DINOv3 ViT** that turns each camera image into patch tokens.
2. A **task encoder**: a small transformer that fuses the image tokens of all cameras
   with proprioceptive state tokens and, optionally, a language token.
3. A **DiT action expert** trained with rectified flow. It denoises a chunk of future
   actions while cross-attending to the task encoder's outputs.

Two optional heads read the task encoder's final-layer tokens: a **discrete gripper
head** (binary open/close per chunk step) and a **heatmap auxiliary head** (a
training-only spatial grounding loss, which gives the method its name). At inference
the policy consumes RGB images, the robot state and, if enabled, a text command.
Heatmaps are never an input.

```
images  {cam_1 .. cam_C}, each (B, 3, H, W) in [0, 1]
   |  resize to 224x224, ImageNet normalisation (inside the backbone)
   v
DINOv3 ViT-S/16 (frozen)            -> (B, 384, 14, 14) per camera
   |  + 2-D sinusoidal position embedding (shared by all cameras)
   |  + learnable per-camera id embedding (zero-initialised)
   |  flatten, concatenate cameras   -> (B, 196*C, 384)
   v
in_proj: Linear(384 -> 256)          -> (B, 196*C, 256)   image tokens
                                                          |
task (str) -> frozen sentence encoder -> LayerNorm+Linear -> (B, 1, 256)   [optional]
state (B, D_state) -> StateTokenizer                      -> (B, <=2, 256) [joint, gripper]
                                                          |
                 token order: [ image | language | state ]
                                                          v
TASK ENCODER: L = 6 pre-norm transformer layers (width 256)
   |-- output of layer i  ----------------> cross-attention K/V of DiT block i
   |-- final-layer image tokens ----------> heatmap head(s)        [optional, training only]
   '-- final-layer tokens ----------------> gripper head           [optional]
                                              -> logits (B, S, n_gripper)

DiT ACTION EXPERT: L = 6 blocks (width 256)
   x_t (B, S, D_flow) -> Linear -> [RoPE self-attn -> cross-attn -> MLP] x 6 -> FinalLayer
   AdaLN condition c = MLP(sinusoidal(t))          (timestep only)
   output: velocity v (B, S, D_flow)

inference: x ~ N(0, I), 8 Euler steps from t = 0 to t = 1 -> action chunk (B, S, D_action)
```

`S` is `chunk_size` (default 50). `D_flow` is the number of action dimensions modelled
by the flow: all of them, or all except `gripper_dims` when the gripper head is on. The
shapes above are for the default backbone (`facebook/dinov3-vits16-pretrain-lvd1689m`,
hidden size 384, patch size 16) at `dinov3_input_size = 224`. Only a single observation
step is supported (`n_obs_steps = 1`).

## 2. Components

### 2.1 Vision backbone

`hsg/dinov3_backbone.py`, class `DinoBackbone`.

- Loads the DINOv3 checkpoint named by `dinov3_model_id` through `transformers.AutoModel`.
- Bilinearly resizes each image to `dinov3_input_size` (which must be a multiple of the
  patch size) and applies ImageNet mean/std normalisation internally. For this reason
  the policy's visual normalisation mode is forced to identity, and images must arrive
  in `[0, 1]`.
- Drops the CLS and register tokens and returns the patch tokens as a
  `(B, D, h, w)` feature map, with `h = w = input_size / patch_size`.
- Frozen by default: `requires_grad = False`, eval mode regardless of the outer
  `.train()` call, and a `no_grad` forward. It can be unfrozen
  (see [frozen_components.md](frozen_components.md)), in which case it uses its own
  learning rate, `optimizer_lr_backbone`.

All cameras share the backbone weights. `HSGModel._build_image_tokens` adds a 2-D
sinusoidal position embedding (shared across cameras) and a learnable per-camera id
embedding (zero-initialised, so it is inert at step 0) to each patch grid, flattens it
and concatenates the cameras in the order of the config's image features.

### 2.2 State tokenizer

`hsg/modeling.py`, class `StateTokenizer`. Active when `state_to_encoder = True` (default).

- The state vector is split into two groups: the gripper dimensions (the entries of
  `gripper_dims` that fall inside the state; state index `j` is assumed to correspond
  to action index `j`) and all remaining dimensions ("joint").
- Each group has its own 2-layer MLP (`Linear -> SiLU -> Linear`) and produces one
  token of width `dit_dim`. The order is `[joint, gripper]`, so the gripper token is
  always the last token of the encoder sequence. Without `gripper_dims` there is a
  single joint token.
- **State-token dropout** (`state_token_dropout`, default 0.1, training only): each
  token is independently replaced by a learned null token.

State is normalised by mean/std in the preprocessor before it reaches the tokenizer.

### 2.3 Task encoder

`hsg/dit_action_expert.py`, class `VisualTransformer`. Selected by
`obs_kv_mode = "transformer"` (default).

- Image tokens go through `in_proj` (a Linear from the backbone width to `dit_dim`).
  The language and state tokens are already at `dit_dim` and are appended after the
  image tokens. Keeping image tokens first means each camera's tokens can be sliced
  back out by offset, and keeping the gripper state token last lets the gripper head
  remove it by slicing.
- Each layer is a pre-norm transformer encoder layer: `LayerNorm -> multi-head
  self-attention -> residual`, `LayerNorm -> MLP (GELU) -> residual`. The number of
  layers equals `dit_num_layers`, the number of heads defaults to `dit_num_heads`
  (`visual_transformer_num_heads` overrides it), and the MLP ratio is
  `visual_transformer_mlp_ratio` (default 2.0).
- The encoder returns **every layer's output**. Layer `i` provides the cross-attention
  keys and values of DiT block `i`. The final layer's tokens feed the two heads.
- The encoder does not depend on the flow timestep. `encode_obs` runs it once per
  observation, and all Euler steps reuse the result.

Two legacy values of `obs_kv_mode` remain for ablations: `"shared"` (one Linear, the
same K/V for every block) and `"per_block_linear"` (one Linear per block, no
self-attention). In these modes each camera first passes through a 1x1 convolution with
GroupNorm (`SimpleProjection`, width `vision_proj_dim`). They support neither state
tokens, heatmap heads nor language, and require `state_to_encoder = False` together
with `dit_state_condition = True`.

### 2.4 Action expert (DiT)

`hsg/dit_action_expert.py`, classes `DiTActionExpert`, `DiTBlock`, `FinalLayer`.

**Block structure.** The noisy action chunk `x_t` is embedded per step by a Linear
layer. Each of the `dit_num_layers` blocks applies three sub-layers, each with a
residual connection:

1. self-attention over the `S` action tokens, with rotary position embeddings (RoPE);
2. cross-attention, with action tokens as queries and the matching task-encoder layer
   output as keys and values;
3. an MLP (`dit_mlp_ratio`, default 4.0, tanh-approximated GELU).

**AdaLN-Zero conditioning.** Each sub-layer normalises its input with a
parameter-free LayerNorm and then applies a scale and shift predicted from the
condition vector `c`. A third predicted tensor gates the residual branch. One Linear
layer per block produces all nine modulation tensors, and it is zero-initialised, so
every block is the identity at the start of training. The final layer uses the same
modulated norm followed by a zero-initialised projection, so the predicted velocity is
exactly zero at step 0.

The condition is **timestep-only** by default: `c = MLP(sinusoidal(1000 * t))`. State
reaches the action expert through the cross-attention K/V. Setting
`dit_state_condition = True` adds `MLP(state)` to `c`; this exists as an ablation and
as the state path of the legacy K/V modes.

**RoPE.** Position within the chunk is injected by rotating the query and key vectors
of the action self-attention. There is no additive position embedding on the action
tokens. Observation tokens carry their own position information (section 2.1).

**Rectified-flow objective.** With ground-truth chunk `a`, noise `z0 ~ N(0, I)` and
timestep `t`:

```
x_t      = (1 - t) * z0 + t * a
v_target = a - z0
L_rf     = mean || v_pred(x_t, t, obs) - v_target ||^2
```

`t = 0` is pure noise and `t = 1` is the clean action. The loss is averaged over action
steps that are not padding (steps past the end of an episode), unless `loss_on_pad` is
set.

**Timestep sampling.** `t ~ Beta(rf_beta_alpha, rf_beta_beta)`, clamped to
`[1e-3, 1 - 1e-3]`. The default `Beta(1, 1.5)` puts somewhat more mass near `t = 0`,
which is where the first Euler step of sampling is taken. `Beta(1, 1)` is uniform.

**Euler sampling.** Starting from `x ~ N(0, I)`, the sampler takes
`rf_num_sample_steps` (default 8) uniform steps `x <- x + dt * v_pred(x, t)` from
`t = 0` to `t = 1`.

### 2.5 Gripper head

`hsg/modeling.py`, class `GripperHead`. Built when `gripper_dims` is non-empty
(`--gripper-head`).

Grippers and vacuum triggers are close to binary. With the head enabled, these
dimensions are removed from the flow and predicted by a classifier instead:

- `chunk_size` learned queries cross-attend once to the task encoder's final-layer
  tokens, then a 2-layer MLP maps each query to `len(gripper_dims)` logits.
- The head depends only on the observation, not on the flow timestep, so it runs once
  per observation.
- Training target: the ground-truth gripper value thresholded at 0.5, with binary
  cross-entropy weighted by `gripper_loss_weight` (default 0.2). The action
  normalisation statistics of the gripper dimensions are set to identity, so the target
  is read in its raw `[0, 1]` range.
- Inference: `sigmoid(logit) > 0.5`, written into the gripper dimensions of the
  assembled action vector.
- `gripper_head_mask_gripper_state` (default True) removes the gripper **state** token
  from the head's keys and values. See section 7.

`gripper_dims` must be disjoint from `delta_action_dims`. With `--gripper-head` and no
explicit `--gripper-dims`, the trainer selects every action dimension whose name
contains `trigger` or `gripper`.

### 2.6 Heatmap auxiliary head (Hindsight Spatial Guidance)

`hsg/modeling.py`, classes `HeatmapPredictionHead` and `TokenMLPHeatmapHead`. Built for
each camera listed in `heatmap_camera_keys` (`--heatmap-cameras`).

The auxiliary task is to predict, for a camera, a heatmap of the object the robot is
about to manipulate. The label is produced offline and in hindsight:
`scripts/make_heatmaps_sam2.py` finds each grasp from the gripper signal, prompts SAM 2
at the grasp frame and propagates the mask backward over the approach and forward over
the carry. The policy therefore learns, from frames recorded before the grasp, where
the eventual target is.

- The final-layer tokens of the camera are sliced out, reshaped to a
  `(B, dit_dim, h, w)` grid and passed to the head.
- `heatmap_aux_head_type = "conv"` (default): three `ConvTranspose2d` stages (each
  doubles the resolution, with GroupNorm and ReLU) followed by a 1x1 convolution. A
  14x14 grid becomes a 112x112 logit map.
- `heatmap_aux_head_type = "token_mlp"`: a per-patch MLP built from 1x1 convolutions,
  with no normalisation layer and no spatial mixing. The output stays at patch
  resolution.
- Loss: the logits are bilinearly resized to the label resolution and scored with
  binary cross-entropy, averaged over the heatmap cameras and weighted by
  `heatmap_aux_loss_weight` (default 1.0).
- Labels are read by `HeatmapWrapper` from
  `{heatmap_root}/{image_key}/episode_{index:06d}.npy`, shape `(T, H, W)`, either
  float in `[0, 1]` or uint8 in `0..255`. `--heatmap-root` defaults to
  `{root}/heatmaps`.
- Each sample carries a validity flag. An episode with no label file is masked out of
  the loss. With `heatmap_skip_zero_frames` (`--heatmap-skip-zero-frames`), frames
  whose label is all zero are masked out as well.

The head's output is not used at inference.

### 2.7 Total loss

```
L = L_rf + gripper_loss_weight * BCE_gripper + heatmap_aux_loss_weight * BCE_heatmap
```

The trainer also logs `rf_exec`, the flow loss restricted to chunk rows `[2, 14)`. It
is a logging metric only. Because it ignores the far end of the chunk, it can be
compared between models with different chunk sizes.

## 3. Action representation

### 3.1 Absolute and delta actions

By default every action dimension is an absolute target, normalised by the dataset's
mean and standard deviation.

With `--delta-action`, the dimensions in `delta_action_dims` are predicted relative to
the current state:

```
D[k, i] = action[t0 + k, i] - state[t0, i]        k = 0 .. chunk_size - 1
```

All rows of a chunk are relative to the same state at `t0`; they are not step-to-step
differences. Other dimensions (gripper, base) stay absolute. When
`--delta-action-dims` is not given, the trainer selects the action dimensions whose
names contain `arm` and not `trigger`/`gripper`; if no name contains `arm`
(end-effector layouts), it selects every dimension that is not a trigger or gripper.

The conversion is applied by `DeltaActionWrapper` in `hsg/data.py`. The policy outputs
the chunk in this normalised delta representation, and the caller restores absolute
targets (section 4.1).

### 3.2 Per-horizon delta normalisation

`--delta-norm-mode per_horizon` (default). Delta magnitudes grow with the chunk offset
`k`, so each `(k, dimension j)` pair gets its own scale `h[k, j]`:

```
half[k, j]  = max(|Q_low|, |Q_high|) of D[k, j] over the training episodes
sigma_noise = 1.4826 * MAD(second difference of state[j]) / sqrt(6)
h[k, j]     = sqrt(half[k, j]^2 + sigma_noise[j]^2)
D_hat[k, j] = clip(D[k, j] / h[k, j], -1, 1)
```

- The quantiles default to 0.01 and 0.99 (`--delta-norm-quantile`).
- The mean is fixed at zero, so a normalised value of 0 always means "stay at the
  current state".
- `sigma_noise` is an estimate of the state measurement noise. The second difference
  of a smooth trajectory is close to zero, so its robust spread is dominated by sensor
  noise. It acts as a floor on the scale.
- `h` is computed once from the training episodes and stored in the checkpoint as
  `delta_norm_scale`, with shape `(chunk_size, len(delta_action_dims))`. The dataset
  statistics of the delta dimensions are set to identity, so the regular normaliser
  leaves them untouched.

`--delta-norm-mode global` keeps the older behaviour: one pooled mean and standard
deviation per dimension, written into the dataset statistics, and an empty
`delta_norm_scale`.

### 3.3 End-effector rotations on SO(3)

For end-effector actions expressed as position plus axis-angle orientation,
subtracting two axis-angle vectors does not give a relative rotation. The dimensions
listed in `delta_rotation_dims` are instead converted with a relative rotation on
SO(3) (`hsg/rotation.py`):

```
delta = log(R_state^T * R_action)            # body ("ee") frame
R_action = R_state * exp(delta)              # inverse, used to restore
```

- The dimensions must form consecutive `[rx, ry, rz]` triplets, be a subset of
  `delta_action_dims`, and be contiguous inside it.
- The frame is fixed to the body frame by the constant `ROTATION_DELTA_FRAME = "ee"`
  in `hsg/data.py`, and every user of the convention reads that constant.
- When `--delta-rotation-dims` is not given, the trainer selects action dimensions
  whose names end in `_rx`, `_ry` or `_rz`.
- Rotation deltas require the per-horizon normalisation.

### 3.4 Time-warp

Time-warp changes which future frames a chunk contains, so that a policy executed at
the recording rate moves faster than the demonstration during the approach and at
demonstration speed at the end. Chunk row `k` is sampled at a fractional frame position
`f_k`:

```
f_0 = anchor frame,   f_{k+1} = min(f_k + speed(f_k), T - 1)
```

Two speed profiles are available and are mutually exclusive (`T` is the episode length):

| Profile | Flag | `speed(u)` |
|---|---|---|
| Progress ramp | `--time-warp-gamma G` | `G - (G - 1) * u / (T - 1)` |
| Remaining ramp | `--time-warp-slope s` | `min(1 + s * max(T - 1 - u - hold, 0), max_speed)` |

Both reach exactly 1x at the end of the episode. In the remaining ramp,
`--time-warp-max-speed` (CLI default 3.0; values of 1 or less mean no cap) bounds the
speed for long episodes, and `--time-warp-hold N` keeps the last `N` frames at exactly
1x.

Values at fractional positions are linearly interpolated. Rotation triplets are
interpolated on SO(3), and the dimensions in `gripper_dims` take the value of the
earlier frame instead of being averaged. The observation is unchanged. The same two functions
(`warp_positions`, `sample_action_at_positions`) produce both the training targets and
the per-horizon statistics, so the two cannot drift apart. With delta
actions, time-warp requires the per-horizon normalisation. Inference
code is unchanged: the speed profile is part of what the model has learned to output.

## 4. Inference

### 4.1 Chunked execution

`HSGPolicy.predict_action_chunk(batch)` returns one chunk of shape
`(B, chunk_size, D_action)` in the model's normalised action space.
`HSGPolicy.select_action(batch)` wraps it with a queue: it predicts a chunk, keeps the
first `n_action_steps` rows and returns one row per call until the queue is empty.

The checkpoint's postprocessor undoes the mean/std normalisation of absolute
dimensions. For a delta-action checkpoint the caller must also undo the delta
transform, because it needs the state at prediction time:

```
D[k, j] = D_hat[k, j] * delta_norm_scale[k][j]
position-like dimensions:  action = state + D
rotation triplets:         action = apply_delta_axis_angle(state_aa, D, frame="ee")
```

This repository ships the policy and an evaluation script, not a robot runtime.
`scripts/libero_eval.py` runs closed-loop evaluation in the LIBERO simulator by
executing the first `--exec-steps` rows of each chunk (default `n_action_steps`); it
applies the postprocessor only. `scripts/policy_latency.py` measures the latency of one
`predict_action_chunk` call.

### 4.2 Real-Time Chunking (RTC)

When a new chunk is predicted while the previous one is still being executed, the two
plans can disagree at the hand-off. RTC guides the sampler toward the previous plan on
the first rows of the new chunk. It needs no retraining.

The caller passes the previous plan, aligned to the new chunk's row indices and in the
normalised action space, as `predict_action_chunk(batch, prev_actions=...)`, and sets
`rtc_enabled = True` on the loaded config. The policy builds a per-row weight
(`build_rtc_weights`):

| Rows | Weight |
|---|---|
| `i < rtc_delay` | 1 (frozen to the previous plan) |
| `rtc_delay <= i < rtc_delay + rtc_soft_steps` | `rtc_guidance_weight * ramp`, decreasing toward 0 (`rtc_decay`: `cosine` or `linear`) |
| later rows | 0 (free) |

After each Euler step the sampler blends the sample toward the straight-line flow path
that ends at the previous plan:

```
x <- (1 - w) * x + w * ((1 - t) * z0 + t * prev)
```

The weights apply only to the delta-action dimensions (or to all flow dimensions when
delta actions are off). Gripper and other absolute dimensions are left free.

With delta actions, the previous plan was expressed relative to an older state, so it
must be re-expressed relative to the current state before it is used as guidance.
`hsg/rtc.py::retarget_prev_deltas_perhorizon` does this in real units and renormalises
with the current rows' scales; rotation triplets are retargeted on SO(3).
`rtc_stride` records how many steps are executed between re-plans. The policy itself
does not read it; it is a default for the calling loop.

The RTC fields are inference settings and are ignored during training.

### 4.3 Training-time RTC (TRTC)

TRTC moves the prefix conditioning into training, following the method the code cites
as arXiv:2512.05964.

**Training** (`--trtc`). For each sample a delay `d` is drawn from `{0 .. trtc_max_delay}`.
The first `d` rows of the chunk are given to the action expert as clean ground-truth
actions with their own flow timestep `t = 1`, while the remaining rows keep the sampled
`t`. The AdaLN modulation is applied per token, using the same weights as the
per-sample path, so a model trained without TRTC can be fine-tuned with it. The flow
loss excludes the prefix rows. The gripper loss does not, since the gripper head never
sees the action prefix. `trtc_delay_decay = q` in `(0, 1)` draws `d` with probability
proportional to `q^d`; `0` draws it uniformly. CLI defaults: `--trtc-max-delay 4`,
`--trtc-delay-decay 0.5`.

**Inference.** The caller sets `trtc_inference = True` and passes the aligned previous
plan as `prev_actions`. Before every Euler step the sampler overwrites the first
`rtc_delay` rows with the previous plan and pins their timestep to 1. This needs no
guidance weights and no extra network evaluations. It is mutually exclusive with the
guided mode of section 4.2 and must only be used with a checkpoint whose config has
`trtc = True`.

## 5. Training options

Training is run with `python -m hsg.train --root <lerobot v3.0 dataset> ...`. The
optimiser is AdamW with a constant learning rate; `model.dit.*` parameters (the task
encoder and the action expert) may use a separate rate, `--lr-dit`.

**Weight EMA.** On by default (`--ema-decay 0.999`, `--no-ema` to disable). The EMA
tracks trainable parameters only. Validation reports both live and EMA weights,
checkpoints store the EMA weights, and the `best` checkpoint is selected by the EMA
validation loss. The model's own modules use LayerNorm and GroupNorm only, so there are
no running statistics to average.

**Mixed precision.** `--precision bf16` (default) wraps the forward pass and loss in
bfloat16 autocast on CUDA. Parameters, gradients, optimiser state and EMA stay in
fp32. No gradient scaler is used: bfloat16 has the same exponent range as fp32, so the
underflow that requires loss scaling under fp16 does not arise. Devices other than CUDA fall back to fp32. The
choice is not stored in the checkpoint.

**QK-norm.** `--qk-norm` (CLI default on) applies a per-head RMS normalisation with a
learnable gain to the attention queries and keys in the task encoder and in every DiT
self- and cross-attention, computed in fp32. It bounds the attention logits. It changes
the parameter set, so it is fixed for the lifetime of a run and its checkpoints.

**Multi-GPU.** `torchrun --standalone --nproc-per-node=N -m hsg.train ...` trains with
DDP. `--batch-size` is per process. Logging, EMA, validation and checkpoint writing
happen on rank 0. The per-horizon delta scales are computed on rank 0 and broadcast so
that every rank normalises identically.

**PCGrad.** `--pcgrad` computes the action gradient (flow plus gripper loss) and the
heatmap gradient separately. When their dot product is negative, the component of the
heatmap gradient along the action gradient is removed; the action gradient is never
changed. It costs one extra backward pass per step, logs `train/pcgrad_conflict` and
`train/grad_cos`, and supports single-process training only. Off by default.

**Loss on padding.** `--loss-on-pad` keeps the padded tail of a chunk (repeats of the
episode's final frame) in the flow and gripper losses, which supervises holding the
final pose after the episode ends.

**Data selection.** `--minutes`, `--task-filter` (regex over episode task strings),
`--episodes-file`, `--state-action-dims` and `--image-keys` restrict the episodes,
state/action dimensions and cameras used. The last four are stored in the checkpoint.

**Component freezing and fine-tuning.** `--frozen-components` and `--init-from` are
described in [frozen_components.md](frozen_components.md).

**Language conditioning.** `--language-encoder`, `--paraphrases` and the validation
views are described in [language_conditioning.md](language_conditioning.md).

On `--resume`, the fields that define the architecture and the data representation
(chunk size, delta and rotation dimensions, the stored delta scales, time-warp
settings, QK-norm, language encoder, feature subset) are taken from the checkpoint.
TRTC is the exception: it may be switched on when resuming.

## 6. Main configuration fields

"Default" is the default of the `HSGConfig` field, which is also the CLI default unless
a separate CLI default is given.

| Config field | CLI flag | Default | Meaning |
|---|---|---|---|
| `chunk_size` | `--chunk-size` | 50 | Action steps per predicted chunk |
| `n_action_steps` | `--n-action-steps` | 50 (CLI: chunk size) | Rows consumed per prediction by `select_action` |
| `dinov3_model_id` | `--dinov3-model-id` | `facebook/dinov3-vits16-pretrain-lvd1689m` | Vision backbone |
| `dinov3_input_size` | `--dinov3-input-size` | 224 | Square input side fed to the backbone |
| `frozen_components` | `--frozen-components` | `["vision_encoder"]` | Components that are not trained |
| `obs_kv_mode` | `--obs-kv-mode` | `transformer` | Source of the cross-attention K/V |
| `visual_transformer_num_heads` | `--visual-transformer-heads` | None (= `dit_num_heads`) | Task-encoder heads |
| `visual_transformer_mlp_ratio` | `--visual-transformer-mlp-ratio` | 2.0 | Task-encoder MLP ratio |
| `visual_transformer_dropout` | `--visual-transformer-dropout` | 0.0 | Task-encoder attention dropout |
| `state_to_encoder` | `--no-state-to-encoder` | True | State enters the task encoder as tokens |
| `state_token_dropout` | `--state-token-dropout` | 0.1 | Per-token null-token probability |
| `dit_state_condition` | `--dit-state-condition` | False | Also add state to the AdaLN condition |
| `dit_dim` | `--dit-dim` | 256 | Width of task encoder and DiT |
| `dit_num_layers` | `--dit-num-layers` | 6 | Layers of the task encoder and of the DiT |
| `dit_num_heads` | `--dit-num-heads` | 4 | DiT attention heads |
| `dit_mlp_ratio` | `--dit-mlp-ratio` | 4.0 | DiT MLP ratio |
| `rf_num_sample_steps` | `--rf-num-sample-steps` | 8 | Euler steps at inference |
| `rf_beta_alpha`, `rf_beta_beta` | `--rf-beta-alpha`, `--rf-beta-beta` | 1.0, 1.5 | Training timestep distribution |
| `qk_norm` | `--qk-norm` / `--no-qk-norm` | False (CLI: on) | QK-norm in all attention layers |
| `gripper_dims` | `--gripper-head`, `--gripper-dims` | `[]` | Action dims predicted by the gripper head |
| `gripper_loss_weight` | `--gripper-loss-weight` | 0.2 | Weight of the gripper loss |
| `gripper_head_mask_gripper_state` | (none) | True | Hide the gripper state token from the gripper head |
| `heatmap_camera_keys` | `--heatmap-cameras` | `[]` | Cameras with a heatmap head |
| `heatmap_aux_loss_weight` | `--heatmap-aux-loss-weight` | 1.0 | Weight of the heatmap loss |
| `heatmap_aux_head_type` | `--heatmap-aux-head-type` | `conv` | `conv` or `token_mlp` |
| `heatmap_skip_zero_frames` | `--heatmap-skip-zero-frames` | False | Mask all-zero label frames |
| `delta_action`, `delta_action_dims` | `--delta-action`, `--delta-action-dims` | False, `[]` | Delta actions and their dims |
| `delta_norm_scale` | `--delta-norm-mode` | `[]` (CLI: `per_horizon`) | Per-horizon scales `h[k, j]` |
| `delta_rotation_dims` | `--delta-rotation-dims` | `[]` | Axis-angle dims with SO(3) deltas |
| `time_warp_gamma` | `--time-warp-gamma` | 0.0 | Progress-ramp start speed (0 or 1 = off) |
| `time_warp_slope` | `--time-warp-slope` | 0.0 | Remaining-ramp slope per frame (0 = off) |
| `time_warp_max_speed` | `--time-warp-max-speed` | 0.0 (CLI: 3.0) | Remaining-ramp speed cap |
| `time_warp_hold` | `--time-warp-hold` | 0.0 | Frames at the end kept at 1x |
| `loss_on_pad` | `--loss-on-pad` | False | Train on the padded chunk tail |
| `trtc` | `--trtc` | False | Training-time RTC |
| `trtc_max_delay` | `--trtc-max-delay` | 8 (CLI: 4) | Largest simulated delay |
| `trtc_delay_decay` | `--trtc-delay-decay` | 0.0 (CLI: 0.5) | Delay distribution (`0` = uniform) |
| `trtc_inference` | (set by caller) | False | Use the hard prefix at inference |
| `rtc_enabled` | (set by caller) | False | Guided RTC at inference |
| `rtc_delay` | (set by caller) | 2 | Frozen prefix length; also the TRTC prefix length |
| `rtc_soft_steps` | (set by caller) | 6 | Length of the soft transition |
| `rtc_guidance_weight`, `rtc_decay` | (set by caller) | 1.0, `cosine` | Strength and shape of the soft region |
| `rtc_stride` | (set by caller) | 8 | Steps executed between re-plans |
| `pcgrad` | `--pcgrad` | False | PCGrad for the heatmap loss |
| `language_encoder_id` | `--language-encoder` | `""` | Frozen sentence encoder (empty = no language) |
| `optimizer_lr` | `--lr` | 1e-4 | Learning rate |
| `optimizer_lr_dit` | `--lr-dit` | None (= `optimizer_lr`) | Learning rate of `model.dit.*` |
| `optimizer_lr_backbone` | `--lr-backbone` | 1e-5 | Backbone learning rate when unfrozen |
| `optimizer_weight_decay` | `--weight-decay` | 1e-4 | AdamW weight decay |

Trainer-only flags (not stored in the config):

| Flag | Default | Meaning |
|---|---|---|
| `--steps` | 50000 | Optimiser steps |
| `--batch-size` | 8 | Batch size per process |
| `--precision` | `bf16` | `bf16` or `fp32` |
| `--grad-clip-norm` | 10.0 | Gradient-norm clip (0 disables) |
| `--ema-decay`, `--no-ema` | 0.999, EMA on | Weight EMA |
| `--val-fraction`, `--val-freq` | 0.1, 2000 | Held-out episode fraction and validation interval |
| `--ckpt-freq` | 5000 | Checkpoint interval |
| `--delta-norm-quantile` | 0.01 0.99 | Quantiles of the per-horizon scale |
| `--resume`, `--init-from` | none | Continue a run, or start a new run from a checkpoint's weights |
| `--logger` | `none` | `none`, `tensorboard` or `wandb` |

## 7. Design rationale

**One task representation for every consumer.** The action expert, the gripper head
and the heatmap head all read the same task-encoder tokens. An auxiliary loss on those
tokens therefore shapes the representation the action expert attends to, which is the
purpose of the heatmap task: it costs nothing at inference because only the shared
encoder is kept.

**State enters the encoder as tokens, and AdaLN carries only the timestep.** State is
an observation, so it is fused with the image tokens by self-attention and reaches the
action expert through cross-attention. Having a single entry point means one mechanism
(state-token dropout) controls how much every consumer can rely on proprioception, and
the gripper head needs no separate state input. The config rejects the combination in
which state would enter nowhere.

**State-token dropout.** A policy can reduce its training loss by extrapolating from
proprioception and ignoring the images. Replacing state tokens with a learned null
token during training makes that shortcut unreliable and gives the model a defined
input for "state unknown".

**Per-layer keys and values.** DiT block `i` attends to encoder layer `i`, so shallow
blocks see features close to the raw patch tokens and deep blocks see fused ones. The
encoder is independent of the flow timestep, so this adds no cost per Euler step.

**A classifier for the gripper.** A near-binary signal is bimodal. A regression-style
flow output can land between the two modes, which shows up as mid-range commands and
oscillation. A per-step binary classifier commits to one side, and training and
inference use the same decision rule.

**Hiding the gripper's own state from the gripper head.** The gripper changes rarely,
so "predict the current gripper state" already gives a low loss while ignoring the
visual cue for when to open or close. Removing the gripper state token from the head's
keys closes the direct route. Gripper state can still reach image tokens through the
encoder's self-attention; state-token dropout limits this.

**Per-horizon delta normalisation.** With a single pooled scale, the scale is set by
the large deltas at the end of the chunk, and the early rows occupy a small part of the
normalised range. The early rows are the ones that get executed, so prediction and
sampling error of a fixed normalised size translates into relatively large error
exactly there. A scale per offset gives each row the full range. Fixing the mean at
zero keeps "no motion" at the origin, quantiles keep the scale robust to outliers, and
the noise floor prevents the smallest offsets from being scaled up until sensor noise
fills the range.

**Body-frame rotation deltas.** A body-frame delta `R_prev^T * R_next` is unchanged
when both orientations are re-expressed relative to a fixed reference rotation, because
the reference cancels. Targets therefore do not depend on how the dataset chooses to
centre its orientation representation. Spatial-frame deltas do not have this property.

**Time-warp keyed on frames remaining.** With the progress ramp, speed depends on the
normalised position in the episode, so demonstrations that start at different distances
from the goal assign different speeds to the same phase of the task. Keying speed on
the number of frames left gives the same phase the same speed. In both profiles the
speed depends only on the frame position, so advancing `s` steps and then `j` steps
lands on the same frame as advancing `s + j` steps. Consecutive chunks therefore lie on
one timeline, and the row alignment used by RTC and TRTC stays valid for time-warped
models (`tests/check_warp_rtc_alignment.py`).

**RTC guides only the smoothly varying dimensions.** Pulling a near-binary gripper
command toward the previous plan delays the transition and can make it flip between
re-plans, so gripper dimensions always take the fresh prediction.

**TRTC loss masking.** Prefix rows are given as inputs, so they are excluded from the
flow loss even when `loss_on_pad` is set; padded rows, in contrast, are legitimate
targets. A decaying delay distribution keeps most training samples at short delays, so
the early rows of the chunk still receive denoising supervision and the model is not
biased toward extrapolating a long prefix.

**QK-norm and the split default.** Attention logits are a product of two learned
projections and can grow without bound over a long run, which saturates the softmax;
low precision reaches that point sooner. Normalising queries and keys bounds the
logits. The CLI enables it because bf16 is the default precision. The `HSGConfig`
default stays False so that a checkpoint saved without the field is rebuilt without
QK-norm.

**Masking all-zero heatmap frames.** A frame with an empty label is either a true
negative or a frame where the label generator missed a visible target. The two cannot
be told apart, and the second kind teaches the head to predict nothing. Since the
heatmap is only an auxiliary signal, dropping all empty frames keeps the positive
localisation signal and removes the contradictory targets.
