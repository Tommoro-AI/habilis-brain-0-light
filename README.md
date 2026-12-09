# Habilis Brain 0 Light

A lightweight robot manipulation policy built around **HSG (Hindsight Spatial Guidance)**:
a frozen **DINOv3** vision backbone, a **task encoder** that fuses image, language and
proprioceptive tokens, and a **DiT action expert** trained with rectified flow.

```
images ─► DINOv3 (frozen) ─┐
command ─► sentence encoder (frozen, optional) ─┤─► task encoder ─► DiT (rectified flow) ─► action chunk
robot state ─► state tokenizer ─┘        │
                                         └─► heatmap aux head (training only), gripper head
```

- **Small and fast.** No VLM and no VAE; the only large pretrained part is the frozen
  DINOv3 backbone.
- **Heatmap auxiliary (HSG).** During training the task encoder also predicts a heatmap of
  the target object, which regularises the shared representation. Inference still takes
  RGB and robot state only.
- **Language conditioning (optional).** A frozen sentence encoder turns the command into
  one more task-encoder token. See [docs/language_conditioning.md](docs/language_conditioning.md).
- **Action options.** Delta actions with per-horizon normalisation, SO(3)-aware end-effector
  rotation deltas, a discrete gripper head, time-warp.
- **Real-Time Chunking.** Inference-time RTC guidance and training-time RTC for smooth
  re-planning.
- **Component freezing and fine-tuning.** See [docs/frozen_components.md](docs/frozen_components.md).

The full design is described in [docs/architecture.md](docs/architecture.md).

## Installation

Python 3.12 and a CUDA GPU are recommended.

```bash
git clone https://github.com/Tommoro-AI/habilis-brain-0-light.git
cd habilis-brain-0-light
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e .            # add ".[wandb]" for Weights & Biases logging
```

The pinned versions are `torch 2.7.1`, `lerobot 0.4.3` and `transformers 4.56.2`.

### Pretrained weights

No pretrained weights are stored in this repository. The vision backbone
(`facebook/dinov3-vits16-pretrain-lvd1689m`) and, with language conditioning, the sentence
encoder (`ibm-granite/granite-embedding-30m-english`) are loaded from the local Hugging Face
cache, and downloaded from the Hub on first use if they are not there.

Built with DINOv3. DINOv3 is released under the [DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license/),
which also applies to checkpoints trained with this code because they contain the backbone
weights (see [NOTICE](NOTICE)). The model is gated on the Hub. Before the first run, accept the license on the
[model page](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m) and log in:

```bash
huggingface-cli login
```

On an offline machine, copy a populated cache and set `HF_HOME` (and `HF_HUB_OFFLINE=1`).

## Dataset

Training reads a [LeRobot](https://github.com/huggingface/lerobot) dataset directory:

```
dataset/<name>/
├── meta/      # info.json, episodes, stats, tasks
├── data/      # parquet files (state, action, timestamps)
└── videos/    # one mp4 stream per camera
```

Check that a dataset loads:

```bash
python -m hsg.data --root dataset/<name> --minutes 30
```

## Training

```bash
python -m hsg.train \
  --root dataset/<name> \
  --minutes 0 --val-fraction 0.1 \
  --steps 50000 --batch-size 16 \
  --out outputs/train/my_run \
  --logger tensorboard
```

Multi-GPU (DDP; the global batch is `N × --batch-size`):

```bash
torchrun --standalone --nproc-per-node=N -m hsg.train --root dataset/<name> ...
```

Resume, or fine-tune from a trained checkpoint:

```bash
python -m hsg.train --resume outputs/train/my_run/step_0010000 --steps 50000
python -m hsg.train --root dataset/<new_task> --init-from outputs/train/my_run/final ...
```

Frequently used arguments (`python -m hsg.train --help` lists all of them):

| Argument | Default | Meaning |
|---|---|---|
| `--root` | – | Dataset directory |
| `--minutes` | `30` | Cap the dataset by duration; `0` uses everything |
| `--val-fraction` / `--val-freq` | – / `2000` | Held-out episode fraction; validate every N steps |
| `--steps` / `--batch-size` | `50000` / `8` | Optimizer steps; per-process batch size |
| `--chunk-size` | `50` | Action chunk length |
| `--dit-num-layers` / `--dit-dim` / `--dit-num-heads` | `6` / `256` / `4` | Action expert size |
| `--delta-action` | off | Predict arm actions as deltas from the current state |
| `--heatmap-cameras` / `--heatmap-root` | – | Enable the heatmap auxiliary head |
| `--language-encoder` / `--paraphrases` | – | Enable language conditioning |
| `--frozen-components` | vision encoder | Components kept frozen |
| `--logger` | `none` | `none`, `tensorboard` or `wandb` |
| `--out` | `outputs/train/base_dit` | Output directory |

Each checkpoint directory (`step_XXXXXXX/`, `final/`) is self-contained: model weights,
`config.json`, the pre/post-processors with their normalisation statistics, and the
optimizer state.

### Heatmap ground truth

The heatmap auxiliary head needs a per-frame target-object heatmap for the chosen cameras.
`scripts/make_heatmaps_sam2.py` generates it from gripper open/close events with SAM 2
point prompts; `scripts/viz_heatmap_check.py` and `scripts/viz_heatmap_preview.py` help to
inspect the result.

## LIBERO

`scripts/libero_train_eval.sh` trains on a LIBERO suite and scores the checkpoints in the
simulator. [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) is installed through
the `libero` extra; its first import asks where to store its config, so answer that once:

```bash
uv pip install -e ".[libero]"
echo N | python -c "import libero.libero"
huggingface-cli download lerobot/libero_object_image --repo-type dataset \
    --local-dir dataset/libero_object_image
SUITE=object VARIANT=lang GPUS=1 bash scripts/libero_train_eval.sh
```

A single checkpoint can be evaluated directly:

```bash
MUJOCO_GL=egl python scripts/libero_eval.py --ckpt outputs/train/<run>/step_0030000 \
    --suite libero_object --mode original --trials 50 --out eval.json
```

For language-conditioned checkpoints, `--mode heldout | swap | hard | typo` measures how
the policy reacts to unseen paraphrases, to another task's command, and to noisy commands.
The paraphrase sets are in `configs/paraphrases/`.

## Using a trained policy

```python
from hsg import HSGPolicy

policy = HSGPolicy.from_pretrained("outputs/train/my_run/final").eval()
```

`scripts/libero_eval.py` is a complete closed-loop example (observation pre-processing,
chunked execution, action post-processing) and `scripts/policy_latency.py` measures
inference latency. Robot-specific serving code is not part of this repository.

## Repository layout

| Path | Contents |
|---|---|
| `hsg/configuration.py` | Policy configuration |
| `hsg/modeling.py` | Policy, task encoder, heads |
| `hsg/dit_action_expert.py` | DiT action expert, rectified-flow training and sampling |
| `hsg/dinov3_backbone.py` | DINOv3 backbone wrapper |
| `hsg/language_encoder.py` | Frozen sentence encoder |
| `hsg/data.py` | Dataset loading, delta actions, heatmap and language wrappers |
| `hsg/rotation.py`, `hsg/rtc.py` | SO(3) utilities, Real-Time Chunking helpers |
| `hsg/train.py` | Training entry point |
| `scripts/` | LIBERO evaluation, heatmap generation, dataset and latency utilities |
| `tests/` | CPU-only checks (`pytest -q`) |
| `docs/` | Architecture and feature documentation |

## License

Released under the [Apache License 2.0](LICENSE). Third-party models and benchmarks are
subject to their own licenses; see [NOTICE](NOTICE).
