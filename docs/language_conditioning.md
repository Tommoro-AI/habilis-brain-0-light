# Language conditioning (HSG-v3 baseline)

HSG-v3 adds a language command as one more Task Encoder input. There is no LLM, no command
class set, and no router: the frozen sentence embedding of the command is projected and fed
to the Task Encoder like any other modality, and everything after it is trained by the
action loss.

```
task (str) ─► granite-embedding-30m (frozen) ─► CLS, L2-normalised (384)
           ─► lang_proj: LayerNorm + Linear(384 → dit_dim) ─► 1 token
Task Encoder input = [image tokens | language token | joint token | gripper token]
```

- The language token sits between the image and the state tokens, so the heatmap heads'
  image offsets and the gripper head's "drop the last (gripper) token" mask are unchanged.
- The encoder is always frozen; its embedding is computed once per unique string and
  cached, so language adds no per-step cost. Inference is still one call:
  text + images + state → action chunk.
- Off by default (`language_encoder_id = ""`): existing v2 checkpoints and runs are
  unaffected.

## Training

```bash
python -m hsg.train --root <dataset> \
    --language-encoder ibm-granite/granite-embedding-30m-english \
    --paraphrases configs/paraphrases/<dataset>.json \
    ...
```

The command for each sample is the episode's lerobot `task` string. With `--paraphrases`,
each training sample draws uniformly from the original string and its `train`
paraphrases (a fresh draw every time, so the model never sees a fixed string per episode).

`--init-from` may add language to a checkpoint trained without it: shared weights are
copied, the language projection starts fresh. A checkpoint trained with language pins
its encoder on `--resume` and `--init-from`.

### Paraphrase file

JSON keyed by the exact dataset task string (`meta/tasks.parquet`):

```json
{
  "Pick the red block and place it in the red bin.": {
    "train":   ["Grab the red block and drop it into the red bin.", "..."],
    "heldout": ["Carry the red cube to the red basket."]
  },
  "Pick the yellow block and place it in the yellow bin.": ["...plain list = all train..."]
}
```

Loading fails on a key that matches no dataset task, and on a paraphrase that appears
under two tasks or equals another task's string.

## Validation views

With a val split, every validation pass logs three views of the same val episodes:

| Prefix     | Command fed                    | Reads as |
|------------|--------------------------------|----------|
| `val/`, `val_ema/` | the original task string | the usual val loss (best-checkpoint selection is unchanged) |
| `val_para/` | a held-out paraphrase (never trained) | offline language generalisation; stop when it turns up while `val` still falls |
| `val_swap/` | another task's original string | language use: `val_swap − val` ≈ 0 means the policy ignores the command |

`val_para` and `val_swap` are scored with the selection weights (EMA when on).
`val_swap` needs at least two tasks; `val_para` needs held-out paraphrases.

## Serving

The caller passes the command as `batch["task"]`. A language-conditioned checkpoint
called without it raises an error.

## Tests

```bash
python tests/check_language_conditioning.py
```
