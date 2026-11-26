#!/usr/bin/env bash
# Train on a LIBERO suite and score the checkpoints in the LIBERO simulator.
#
#   SUITE=object VARIANT=lang GPUS=1 bash scripts/libero_train_eval.sh
#
# SUITE    spatial | object | goal | 10
# VARIANT  nolang   no language input
#          lang     sentence token (frozen Granite CLS) + paraphrase sampling
#          langtok  lang + layer-3 word tokens into the task encoder
# The dataset is expected under $DATA/libero_<suite>_image (lerobot format), e.g.
#   huggingface-cli download lerobot/libero_object_image --repo-type dataset \
#       --local-dir dataset/libero_object_image
# Re-running the script resumes an unfinished training and skips existing eval JSONs.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

SUITE=${SUITE:-object}
VARIANT=${VARIANT:-lang}
SEED=${SEED:-42}
GPUS=${GPUS:-1}
STEPS=${STEPS:-30000}
BATCH=${BATCH:-64}                # per GPU (global batch = BATCH * GPUS)
WORKERS=${WORKERS:-8}             # dataloader workers per rank
CKPT_FREQ=${CKPT_FREQ:-5000}
EVAL_STEPS=${EVAL_STEPS:-"5000 10000 20000 30000"}
TRIALS=${TRIALS:-50}
EXEC_STEPS=${EXEC_STEPS:-10}
EVAL_WORKERS=${EVAL_WORKERS:-$GPUS}   # parallel task workers, spread over the GPUs
ENV_BATCH=${ENV_BATCH:-25}        # envs per worker; ~0.55 GB GPU memory each (25 envs = ~14 GB)
LANG_MODES=${LANG_MODES:-"heldout swap"}
DATA=${DATA:-dataset}
OUT=${OUT:-outputs/train/libero_${SUITE}_${VARIANT}_s${SEED}}
LOGGER=${LOGGER:-tensorboard}     # none | tensorboard | wandb
ENCODER=ibm-granite/granite-embedding-30m-english
PARAPHRASES=configs/paraphrases/libero_${SUITE}.json

export MUJOCO_GL=${MUJOCO_GL:-egl}

extra=()
case "$VARIANT" in
  nolang) ;;
  lang) extra+=(--language-encoder "$ENCODER" --paraphrases "$PARAPHRASES") ;;
  langtok) extra+=(--language-encoder "$ENCODER" --paraphrases "$PARAPHRASES" --language-token-layer 3) ;;
  *) echo "unknown VARIANT $VARIANT" >&2; exit 1 ;;
esac

if [ ! -d "$OUT/final" ]; then
  resume=()
  last=$(ls -d "$OUT"/step_* 2>/dev/null | sort | tail -1 || true)
  [ -n "$last" ] && resume=(--resume "$last")
  python -m torch.distributed.run --standalone --nproc-per-node="$GPUS" -m hsg.train \
    --root "$DATA/libero_${SUITE}_image" --minutes 0 --val-fraction 0.1 --seed "$SEED" \
    --steps "$STEPS" --batch-size "$BATCH" --num-workers "$WORKERS" \
    --ckpt-freq "$CKPT_FREQ" --val-freq 2000 --val-max-batches 50 \
    --out "$OUT" --logger "$LOGGER" "${resume[@]}" "${extra[@]}"
fi

gpu_list=$(seq -s ' ' 0 $((GPUS - 1)))
for step in $EVAL_STEPS; do
  tag=$(printf 'step_%07d' "$step")
  ckpt="$OUT/$tag"
  [ -d "$ckpt" ] || { echo "missing $ckpt, skipped"; continue; }
  modes="original"
  [ "$VARIANT" != nolang ] && modes="original $LANG_MODES"
  for mode in $modes; do
    js="$OUT/eval/${tag}_${mode}.json"
    [ -f "$js" ] && continue
    # shellcheck disable=SC2086
    python scripts/libero_eval.py --ckpt "$ckpt" --suite "libero_$SUITE" --mode "$mode" \
      --paraphrases "$PARAPHRASES" --trials "$TRIALS" --exec-steps "$EXEC_STEPS" \
      --gpus $gpu_list --workers "$EVAL_WORKERS" --env-batch "$ENV_BATCH" --out "$js"
  done
done
python scripts/libero_summary.py "$(dirname "$OUT")"
