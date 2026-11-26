"""Closed-loop LIBERO evaluation of an HSG checkpoint (v2 or v3 language-conditioned).

Runs the policy in the LIBERO simulator on the benchmark's fixed initial states and reports
the success rate per task. Observation processing matches the ``lerobot/libero_*_image``
datasets (OpenVLA-processed LIBERO demos): both camera images rotated by 180 degrees,
state = [eef_pos(3), eef_axis_angle(3), gripper_qpos(2)], 7-d relative EEF action with the
gripper dim in {-1 (open), +1 (close)}.

Command modes (language-conditioned checkpoints only; a v2 checkpoint ignores the command):
  original  the task's own instruction
  heldout   a held-out paraphrase from --paraphrases (cycled over trials)
  swap      ANOTHER task's instruction, while the scene and the success check stay those of
            the evaluated task (cycled over the other tasks). Success here means the policy
            did the scene's task regardless of the command: a language-following policy
            scores LOW, a policy that ignores language scores like ``original``.
  hard      a "hard" paraphrase from --paraphrases (key ``hard``: reordered / passive /
            wordy commands, never used for training; cycled over trials)
  typo      the task's own instruction with TYPO_EDITS random character edits per trial
            (swap / drop / double / substitute a letter; deterministic per task and trial)

Parallelism: one worker process per task (``--workers``), round-robin over ``--gpus``;
inside a worker the trials run as batches of ``--env-batch`` environments, so the policy runs
one batched forward per replanning step.

Usage (from the repo root):
    MUJOCO_GL=egl python scripts/libero_eval.py --ckpt outputs/train/run/checkpoints/best \\
        --suite libero_object --mode original --trials 50 --gpus 0 1 --out eval.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

REPO = Path(__file__).resolve().parents[1]

# Steps per episode used by the LIBERO / OpenVLA evaluation protocol (longest demo + margin).
MAX_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}
NUM_WAIT_STEPS = 10  # no-op steps after reset so objects settle (standard protocol)
DUMMY_ACTION = [0.0] * 6 + [-1.0]
IMAGE_KEYS = ("observation.images.image", "observation.images.wrist_image")
SIM_CAMERAS = ("agentview_image", "robot0_eye_in_hand_image")


def quat2axisangle(quat: np.ndarray) -> np.ndarray:
    """(x, y, z, w) quaternion → axis-angle (robosuite convention, as in the datasets)."""
    quat = np.asarray(quat, dtype=np.float64).copy()
    quat[3] = min(max(quat[3], -1.0), 1.0)
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def obs_to_inputs(obs: dict) -> tuple[dict[str, np.ndarray], np.ndarray]:
    images = {
        key: np.ascontiguousarray(obs[cam][::-1, ::-1]) for key, cam in zip(IMAGE_KEYS, SIM_CAMERAS, strict=True)
    }
    state = np.concatenate(
        [obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]]
    ).astype(np.float32)
    return images, state


MODES = ("original", "heldout", "swap", "hard", "typo")
TYPO_EDITS = 2


def add_typos(text: str, n_edits: int, rng: np.random.Generator) -> str:
    """Apply ``n_edits`` random letter-level edits (swap with the next letter, drop, double,
    substitute) at distinct letter positions."""
    chars = list(text)
    letters = [i for i, c in enumerate(chars) if c.isalpha()]
    picks = sorted(rng.choice(letters, size=min(n_edits, len(letters)), replace=False).tolist(), reverse=True)
    for i in picks:  # right to left, so earlier indices stay valid
        op = int(rng.integers(4))
        if op == 0 and i + 1 < len(chars) and chars[i + 1].isalpha() and chars[i + 1] != chars[i]:
            chars[i], chars[i + 1] = chars[i + 1], chars[i]
        elif op == 1:
            del chars[i]
        elif op == 2:
            chars.insert(i, chars[i])
        else:
            choices = [c for c in "abcdefghijklmnopqrstuvwxyz" if c != chars[i].lower()]
            chars[i] = str(rng.choice(choices))
    return "".join(chars)


def annotate_frame(img: np.ndarray, lines: list[str]) -> np.ndarray:
    """Return ``img`` (H, W, 3 uint8) with a black text bar of ``lines`` stacked on top
    (long lines are wrapped)."""
    import cv2

    h, w = img.shape[:2]
    scale, lh = 0.4, 14
    max_chars = max(10, int(w / 7.2))
    wrapped: list[str] = []
    for line in lines:
        while len(line) > max_chars:
            cut = line.rfind(" ", 0, max_chars)
            cut = cut if cut > 0 else max_chars
            wrapped.append(line[:cut])
            line = "  " + line[cut:].lstrip()
        wrapped.append(line)
    bar = np.zeros((lh * len(wrapped) + 6, w, 3), dtype=np.uint8)
    for i, line in enumerate(wrapped):
        cv2.putText(bar, line, (4, lh * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return np.concatenate([bar, img], axis=0)


def commands_for(mode: str, task_id: int, languages: list[str], trials: int, paraphrases: dict | None) -> list[str]:
    own = languages[task_id]
    if mode == "original":
        return [own] * trials
    if mode in ("heldout", "hard"):
        pool = ((paraphrases or {}).get(own) or {}).get(mode) or []
        if not pool:
            raise SystemExit(f"--mode {mode}: no {mode!r} paraphrases for {own!r}")
        return [pool[j % len(pool)] for j in range(trials)]
    if mode == "typo":
        rng = np.random.default_rng(1000 + task_id)
        return [add_typos(own, TYPO_EDITS, rng) for _ in range(trials)]
    if mode == "swap":
        others = [t for i, t in enumerate(languages) if i != task_id]
        return [others[j % len(others)] for j in range(trials)]
    raise ValueError(mode)


def run_task(job: dict) -> dict:
    """Worker: evaluate one task with all its trials batched. Returns a result dict."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(job["gpu"])
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(job["gpu"])
    os.environ.setdefault("MUJOCO_GL", "egl")
    sys.path.insert(0, str(REPO))

    import torch
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from lerobot.processor import PolicyProcessorPipeline
    from lerobot.processor.converters import policy_action_to_transition, transition_to_policy_action
    from lerobot.utils.constants import POLICY_POSTPROCESSOR_DEFAULT_NAME, POLICY_PREPROCESSOR_DEFAULT_NAME

    from hsg import HSGPolicy

    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy = HSGPolicy.from_pretrained(job["ckpt"]).to(device).eval()
    cfg = policy.config
    if getattr(cfg, "delta_action", False):
        raise SystemExit("delta-action checkpoints are not supported (LIBERO actions are already relative)")
    pre = PolicyProcessorPipeline.from_pretrained(job["ckpt"], config_filename=f"{POLICY_PREPROCESSOR_DEFAULT_NAME}.json")
    post = PolicyProcessorPipeline.from_pretrained(
        job["ckpt"],
        config_filename=f"{POLICY_POSTPROCESSOR_DEFAULT_NAME}.json",
        to_transition=policy_action_to_transition,
        to_output=transition_to_policy_action,
    )
    language = bool(getattr(cfg, "language_encoder_id", ""))
    wanted_images = sorted(cfg.image_features)
    missing = [k for k in wanted_images if k not in IMAGE_KEYS]
    if missing:
        raise SystemExit(f"checkpoint expects image keys {missing} that the LIBERO env does not provide")
    exec_steps = int(job["exec_steps"] or cfg.n_action_steps)

    suite = benchmark.get_benchmark_dict()[job["suite"]]()
    task = suite.get_task(job["task_id"])
    languages = [suite.get_task(i).language for i in range(suite.get_num_tasks())]
    init_states = suite.get_task_init_states(job["task_id"])
    trials = min(int(job["trials"]), len(init_states))
    commands = commands_for(job["mode"], job["task_id"], languages, trials, job["paraphrases"])
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)

    max_steps = MAX_STEPS[job["suite"]]
    success = [False] * trials
    n_videos = min(job["videos"], trials)
    frames: list[list[np.ndarray]] = [[] for _ in range(n_videos)]
    # --fail-videos: record every trial (annotated), keep only failures (first N per task).
    n_fail_keep = int(job.get("fail_videos") or 0)
    rec: dict[int, list[np.ndarray]] = {}
    fail_frames: dict[int, list[np.ndarray]] = {}
    trial_info: list[dict] = [{} for _ in range(trials)]
    t0 = time.time()
    group = max(1, int(job["env_batch"]))
    # Trials run in groups of `env_batch` simultaneous environments: every environment holds
    # its own EGL render context on the GPU, so the group size bounds GPU memory.
    for g0 in range(0, trials, group):
        idx = list(range(g0, min(g0 + group, trials)))
        envs, obs = {}, {}
        for j in idx:
            env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
            env.seed(job["seed"] + j)
            env.reset()
            o = env.set_init_state(init_states[j])
            for _ in range(NUM_WAIT_STEPS):
                o, _, _, _ = env.step(DUMMY_ACTION)
            envs[j] = env
            obs[j] = o
        done = {j: False for j in idx}
        queue: dict[int, list[np.ndarray]] = {j: [] for j in idx}
        grip_prev = {j: -1.0 for j in idx}
        toggles = {j: 0 for j in idx}
        if n_fail_keep:
            for j in idx:
                rec[j] = []
        for _step in range(max_steps):
            active = [j for j in idx if not done[j]]
            if not active:
                break
            need = [j for j in active if not queue[j]]
            if need:
                batch: dict = {}
                ims, sts = [], []
                for j in need:
                    im, st = obs_to_inputs(obs[j])
                    ims.append(im)
                    sts.append(st)
                batch["observation.state"] = torch.from_numpy(np.stack(sts))
                for k in wanted_images:
                    arr = np.stack([im[k] for im in ims])  # (B, H, W, 3) uint8
                    batch[k] = torch.from_numpy(arr).permute(0, 3, 1, 2).float().div_(255.0)
                if language:
                    batch["task"] = [commands[j] for j in need]
                batch = pre(batch)
                batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
                with torch.inference_mode():
                    norm = policy.predict_action_chunk(batch)
                act = post(norm).float().cpu().numpy()  # (B, chunk, 7)
                for b, j in enumerate(need):
                    queue[j] = list(act[b, :exec_steps])
            for j in active:
                a = np.asarray(queue[j].pop(0), dtype=np.float64).copy()
                a[-1] = 1.0 if a[-1] > 0.0 else -1.0  # binarize gripper: +1 close, -1 open
                if a[-1] != grip_prev[j]:
                    toggles[j] += 1
                    grip_prev[j] = a[-1]
                o, _, d, _ = envs[j].step(a.tolist())
                obs[j] = o
                if j in rec:
                    rec[j].append(annotate_frame(
                        np.concatenate([o[c][::-1, ::-1] for c in SIM_CAMERAS], axis=1),
                        [f"{job['suite']} task {job['task_id']}  trial {j}  step {_step + 1}/{max_steps}  "
                         f"gripper {'CLOSE' if a[-1] > 0 else 'open'}", f"cmd: {commands[j]}"],
                    ))
                if j < n_videos:
                    frames[j].append(np.concatenate([o[c][::-1, ::-1] for c in SIM_CAMERAS], axis=1))
                if envs[j].check_success():
                    success[j] = True
                    done[j] = True
                elif d:
                    done[j] = True
                if done[j] or _step == max_steps - 1:
                    trial_info[j] = {"trial": j, "success": success[j], "steps": _step + 1,
                                     "gripper_toggles": toggles[j], "command": commands[j]}
                    frames_j = rec.pop(j, None)
                    if frames_j is not None and not success[j] and len(fail_frames) < n_fail_keep:
                        fail_frames[j] = frames_j
        for j in idx:  # trials still running when max_steps ran out
            if not trial_info[j]:
                trial_info[j] = {"trial": j, "success": success[j], "steps": max_steps,
                                 "gripper_toggles": toggles[j], "command": commands[j]}
            frames_j = rec.pop(j, None)
            if frames_j is not None and not success[j] and len(fail_frames) < n_fail_keep:
                fail_frames[j] = frames_j
        for env in envs.values():
            env.close()
        del envs, obs

    if frames and job["video_dir"]:
        import imageio.v2 as imageio

        vdir = Path(job["video_dir"])
        vdir.mkdir(parents=True, exist_ok=True)
        for j, fr in enumerate(frames):
            tag = "ok" if success[j] else "fail"
            name = f"{job['suite']}_t{job['task_id']}_{job['mode']}_trial{j}_{tag}.mp4"
            imageio.mimwrite(vdir / name, fr, fps=20, macro_block_size=1)

    if fail_frames and job["fail_dir"]:
        import imageio.v2 as imageio

        fdir = Path(job["fail_dir"])
        fdir.mkdir(parents=True, exist_ok=True)
        for j, fr in fail_frames.items():
            fr = fr + [fr[-1]] * 20  # hold the last frame ~1 s
            imageio.mimwrite(fdir / f"{job['suite']}_t{job['task_id']}_trial{j:02d}_fail.mp4", fr, fps=20,
                             macro_block_size=1, quality=7)

    return {
        "task_id": job["task_id"],
        "task": task.language,
        "trials": trials,
        "successes": int(sum(success)),
        "success_rate": float(np.mean(success)),
        "commands": sorted(set(commands)),
        "seconds": round(time.time() - t0, 1),
        "trials_detail": trial_info,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True, help="Checkpoint directory (config.json + model + processors).")
    p.add_argument("--suite", required=True, choices=sorted(MAX_STEPS))
    p.add_argument("--mode", default="original", choices=MODES)
    p.add_argument("--paraphrases", type=Path, default=None, help="Paraphrase JSON (for --mode heldout / hard).")
    p.add_argument("--task-ids", type=int, nargs="*", default=None, help="Default: all tasks of the suite.")
    p.add_argument("--trials", type=int, default=50, help="Episodes per task (fixed init states 0..N-1).")
    p.add_argument("--exec-steps", type=int, default=None, help="Actions executed per prediction (default: config n_action_steps).")
    p.add_argument("--gpus", type=int, nargs="+", default=[0])
    p.add_argument("--workers", type=int, default=None, help="Parallel task workers (default: number of tasks).")
    p.add_argument("--env-batch", type=int, default=25, help="Simultaneous environments per worker (bounds GPU memory).")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--videos", type=int, default=0, help="Save the first N trials of every task as mp4.")
    p.add_argument("--fail-videos", type=int, default=0,
                   help="Save up to N FAILED trials per task as annotated mp4 (command, step, gripper).")
    p.add_argument("--out", type=Path, required=True, help="Result JSON path.")
    args = p.parse_args()

    os.environ.setdefault("MUJOCO_GL", "egl")
    from libero.libero import benchmark

    n_tasks = benchmark.get_benchmark_dict()[args.suite]().get_num_tasks()
    task_ids = args.task_ids if args.task_ids else list(range(n_tasks))
    # --gpus are indices into this process's visible devices: a worker sets
    # CUDA_VISIBLE_DEVICES itself, so map them to physical ids when the caller restricted it.
    visible = [v for v in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if v.strip()]
    gpus = [int(visible[g]) if visible else g for g in args.gpus]
    paraphrases = json.loads(args.paraphrases.read_text()) if args.paraphrases else None
    jobs = [
        {
            "ckpt": str(Path(args.ckpt).resolve()),
            "suite": args.suite,
            "task_id": t,
            "mode": args.mode,
            "paraphrases": paraphrases,
            "trials": args.trials,
            "exec_steps": args.exec_steps,
            "gpu": gpus[i % len(gpus)],
            "seed": args.seed,
            "videos": args.videos,
            "env_batch": args.env_batch,
            "video_dir": str(args.out.with_suffix("")) + "_videos" if args.videos else None,
            "fail_videos": args.fail_videos,
            "fail_dir": str(args.out.with_suffix("")) + "_fail_videos" if args.fail_videos else None,
        }
        for i, t in enumerate(task_ids)
    ]
    import multiprocessing as mp

    workers = args.workers or len(jobs)
    t0 = time.time()
    with mp.get_context("spawn").Pool(workers) as pool:
        results = []
        for r in pool.imap_unordered(run_task, jobs):
            print(f"[libero_eval] task {r['task_id']}: {r['successes']}/{r['trials']} ({r['seconds']}s)  {r['task']}", flush=True)
            results.append(r)
    results.sort(key=lambda r: r["task_id"])
    total = sum(r["successes"] for r in results)
    n = sum(r["trials"] for r in results)
    summary = {
        "ckpt": str(args.ckpt),
        "suite": args.suite,
        "mode": args.mode,
        "trials_per_task": args.trials,
        "exec_steps": args.exec_steps,
        "success_rate": total / max(n, 1),
        "successes": total,
        "episodes": n,
        "per_task": results,
        "minutes": round((time.time() - t0) / 60, 1),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2))
    print(f"[libero_eval] {args.suite} mode={args.mode}: {total}/{n} = {100 * total / max(n, 1):.1f}%  → {args.out}")


if __name__ == "__main__":
    main()
