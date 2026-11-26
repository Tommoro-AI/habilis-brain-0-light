#!/usr/bin/env python
"""CPU checks for v3 language conditioning (hsg/language_encoder.py, the language token in
hsg/modeling.py, hsg.data.LanguageWrapper / load_paraphrases, hsg/train.py init-from).

No dataset and no model download: DINOv3 is stubbed (tests/check_core.py), the
sentence encoder is stubbed for model-level checks, and the real LanguageEncoder runs on a
tiny fake HF model + tokenizer. Covers:

  1. config: language needs obs_kv_mode="transformer"; max_length range
  2. topology: ONE language token between image and state tokens; gripper-head K/V still
     drops only the (last) gripper state token; component mapping; encoder always frozen
  3. train forward: grads reach lang_proj, never the encoder; optimizer excludes it
  4. the command changes the output (same seed): A != B, A == A
  5. task plumbing: missing task raises, one task broadcasts, wrong count raises
  6. language off = v2 topology unchanged
  7. save/load round-trip of the language config + weights
  8. LanguageWrapper views (train / original / heldout / swap) and load_paraphrases checks
  9. LanguageEncoder: unit-norm CLS, per-string cache, stays frozen in eval mode
 10. --init-from: v2 checkpoint → language model (projection fresh); language pins
 11. word-token ablation (language_token_layer): word tokens enter the encoder after the sentence
     token with a padding mask; padding never changes a sample's output; K/V and aux-head
     layout = baseline; gradients reach lang_tok_proj; real encoder token extraction

Run from the repo root:  python tests/check_language_conditioning.py
"""
from __future__ import annotations

import argparse
import json
import tempfile
import zlib
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import torch
from torch import nn

import hsg.modeling as modeling
from hsg.components import component_of, component_parameters
from hsg.modeling import HSGPolicy

import check_core as core  # tests/ sibling: stub backbone, config + batch factories

ENC_ID = "stub/sentence-encoder"
TASK_A, TASK_B = "pick up the red cup", "place the box in the bin"


def check(name: str, cond: bool):
    core.check(name, bool(cond))


def expect_raises(name: str, exc, fn):
    try:
        fn()
    except exc:
        check(name, True)
        return
    check(name, False)


class StubLanguageEncoder(nn.Module):
    """Stand-in for LanguageEncoder: deterministic unit vector per string, one frozen weight
    (so the component mapping has something to map)."""

    feature_dim = 384
    num_layers = 6

    def __init__(self, model_id, max_length=64):
        super().__init__()
        self.model = nn.Linear(1, 1)
        for p in self.parameters():
            p.requires_grad_(False)

    def encode_tokens(self, texts, layer, device=None):
        """One deterministic vector per WORD (length = word count + 2 'special' tokens)."""
        seqs = []
        for t in texts:
            words = ["<s>"] + str(t).strip().split() + ["</s>"]
            vecs = []
            for i, w in enumerate(words):
                g = torch.Generator().manual_seed(zlib.crc32(f"{layer}|{i}|{w}".encode()))
                vecs.append(torch.randn(self.feature_dim, generator=g))
            seqs.append(torch.stack(vecs))
        t_max = max(x.shape[0] for x in seqs)
        tokens = torch.zeros(len(seqs), t_max, self.feature_dim)
        pad = torch.ones(len(seqs), t_max, dtype=torch.bool)
        for b, x in enumerate(seqs):
            tokens[b, : x.shape[0]] = x
            pad[b, : x.shape[0]] = False
        if device is not None:
            tokens, pad = tokens.to(device), pad.to(device)
        return tokens, pad

    def forward(self, texts, device=None):
        out = []
        for t in texts:
            g = torch.Generator().manual_seed(zlib.crc32(str(t).strip().encode()))
            out.append(nn.functional.normalize(torch.randn(self.feature_dim, generator=g), dim=0))
        emb = torch.stack(out)
        return emb if device is None else emb.to(device)


def lang_config(**kw):
    return core.make_config(language_encoder_id=ENC_ID, **kw)


def lang_batch(tasks=(TASK_A, TASK_B), with_action=True):
    b = core.make_batch(with_action=with_action)
    b["task"] = list(tasks)
    return b


def capture_encoder_inputs(model):
    """Record the extra-token count passed to encode_obs and the gripper head's K/V length."""
    seen = {}
    orig = model.dit.encode_obs

    def encode_obs(image_tokens, state_tokens=None, state_pad=None):
        seen["n_img"] = image_tokens.shape[1]
        seen["n_extra"] = 0 if state_tokens is None else state_tokens.shape[1]
        seen["extra"] = state_tokens
        seen["pad"] = state_pad
        obs_kv, final = orig(image_tokens, state_tokens=state_tokens, state_pad=state_pad)
        seen["n_enc_out"] = final.shape[1]
        return obs_kv, final

    model.dit.encode_obs = encode_obs
    model.dit.blocks[0].cross_attn.register_forward_hook(
        lambda m, args, out: seen.__setitem__("n_dit_kv", args[1].shape[1])
    )
    if model.gripper_head is not None:
        model.gripper_head.register_forward_hook(
            lambda m, args, out: seen.__setitem__("n_gripper_kv", args[0].shape[1])
        )
    return seen


class FakeLeRobot:
    """Minimal dataset with lerobot's ``meta.tasks`` (index = task string) and ``task`` field."""

    def __init__(self, tasks, sample_tasks):
        self.meta = SimpleNamespace(tasks=pd.DataFrame({"task_index": range(len(tasks))}, index=tasks))
        self._t = list(sample_tasks)

    def __len__(self):
        return len(self._t)

    def __getitem__(self, idx):
        return {"task": self._t[idx], "x": torch.tensor(idx)}


def main() -> int:
    torch.manual_seed(0)
    modeling.DinoBackbone = core.StubBackbone
    modeling.LanguageEncoder = StubLanguageEncoder

    print("[1] config")
    expect_raises(
        "language + obs_kv_mode='shared' rejected", ValueError,
        lambda: lang_config(obs_kv_mode="shared", heatmap_camera_keys=[],
                            state_to_encoder=False, dit_state_condition=True),
    )
    expect_raises("language_max_length=0 rejected", ValueError, lambda: lang_config(language_max_length=0))
    check("default: no language", core.make_config().language_encoder_id == "")

    print("[2] topology")
    pol = HSGPolicy(lang_config(frozen_components=[]))  # explicitly ask to freeze NOTHING
    model = pol.model
    seen = capture_encoder_inputs(model)
    pol.train()
    pol.forward(lang_batch())
    check("one language token + 2 state tokens enter the encoder", seen["n_extra"] == 3)
    check("image tokens untouched (heatmap offsets valid)", seen["n_img"] == core.N_IMG)
    check(
        "gripper-head K/V = image + language + joint (only the gripper token dropped)",
        seen["n_gripper_kv"] == core.N_IMG + 2,
    )
    lang_tok = model._build_language_token(lang_batch(), core.B, "cpu")
    check(
        "language token sits FIRST among the extra tokens",
        torch.allclose(seen["extra"][:, :1].float(), lang_tok.float(), atol=1e-6),
    )
    n_all = sum(1 for _ in pol.named_parameters())
    n_mapped = sum(len(v) for v in component_parameters(pol).values())
    check(f"every parameter maps to a component ({n_all})", n_all == n_mapped)
    check("lang_proj → task_encoder", component_of("model.lang_proj.1.weight") == "task_encoder")
    check("lang_encoder → language_encoder", component_of("model.lang_encoder.model.weight") == "language_encoder")
    check(
        "language encoder frozen even with frozen_components=[]",
        all(not p.requires_grad for _, p in component_parameters(pol)["language_encoder"]),
    )
    check(
        "requested set recorded as given (language encoder implicit)",
        pol.config.frozen_components == [],
    )

    print("[3] train forward / gradients")
    pol = HSGPolicy(lang_config())
    pol.train()
    loss, ld = pol.forward(lang_batch())
    check(f"loss finite ({float(loss):.4f})", torch.isfinite(loss).item())
    loss.backward()
    g = pol.model.lang_proj[1].weight.grad
    check("gradient reaches lang_proj", g is not None and float(g.abs().sum()) > 0)
    check(
        "no gradient on the language encoder",
        all(p.grad is None for p in pol.model.lang_encoder.parameters()),
    )
    opt_ids = {id(p) for grp in pol.get_optim_params() for p in grp["params"]}
    check(
        "optimizer excludes the language encoder, includes lang_proj",
        all(id(p) not in opt_ids for p in pol.model.lang_encoder.parameters())
        and all(id(p) in opt_ids for p in pol.model.lang_proj.parameters()),
    )

    print("[4] the command changes the output")
    pol.eval()
    # AdaLN-Zero: the DiT's gates and final layer start at zero, so an UNTRAINED policy
    # outputs the same chunk for any observation. Randomize every zero-initialised DiT
    # weight to make the end-to-end path observable.
    with torch.no_grad():
        for p in pol.model.dit.parameters():
            if not p.any():
                p.normal_(0, 0.1)

    def act(tasks):
        torch.manual_seed(123)
        return pol.predict_action_chunk(lang_batch(tasks, with_action=False))

    a1, a2, b1 = act([TASK_A, TASK_A]), act([TASK_A, TASK_A]), act([TASK_B, TASK_B])
    check("same command, same seed → identical chunk", torch.equal(a1, a2))
    check("different command → different chunk", not torch.allclose(a1, b1))

    print("[5] task plumbing")
    bad = lang_batch()
    bad.pop("task")
    expect_raises("missing task → ValueError", ValueError, lambda: pol.forward(bad))
    one = lang_batch(tasks=[TASK_A])
    torch.manual_seed(1)
    loss_one, _ = pol.forward(one)
    torch.manual_seed(1)
    loss_two, _ = pol.forward(lang_batch(tasks=[TASK_A, TASK_A]))
    check("a single task string broadcasts to the batch", torch.allclose(loss_one, loss_two))
    expect_raises(
        "task count ≠ batch → ValueError", ValueError,
        lambda: pol.forward(lang_batch(tasks=[TASK_A, TASK_B, TASK_A])),
    )

    print("[6] language off = v2")
    v2 = HSGPolicy(core.make_config())
    seen = capture_encoder_inputs(v2.model)
    v2.train()
    v2.forward(core.make_batch())
    check("no language modules", v2.model.lang_encoder is None and v2.model.lang_proj is None)
    check("encoder extra tokens = state only (2)", seen["n_extra"] == 2)

    print("[7] save / load")
    with tempfile.TemporaryDirectory() as td:
        pol.save_pretrained(Path(td))
        cfg = json.loads((Path(td) / "config.json").read_text())
        check(
            "language fields in config.json",
            cfg["language_encoder_id"] == ENC_ID and cfg["language_max_length"] == 64,
        )
        re = HSGPolicy.from_pretrained(Path(td))
        check(
            "lang_proj weights round-trip",
            torch.equal(re.model.lang_proj[1].weight, pol.model.lang_proj[1].weight),
        )

    print("[8] LanguageWrapper / load_paraphrases")
    from hsg.data import LanguageWrapper, load_paraphrases

    tasks = [TASK_A, TASK_B, "stack the block on the block"]
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "p.json"
        f.write_text(json.dumps({
            TASK_A: {"train": ["grab the red cup", "grab the red cup", TASK_A], "heldout": ["could you lift the red cup"]},
            TASK_B: ["put the box into the bin"],
        }))
        para = load_paraphrases(f, tasks)
        check("duplicates and the task itself dropped", para[TASK_A]["train"] == ["grab the red cup"])
        check("plain list = train paraphrases", para[TASK_B] == {"train": ["put the box into the bin"], "heldout": []})
        check("task absent from file → empty lists", para[tasks[2]] == {"train": [], "heldout": []})
        f.write_text(json.dumps({"pick up the cupp": ["x"]}))
        expect_raises("unknown task key → ValueError", ValueError, lambda: load_paraphrases(f, tasks))
        f.write_text(json.dumps({TASK_A: ["move the item"], TASK_B: ["move the item"]}))
        expect_raises("paraphrase under two tasks → ValueError", ValueError, lambda: load_paraphrases(f, tasks))
        f.write_text(json.dumps({TASK_A: [TASK_B]}))
        expect_raises("paraphrase = another task's string → ValueError", ValueError, lambda: load_paraphrases(f, tasks))

    base = FakeLeRobot(tasks, [TASK_A, TASK_B, tasks[2], TASK_A])
    tr = LanguageWrapper(base, "train", para)
    torch.manual_seed(0)
    draws = {tr[0]["task"] for _ in range(200)}
    check("train draws over original + train paraphrases only", draws == {TASK_A, "grab the red cup"})
    check("train: task without paraphrases stays original", {tr[2]["task"] for _ in range(20)} == {tasks[2]})
    check("original view unchanged", LanguageWrapper(base, "original")[1]["task"] == TASK_B)
    ho = LanguageWrapper(base, "heldout", para)
    check("heldout view → held-out paraphrase", ho[0]["task"] == "could you lift the red cup")
    check("heldout view: no held-out paraphrase → original", ho[1]["task"] == TASK_B)
    sw = LanguageWrapper(base, "swap", tasks=[TASK_A, TASK_B])
    check("swap view → the other trained task", sw[0]["task"] == TASK_B and sw[1]["task"] == TASK_A)
    check("swap view deterministic", sw[3]["task"] == sw[3]["task"])
    expect_raises("swap with one task → ValueError", ValueError, lambda: LanguageWrapper(base, "swap", tasks=[TASK_A]))
    expect_raises("unknown mode → ValueError", ValueError, lambda: LanguageWrapper(base, "paraphrase"))
    check("wrapper forwards attributes (meta)", tr.meta is base.meta)

    print("[9] LanguageEncoder (fake HF model)")
    import transformers

    from hsg.language_encoder import LanguageEncoder

    calls = {"n": 0}

    class FakeTok:
        def __call__(self, texts, padding, truncation, max_length, return_tensors):
            ids = torch.tensor([[zlib.crc32(t.encode()) % 97 + 1, 0][:2] for t in texts])
            return transformers.BatchEncoding({"input_ids": ids, "attention_mask": torch.ones_like(ids)})

    class FakeBert(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = argparse.Namespace(hidden_size=8)
            self.emb = nn.Embedding(100, 8)
            self.drop = nn.Dropout(0.5)

        def forward(self, input_ids, attention_mask):
            calls["n"] += len(input_ids)
            return SimpleNamespace(last_hidden_state=self.drop(self.emb(input_ids)) * 5.0)

    orig_m, orig_t = transformers.AutoModel.from_pretrained, transformers.AutoTokenizer.from_pretrained
    transformers.AutoModel.from_pretrained = lambda _id: FakeBert()
    transformers.AutoTokenizer.from_pretrained = lambda _id: FakeTok()
    try:
        enc = LanguageEncoder("fake/encoder")
    finally:
        transformers.AutoModel.from_pretrained, transformers.AutoTokenizer.from_pretrained = orig_m, orig_t
    enc.train()
    e = enc([TASK_A, TASK_B, TASK_A])
    check("shape (3, hidden)", tuple(e.shape) == (3, 8))
    check("unit norm", torch.allclose(e.norm(dim=-1), torch.ones(3), atol=1e-5))
    check("encoded each unique string once", calls["n"] == 2 and enc.cache_size() == 2)
    e2 = enc(["  " + TASK_A + " "])
    check("cache hit (whitespace-stripped), no recompute", calls["n"] == 2 and torch.equal(e2[0], e[0]))
    check("frozen and in eval mode after .train()", not enc.model.training and not any(p.requires_grad for p in enc.parameters()))
    check("tokenizer is not in the state dict", all(k.startswith("model.") for k in enc.state_dict()))

    print("[10] --init-from")
    from hsg import train

    with tempfile.TemporaryDirectory() as td:
        src = HSGPolicy(core.make_config())
        src.save_pretrained(Path(td))
        dst = HSGPolicy(lang_config())
        train.load_init_weights(dst, Path(td))
        check(
            "v2 checkpoint loads into a language model (shared weights copied)",
            torch.equal(dst.model.dit.blocks[0].mlp[0].weight, src.model.dit.blocks[0].mlp[0].weight),
        )
        lang_src = HSGPolicy(lang_config())
        lang_src.save_pretrained(Path(td))
        expect_raises(
            "language checkpoint into a no-language model → SystemExit",
            SystemExit, lambda: train.load_init_weights(HSGPolicy(core.make_config()), Path(td)),
        )
    check("v2 checkpoint pins no language", "language_encoder" not in train.init_from_arch_pins(src.config))
    pins = train.init_from_arch_pins(lang_src.config)
    check("language checkpoint pins its encoder", pins.get("language_encoder") == ENC_ID)

    print("[11] word-token ablation: layer-L word tokens")
    expect_raises("language_token_layer < 0 rejected", ValueError, lambda: lang_config(language_token_layer=-1))
    expect_raises(
        "language_token_layer without an encoder rejected", ValueError,
        lambda: core.make_config(language_token_layer=3),
    )
    expect_raises(
        "language_token_layer beyond the encoder depth rejected", ValueError,
        lambda: HSGPolicy(lang_config(language_token_layer=7)),
    )
    TASK_LONG = "pick up the small red cup next to the blue tray please"
    polc = HSGPolicy(lang_config(language_token_layer=3))
    mc = polc.model
    seen = capture_encoder_inputs(mc)
    polc.train()
    polc.forward(lang_batch([TASK_A, TASK_LONG]))
    n_words = len(TASK_LONG.split()) + 2  # longest command + 2 special tokens
    check(f"encoder extras = sentence + {n_words} word slots + 2 state", seen["n_extra"] == 1 + n_words + 2)
    pad = seen["pad"]
    check(
        "pad mask: sentence/state never padded, short command padded at its tail",
        pad.shape == (core.B, 1 + n_words + 2)
        and not pad[:, 0].any() and not pad[:, -2:].any()
        and not pad[1].any() and int(pad[0].sum()) == n_words - (len(TASK_A.split()) + 2),
    )
    check("DiT K/V = baseline layout (words dropped after the encoder)", seen["n_dit_kv"] == core.N_IMG + 3)
    check("gripper-head K/V = baseline (image + sentence + joint)", seen["n_gripper_kv"] == core.N_IMG + 2)
    check("lang_tok_proj → task_encoder", component_of("model.lang_tok_proj.1.weight") == "task_encoder")
    loss, _ = polc.forward(lang_batch([TASK_A, TASK_LONG]))
    loss.backward()
    g = mc.lang_tok_proj[1].weight.grad
    check("gradient reaches lang_tok_proj", g is not None and float(g.abs().sum()) > 0)

    polc.eval()
    with torch.no_grad():
        for prm in mc.dit.parameters():
            if not prm.any():
                prm.normal_(0, 0.1)

    def act_c(tasks):
        torch.manual_seed(321)
        return polc.predict_action_chunk(lang_batch(tasks, with_action=False))

    alone = act_c([TASK_A, TASK_A])
    padded = act_c([TASK_A, TASK_LONG])  # TASK_A now carries padding up to TASK_LONG's length
    check(
        "padding never changes a sample's output (mask works)",
        torch.allclose(alone[0], padded[0], atol=1e-5),
    )
    # The word path alone must carry information: same sentence embedding, different words.
    orig_fwd = StubLanguageEncoder.forward
    StubLanguageEncoder.forward = lambda self, texts, device=None: orig_fwd(self, [TASK_A] * len(texts), device)
    try:
        wa, wb = act_c([TASK_A, TASK_A]), act_c([TASK_B, TASK_B])
    finally:
        StubLanguageEncoder.forward = orig_fwd
    check("word tokens alone change the output", not torch.allclose(wa, wb))
    with tempfile.TemporaryDirectory() as td:
        polc.save_pretrained(Path(td))
        re = HSGPolicy.from_pretrained(Path(td))
        check(
            "language_token_layer + lang_tok_proj round-trip",
            re.config.language_token_layer == 3
            and torch.equal(re.model.lang_tok_proj[1].weight, mc.lang_tok_proj[1].weight),
        )
    check(
        "baseline (layer 0) has no word path",
        HSGPolicy(lang_config()).model.lang_tok_proj is None,
    )
    pins_c = train.init_from_arch_pins(polc.config)
    check("init-from pins language_token_layer", pins_c.get("language_token_layer") == 3)

    # Real LanguageEncoder.encode_tokens on the fake HF model: per-layer hidden states, only
    # real tokens (attention_mask), right-padded, cached per (layer, string).
    class FakeTok2:
        def __call__(self, texts, padding, truncation, max_length, return_tensors):
            seqs = [[zlib.crc32(w.encode()) % 97 + 1 for w in t.split()] for t in texts]
            n = max(len(x) for x in seqs)
            ids = torch.tensor([x + [0] * (n - len(x)) for x in seqs])
            mask = torch.tensor([[1] * len(x) + [0] * (n - len(x)) for x in seqs])
            return transformers.BatchEncoding({"input_ids": ids, "attention_mask": mask})

    class FakeBert2(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = argparse.Namespace(hidden_size=8, num_hidden_layers=2)
            self.emb = nn.Embedding(100, 8)

        def forward(self, input_ids, attention_mask, output_hidden_states=False):
            calls["n"] += len(input_ids)
            h0 = self.emb(input_ids)
            hs = (h0, h0 * 2.0, h0 * 3.0)
            return SimpleNamespace(last_hidden_state=hs[-1], hidden_states=hs)

    transformers.AutoModel.from_pretrained = lambda _id: FakeBert2()
    transformers.AutoTokenizer.from_pretrained = lambda _id: FakeTok2()
    try:
        enc2 = LanguageEncoder("fake/encoder2")
    finally:
        transformers.AutoModel.from_pretrained, transformers.AutoTokenizer.from_pretrained = orig_m, orig_t
    calls["n"] = 0
    toks, tpad = enc2.encode_tokens(["a b c", "d"], layer=1)
    check("token tensor (2, 3, 8), pad mask right-padded", tuple(toks.shape) == (2, 3, 8) and tpad.tolist() == [[False] * 3, [False, True, True]])
    ref = enc2.model.emb(torch.tensor([zlib.crc32(b"d") % 97 + 1])) * 2.0
    check("layer-1 hidden state of the real token", torch.allclose(toks[1, 0], ref[0]))
    check("padded slots are zero", float(toks[1, 1:].abs().sum()) == 0.0)
    enc2.encode_tokens(["d"], layer=1)
    check("token cache hit per (layer, string)", calls["n"] == 2)
    enc2.encode_tokens(["d"], layer=2)
    check("other layer recomputes", calls["n"] == 3)
    expect_raises("layer out of range → ValueError", ValueError, lambda: enc2.encode_tokens(["d"], layer=3))

    print("all language-conditioning checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
