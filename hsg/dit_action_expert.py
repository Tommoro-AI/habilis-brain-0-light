"""DiT (Diffusion Transformer) action expert with Rectified Flow training.

The action policy for HSG-v2. Design notes:

  * Cross-attention K/V source: the task encoder (VisualTransformer over DINOv3
    tokens + state tokens) — per-layer K/V, encoder layer i → DiT block i. Legacy
    "shared"/"per_block_linear" modes remain. See docs/architecture.md.
  * AdaLN-Zero condition: v2 default is TIMESTEP-ONLY (use_state_condition=False;
    state reaches the DiT through the shared K/V). c = MLP(t) [+ MLP(state) as an
    ablation], with α (residual gate) zero-initialised so the block is identity at
    step 0 (ControlNet / Fixup trick). ``use_z`` support is retained in the module
    but unused here (no VAE latent).
  * Noise schedule: rectified flow (linear path, velocity prediction). N-step
    Euler integration at sampling time.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn
import torch.nn.functional as F


def _sinusoidal_pos_embed_1d(positions: Tensor, dim: int, base: float = 10000.0) -> Tensor:
    """Standard sinusoidal positional encoding for a 1-D position tensor."""
    device = positions.device
    half = dim // 2
    freqs = torch.exp(-math.log(base) * torch.arange(half, device=device).float() / max(half, 1))
    args = positions.unsqueeze(-1).float() * freqs
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


# ---------------------------------------------------------------------------
# RoPE (Rotary Position Embedding) — applied to action self-attention.
# ---------------------------------------------------------------------------


def _build_rope_cache(seq_len: int, dim_head: int, base: float = 10000.0,
                     device=None, dtype=torch.float32) -> tuple[Tensor, Tensor]:
    """Pre-compute (cos, sin) rotation tables for RoPE.

    Each head_dim is split in two; pairs (x_{2k}, x_{2k+1}) get rotated by an
    angle ω_k · pos where ω_k = base^(-2k/dim_head). Returns two (seq_len,
    dim_head/2) tensors of cosines and sines, ready to broadcast against the
    per-token Q/K projections.
    """
    assert dim_head % 2 == 0, f"RoPE requires even head_dim, got {dim_head}"
    half = dim_head // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=device, dtype=dtype) / half))
    positions = torch.arange(seq_len, device=device, dtype=dtype)
    freqs = torch.einsum("s,d->sd", positions, inv_freq)  # (S, half)
    return freqs.cos(), freqs.sin()


def _apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate the last dim of ``x`` by per-position angles encoded in (cos, sin).

    ``x``     shape (B, H, S, D_head).
    cos/sin   shape (S, D_head/2). Each pair (x_{2k}, x_{2k+1}) gets rotated;
              equivalent to multiplying the head as a complex vector by e^{i·θ}.
    """
    # Split into even / odd halves of the head dim.
    x1, x2 = x[..., 0::2], x[..., 1::2]  # (B, H, S, D_head/2) each
    # Broadcast cos/sin to (1, 1, S, D_head/2).
    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)
    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    # Interleave back to (..., D_head). Equivalent to torch.stack + reshape.
    return torch.stack([y1, y2], dim=-1).flatten(-2)


class QKNorm(nn.Module):
    """Per-head RMSNorm for attention Q/K (ViT-22B recipe; SD3/Qwen2/Gemma2 use the same).

    Attention logits are the product of two unconstrained learned projections, so their
    scale can grow without bound over a long run: softmax saturates (entropy collapse)
    and its gradient becomes spike-prone — the "trains fine for 50k steps, then drifts
    and blows up" signature, and low precision (bf16) reaches that cliff earlier.
    Normalizing Q and K per head bounds the logits at ≈|gain_q||gain_k| by construction,
    removing the runaway path while a learnable gain keeps a controlled sharpness knob.
    Computed in fp32 regardless of autocast (rsqrt of small means is exactly where bf16
    rounding hurts), cast back to the input dtype.
    """

    def __init__(self, head_dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = float(eps)
        self.gain = nn.Parameter(torch.ones(int(head_dim)))

    def forward(self, x: Tensor) -> Tensor:  # (..., head_dim)
        dt = x.dtype
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * self.gain.float()).to(dt)


class QKNormMHA(nn.Module):
    """Batch-first multi-head attention with per-head QK-norm.

    Drop-in for the ``nn.MultiheadAttention(batch_first=True)`` call sites in this file
    (returns an ``(out, None)`` tuple so ``need_weights=False`` callers stay unchanged).
    Built only when ``qk_norm=True`` — the default path keeps nn.MultiheadAttention so
    existing checkpoints load bit-identically.
    """

    def __init__(self, dim: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.dropout_p = float(dropout)
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.q_norm = QKNorm(self.head_dim)
        self.k_norm = QKNorm(self.head_dim)

    def forward(self, query: Tensor, key: Tensor, value: Tensor,
                need_weights: bool = False,
                key_padding_mask: Tensor | None = None) -> tuple[Tensor, None]:
        # key_padding_mask: (B, Sk) bool, True = ignore that key (nn.MultiheadAttention API).
        B, Sq, _ = query.shape
        Sk = key.shape[1]
        q = self.q_proj(query).reshape(B, Sq, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).reshape(B, Sk, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).reshape(B, Sk, self.num_heads, self.head_dim).transpose(1, 2)
        q = self.q_norm(q)
        k = self.k_norm(k)
        attn_mask = None
        if key_padding_mask is not None:
            attn_mask = (~key_padding_mask)[:, None, None, :]  # SDPA bool: True = attend
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask,
            dropout_p=self.dropout_p if self.training else 0.0, is_causal=False
        )
        out = out.transpose(1, 2).reshape(B, Sq, self.dim)
        return self.out_proj(out), None


class RoPESelfAttention(nn.Module):
    """Multi-head self-attention with RoPE applied to Q and K.

    Replaces ``nn.MultiheadAttention`` for the DiT action self-attention so that
    chunk position is injected geometrically (rotation in head-dim subspaces)
    instead of additively through a learned position embedding. Same external
    API: ``forward(x)`` returns ``(B, S, dim)``.

    ``qk_norm=True`` applies the per-head QK RMSNorm BEFORE the rotation (norm then
    rotate — RoPE is an isometry, so the logit bound survives it).
    """

    def __init__(self, dim: int, num_heads: int, dropout: float = 0.0, qk_norm: bool = False):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.dropout_p = float(dropout)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out_proj = nn.Linear(dim, dim)
        self.q_norm = QKNorm(self.head_dim) if qk_norm else None
        self.k_norm = QKNorm(self.head_dim) if qk_norm else None
        self._rope_cache: dict[tuple[int, torch.device, torch.dtype], tuple[Tensor, Tensor]] = {}

    def _get_rope(self, seq_len: int, device, dtype) -> tuple[Tensor, Tensor]:
        key = (seq_len, device, dtype)
        if key not in self._rope_cache:
            self._rope_cache[key] = _build_rope_cache(
                seq_len, self.head_dim, device=device, dtype=dtype
            )
        return self._rope_cache[key]

    def forward(self, x: Tensor) -> Tensor:
        B, S, _ = x.shape
        qkv = self.qkv(x).reshape(B, S, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # each (B, H, S, D_head)
        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        cos, sin = self._get_rope(S, q.device, q.dtype)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        out = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout_p if self.training else 0.0, is_causal=False
        )
        out = out.transpose(1, 2).reshape(B, S, self.dim)
        return self.out_proj(out)


class TimestepEmbedder(nn.Module):
    """Sinusoidal-then-MLP embedder for RF diffusion timestep ``t ∈ [0, 1]``."""

    def __init__(self, dim_cond: int, sinusoidal_dim: int = 256):
        super().__init__()
        self.sinusoidal_dim = int(sinusoidal_dim)
        self.mlp = nn.Sequential(
            nn.Linear(sinusoidal_dim, dim_cond),
            nn.SiLU(),
            nn.Linear(dim_cond, dim_cond),
        )

    def forward(self, t: Tensor) -> Tensor:
        # t: (B,) in [0, 1] — or (B, S) for a PER-TOKEN timestep (TRTC prefix conditioning;
        # the sinusoidal encode and MLP are elementwise over leading dims, so the same
        # weights serve both). Scale to a comfortable sinusoidal range before encoding.
        emb = _sinusoidal_pos_embed_1d(t * 1000.0, self.sinusoidal_dim)
        return self.mlp(emb.to(dtype=self.mlp[0].weight.dtype))


def _modulate(x: Tensor, scale: Tensor, shift: Tensor) -> Tensor:
    """AdaLN affine modulation. x: (B, S, D); scale/shift: (B, D) (one condition for the
    whole chunk — the classic DiT path) or (B, S, D) (per-token condition, TRTC)."""
    if scale.dim() == 2:
        scale, shift = scale.unsqueeze(1), shift.unsqueeze(1)
    return x * (1.0 + scale) + shift


def _gate(alpha: Tensor) -> Tensor:
    """AdaLN-Zero residual gate: (B, D) → (B, 1, D) broadcast, (B, S, D) used as-is."""
    return alpha.unsqueeze(1) if alpha.dim() == 2 else alpha


class DiTBlock(nn.Module):
    """Self-attn → cross-attn → MLP, each gated by an AdaLN-Zero modulation.

    Layout matches the DiT paper closely, with one extra sub-layer for the
    image-conditional cross-attention. The block emits 9 modulation tensors
    (γ, β, α) × 3 sub-layers from a single linear projection of ``c``; the α
    rows are zero-init so the block is exactly identity until learning starts
    moving them.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        dim_cond: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        qk_norm: bool = False,
    ):
        super().__init__()
        self.norm_sa = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        # RoPE-aware self-attention over the action chunk — position information is
        # injected by rotating Q/K in the head-dim subspaces, so we no longer need
        # a learned action_pos_embed on the input.
        self.self_attn = RoPESelfAttention(dim, num_heads, dropout=dropout, qk_norm=qk_norm)
        self.norm_ca = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        # Cross-attn: MultiheadAttention by default (checkpoint-compatible); the QK-norm
        # variant swaps in QKNormMHA (same call signature). Observation tokens already
        # carry 2-D sinusoidal pos info added before being passed in as K/V.
        self.cross_attn = (QKNormMHA(dim, num_heads, dropout=dropout) if qk_norm
                           else nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True))
        self.norm_mlp = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_hidden, dim),
        )
        # 9 modulation params per call: (γ_sa, β_sa, α_sa, γ_ca, β_ca, α_ca, γ_mlp, β_mlp, α_mlp).
        # Zero init on the whole projection means at step 0:
        #   γ=β=0 → AdaLN passes x untouched;
        #   α=0   → residual gates are closed → block(x) = x exactly.
        self.modulation = nn.Linear(dim_cond, 9 * dim)
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)

    def forward(self, x: Tensor, kv: Tensor, c: Tensor) -> Tensor:
        # c: (B, dim_cond) — one condition per sample (classic DiT), or (B, S, dim_cond) —
        # per-token condition (TRTC: the flow timestep differs between prefix/postfix tokens).
        γ_sa, β_sa, α_sa, γ_ca, β_ca, α_ca, γ_mlp, β_mlp, α_mlp = self.modulation(c).chunk(9, dim=-1)
        # Self-attention over action tokens (RoPE handles position internally).
        x_n = _modulate(self.norm_sa(x), γ_sa, β_sa)
        sa = self.self_attn(x_n)
        x = x + _gate(α_sa) * sa
        # Cross-attention: Q = action tokens, K/V = observation tokens.
        x_n = _modulate(self.norm_ca(x), γ_ca, β_ca)
        ca, _ = self.cross_attn(x_n, kv, kv, need_weights=False)
        x = x + _gate(α_ca) * ca
        # Position-wise MLP.
        x_n = _modulate(self.norm_mlp(x), γ_mlp, β_mlp)
        x = x + _gate(α_mlp) * self.mlp(x_n)
        return x


class FinalLayer(nn.Module):
    """AdaLN-Zero modulated final norm + linear projection to the action dim."""

    def __init__(self, dim: int, action_dim: int, dim_cond: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.modulation = nn.Linear(dim_cond, 2 * dim)
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)
        self.proj = nn.Linear(dim, action_dim)
        # Zero-init the output head, matching the DiT paper. Combined with α=0 in every
        # block this means the predicted velocity is identically zero at step 0, so the
        # RF loss starts at ‖v_target‖² which is finite and well-conditioned.
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: Tensor, c: Tensor) -> Tensor:
        γ, β = self.modulation(c).chunk(2, dim=-1)
        x = _modulate(self.norm(x), γ, β)
        return self.proj(x)


class VisualTransformerLayer(nn.Module):
    """Pre-norm Transformer encoder layer (LayerNorm + MHSA + MLP).

    Timestep-independent — no AdaLN. LayerNorm is per-sample with no running buffers,
    so this is naturally EMA-clean.
    """

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 2.0, dropout: float = 0.0,
                 qk_norm: bool = False):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = (QKNormMHA(dim, num_heads, dropout=dropout) if qk_norm
                     else nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True))
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(approximate="tanh"),
            nn.Linear(hidden, dim),
        )

    def forward(self, x: Tensor, key_padding_mask: Tensor | None = None) -> Tensor:
        h = self.norm1(x)
        a, _ = self.attn(h, h, h, need_weights=False, key_padding_mask=key_padding_mask)
        x = x + a
        x = x + self.mlp(self.norm2(x))
        return x


class VisualTransformer(nn.Module):
    """v2 TASK ENCODER — an L-layer Transformer over the observation tokens, returning EACH
    layer's output so the DiT can use per-layer cross-attention K/V (encoder layer i → DiT
    block i). Timestep-independent, so ``encode_obs`` runs it once per observation and the
    Euler sampler reuses the cache.

    ``extra_tokens`` (optional) are appended AFTER the projected image tokens — v2 uses this
    for the state tokens (already at width ``dim``; they bypass ``in_proj``). Keeping them at
    the END preserves the image-token offsets the heatmap aux heads slice by.
    """

    def __init__(
        self,
        dim_in: int,
        dim: int,
        num_layers: int,
        num_heads: int,
        mlp_ratio: float = 2.0,
        dropout: float = 0.0,
        qk_norm: bool = False,
    ):
        super().__init__()
        self.in_proj = nn.Linear(dim_in, dim) if dim_in != dim else nn.Identity()
        self.layers = nn.ModuleList(
            [VisualTransformerLayer(dim, num_heads, mlp_ratio, dropout, qk_norm=qk_norm)
             for _ in range(num_layers)]
        )

    def forward(self, image_tokens: Tensor, extra_tokens: Tensor | None = None,
                extra_pad: Tensor | None = None) -> list[Tensor]:
        """``extra_pad`` (B, N_extra) bool, True = padding: those extra tokens are masked out
        as attention KEYS in every layer (their own outputs are computed but meaningless)."""
        x = self.in_proj(image_tokens)
        pad = None
        if extra_tokens is not None:
            x = torch.cat([x, extra_tokens.to(dtype=x.dtype)], dim=1)
            if extra_pad is not None:
                img_pad = torch.zeros(
                    extra_pad.shape[0], image_tokens.shape[1], dtype=torch.bool, device=extra_pad.device
                )
                pad = torch.cat([img_pad, extra_pad.bool()], dim=1)
        outs: list[Tensor] = []
        for layer in self.layers:
            x = layer(x, key_padding_mask=pad)
            outs.append(x)
        return outs


def build_rtc_weights(
    chunk_size: int,
    delay: int,
    soft_steps: int,
    guidance_weight: float = 1.0,
    decay: str = "cosine",
    device=None,
    dtype=torch.float32,
) -> Tensor:
    """Per-chunk-index Real-Time Chunking guidance weights ``w[i] ∈ [0, 1]``.

    Layout (i = chunk index, aligned so i=0 is the current observation timestep):
      * ``i < delay``                      → 1.0  (hard freeze: inpaint the committed prefix
                                                   that executes during the inference delay)
      * ``delay ≤ i < delay + soft_steps`` → ``guidance_weight · ramp(1→0)``  (soft
                                                   transition that bridges frozen → free)
      * ``i ≥ delay + soft_steps``         → 0.0  (free generation, fully reactive)

    Higher ``guidance_weight`` / longer ``soft_steps`` = smoother but stickier to the old
    plan; smaller = snappier. ``decay`` is "cosine" (default) or "linear".
    """
    w = torch.zeros(int(chunk_size), device=device, dtype=dtype)
    d = max(0, int(delay))
    m = max(0, int(soft_steps))
    if d > 0:
        w[: min(d, int(chunk_size))] = 1.0
    for j in range(m):
        idx = d + j
        if idx >= int(chunk_size):
            break
        frac = (j + 1) / (m + 1)  # in (0, 1)
        ramp = (1.0 - frac) if decay == "linear" else 0.5 * (1.0 + math.cos(math.pi * frac))
        w[idx] = float(guidance_weight) * ramp
    return w


class DiTActionExpert(nn.Module):
    """End-to-end DiT action expert with rectified-flow training and sampling.

    Inputs (training):
        image_tokens (B, N_obs, D_obs) — observation K/V bag (concat of per-camera
                                         adapter patches with positional info added).
        state        (B, D_state)
        z            (B, D_z) | None
        gt_actions   (B, S, D_action)
        action_pad   (B, S) bool, True = padded (= ignore in loss). Optional.

    Returns:
        (v_pred, v_target, action_pad, prefix_mask) tuple — prefix_mask (B, S) marks the
        TRTC clean-conditioning rows (None unless trtc_max_delay > 0). The caller
        (HSGPolicy.forward) computes the MSE over the non-masked entries; we keep that
        separation so that this module owns the RF mechanics but not the loss-weighting
        policy.

    Inputs (sampling):
        Same as training minus gt_actions / action_pad.

    Returns:
        actions (B, S, D_action) — sampled action chunk after N-step Euler integration.
    """

    def __init__(
        self,
        action_dim: int,
        chunk_size: int,
        dim_obs: int,
        dim_state: int,
        dim_z: int,
        dim_dit: int = 256,
        num_layers: int = 6,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
        dim_cond: int | None = None,
        num_sample_steps: int = 8,
        use_z: bool = True,
        # Rectified-flow timestep sampling distribution. (1, 1) recovers uniform.
        # See MolmoAct2 for the rationale; defaults below
        # mildly emphasise t ≈ 0 to improve the first Euler step at sampling time.
        beta_alpha: float = 1.0,
        beta_beta: float = 1.5,
        # K/V source. "shared" (single obs_in_proj), "per_block_linear" (L
        # independent Linears → per-block K/V), or "transformer" (L-layer visual
        # transformer → per-layer K/V). ``vt_num_heads`` defaults to num_heads.
        obs_kv_mode: str = "shared",
        vt_num_heads: int | None = None,
        vt_mlp_ratio: float = 2.0,
        vt_dropout: float = 0.0,
        # v2: when False the AdaLN condition is timestep-only (state reaches the DiT through
        # the task encoder's shared K/V instead). No state_embedder is built.
        use_state_condition: bool = True,
        # QK-norm (per-head RMSNorm on attention Q/K) across the task encoder and every
        # DiT self/cross attention — bounds attention logits to prevent the long-run
        # entropy-collapse divergence (see QKNorm). New runs only: not checkpoint-
        # compatible with qk_norm=False weights.
        qk_norm: bool = False,
    ):
        super().__init__()
        # DiT recipe (Peebles & Xie 2022): the condition vector lives at the same
        # width as the token stream. Larger ``dim_cond`` doesn't help small models
        # and just inflates the AdaLN modulation matrices.
        if dim_cond is None:
            dim_cond = dim_dit
        self.action_dim = int(action_dim)
        self.chunk_size = int(chunk_size)
        self.dim_dit = int(dim_dit)
        self.num_sample_steps = int(num_sample_steps)
        self.use_z = bool(use_z)

        # Action input embedding. Position info is injected by RoPE inside the
        # self-attention modules (not as an additive embedding on the input).
        self.action_in_proj = nn.Linear(action_dim, dim_dit)

        # Observation encoding (image tokens → per-block K/V), unified by ``encode_obs``:
        #   "shared"           — one Linear, one K/V bag for all blocks.
        #   "per_block_linear" — L independent Linears → per-block K/V, no self-attn.
        #   "transformer"      — L-layer visual transformer → per-layer K/V.
        self.obs_kv_mode = str(obs_kv_mode)
        self.obs_in_proj = None
        self.obs_in_projs = None
        self.visual = None
        if self.obs_kv_mode == "transformer":
            self.visual = VisualTransformer(
                dim_in=dim_obs,
                dim=dim_dit,
                num_layers=num_layers,
                num_heads=int(vt_num_heads) if vt_num_heads is not None else int(num_heads),
                mlp_ratio=float(vt_mlp_ratio),
                dropout=float(vt_dropout),
                qk_norm=bool(qk_norm),
            )
        elif self.obs_kv_mode == "per_block_linear":
            self.obs_in_projs = nn.ModuleList(
                [nn.Linear(dim_obs, dim_dit) for _ in range(num_layers)]
            )
        elif self.obs_kv_mode == "shared":
            self.obs_in_proj = nn.Linear(dim_obs, dim_dit) if dim_obs != dim_dit else nn.Identity()
        else:
            raise ValueError(f"Unknown obs_kv_mode: {self.obs_kv_mode!r}")

        # Condition embedders. The signals (t / state / z) are summed in condition
        # space; sum is enough because each MLP can route its own information into
        # orthogonal subspaces if it needs to. v2 (use_state_condition=False): the
        # condition is timestep-only and no state_embedder exists.
        self.use_state_condition = bool(use_state_condition)
        self.t_embedder = TimestepEmbedder(dim_cond)
        self.state_embedder = None
        if self.use_state_condition:
            self.state_embedder = nn.Sequential(
                nn.Linear(dim_state, dim_cond),
                nn.SiLU(),
                nn.Linear(dim_cond, dim_cond),
            )
        if use_z:
            self.z_embedder = nn.Sequential(
                nn.Linear(dim_z, dim_cond),
                nn.SiLU(),
                nn.Linear(dim_cond, dim_cond),
            )

        self.blocks = nn.ModuleList(
            [DiTBlock(dim_dit, num_heads, dim_cond, mlp_ratio, qk_norm=bool(qk_norm))
             for _ in range(num_layers)]
        )
        self.final = FinalLayer(dim_dit, action_dim, dim_cond)

        # Timestep sampler. Stored as plain floats; the Beta distribution is built
        # fresh on the right device/dtype inside training_loss_inputs.
        self.beta_alpha = float(beta_alpha)
        self.beta_beta = float(beta_beta)

    def _condition(self, t: Tensor, state: Tensor, z: Tensor | None) -> Tensor:
        # t: (B,) → c (B, dim_cond); t: (B, S) (per-token, TRTC) → c (B, S, dim_cond) with
        # the per-sample state/z embeddings broadcast over the token axis.
        c = self.t_embedder(t)
        per_token = c.dim() == 3
        if self.use_state_condition:
            s_emb = self.state_embedder(state)
            c = c + (s_emb.unsqueeze(1) if per_token else s_emb)
        if self.use_z and z is not None:
            z_emb = self.z_embedder(z)
            c = c + (z_emb.unsqueeze(1) if per_token else z_emb)
        return c

    def encode_obs(self, image_tokens: Tensor, state_tokens: Tensor | None = None,
                   state_pad: Tensor | None = None):
        """Encode observation tokens into cross-attention K/V (timestep-independent).

        ``state_tokens`` (v2, transformer mode only) are appended after the image tokens
        inside the task encoder, so every per-layer K/V bag carries state.

        Returns ``(obs_kv, final_tokens)``: a single tensor for "shared", or a per-layer
        list for "per_block_linear"/"transformer" (block i attends to ``obs_kv[i]``).
        Called once per observation; the Euler sampler reuses ``obs_kv``.
        """
        if self.obs_kv_mode == "transformer":
            layer_outs = self.visual(image_tokens, extra_tokens=state_tokens, extra_pad=state_pad)
            return layer_outs, layer_outs[-1]
        if state_tokens is not None:
            raise ValueError(
                f"state_tokens are only supported with obs_kv_mode='transformer', "
                f"got {self.obs_kv_mode!r}."
            )
        if self.obs_kv_mode == "per_block_linear":
            layer_outs = [proj(image_tokens) for proj in self.obs_in_projs]
            return layer_outs, layer_outs[-1]
        kv = self.obs_in_proj(image_tokens)
        return kv, kv

    def _forward_blocks(self, x_t: Tensor, obs_kv, c: Tensor) -> Tensor:
        x = self.action_in_proj(x_t)
        if isinstance(obs_kv, (list, tuple)):
            for i, blk in enumerate(self.blocks):
                x = blk(x, obs_kv[i], c)
        else:
            for blk in self.blocks:
                x = blk(x, obs_kv, c)
        return self.final(x, c)

    # ---- Training ---------------------------------------------------------------
    def training_loss_inputs(
        self,
        obs_kv,
        state: Tensor,
        z: Tensor | None,
        gt_actions: Tensor,
        action_pad: Tensor | None = None,
        trtc_max_delay: int = 0,
        trtc_delay_decay: float = 0.0,
    ) -> tuple[Tensor, Tensor, Tensor | None, Tensor | None]:
        """Sample a noised state on the RF path; return ``(v_pred, v_target, pad, prefix)``.

        ``obs_kv`` is the precomputed K/V from ``encode_obs`` (tensor, or per-layer list).

        TRTC (``trtc_max_delay > 0``) — training-time action conditioning (arXiv:2512.05964):
        a per-sample inference delay d is simulated by feeding the first d GT actions
        CLEAN with per-token flow timestep t=1 (our RF convention: x_t = (1-t)·noise +
        t·action, so t=1 is the clean endpoint), while the postfix keeps the usual
        sampled t. ``prefix`` (B, S) marks those conditioning rows — the caller must
        exclude them from the RF loss (they are inputs, not targets; this holds even
        under loss_on_pad). d=0 rows train exactly like the plain path, preserving the
        no-prefix (first-chunk / non-RTC) capability.

        ``trtc_delay_decay`` picks the delay distribution over {0..max_delay}:
        0 = uniform; q in (0, 1) = P(d) ∝ q^d (the paper's sim recipe — "higher delays
        need less training supervision"). The decay matters: under Unif{0..8} row k<8
        loses (8-k)/9 of its denoising supervision (row 0 trains on 11% of samples) and
        the heavy long-prefix mass biases the model toward prefix extrapolation over
        reactive vision; q=0.5, max=4 keeps the EXECUTED rows (k >= serving delay) at
        >= 90% supervision while still covering latency jitter.
        """
        B = gt_actions.shape[0]
        device, dtype = gt_actions.device, gt_actions.dtype
        if self.beta_alpha == 1.0 and self.beta_beta == 1.0:
            # Uniform fast-path.
            t = torch.rand(B, device=device, dtype=dtype)
        else:
            beta_dist = torch.distributions.Beta(
                torch.tensor(self.beta_alpha, dtype=torch.float32, device=device),
                torch.tensor(self.beta_beta, dtype=torch.float32, device=device),
            )
            t = beta_dist.sample((B,)).to(dtype=dtype)
            # Clip away the exact endpoints so x_t isn't pure noise / pure action.
            t = t.clamp(1e-3, 1.0 - 1e-3)
        z0 = torch.randn_like(gt_actions)
        v_target = gt_actions - z0
        prefix_mask = None
        if trtc_max_delay > 0:
            S = gt_actions.shape[1]
            if 0.0 < float(trtc_delay_decay) < 1.0:
                w = torch.pow(
                    torch.tensor(float(trtc_delay_decay), device=device),
                    torch.arange(int(trtc_max_delay) + 1, device=device, dtype=torch.float32),
                )
                delay = torch.multinomial(w, B, replacement=True)
            else:
                delay = torch.randint(0, int(trtc_max_delay) + 1, (B,), device=device)
            prefix_mask = torch.arange(S, device=device).unsqueeze(0) < delay.unsqueeze(1)
            # Per-token timestep: 1.0 (clean) on the prefix, the sampled t elsewhere.
            t_tok = torch.where(
                prefix_mask, torch.ones((), device=device, dtype=dtype), t.unsqueeze(1)
            )
            x_t = (1.0 - t_tok).unsqueeze(-1) * z0 + t_tok.unsqueeze(-1) * gt_actions
            c = self._condition(t_tok, state, z)
        else:
            x_t = (1.0 - t).view(B, 1, 1) * z0 + t.view(B, 1, 1) * gt_actions
            c = self._condition(t, state, z)
        v_pred = self._forward_blocks(x_t, obs_kv, c)
        return v_pred, v_target, action_pad, prefix_mask

    # ---- Inference --------------------------------------------------------------
    @torch.no_grad()
    def sample(
        self,
        obs_kv,
        state: Tensor,
        z: Tensor | None,
        num_steps: int | None = None,
        *,
        prev_actions: Tensor | None = None,
        guide_weights: Tensor | None = None,
        prefix_actions: Tensor | None = None,
        prefix_len: int = 0,
    ) -> Tensor:
        """N-step Euler integration of the predicted velocity field from t=0 to t=1.

        ``obs_kv`` (from ``encode_obs``) is encoded once and reused across every step.

        Real-Time Chunking (RTC): when ``prev_actions`` and ``guide_weights`` are given, the
        sample is guided toward the previous chunk via soft-masked flow inpainting.
        ``prev_actions`` (B, chunk, action_dim) is the previous plan aligned to THIS chunk's
        indices, in the SAME (normalized) space the sampler outputs. ``guide_weights``
        (chunk,) or (chunk, action_dim) ∈ [0,1] is per-index (see ``build_rtc_weights``):
        after each Euler step the constrained indices are blended toward the straight-line RF
        path to ``prev_actions``
            x ← (1-w)·x + w·[(1-t)·z0 + t·prev_actions]
        so w=1 indices are inpainted exactly (end at prev_actions), w=0 indices are free, and
        the soft region bridges the two for a smooth chunk hand-off. Both None ⇒ plain sample.

        TRTC (``prefix_actions`` + ``prefix_len``): hard prefix conditioning for a model
        TRAINED with trtc (per-token timestep). ``prefix_actions`` (B, chunk, action_dim) is
        the previous plan aligned to THIS chunk's indices in the sampler's normalized space
        (same alignment as ``prev_actions``); only the first ``prefix_len`` rows are used. At
        every Euler step those rows are overwritten with the clean prefix and their per-token
        timestep is pinned to 1, exactly reproducing the training-time conditioning — no
        guidance weights, no extra compute. Mutually exclusive with the guided mode.
        """
        steps = int(num_steps if num_steps is not None else self.num_sample_steps)
        B = state.shape[0]
        device, dtype = state.device, state.dtype
        x = torch.randn(B, self.chunk_size, self.action_dim, device=device, dtype=dtype)

        guided = prev_actions is not None and guide_weights is not None
        trtc = prefix_actions is not None and int(prefix_len) > 0
        if guided and trtc:
            raise ValueError("sample(): guided RTC and TRTC prefix conditioning are mutually exclusive")
        if trtc:
            d = int(prefix_len)
            prefix = prefix_actions.to(device=device, dtype=dtype)
            if prefix.dim() == 2:
                prefix = prefix.unsqueeze(0).expand(B, -1, -1)
            prefix_mask = (
                torch.arange(self.chunk_size, device=device).unsqueeze(0) < d
            )  # (1, chunk), broadcast over batch
        if guided:
            z0 = x  # the initial noise defines the straight target path for constrained dims
            gw = guide_weights.to(device=device, dtype=dtype)
            # (chunk,) → per-index weight for all dims; (chunk, action_dim) → per-index,
            # per-dim (e.g. RTC guides arm joints only, gripper/base free).
            w = gw.view(1, -1, 1) if gw.dim() == 1 else gw.unsqueeze(0)  # (1, chunk, 1|action_dim)
            prev = prev_actions.to(device=device, dtype=dtype)
            if prev.dim() == 2:
                prev = prev.unsqueeze(0).expand(B, -1, -1)

        ts = torch.linspace(0.0, 1.0, steps + 1, device=device, dtype=dtype)
        for i in range(steps):
            t_cur = ts[i].expand(B)
            dt = (ts[i + 1] - ts[i]).item()
            if trtc:
                # Clamp the prefix rows to the clean actions and pin their timestep to 1
                # before every velocity evaluation (paper Alg. 1).
                x = torch.where(prefix_mask.unsqueeze(-1), prefix, x)
                t_tok = torch.where(
                    prefix_mask, torch.ones((), device=device, dtype=dtype), t_cur.unsqueeze(1)
                )
                c = self._condition(t_tok, state, z)
            else:
                c = self._condition(t_cur, state, z)
            v = self._forward_blocks(x, obs_kv, c)
            x = x + dt * v
            if guided:
                t_next = ts[i + 1]
                x_target = (1.0 - t_next) * z0 + t_next * prev
                x = (1.0 - w) * x + w * x_target
        if trtc:
            # Final clamp: the last Euler update also moved the prefix rows; the executed
            # slice is [d, d+s) so this is cosmetic, but it keeps the returned chunk exact.
            x = torch.where(prefix_mask.unsqueeze(-1), prefix, x)
        return x
