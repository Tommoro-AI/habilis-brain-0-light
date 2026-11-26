"""Named HSG components and per-component freezing.

HSG is described to users as six components. Their parameters are not one-module-each
(the task encoder lives inside ``DiTActionExpert`` as ``dit.visual``), so membership is
defined here by parameter-name prefix, and ``component_of`` is the single source of
truth for "which component does this weight belong to".

    vision_encoder  DINOv3 backbone (pretrained, external)          frozen by default
    state_encoder   StateTokenizer (+ legacy DiT state_embedder)
    task_encoder    visual transformer + camera-id embed (+ legacy obs projections)
    action_expert   DiT denoiser: action in-proj, timestep embed, blocks, final layer
    heatmap_head    heatmap aux head(s)
    gripper_head    discrete gripper head
    language_encoder frozen sentence encoder (v3, pretrained, external)  ALWAYS frozen

Freezing a component only stops its weights from being updated (``requires_grad=False``
→ no gradient, not in the optimizer, not tracked by EMA). Its forward behaviour is
unchanged: losses that read a frozen head are still computed and still train whatever
upstream component is trainable. The one exception is the vision encoder, which keeps
the historical DINOv3 behaviour: frozen ⇒ eval mode + ``no_grad`` forward.

The language encoder (v3) is frozen regardless of the requested set: its embeddings are
cached per command string, which is only valid while its weights never change. Its
projection into the task encoder (``lang_proj``) belongs to ``task_encoder``.
"""

from __future__ import annotations

from collections.abc import Iterable

from torch import nn

VISION_ENCODER = "vision_encoder"
STATE_ENCODER = "state_encoder"
TASK_ENCODER = "task_encoder"
ACTION_EXPERT = "action_expert"
HEATMAP_HEAD = "heatmap_head"
GRIPPER_HEAD = "gripper_head"
LANGUAGE_ENCODER = "language_encoder"

COMPONENTS: tuple[str, ...] = (
    VISION_ENCODER,
    STATE_ENCODER,
    TASK_ENCODER,
    ACTION_EXPERT,
    HEATMAP_HEAD,
    GRIPPER_HEAD,
    LANGUAGE_ENCODER,
)
#: Components that are frozen whatever the requested set says (see module docstring).
ALWAYS_FROZEN: tuple[str, ...] = (LANGUAGE_ENCODER,)
DEFAULT_FROZEN: tuple[str, ...] = (VISION_ENCODER,)

# Ordered (prefix → component) rules over HSGModel parameter names; first match wins, so
# the task-encoder / state-encoder pieces nested under ``dit.`` must precede ``dit.``.
_PREFIX_RULES: tuple[tuple[str, str], ...] = (
    ("backbone.", VISION_ENCODER),
    ("state_tokenizer.", STATE_ENCODER),
    ("dit.state_embedder.", STATE_ENCODER),       # legacy: state via AdaLN condition
    ("dit.visual.", TASK_ENCODER),
    ("dit.obs_in_proj.", TASK_ENCODER),           # legacy obs_kv_mode="shared"
    ("dit.obs_in_projs.", TASK_ENCODER),          # legacy obs_kv_mode="per_block_linear"
    ("vision_proj.", TASK_ENCODER),               # legacy per-camera 1x1 projection
    ("dit_cam_id_embed.", TASK_ENCODER),
    ("lang_proj.", TASK_ENCODER),                 # v3: language embedding → encoder token
    ("lang_tok_proj.", TASK_ENCODER),             # word tokens: per-token projection
    ("lang_encoder.", LANGUAGE_ENCODER),
    ("dit.", ACTION_EXPERT),
    ("heatmap_aux_heads.", HEATMAP_HEAD),
    ("gripper_head.", GRIPPER_HEAD),
)


def parse_components(value: str | Iterable[str] | None) -> list[str]:
    """Normalise a user-supplied component list.

    Accepts a list, or a string separated by commas and/or whitespace; ``"none"`` or an
    empty value means "nothing". Unknown names raise ``ValueError``; the result is
    de-duplicated and in canonical ``COMPONENTS`` order.
    """
    if value is None:
        return []
    if isinstance(value, str):
        items = value.replace(",", " ").split()
    else:
        items = [str(v).strip() for v in value]
    items = [v for v in items if v]
    if items in (["none"], ["None"]):
        return []
    unknown = sorted({v for v in items if v not in COMPONENTS})
    if unknown:
        raise ValueError(
            f"Unknown HSG component(s): {', '.join(unknown)}. "
            f"Valid components: {', '.join(COMPONENTS)} (or 'none')."
        )
    return [c for c in COMPONENTS if c in set(items)]


def component_of(param_name: str) -> str:
    """Component that owns a parameter. Accepts HSGModel names (``dit.blocks.0...``) or
    HSGPolicy names (``model.dit.blocks.0...``)."""
    name = param_name[len("model."):] if param_name.startswith("model.") else param_name
    for prefix, comp in _PREFIX_RULES:
        if name.startswith(prefix):
            return comp
    raise KeyError(
        f"Parameter {param_name!r} does not belong to any HSG component — add a rule to "
        "hsg/components.py::_PREFIX_RULES when introducing a new module."
    )


def _core(model: nn.Module) -> nn.Module:
    """HSGPolicy → its HSGModel; HSGModel passes through."""
    return model if hasattr(model, "dit") else model.model


def component_parameters(model: nn.Module) -> dict[str, list[tuple[str, nn.Parameter]]]:
    """All parameters grouped by component (every component key present, possibly empty)."""
    groups: dict[str, list[tuple[str, nn.Parameter]]] = {c: [] for c in COMPONENTS}
    for name, p in _core(model).named_parameters():
        groups[component_of(name)].append((name, p))
    return groups


def present_components(model: nn.Module) -> list[str]:
    """Components that actually have parameters in this model (e.g. no ``heatmap_head``
    when heatmap aux is off, no ``gripper_head`` without gripper dims)."""
    return [c for c, ps in component_parameters(model).items() if ps]


def apply_frozen_components(model: nn.Module, frozen: Iterable[str]) -> list[str]:
    """Set ``requires_grad`` per component. Returns the requested components that are not
    present in this model (they are ignored — caller decides whether to warn). Never
    raises on an all-frozen model (inference loads must not fail); training calls
    ``assert_trainable`` separately.
    """
    requested = set(parse_components(list(frozen)))
    frozen_set = requested | set(ALWAYS_FROZEN)
    core = _core(model)
    groups = component_parameters(core)
    present = [c for c, ps in groups.items() if ps]
    for comp, params in groups.items():
        for _, p in params:
            p.requires_grad_(comp not in frozen_set)
    backbone = getattr(core, "backbone", None)
    if backbone is not None and hasattr(backbone, "set_frozen"):
        backbone.set_frozen(VISION_ENCODER in frozen_set)
    return [c for c in COMPONENTS if c in requested and c not in present]


def assert_trainable(model: nn.Module) -> None:
    """Raise ``ValueError`` when no parameter would be trained."""
    if any(p.requires_grad for p in _core(model).parameters()):
        return
    frozen = [c for c in present_components(model)]
    raise ValueError(
        "Every HSG component in this model is frozen — nothing would be trained "
        f"(frozen: {', '.join(frozen)}). Unfreeze at least one component."
    )


def frozen_summary(model: nn.Module) -> str:
    """Multi-line table: component, state, parameter count."""
    lines = ["[train] components (trainable / frozen):"]
    total_train = total_frozen = 0
    for comp, params in component_parameters(model).items():
        n = sum(p.numel() for _, p in params)
        if not params:
            lines.append(f"        {comp:<15} -          (not in this model)")
            continue
        n_train = sum(p.numel() for _, p in params if p.requires_grad)
        if n_train == n:
            state = "TRAIN"
        elif n_train == 0:
            state = "FROZEN"
        else:
            state = "PARTIAL"
        total_train += n_train
        total_frozen += n - n_train
        lines.append(f"        {comp:<15} {state:<10} {n / 1e6:9.3f}M params")
    lines.append(
        f"        total: {total_train / 1e6:.3f}M trainable, {total_frozen / 1e6:.3f}M frozen"
    )
    return "\n".join(lines)
