"""Batched SO(3) utilities for the axis-angle EEF representation.

All functions are pure torch, broadcast over leading batch dims, and run on
whatever device the inputs live on.

Conventions
-----------
* axis-angle (aa): rotation vector r = theta * u, shape (..., 3). theta = |r|,
  u = r / theta. Identity rotation = zero vector.
* Rotation matrices act on column vectors: x_base = R @ x_local.
* Delta rotations ("delta action") are computed on the SO(3) group, NOT by
  element-wise subtraction of axis-angle vectors:

      frame="base" (spatial):  dR = R_next @ R_prev^T,  R_next = dR @ R_prev
      frame="ee"   (body):     dR = R_prev^T @ R_next,  R_next = R_prev @ dR

  and delta_aa = log(dR). Plain subtraction is not a relative rotation: rotation
  vectors do not add (rotations do not commute), and the chart wraps at theta = pi,
  so a small physical motion can produce a large element-wise difference.
"""

from __future__ import annotations

import torch

_EPS = 1e-8


def axis_angle_to_matrix(aa: torch.Tensor) -> torch.Tensor:
    """Rodrigues formula. aa: (..., 3) -> (..., 3, 3).

    Uses the numerically stable small-angle expansions of sin(t)/t and
    (1-cos(t))/t^2 so that gradients and values are exact near t = 0.
    """
    theta = aa.norm(dim=-1, keepdim=True).clamp(min=0)  # (..., 1)
    theta2 = (theta * theta).unsqueeze(-1)  # (..., 1, 1)
    small = theta.unsqueeze(-1) < 1e-4

    K = _hat(aa)  # (..., 3, 3)
    K2 = K @ K

    sin_t = torch.sin(theta).unsqueeze(-1)
    cos_t = torch.cos(theta).unsqueeze(-1)
    t = theta.unsqueeze(-1)
    # sin(t)/t and (1-cos t)/t^2 with Taylor fallback near 0
    A = torch.where(small, 1.0 - theta2 / 6.0, sin_t / t.clamp(min=_EPS))
    B = torch.where(small, 0.5 - theta2 / 24.0, (1.0 - cos_t) / theta2.clamp(min=_EPS))

    eye = torch.eye(3, dtype=aa.dtype, device=aa.device).expand(K.shape)
    return eye + A * K + B * K2


def matrix_to_axis_angle(R: torch.Tensor) -> torch.Tensor:
    """Log map SO(3) -> so(3) via quaternions. R: (..., 3, 3) -> (..., 3).

    The quaternion path (branchless matrix->quat, then atan2-based quat->aa)
    stays accurate for all angles including theta near 0 and near pi, where
    the naive acos((tr-1)/2) formulation loses precision.
    """
    return quaternion_to_axis_angle(matrix_to_quaternion(R))


def matrix_to_quaternion(R: torch.Tensor) -> torch.Tensor:
    """R: (..., 3, 3) -> unit quaternion (w, x, y, z), (..., 4), w >= 0."""
    batch = R.shape[:-2]
    m = R.reshape(-1, 3, 3)
    m00, m01, m02 = m[:, 0, 0], m[:, 0, 1], m[:, 0, 2]
    m10, m11, m12 = m[:, 1, 0], m[:, 1, 1], m[:, 1, 2]
    m20, m21, m22 = m[:, 2, 0], m[:, 2, 1], m[:, 2, 2]

    # Four candidate quaternions, each stable in a different trace regime.
    q_abs = torch.sqrt(
        torch.clamp(
            torch.stack(
                [
                    1.0 + m00 + m11 + m22,
                    1.0 + m00 - m11 - m22,
                    1.0 - m00 + m11 - m22,
                    1.0 - m00 - m11 + m22,
                ],
                dim=-1,
            ),
            min=0.0,
        )
    )
    quat_by_w = torch.stack([q_abs[:, 0] ** 2, m21 - m12, m02 - m20, m10 - m01], dim=-1)
    quat_by_x = torch.stack([m21 - m12, q_abs[:, 1] ** 2, m10 + m01, m02 + m20], dim=-1)
    quat_by_y = torch.stack([m02 - m20, m10 + m01, q_abs[:, 2] ** 2, m12 + m21], dim=-1)
    quat_by_z = torch.stack([m10 - m01, m20 + m02, m21 + m12, q_abs[:, 3] ** 2], dim=-1)
    quat_candidates = torch.stack([quat_by_w, quat_by_x, quat_by_y, quat_by_z], dim=-2)
    quat_candidates = quat_candidates / (2.0 * q_abs[..., None].clamp(min=_EPS))

    best = q_abs.argmax(dim=-1)
    quat = quat_candidates[torch.arange(m.shape[0], device=R.device), best]
    # Canonicalise sign so w >= 0 (q and -q are the same rotation).
    quat = torch.where(quat[:, :1] < 0, -quat, quat)
    return (quat / quat.norm(dim=-1, keepdim=True).clamp(min=_EPS)).reshape(*batch, 4)


def quaternion_to_axis_angle(q: torch.Tensor) -> torch.Tensor:
    """(w, x, y, z) unit quaternion, w >= 0 -> axis-angle (..., 3).

    theta = 2 * atan2(|v|, w) in [0, pi]; atan2 is stable at both ends.
    """
    w, v = q[..., :1], q[..., 1:]
    v_norm = v.norm(dim=-1, keepdim=True)
    theta = 2.0 * torch.atan2(v_norm, w)
    scale = torch.where(v_norm < _EPS, 2.0 * torch.ones_like(v_norm), theta / v_norm.clamp(min=_EPS))
    return v * scale


def axis_angle_to_quaternion(aa: torch.Tensor) -> torch.Tensor:
    """(..., 3) -> unit quaternion (w, x, y, z), (..., 4). Small-angle safe."""
    theta = aa.norm(dim=-1, keepdim=True)
    half = 0.5 * theta
    small = theta < 1e-6
    # sin(theta/2)/theta with Taylor fallback near 0
    sinc_half = torch.where(small, 0.5 - theta * theta / 48.0, torch.sin(half) / theta.clamp(min=_EPS))
    return torch.cat([torch.cos(half), aa * sinc_half], dim=-1)


def mean_rotation(aa: torch.Tensor) -> torch.Tensor:
    """Chordal (quaternion L2) mean of a set of rotations. (N, 3) -> (3,).

    Principal eigenvector of the quaternion outer-product sum — the classic
    Markley method. The outer product q q^T is sign-invariant, so the
    double-cover ambiguity of quaternions cannot bias the mean. Used to pick
    the per-arm reference rotation R0 for re-centering.
    """
    q = axis_angle_to_quaternion(aa.reshape(-1, 3))
    M = (q.unsqueeze(-1) @ q.unsqueeze(-2)).mean(dim=0)  # (4, 4)
    _, evecs = torch.linalg.eigh(M)
    qm = evecs[:, -1]  # eigenvector of the largest eigenvalue
    if qm[0] < 0:
        qm = -qm
    return quaternion_to_axis_angle(qm)


def minimax_center_rotation(aa: torch.Tensor, iters: int = 128) -> torch.Tensor:
    """Geodesic Chebyshev center of a set of rotations. (N, 3) -> (3,).

    Returns the R0 that (approximately) MINIMIZES THE MAXIMUM geodesic
    distance to the samples — i.e. maximizes the axis-angle chart margin
    pi - max|log(R0^T R_i)|. This is the right criterion for re-centering:
    the chordal MEAN minimizes the average distance and can sit a full pi
    away from outlying samples when the axes are spread (observed on the
    RB-Y1 right wrist), which re-introduces the very chart flips
    re-centering is meant to remove.

    Badoiu-Clarkson style: start from the chordal mean, repeatedly step
    toward the farthest sample with decaying step 1/(k+2); finally return
    the best of {identity, mean, iterate} by max-distance.
    """
    R = axis_angle_to_matrix(aa.reshape(-1, 3))

    def max_dist(C: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # angle(C^T R_i) via trace(C^T R_i) = <C, R_i>, no explicit matmul
        cos = ((R * C).sum(dim=(-2, -1)) - 1.0) / 2.0
        d = torch.acos(cos.clamp(-1.0, 1.0))
        far = d.argmax()
        return d[far], far

    candidates = [torch.eye(3, dtype=R.dtype, device=R.device), axis_angle_to_matrix(mean_rotation(aa))]
    C = candidates[1].clone()
    for k in range(iters):
        _, far = max_dist(C)
        step_aa = matrix_to_axis_angle(C.transpose(-1, -2) @ R[far]) / (k + 2.0)
        C = C @ axis_angle_to_matrix(step_aa)
    candidates.append(C)
    dists = [max_dist(cand)[0] for cand in candidates]
    return matrix_to_axis_angle(candidates[int(torch.stack(dists).argmin())])


def recenter_axis_angle(aa: torch.Tensor, center_aa: torch.Tensor) -> torch.Tensor:
    """Re-express an absolute orientation relative to a reference: log(R0^T @ R).

    Moves the working region of the axis-angle chart to the identity, pushing
    the theta = pi discontinuity to poses a half-turn away from the reference.
    Inverse: uncenter_axis_angle.
    """
    R0 = axis_angle_to_matrix(center_aa)
    return matrix_to_axis_angle(R0.transpose(-1, -2) @ axis_angle_to_matrix(aa))


def uncenter_axis_angle(aa_centered: torch.Tensor, center_aa: torch.Tensor) -> torch.Tensor:
    """Inverse of recenter_axis_angle: R = R0 @ exp(aa_centered)."""
    R0 = axis_angle_to_matrix(center_aa)
    return matrix_to_axis_angle(R0 @ axis_angle_to_matrix(aa_centered))


def delta_axis_angle(aa_prev: torch.Tensor, aa_next: torch.Tensor, frame: str = "base") -> torch.Tensor:
    """Relative rotation between two axis-angle orientations, as axis-angle.

    frame="base": delta = log(R_next @ R_prev^T)  (spatial-frame delta)
    frame="ee":   delta = log(R_prev^T @ R_next)  (body-frame delta)

    Small physical motion always maps to a small delta vector, and
    apply_delta_axis_angle(aa_prev, delta) == aa_next exactly.

    NOTE: "ee" deltas are INVARIANT under R0 re-centering
    (R'_prev^T R'_next = R_prev^T R0 R0^T R_next = R_prev^T R_next), so a
    pipeline using ee-frame deltas is unaffected by the centered
    representation. "base" deltas get conjugated by R0^T (same magnitude,
    rotated axis). The project convention is ee-frame deltas.
    """
    R_prev = axis_angle_to_matrix(aa_prev)
    R_next = axis_angle_to_matrix(aa_next)
    if frame == "base":
        dR = R_next @ R_prev.transpose(-1, -2)
    elif frame == "ee":
        dR = R_prev.transpose(-1, -2) @ R_next
    else:
        raise ValueError(f"frame must be 'base' or 'ee', got {frame!r}")
    return matrix_to_axis_angle(dR)


def apply_delta_axis_angle(aa_cur: torch.Tensor, delta: torch.Tensor, frame: str = "base") -> torch.Tensor:
    """Compose a delta rotation onto a current orientation (inverse of delta_axis_angle)."""
    R_cur = axis_angle_to_matrix(aa_cur)
    dR = axis_angle_to_matrix(delta)
    if frame == "base":
        R_next = dR @ R_cur
    elif frame == "ee":
        R_next = R_cur @ dR
    else:
        raise ValueError(f"frame must be 'base' or 'ee', got {frame!r}")
    return matrix_to_axis_angle(R_next)


def _hat(v: torch.Tensor) -> torch.Tensor:
    """Skew-symmetric matrix of v: (..., 3) -> (..., 3, 3)."""
    zero = torch.zeros_like(v[..., 0])
    return torch.stack(
        [
            torch.stack([zero, -v[..., 2], v[..., 1]], dim=-1),
            torch.stack([v[..., 2], zero, -v[..., 0]], dim=-1),
            torch.stack([-v[..., 1], v[..., 0], zero], dim=-1),
        ],
        dim=-2,
    )
