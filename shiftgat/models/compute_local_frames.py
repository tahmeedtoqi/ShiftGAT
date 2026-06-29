from shiftgat.common import *


def compute_local_frames(pos, edge_index, eps=1e-8):
    """
    Extension 2: Gauge-Invariant Local Reference Frames (PaiNN-inspired).

    For every atom i, builds a deterministic orthonormal basis (e1, e2, e3) from
    its two closest bonded neighbors j and k (sorted by source-atom index for
    reproducibility):
        e1 = (rij) / |rij|
        e2 = orthonormalized component of rik w.r.t. e1
        e3 = e1 × e2

    Projecting the equivariant relative-position vector v into this frame:
        h_geom = (v·e1,  v·e2,  v·e3)
    produces three purely invariant scalars that carry directional information
    without depending on the molecule's absolute orientation — protecting the
    model from scaffold-level rotational variation.

    Atoms with fewer than 2 bonded neighbors fall back to the canonical identity
    frame [x̂, ŷ, ẑ], so the result is always well-defined.

    Args:
        pos        : Tensor [N, 3] — atom Cartesian coordinates
        edge_index : Tensor [2, E] — bond graph (directed, both directions present)
        eps        : float         — numerical safety floor

    Returns:
        frames : Tensor [N, 3, 3]  — frames[i] = row-stacked (e1, e2, e3)
    """
    N      = pos.size(0)
    device = pos.device

    # Initialise with identity frames (handles atoms with < 2 neighbours)
    e1 = torch.zeros(N, 3, device=device); e1[:, 0] = 1.0
    e2 = torch.zeros(N, 3, device=device); e2[:, 1] = 1.0
    e3 = torch.zeros(N, 3, device=device); e3[:, 2] = 1.0

    if edge_index.size(1) == 0:
        return torch.stack([e1, e2, e3], dim=1)

    src, dst = edge_index                                    # each of shape [E]
    E        = src.size(0)

    # Normalised direction vectors (from dst toward src)
    rel_vecs = pos[src] - pos[dst]                          # [E, 3]
    dist     = rel_vecs.norm(dim=-1, keepdim=True).clamp(min=eps)
    rel_norm = rel_vecs / dist                              # [E, 3]

    # ── Sort edges by (dst, src) for deterministic frame construction ──────────
    sort_key = dst.long() * N + src.long()
    perm     = torch.argsort(sort_key)
    dst_s    = dst[perm]                                    # sorted dst indices
    rel_s    = rel_norm[perm]                               # sorted unit vectors

    # ── Identify the 1st and 2nd occurrences of each dst value ────────────────
    first_occ  = torch.zeros(E, dtype=torch.bool, device=device)
    second_occ = torch.zeros(E, dtype=torch.bool, device=device)
    first_occ[0] = True
    if E > 1:
        boundary         = dst_s[1:] != dst_s[:-1]
        first_occ[1:]    = boundary
        second_occ[1:]   = (~boundary) & first_occ[:-1]

    # ── Build e1 from the first neighbour direction ────────────────────────────
    if first_occ.any():
        dst_first = dst_s[first_occ]
        e1[dst_first] = rel_s[first_occ]

    # ── Build e2 via Gram-Schmidt against e1 (second neighbour) ───────────────
    if second_occ.any():
        dst_sec   = dst_s[second_occ]
        r_ik      = rel_s[second_occ]                       # [M, 3]
        e1_i      = e1[dst_sec]                             # [M, 3]
        proj      = (r_ik * e1_i).sum(-1, keepdim=True) * e1_i
        e2_raw    = r_ik - proj
        e2_norm   = e2_raw.norm(dim=-1, keepdim=True).clamp(min=eps)
        e2_dirs   = e2_raw / e2_norm
        e2[dst_sec] = e2_dirs

        # e3 = e1 × e2  (right-handed frame)
        e3[dst_sec] = torch.linalg.cross(e1[dst_sec], e2_dirs, dim=-1)

    return torch.stack([e1, e2, e3], dim=1)                 # [N, 3, 3]
