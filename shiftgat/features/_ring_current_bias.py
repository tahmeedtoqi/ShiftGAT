from shiftgat.common import *


def _ring_current_bias(pos, atom_idx, ring_atom_indices):
    """
    Compute the semiclassical Johnson-Bovey ring-current geometric shielding factor:
        Δσ ∝ (1 / r³)(3·cos²θ − 1)
    where r is the distance from the proton to the ring centroid, and θ is the
    angle between the centroid→atom vector and the ring normal n̂.

    The physical constant (e²/4πmₑ) is absorbed into the learnable ring_physics_proj
    layer in ShiftGATv3, so only the pure geometric invariant is stored on the graph
    as an immutable edge bias tensor (ring_physics_bias).

    Args:
        pos              : np.ndarray [N_atoms, 3] — full conformer positions
        atom_idx         : int         — index of the proton-bearing atom
        ring_atom_indices: sequence of ints — atom indices forming the ring

    Returns:
        float  (negative ≡ in-plane deshielding; positive ≡ axial shielding)
    """
    ring_pos  = pos[list(ring_atom_indices)]       # [ring_size, 3]
    center    = ring_pos.mean(axis=0)              # [3]

    # Robust ring normal: sum of cross-products of consecutive centroid-bond vectors
    n_acc     = np.zeros(3, dtype=np.float64)
    ring_size = len(ring_atom_indices)
    for _k in range(ring_size):
        a = ring_pos[_k]                        - center
        b = ring_pos[(_k + 1) % ring_size]      - center
        n_acc += np.cross(a, b)

    n_norm = np.linalg.norm(n_acc)
    if n_norm < 1e-8:
        return 0.0
    n_hat = n_acc / n_norm

    # Displacement from ring centroid to atom
    r_vec = pos[atom_idx] - center
    r     = np.linalg.norm(r_vec)
    if r < 0.10:          # atom essentially at ring center — degenerate
        return 0.0

    cos_theta = float(np.dot(r_vec / r, n_hat))
    # McConnell geometric factor (model learns the sign & scale via ring_physics_proj)
    shielding = (1.0 / r ** 3) * (3.0 * cos_theta ** 2 - 1.0)
    return float(shielding)
