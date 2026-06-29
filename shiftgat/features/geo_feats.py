from shiftgat.common import *
from shiftgat.features._angle import _angle
from shiftgat.features._dihedral import _dihedral
from shiftgat.features.rbf import rbf


def geo_feats(mol, conf, i, j, mask_3d=False):
    """24-d geometry features. Returns zeros if mask_3d=True (2D-only ablation)."""
    if mask_3d:
        return [0.0] * 24
    try:
        pos = conf.GetPositions()
        pi, pj = np.array(pos[i]), np.array(pos[j])
        dist   = float(np.linalg.norm(pi - pj))
        nbrs_i = [a.GetIdx() for a in mol.GetAtomWithIdx(i).GetNeighbors()
                  if a.GetIdx() != j]
        nbrs_j = [a.GetIdx() for a in mol.GetAtomWithIdx(j).GetNeighbors()
                  if a.GetIdx() != i]
        theta  = _angle(np.array(pos[nbrs_i[0]]), pi, pj) if nbrs_i else 0.0
        phi    = (_dihedral(np.array(pos[nbrs_i[0]]), pi, pj,
                            np.array(pos[nbrs_j[0]]))
                  if nbrs_i and nbrs_j else 0.0)
        return rbf(dist) + [math.sin(theta), math.cos(theta),
                             math.sin(phi),   math.cos(phi)]
    except Exception:
        return [0.0] * 24
