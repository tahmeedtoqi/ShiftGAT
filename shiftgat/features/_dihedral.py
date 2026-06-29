from shiftgat.common import *


def _dihedral(a, b, c, d):
    b1, b2, b3 = b - a, c - b, d - c
    n1 = np.cross(b1, b2);  n2 = np.cross(b2, b3)
    m1 = np.cross(n1, b2 / (np.linalg.norm(b2) + 1e-8))
    return float(np.arctan2(np.dot(m1, n2), np.dot(n1, n2)))
