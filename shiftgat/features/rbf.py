from shiftgat.common import *


def rbf(d):
    return list(np.exp(-0.5 * ((d - _RBF_MU) / _RBF_SIGMA) ** 2))
