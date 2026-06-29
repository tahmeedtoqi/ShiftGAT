from shiftgat.common import *


def compute_cluster_purity(labels_true, labels_pred):
    """Cluster purity: fraction of atoms in each cluster that share the majority label."""
    n     = len(labels_true)
    total = 0
    for k in np.unique(labels_pred):
        mask       = labels_pred == k
        true_in_k  = labels_true[mask]
        vals, cnts = np.unique(true_in_k, return_counts=True)
        total     += cnts.max()
    return total / n
