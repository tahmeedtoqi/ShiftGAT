from shiftgat.common import *


def random_split(df, train_frac=0.70, val_frac=0.15, seed=42):
    """Molecule-level random split with the same fractions as scaffold_split."""
    idxs = list(range(len(df)))
    random.Random(seed).shuffle(idxs)
    n = len(idxs)
    n_train = max(1, int(round(train_frac * n)))
    n_val = max(1, int(round(val_frac * n)))
    n_train = min(n_train, n - 2)
    n_val = min(n_val, n - n_train - 1)
    tr = idxs[:n_train]
    va = idxs[n_train:n_train + n_val]
    te = idxs[n_train + n_val:]
    assert len(tr) > 0 and len(va) > 0 and len(te) > 0, \
        f"Random split produced empty split: train={len(tr)}, val={len(va)}, test={len(te)}"
    return tr, va, te
