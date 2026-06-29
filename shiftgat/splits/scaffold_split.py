from shiftgat.common import *


def scaffold_split(df, train_frac=0.70, val_frac=0.15, seed=42):
    groups = defaultdict(list)
    for i, mol in enumerate(df["Molecule"]):
        try:   s = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
        except: s = None
        groups[s or f"__none_{i}"].append(i)
    keys = list(groups.keys())
    random.Random(seed).shuffle(keys)
    n = len(df)
    tr, va, te = [], [], []
    for k in keys:
        idx = groups[k]
        if   len(tr)/n < train_frac:               tr.extend(idx)
        elif (len(tr)+len(va))/n < train_frac+val_frac: va.extend(idx)
        else:                                       te.extend(idx)
    # Safety: ensure no split is empty
    assert len(tr) > 0 and len(va) > 0 and len(te) > 0, \
        f"Scaffold split produced empty split: train={len(tr)}, val={len(va)}, test={len(te)}"
    return tr, va, te
