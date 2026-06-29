from shiftgat.common import *
from shiftgat.features.one_hot import one_hot


def get_bond_topo(bond):
    feats  = one_hot(bond.GetBondType(),
                     [rdchem.BondType.SINGLE, rdchem.BondType.DOUBLE,
                      rdchem.BondType.TRIPLE, rdchem.BondType.AROMATIC])    # 5
    feats += [int(bond.GetIsConjugated()), int(bond.IsInRing())]            # 2
    return feats   # total = 7
