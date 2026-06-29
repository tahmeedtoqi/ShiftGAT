from shiftgat.common import *
from shiftgat.features.one_hot import one_hot


def get_atom_features(atom, mask_hyb=False, mask_arom=False,
                      mask_ring=False):
    """
    55-d atom feature vector.
    mask_* flags zero out the corresponding feature slice for ablation
    retraining — they are applied at feature extraction time so the
    model never sees those features during training or evaluation.
    """
    feats  = one_hot(atom.GetSymbol(),
                     ["C","N","O","F","S","Cl","Br","I","P","Si"])          # 11
    hyb    = [rdchem.HybridizationType.SP,  rdchem.HybridizationType.SP2,
              rdchem.HybridizationType.SP3, rdchem.HybridizationType.SP3D,
              rdchem.HybridizationType.SP3D2, rdchem.HybridizationType.S]
    hyb_f  = one_hot(atom.GetHybridization(), hyb) if not mask_hyb \
             else [0] * 7                                                    #  7
    feats += hyb_f
    feats += one_hot(atom.GetDegree(),        [0,1,2,3,4,5,6])              #  8
    feats += one_hot(atom.GetTotalNumHs(),    [0,1,2,3,4])                  #  6
    feats += one_hot(atom.GetFormalCharge(),  [-2,-1,0,1,2])                #  6
    arom   = int(atom.GetIsAromatic()) if not mask_arom else 0
    in_ring = 0 if mask_ring else int(atom.IsInRing())
    ring3  = 0 if mask_ring else int(atom.IsInRingSize(3))
    ring4  = 0 if mask_ring else int(atom.IsInRingSize(4))
    ring5  = 0 if mask_ring else int(atom.IsInRingSize(5))
    ring6  = 0 if mask_ring else int(atom.IsInRingSize(6))
    feats += [arom, in_ring,
              ring3, ring4, ring5, ring6,
              int(atom.GetNoImplicit())]                                     #  7
    feats += one_hot(atom.GetTotalValence(), [0,1,2,3,4])                   #  6
    ring7  = 0 if mask_ring else int(atom.IsInRingSize(7))
    ring8  = 0 if mask_ring else int(atom.IsInRingSize(8))
    feats += [ring7, ring8,
              0 if mask_ring else int(atom.IsInRingSize(9)),
              0 if mask_ring else int(atom.IsInRingSize(10))]                #  4
    return feats   # total = 55
