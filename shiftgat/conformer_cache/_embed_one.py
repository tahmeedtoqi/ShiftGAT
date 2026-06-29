from shiftgat.common import *


def _embed_one(args):
    idx, mol = args
    try:
        mol_h  = Chem.AddHs(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed           = 42
        params.enforceChirality     = True
        params.useSmallRingTorsions = True
        if AllChem.EmbedMolecule(mol_h, params) == -1:
            return idx, None
        ff = AllChem.MMFFGetMoleculeForceField(
            mol_h,
            AllChem.MMFFGetMoleculeProperties(mol_h, mmffVariant="MMFF94s"),
            confId=0,
        )
        if ff is not None:
            ff.Minimize(maxIts=20)
        return idx, mol_h
    except Exception:
        return idx, None
