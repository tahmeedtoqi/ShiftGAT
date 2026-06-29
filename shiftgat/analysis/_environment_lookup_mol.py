from shiftgat.common import *


def _environment_lookup_mol(df_clean, conf_cache, df_idx):
    """Return the same explicit-H molecule layout used by NMRDataset3D."""
    mol_h = conf_cache.get(df_idx) if conf_cache is not None else None
    if mol_h is not None:
        return mol_h
    mol_raw = df_clean["Molecule"].iloc[df_idx]
    return Chem.AddHs(mol_raw)
