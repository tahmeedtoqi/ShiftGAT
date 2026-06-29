from shiftgat.common import *


def classify_environment(mol, atom_idx):
    """
    Classify explicit proton nodes based on their parent heavy atom environment.
    """
    if mol is None or atom_idx < 0 or atom_idx >= mol.GetNumAtoms():
        return "other"

    atom = mol.GetAtomWithIdx(atom_idx)
    sym  = atom.GetSymbol()

    # If evaluating an explicit Hydrogen node, jump to its parent heavy atom
    if sym == "H":
        nbrs = list(atom.GetNeighbors())
        if not nbrs:
            return "other"
        parent = nbrs[0]
        atom = parent
        sym = parent.GetSymbol()
        atom_idx = parent.GetIdx()

    if sym != "C":
        return "other"

    nbrs = list(atom.GetNeighbors())
    has_dbl_O = any(
        n.GetSymbol() == "O" and
        mol.GetBondBetweenAtoms(atom_idx, n.GetIdx()).GetBondTypeAsDouble() == 2.0
        for n in nbrs
    )
    if has_dbl_O:
        return "aldehyde"

    if atom.GetIsAromatic() or atom.GetHybridization() == rdchem.HybridizationType.SP2:
        return "aryl/vinyl"

    if any(n.GetSymbol() in {"N", "O", "S", "F", "Cl", "Br", "I", "P"} for n in nbrs):
        return "heteroatom-adj"

    return "alkyl"
