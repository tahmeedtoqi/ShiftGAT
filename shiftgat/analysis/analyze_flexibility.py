from shiftgat.common import *
from shiftgat.data.NMRDataset3D import NMRDataset3D


def analyze_flexibility(model, df_clean, test_idxs, conf_cache, device, save_dir):
    """
    Compute ¹H MAE stratified by number of rotatable bonds.

    Rotatable-bond buckets: 0, 1–2, 3–5, 6+
    Reports: bucket MAE, observation count, fraction of test molecules,
    and a Pearson r between per-molecule n_rotatable and per-molecule MAE.

    This directly addresses reviewer W5's request to 'quantify the fraction
    of test molecules with ≥3 rotatable bonds and report whether MAE scales
    with molecular flexibility.'
    """
    from rdkit.Chem import Descriptors

    model.eval()
    lookup_dataset = NMRDataset3D(df_clean, conf_cache)

    # Per-molecule data for Pearson r
    mol_n_rot, mol_mae = [], []
    # Per-proton data for bucket analysis
    bucket_preds = defaultdict(list)
    bucket_trues = defaultdict(list)
    mol_counts   = defaultdict(int)   # molecule count per bucket (not proton count)

    def _bucket(n):
        if n == 0: return "0"
        if n <= 2: return "1–2"
        if n <= 5: return "3–5"
        return "6+"

    for df_idx in test_idxs:
        data      = lookup_dataset[df_idx].to(device)
        mol_raw   = df_clean["Molecule"].iloc[df_idx]
        n_rot     = Descriptors.NumRotatableBonds(mol_raw)
        bk        = _bucket(n_rot)

        p1h, _ = model(data)
        if data.mask_1h.sum() == 0:
            continue

        preds = p1h[data.mask_1h].cpu().numpy()
        trues = data.y_1h[data.mask_1h].cpu().numpy()
        m_mae = mean_absolute_error(trues, preds)

        mol_n_rot.append(n_rot)
        mol_mae.append(m_mae)
        bucket_preds[bk].extend(preds.tolist())
        bucket_trues[bk].extend(trues.tolist())
        mol_counts[bk] += 1

    # Pearson correlation: per-molecule n_rotatable vs per-molecule MAE
    if len(mol_n_rot) >= 5:
        r = np.corrcoef(mol_n_rot, mol_mae)[0, 1]
    else:
        r = float("nan")

    total_mols = len(mol_n_rot)
    n_flex     = sum(1 for n in mol_n_rot if n >= 3)   # ≥3 rotatable bonds

    print(f"\n{'═'*68}")
    print(f"  FLEXIBILITY ANALYSIS — Single Conformer Assumption (W5)")
    print(f"  Test set: {total_mols} molecules | ≥3 rot. bonds: "
          f"{n_flex} ({100*n_flex/max(total_mols,1):.1f}%)")
    print(f"  Pearson r (n_rot. bonds vs per-molecule MAE): {r:+.3f}")
    print(f"\n  {'Rot. bonds':<12} {'MAE (ppm)':>10} {'N atoms':>9} {'N mols':>8}")
    print(f"  {'-'*44}")

    bucket_order = ["0", "1–2", "3–5", "6+"]
    for bk in bucket_order:
        if bk not in bucket_preds:
            continue
        p = np.array(bucket_preds[bk])
        t = np.array(bucket_trues[bk])
        print(f"  {bk:<12} {mean_absolute_error(t, p):>10.4f} "
              f"{len(p):>9,} {mol_counts[bk]:>8,}")

    print(f"\n  Interpretation:")
    if abs(r) > 0.25:
        print(f"    r = {r:+.3f} indicates MAE increases with flexibility.")
        print(f"    This supports the limitation: single-conformer MMFF94s is a")
        print(f"    poor proxy for the conformational ensemble on flexible molecules.")
    else:
        print(f"    r = {r:+.3f} — MAE does not strongly correlate with flexibility.")
        print(f"    The single-conformer assumption may be less harmful than expected.")
    print(f"{'═'*68}")

    # Save CSV
    rows = []
    for bk in bucket_order:
        if bk not in bucket_preds:
            continue
        p = np.array(bucket_preds[bk])
        t = np.array(bucket_trues[bk])
        rows.append({"rot_bond_bucket": bk,
                     "mae_ppm": mean_absolute_error(t, p),
                     "n_atoms": len(p),
                     "n_mols": mol_counts[bk]})
    csv_path = os.path.join(save_dir, "flexibility_analysis.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["rot_bond_bucket", "mae_ppm",
                                           "n_atoms", "n_mols"])
        w.writeheader(); w.writerows(rows)
    print(f"  Saved → '{csv_path}'")
    return rows, r
