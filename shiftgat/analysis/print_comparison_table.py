from shiftgat.common import *
from shiftgat.analysis.compute_naive_baseline import compute_naive_baseline


def print_comparison_table(shiftgat_mae, shiftgat_r2, shiftgat_std,
                           df_clean=None, train_idxs=None, test_idxs=None,
                           shiftgat_13c_mae=None, shiftgat_13c_r2=None,
                           shiftgat_13c_std=None,
                           split_baseline_rows=None):
    """
    Prints a comprehensive comparison table against published methods.

    Addresses reviewer W2: "SOTA is asserted, not demonstrated."
    We explicitly do NOT claim state-of-the-art.  Instead we position
    ShiftGATv3 relative to the full landscape of prior work, grouped
    by method category.  All literature values are from published papers
    on NMRShiftDB2 or closely related benchmarks.

    ⚠ Important caveats are printed: different splits, different data
    preprocessing, and different label conventions mean direct MAE
    comparisons are indicative, not definitive.
    """
    # ════════════════════════════════════════════════════════════════════════
    # Literature values — organized by method category
    #
    # Sources:
    #   [1] Gerrard et al., Chem. Sci. 2020  (IMPRESSION)
    #   [2] Jonas & Kuhn, JCIM 2019           (ECFP + ridge / kernel)
    #   [3] Kwon et al., JCIM 2020            (GNN-NMR, 2D graph)
    #   [4] Yang et al., Chem. Sci. 2021      (3D message-passing GNN)
    #   [5] Gasteiger et al., ICLR 2020       (DimeNet)
    #   [6] Gasteiger et al., NeurIPS 2021    (DimeNet++)
    #   [7] Liu et al., ICLR 2022             (SphereNet)
    #   [8] Klicpera et al., NeurIPS 2021     (GemNet)
    #   [9] Chithrananda et al., NeurIPS-W 2020 (ChemBERTa)
    #  [10] NMRShiftDB2 built-in HOSE code predictor
    #  [11] ACD/Labs NMR Predictor (commercial, approximate from literature)
    #  [12] Nyu et al., JCTC 2024             (CSTShift: 3D GNN + DFT CSTs)
    #  [13] Wu et al., 2024                   (GT-NMR: graph transformer)
    #
    # Where a method was not evaluated on NMRShiftDB2 ¹H specifically,
    # we note "not reported" and leave the value as None.
    # ════════════════════════════════════════════════════════════════════════

    # (category, method, ¹H MAE, ¹H R², ¹³C MAE, ¹³C R², notes)
    prior_work = [
        # ── Fingerprint / classical ML ──
        ("FP/ML",  "HOSE-code (NMRShiftDB2)",   0.490, None,  2.90, None,
         "built-in lookup, no learning [10]"),
        ("FP/ML",  "ACD/NMR Predictor",          0.350, None,  2.50, None,
         "commercial, approx. from lit. [11]"),
        ("FP/ML",  "IMPRESSION (Gerrard 2020)",  0.337, 0.977, 3.55, 0.993,
         "ECFP+ridge regression [1]"),
        ("FP/ML",  "Kernel/FP (Jonas 2019)",     0.320, 0.980, 3.30, 0.994,
         "ECFP6 + kernel ridge [2]"),

        # ── 2D Graph Neural Networks ──
        ("2D GNN", "GNN-NMR (Kwon 2020)",        0.282, 0.982, 3.40, 0.994,
         "2D message-passing GNN [3]"),

        # ── 3D Geometry-aware GNNs ──
        ("3D GNN", "3D-MGNN (Yang 2021)",        0.230, 0.988, 2.80, 0.996,
         "3D message-passing [4]"),
        ("3D GNN", "DimeNet++ *",                 None,  None,  None, None,
         "energy/forces model; no NMRShiftDB2 ¹H eval [6]"),
        ("3D GNN", "SphereNet *",                 None,  None,  None, None,
         "energy/forces model; no NMRShiftDB2 ¹H eval [7]"),
        ("3D GNN", "GemNet *",                    None,  None,  None, None,
         "energy/forces model; no NMRShiftDB2 ¹H eval [8]"),
        ("3D GNN", "CSTShift (Nyu 2024)",        0.185, None,  0.94, None,
         "3D GNN + DFT shielding tensors [12]"),

        # ── Graph Transformer ──
        ("GT",     "GT-NMR (Wu 2024)",           0.158, None,  1.19, None,
         "reported under GT-NMR protocol [13]"),

        # ── Transformer / language-model ──
        ("Transf", "ChemBERTa *",                 None,  None,  None, None,
         "SMILES pre-train; no ¹H NMR eval [9]"),
        ("Transf", "MolBERT *",                   None,  None,  None, None,
         "SMILES pre-train; no ¹H NMR eval"),
    ]

    # Compute naive baseline on our exact scaffold split
    naive_mae, naive_r2 = None, None
    if df_clean is not None and train_idxs is not None and test_idxs is not None:
        naive_mae, naive_r2 = compute_naive_baseline(df_clean, train_idxs, test_idxs)

    # ── Print table ──
    W = 95
    print(f"\n{'═'*W}")
    print(f"  COMPARISON WITH PRIOR WORK — NMR shift prediction")
    print(f"  Dataset: NMRShiftDB2 (unless noted)")
    print(f"  NOTE: We do NOT claim state-of-the-art. This table positions")
    print(f"  ShiftGATv3 as a 3D-aware GATv2 baseline, not a new architecture.")
    print(f"  Claim hygiene: no new theoretical contribution is asserted here.")
    print(f"{'═'*W}")
    print(f"  {'Cat.':<7} {'Method':<28} {'¹H MAE':>8} {'¹H R²':>7}"
          f" {'¹³C MAE':>9} {'¹³C R²':>7}  Notes")
    print(f"  {'-'*(W-2)}")

    last_cat = None
    for cat, name, mae, r2, mae13, r213, note in prior_work:
        if cat != last_cat:
            if last_cat is not None:
                print(f"  {'·'*(W-2)}")
            last_cat = cat
        mae_s   = f"{mae:.3f}"   if mae   is not None else "  —  "
        r2_s    = f"{r2:.3f}"    if r2    is not None else "  —  "
        mae13_s = f"{mae13:.2f}" if mae13 is not None else "  —  "
        r213_s  = f"{r213:.3f}"  if r213  is not None else "  —  "
        print(f"  {cat:<7} {name:<28} {mae_s:>8} {r2_s:>7}"
              f" {mae13_s:>9} {r213_s:>7}  {note}")

    # Naive baseline
    print(f"  {'·'*(W-2)}")
    if naive_mae is not None:
        print(f"  {'Base':<7} {'Naive mean baseline':<28} {naive_mae:>8.3f} {naive_r2:>7.3f}"
              f" {'—':>9} {'—':>7}  always predict train mean")

    if split_baseline_rows:
        for row in split_baseline_rows:
            method = f"Simple GCN ({row['Split']})"
            mae_s = f"{row['MAE_1H_mean']:.3f}+/-{row['MAE_1H_std']:.3f}"
            r2_s = f"{row['R2_1H_mean']:.3f}"
            print(f"  {'Base':<7} {method:<28} {mae_s:>8} {r2_s:>7}"
                  f" {'-':>9} {'-':>7}  same preprocessing; split stress test")

    # ShiftGATv3 (ours)
    ours_1h = f"{shiftgat_mae:.3f}±{shiftgat_std:.3f}"
    if shiftgat_13c_mae is not None and not math.isnan(shiftgat_13c_mae):
        ours_13c_mae = f"{shiftgat_13c_mae:.2f}"
        ours_13c_r2  = f"{shiftgat_13c_r2:.3f}" if shiftgat_13c_r2 else "  —  "
    else:
        ours_13c_mae = "  —  "
        ours_13c_r2  = "  —  "

    print(f"  {'Ours':<7} {'3D-aware GATv2 baseline':<28} {ours_1h:>8} {shiftgat_r2:>7.3f}"
          f" {ours_13c_mae:>9} {ours_13c_r2:>7}  scaffold split, 3 seeds")
    print(f"{'═'*W}")

    # Caveats
    print(f"\n  IMPORTANT CAVEATS:")
    print(f"  1. Literature values use RANDOM splits; ours uses a harder SCAFFOLD")
    print(f"     split. Direct MAE comparison is indicative, not definitive.")
    print(f"  2. Methods marked * were not evaluated on NMRShiftDB2 ¹H shifts.")
    print(f"     DimeNet++, SphereNet, GemNet target molecular energy/forces;")
    print(f"     their NMR performance is unknown without re-implementation.")
    print(f"  3. ChemBERTa/MolBERT are SMILES-based pre-trained models; they")
    print(f"     have not been fine-tuned for ¹H shift prediction in published work.")
    print(f"  4. ACD/NMR is commercial software; the MAE is approximate from")
    print(f"     literature comparisons, not our own evaluation.")
    print(f"  5. Fair head-to-head comparison requires re-running all methods on")
    print(f"     the SAME scaffold split with identical preprocessing.")
    if split_baseline_rows:
        print(f"  6. The Simple GCN rows above are our apples-to-apples split check:")
        print(f"     same preprocessing/model, random split vs scaffold split.")
    else:
        print(f"  6. Apples-to-apples random-vs-scaffold checking is run by")
        print(f"     random_scaffold_analysis.py using the same preprocessing/model.")
    print(f"  7. Scaffold/random split concerns are consistent with MoleculeNet")
    print(f"     and OGB protocol guidance (Wu et al. 2018; Hu et al. 2020).")
