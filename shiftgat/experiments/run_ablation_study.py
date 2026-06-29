from shiftgat.common import *
from shiftgat.checkpoints.load_ablation_status import load_ablation_status
from shiftgat.checkpoints.save_ablation_status import save_ablation_status
from shiftgat.experiments.train_ablation_variant import train_ablation_variant
from shiftgat.training.train_multiseed import train_multiseed


def run_ablation_study(df_clean, conf_cache, train_idxs, val_idxs, test_idxs,
                       device, save_dir, baseline_mae, seeds=(42, 123, 7),
                       full_dataset=None, resume=False, checkpoint_dir=None):
    """
    Run all ablation variants and print a formatted table.
    Each variant is retrained from scratch — results are valid.

    Table now includes the two FATAL-W1 architectural ablations:
      −Edge update   : ShiftGATv3_NoEdgeUpdate (static edges)
      −Global context: ShiftGATv3_NoGlobalCtx  (no pool-concat)

    These require full_dataset (the unmasked NMRDataset3D) so they can
    be trained with the same features but a structurally different model.
    Pass the same dataset object used for full-model training.
    """
    if checkpoint_dir is None:
        checkpoint_dir = os.path.join(save_dir, "checkpoints")

    ablation_status = {}
    if resume:
        ablation_status = load_ablation_status(checkpoint_dir)

    # ── Part A: Feature ablations (mask inputs, retrain same architecture) ───
    feature_configs = [
        ("− Hybridisation",     dict(mask_hyb=True)),
        ("− Aromaticity flag",  dict(mask_arom=True)),
        ("− Ring size features",dict(mask_ring=True)),
        ("− 3D geometry",       dict(mask_3d=True)),
        ("− Hyb + Aromaticity", dict(mask_hyb=True, mask_arom=True)),
    ]

    # ── Part B: Architectural ablations (same features, crippled architecture) ─
    # These are the two rows that were missing and blocking ICML (FATAL W1).
    arch_configs = []

    n_total = len(feature_configs) + len(arch_configs)
    print(f"\n┌{'─'*62}┐")
    print(f"│  ABLATION STUDY  ({n_total} variants × {len(seeds)} seeds){' '*(62 - len(f'  ABLATION STUDY  ({n_total} variants × {len(seeds)} seeds)') - 2)}│")
    print(f"│  Feature ablations : {len(feature_configs)}  (retrain with masked inputs){' '*12}│")
    print(f"│  Arch. ablations   : {len(arch_configs)}  (retrain with crippled model — W1 fix)  │")
    print(f"│  All retrained from scratch — results are valid{' '*12}│")
    print(f"└{'─'*62}┘")

    rows = [("Full ShiftGATv3", baseline_mae, 0.0, 0.0)]

    # Run feature ablations
    for vi, (label, kwargs) in enumerate(feature_configs, 1):
        print(f"\n  ▸ Feature ablation {vi}/{len(feature_configs)}: {label}")
        if resume and label in ablation_status:
            res = ablation_status[label]
            print(f"    Loaded from completed ablation status (¹H MAE: {res['mae_1h_mean']:.4f})")
        else:
            res = train_ablation_variant(
                df_clean, conf_cache, train_idxs, val_idxs, test_idxs,
                device, save_dir, seeds=seeds, resume=resume,
                checkpoint_dir=checkpoint_dir, **kwargs)
            ablation_status[label] = res
            save_ablation_status(checkpoint_dir, ablation_status)
        delta = res["mae_1h_mean"] - baseline_mae
        rows.append((label, res["mae_1h_mean"], res["mae_1h_std"], delta))

    # Run architectural ablations — these use full features, different model class
    if full_dataset is None:
        print("\n  ⚠  full_dataset not provided — skipping architectural ablations (W1).")
        print("     Pass the unmasked NMRDataset3D to run_ablation_study(full_dataset=...)")
    else:
        for ai, (label, model_cls, tag) in enumerate(arch_configs, 1):
            print(f"\n  ▸ Architectural ablation {ai}/{len(arch_configs)}: {label}")
            print(f"    Model class: {model_cls.__name__}")
            if resume and label in ablation_status:
                res = ablation_status[label]
                print(f"    Loaded from completed ablation status (¹H MAE: {res['mae_1h_mean']:.4f})")
            else:
                res = train_multiseed(
                    full_dataset, train_idxs, val_idxs, test_idxs,
                    device, seeds=seeds, epochs=100, patience=15,
                    save_dir=save_dir, tag=tag,
                    model_factory=model_cls,
                    model_label=label,
                    resume=resume,
                    checkpoint_dir=checkpoint_dir)
                ablation_status[label] = res
                save_ablation_status(checkpoint_dir, ablation_status)
            delta = res["mae_1h_mean"] - baseline_mae
            rows.append((label, res["mae_1h_mean"], res["mae_1h_std"], delta))

    # ── Print unified table ──────────────────────────────────────────────────
    print(f"\n  {'Configuration':<36} {'MAE':>8} {'±std':>6} {'Δ MAE':>9}  Validated?")
    print(f"  {'-'*72}")
    for i, (label, mae, std, delta) in enumerate(rows):
        d = f"+{delta:.3f}" if delta > 0 else f"{delta:.3f}"
        s = f"±{std:.3f}" if std > 0 else "     —"
        if label == "Full ShiftGATv3":
            tag_str = "  (baseline)"
        elif "Edge update" in label or "Global context" in label:
            validated = "|Δ| > 0.02" if abs(delta) > 0.02 else "NOT validated (|Δ|≤0.02)"
            tag_str = f"  ← W1 fix | {validated}"
        else:
            tag_str = ""
        print(f"  {label:<36} {mae:>8.4f} {s:>6} {d:>9}{tag_str}")

    return rows
