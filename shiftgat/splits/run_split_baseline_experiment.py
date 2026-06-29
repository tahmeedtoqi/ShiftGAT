from shiftgat.common import *
from shiftgat.models.SimpleGCNBaseline import SimpleGCNBaseline
from shiftgat.training.train_multiseed import train_multiseed


def run_split_baseline_experiment(dataset, scaffold_idxs, random_idxs, device,
                                  save_dir, seeds=(42, 123, 7),
                                  epochs=100, patience=25):
    """
    Train the same SimpleGCNBaseline on random and scaffold splits.

    This is the apples-to-apples split-stress experiment requested by W2:
    same labels, same preprocessing, same model family, different split only.
    """
    rows = []
    split_specs = [
        ("random", random_idxs),
        ("scaffold", scaffold_idxs),
    ]

    print(f"\n{'='*72}")
    print("  SPLIT STRESS TEST: SimpleGCNBaseline")
    print("  Same preprocessing/model; only the split protocol changes.")
    print(f"{'='*72}")

    for split_name, (tr, va, te) in split_specs:
        tag = f"simplegcn_{split_name}"
        res = train_multiseed(
            dataset, tr, va, te, device, seeds=seeds, epochs=epochs,
            patience=patience, save_dir=save_dir, tag=tag,
            model_factory=SimpleGCNBaseline,
            model_label=f"SimpleGCNBaseline ({split_name} split)")
        row = {
            "Model": "SimpleGCNBaseline",
            "Split": split_name,
            "MAE_1H_mean": res["mae_1h_mean"],
            "MAE_1H_std": res["mae_1h_std"],
            "R2_1H_mean": res["r2_1h_mean"],
            "R2_1H_std": res["r2_1h_std"],
            "MAE_13C_mean": res["mae_13c_mean"],
            "MAE_13C_std": res["mae_13c_std"],
            "R2_13C_mean": res["r2_13c_mean"],
            "R2_13C_std": res["r2_13c_std"],
        }
        rows.append(row)

    by_split = {row["Split"]: row for row in rows}
    random_mae = by_split["random"]["MAE_1H_mean"]
    scaffold_mae = by_split["scaffold"]["MAE_1H_mean"]
    delta = scaffold_mae - random_mae
    pct = 100.0 * delta / random_mae if random_mae else float("nan")

    for row in rows:
        row["Scaffold_minus_random_MAE"] = delta
        row["Scaffold_degradation_pct"] = pct

    csv_path = os.path.join(save_dir, "split_baseline_results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n  {'Split':<10} {'1H MAE':>12} {'1H R2':>10}")
    print(f"  {'-'*36}")
    for row in rows:
        print(f"  {row['Split']:<10} "
              f"{row['MAE_1H_mean']:.4f}+/-{row['MAE_1H_std']:.4f} "
              f"{row['R2_1H_mean']:>10.4f}")
    print(f"  Scaffold degradation: {delta:+.4f} ppm ({pct:+.1f}%)")
    print(f"  Saved split baseline table -> '{csv_path}'")
    return rows
