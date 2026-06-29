from shiftgat.common import *
from shiftgat.data.parse_nmr_string import parse_nmr_string


def print_dataset_stats(df_clean, train_idxs, val_idxs, test_idxs, nmr_dataset):
    """Print a publication-ready dataset characterisation table."""
    print(f"\n{'═'*60}")
    print(f"  DATASET STATISTICS")
    print(f"{'═'*60}")
    print(f"  {'Split':<10} {'Molecules':>10} {'% total':>8}")
    n = len(df_clean)
    for name, idxs in [("Train", train_idxs), ("Val", val_idxs), ("Test", test_idxs)]:
        print(f"  {name:<10} {len(idxs):>10,} {100*len(idxs)/n:>7.1f}%")
    print(f"  {'Total':<10} {n:>10,} {'100.0':>7}%")

    # Collect shift values directly from dataframe (much faster than iterating dataset)
    all_shifts = []
    for _, row in df_clean.iterrows():
        p1h = parse_nmr_string(row.get("Spectrum 1H 0", None))
        if p1h:
            all_shifts.extend([shift for _, shift in p1h])
    all_shifts = np.array(all_shifts)

    print(f"\n  ¹H shift distribution (n = {len(all_shifts):,} observations):")
    print(f"    Mean  : {all_shifts.mean():.3f} ppm")
    print(f"    Std   : {all_shifts.std():.3f} ppm")
    print(f"    Min   : {all_shifts.min():.3f} ppm")
    print(f"    p25   : {np.percentile(all_shifts, 25):.3f} ppm")
    print(f"    Median: {np.median(all_shifts):.3f} ppm")
    print(f"    p75   : {np.percentile(all_shifts, 75):.3f} ppm")
    print(f"    Max   : {all_shifts.max():.3f} ppm")

    heavy_counts = [df_clean["Molecule"].iloc[i].GetNumAtoms() for i in range(len(df_clean))]
    heavy_counts = np.array(heavy_counts)
    print(f"\n  Molecule size (# heavy atoms):")
    print(f"    Mean  : {heavy_counts.mean():.1f}")
    print(f"    Median: {np.median(heavy_counts):.1f}")
    print(f"    Range : {heavy_counts.min()} – {heavy_counts.max()}")
    print(f"{'═'*60}")
    return all_shifts
