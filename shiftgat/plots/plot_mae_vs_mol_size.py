from shiftgat.common import *
from shiftgat.plots._bootstrap_mae_ci import _bootstrap_mae_ci
from shiftgat.plots._savefig import _savefig


def plot_mae_vs_mol_size(model, dataset, test_idxs, device, save_dir):
    """Fig 8: MAE as a function of molecule size (# heavy atoms).
    Includes bootstrap 95 % CI error bars and marks bins with n < N_THRESHOLD
    as unreliable (open grey markers, excluded from trend line)."""
    model.eval()
    bucket_preds = defaultdict(list)
    bucket_trues = defaultdict(list)

    with torch.no_grad():
        for di in test_idxs:
            data     = dataset[di]
            data_dev = data.to(device)
            p1h, _   = model(data_dev)
            m        = data.mask_1h
            if m.sum() == 0:
                continue
            n_heavy = data.n_heavy
            bucket  = (n_heavy // 5) * 5   # bin by groups of 5 heavy atoms
            bucket_preds[bucket].extend(p1h[m].cpu().numpy().tolist())
            bucket_trues[bucket].extend(data.y_1h[m].cpu().numpy().tolist())

    buckets = sorted(bucket_preds.keys())
    stats = []
    for b in buckets:
        mae, ci_lo, ci_hi = _bootstrap_mae_ci(bucket_trues[b], bucket_preds[b])
        stats.append((b, mae, ci_lo, ci_hi, len(bucket_trues[b])))

    reliable   = [(b, m, lo, hi, n) for b, m, lo, hi, n in stats if n >= N_THRESHOLD]
    unreliable = [(b, m, lo, hi, n) for b, m, lo, hi, n in stats if n <  N_THRESHOLD]

    fig, ax = plt.subplots(figsize=(10, 6))

    # Reliable bins — solid markers + error bars + trend line
    if reliable:
        rb  = [s[0] for s in reliable]
        rm  = [s[1] for s in reliable]
        rlo = [s[2] for s in reliable]
        rhi = [s[3] for s in reliable]
        rn  = [s[4] for s in reliable]
        yerr_lo = [m - lo for m, lo in zip(rm, rlo)]
        yerr_hi = [hi - m for m, hi in zip(rm, rhi)]
        sc = ax.scatter(rb, rm, c=rn, cmap="Blues", s=60, zorder=3,
                        edgecolors="steelblue", linewidths=0.5)
        ax.errorbar(rb, rm, yerr=[yerr_lo, yerr_hi], fmt="none",
                    ecolor="steelblue", elinewidth=1.2, capsize=3, zorder=2)
        ax.plot(rb, rm, lw=1.5, color="steelblue", alpha=0.6, zorder=2)
        cbar = plt.colorbar(sc, ax=ax, pad=0.02)
        cbar.set_label("# observations in bin", fontsize=11)

    # Unreliable bins — open grey markers, no trend line
    if unreliable:
        ub = [s[0] for s in unreliable]
        um = [s[1] for s in unreliable]
        ax.scatter(ub, um, facecolors="none", edgecolors="grey", s=50,
                   zorder=3, linewidths=1.0, label=f"n < {N_THRESHOLD} (unreliable)")
        ax.legend(fontsize=10)

    ax.set_xlabel("Molecule size (# heavy atoms, binned by 5)", fontsize=13)
    ax.set_ylabel("MAE (ppm)", fontsize=13)
    ax.set_title("Prediction error vs. molecule size\n"
                 f"Error bars: bootstrap 95% CI  |  grey = n < {N_THRESHOLD}",
                 fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _savefig(save_dir, "fig8_mae_vs_mol_size.png")
