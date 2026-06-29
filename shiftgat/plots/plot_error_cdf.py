from shiftgat.common import *
from shiftgat.plots._savefig import _savefig


def plot_error_cdf(p1h, t1h, save_dir):
    """Fig 7: Cumulative distribution of |error|. More informative than single MAE."""
    abs_err = np.abs(p1h - t1h)
    thresholds = np.linspace(0, 1.5, 300)
    cdf        = [np.mean(abs_err <= th) * 100 for th in thresholds]

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(thresholds, cdf, lw=2.5, color="steelblue")
    for th, label in [(0.1, "0.1 ppm"), (0.25, "0.25 ppm"), (0.5, "0.5 ppm")]:
        frac = np.mean(abs_err <= th) * 100
        ax.axvline(th, color="gray", linestyle=":", lw=1, alpha=0.7)
        ax.annotate(f"{frac:.1f}% ≤ {label}",
                    xy=(th, frac), xytext=(th + 0.05, frac - 8),
                    fontsize=10, color="gray")
    ax.set_xlabel("|Prediction error| (ppm)", fontsize=13)
    ax.set_ylabel("Cumulative % of predictions", fontsize=13)
    ax.set_title("Error CDF — ¹H predictions\n"
                 "Fraction of atoms predicted within ±X ppm",
                 fontsize=14, fontweight="bold")
    ax.set_ylim(0, 102)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _savefig(save_dir, "fig7_error_cdf.png")
