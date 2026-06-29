from shiftgat.common import *


def _bootstrap_mae_ci(trues, preds, n_boot=500, ci=95):
    """Return (mae, ci_low, ci_high) via bootstrap resampling."""
    trues, preds = np.array(trues), np.array(preds)
    mae = np.mean(np.abs(trues - preds))
    boot_maes = []
    rng = np.random.RandomState(42)
    for _ in range(n_boot):
        idx = rng.randint(0, len(trues), len(trues))
        boot_maes.append(np.mean(np.abs(trues[idx] - preds[idx])))
    lo = np.percentile(boot_maes, (100 - ci) / 2)
    hi = np.percentile(boot_maes, 100 - (100 - ci) / 2)
    return mae, lo, hi
