from shiftgat.common import *
from shiftgat.data.parse_nmr_string import parse_nmr_string


def compute_naive_baseline(df_clean, train_idxs, test_idxs):
    """Compute MAE/R² for a baseline that always predicts the training set mean."""
    train_shifts = []
    for i in train_idxs:
        p1h = parse_nmr_string(df_clean.iloc[i].get("Spectrum 1H 0", None))
        if p1h:
            train_shifts.extend([s for _, s in p1h])
    train_mean = np.mean(train_shifts)

    test_trues = []
    for i in test_idxs:
        p1h = parse_nmr_string(df_clean.iloc[i].get("Spectrum 1H 0", None))
        if p1h:
            test_trues.extend([s for _, s in p1h])
    test_trues = np.array(test_trues)
    test_preds = np.full_like(test_trues, train_mean)
    mae = mean_absolute_error(test_trues, test_preds)
    r2  = r2_score(test_trues, test_preds)
    return mae, r2
