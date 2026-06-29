from shiftgat.common import *


def evaluate(model, loader, device, nucleus="1h"):
    model.eval()
    ps, ts = [], []
    for batch in loader:
        batch = batch.to(device)
        p1h, p13c = model(batch)
        m = batch.mask_1h  if nucleus == "1h" else batch.mask_13c
        p = p1h            if nucleus == "1h" else p13c
        t = batch.y_1h     if nucleus == "1h" else batch.y_13c
        if m.sum() == 0: continue
        ps.append(p[m].cpu().numpy()); ts.append(t[m].cpu().numpy())
    if not ps:
        return float("nan"), float("nan"), np.array([]), np.array([])
    p, t = np.concatenate(ps), np.concatenate(ts)
    valid = np.isfinite(p) & np.isfinite(t)
    if valid.sum() == 0:
        return float("nan"), float("nan"), p, t
    return mean_absolute_error(t[valid], p[valid]), r2_score(t[valid], p[valid]), p, t
