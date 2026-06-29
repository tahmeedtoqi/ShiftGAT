from shiftgat.common import *


def explain_prediction(model, data, atom_idx, device):
    model.eval()
    data        = data.to(device)
    p1h, _, atts = model.predict_with_attention(data)
    pred        = p1h[atom_idx].item()
    n           = data.x.shape[0]
    imp         = np.zeros(n)
    for ei, alpha in atts:
        ei  = ei.cpu().numpy()
        alp = alpha.cpu().numpy()
        for e in np.where(ei[1] == atom_idx)[0]:
            imp[ei[0][e]] += alp[e].mean()
    if imp.max() > 0: imp /= imp.max()
    return imp, pred
