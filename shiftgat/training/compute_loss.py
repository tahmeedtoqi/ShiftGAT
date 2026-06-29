from shiftgat.common import *


def compute_loss(p1h, p13c, batch, w1=1.0, w2=0.5):
    L = torch.tensor(0.0, device=p1h.device, requires_grad=True)
    has_1h  = batch.mask_1h.any()
    has_13c = batch.mask_13c.any()
    if has_1h:
        L = L + w1 * _loss1h( p1h[batch.mask_1h],  batch.y_1h[batch.mask_1h])
    if has_13c:
        L = L + w2 * _loss13c(p13c[batch.mask_13c], batch.y_13c[batch.mask_13c])
    return L, (has_1h or has_13c)
