from shiftgat.common import *
from shiftgat.training.compute_loss import compute_loss


def train_epoch(model, loader, optimizer, device):
    model.train()
    tot, n = 0.0, 0
    for batch in loader:
        batch = batch.to(device)
        # Skip batches with no valid NMR labels BEFORE forward pass
        if not (batch.mask_1h.any() or batch.mask_13c.any()):
            continue

        # ─── NEW: 3D COORDINATE AUGMENTATION ───
        # Add 0.02 Ångströms of noise to prevent xTB memorization
        # This is strictly applied in train(), never in evaluate()
        noise = torch.randn_like(batch.pos) * 0.02
        batch.pos = batch.pos + noise
        optimizer.zero_grad(set_to_none=True)
        
        with torch.amp.autocast("cuda", enabled=_use_amp):
            p1h, p13c = model(batch)
            loss, _ = compute_loss(p1h, p13c, batch)
        if not torch.isfinite(loss):
            optimizer.zero_grad(set_to_none=True)
            continue
        _scaler.scale(loss).backward()
        _scaler.unscale_(optimizer)
        # Skip step if any gradient is NaN (weights would be corrupted)
        grad_ok = all(
            torch.isfinite(p.grad).all()
            for p in model.parameters() if p.grad is not None
        )
        if grad_ok:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            _scaler.step(optimizer)
        _scaler.update()
        tot += loss.item(); n += 1
    return tot / max(n, 1)
