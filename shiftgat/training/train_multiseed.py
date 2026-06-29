from shiftgat.common import *
from shiftgat.models.ShiftGATv3 import ShiftGATv3
from shiftgat.checkpoints._load_model_weights_flexible import _load_model_weights_flexible
from shiftgat.checkpoints._normalize_state_dict_keys import _normalize_state_dict_keys
from shiftgat.training._print_status import _print_status
from shiftgat.checkpoints._safe_torch_load import _safe_torch_load
from shiftgat.checkpoints._state_dict_from_payload import _state_dict_from_payload
from shiftgat.training.evaluate import evaluate
from shiftgat.checkpoints.get_seed_completion import get_seed_completion
from shiftgat.checkpoints.load_latest_checkpoint import load_latest_checkpoint
from shiftgat.checkpoints.mark_seed_complete import mark_seed_complete
from shiftgat.checkpoints.save_checkpoint import save_checkpoint
from shiftgat.training.set_seed import set_seed
from shiftgat.training.train_epoch import train_epoch


def train_multiseed(dataset, train_idxs, val_idxs, test_idxs, device,
                    seeds=(42, 123, 7), epochs=80, patience=15,
                    save_dir="/kaggle/working", tag="full",
                    model_factory=ShiftGATv3, model_label=None,
                    resume=False, checkpoint_dir=None):
    """
    Train a model factory with multiple seeds.
    Returns dict with per-seed metrics and aggregate mean±std.
    """
    if checkpoint_dir is None:
        checkpoint_dir = os.path.join(save_dir, "checkpoints")

    results = {"seeds": [], "mae_1h": [], "r2_1h": [], "mae_13c": [], "r2_13c": []}
    model_label = model_label or getattr(model_factory, "__name__", "model")

    # ── Compact training plan header ──
    total_seeds = len(seeds)
    print(f"\n  Model factory: {model_label}")
    print(f"\n┌{'─'*58}┐")
    print(f"│  TRAINING: {tag.upper():<45} │")
    print(f"│  {total_seeds} seeds × {epochs} epochs (patience={patience}){' '*(45 - len(f'{total_seeds} seeds × {epochs} epochs (patience={patience})'))}│")
    print(f"│  Seeds: {str(seeds):<48} │")
    print(f"└{'─'*58}┘")

    for si, seed in enumerate(seeds, 1):
        if resume:
            comp = get_seed_completion(checkpoint_dir, tag, seed)
            if comp is not None:
                results["seeds"].append(seed)
                results["mae_1h"].append(comp["mae_1h"])
                results["r2_1h"].append(comp["r2_1h"])
                results["mae_13c"].append(comp["mae_13c"])
                results["r2_13c"].append(comp["r2_13c"])
                print(f"  └─ Seed {seed} loaded from completed marker (¹H MAE: {comp['mae_1h']:.4f})")
                continue

        set_seed(seed)

        _nw = min(2, multiprocessing.cpu_count())  # parallel data loading
        train_loader = DataLoader(dataset[train_idxs], batch_size=32,
                                  shuffle=True,  num_workers=_nw, pin_memory=True,
                                  persistent_workers=(_nw > 0))
        val_loader   = DataLoader(dataset[val_idxs],   batch_size=32,
                                  shuffle=False, num_workers=_nw, pin_memory=True,
                                  persistent_workers=(_nw > 0))
        test_loader  = DataLoader(dataset[test_idxs],  batch_size=32,
                                  shuffle=False, num_workers=_nw, pin_memory=True,
                                  persistent_workers=(_nw > 0))

        model     = model_factory().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-3)
        # Linear warmup for 10 epochs then cosine decay
        warmup_epochs = min(10, epochs // 5)
        warmup_sched  = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_epochs)
        cosine_sched  = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs - warmup_epochs, eta_min=1e-6)
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup_sched, cosine_sched],
            milestones=[warmup_epochs])

        best_path      = f"{save_dir}/shiftgat_{tag}_seed{seed}.pt"
        best_mae, pctr = float("inf"), 0
        start_epoch = 1
        training_history = {"epoch": [], "loss": [], "val_mae": [], "lr": []}
        best_model_state = None

        ckpt = None
        if resume:
            ckpt = load_latest_checkpoint(checkpoint_dir, tag, seed, device)

        if ckpt is not None:
            state_dict = _state_dict_from_payload(ckpt)
            if state_dict is None:
                raise ValueError(f"Checkpoint for tag={tag}, seed={seed} has no model weights.")
            state_dict = _normalize_state_dict_keys(state_dict, model)
            model.load_state_dict(state_dict, strict=False)
            if 'optimizer_state_dict' in ckpt:
                optimizer.load_state_dict(ckpt['optimizer_state_dict'])
            if 'scheduler_state_dict' in ckpt:
                scheduler.load_state_dict(ckpt['scheduler_state_dict'])
            if 'scaler_state_dict' in ckpt and ckpt['scaler_state_dict'] is not None:
                _scaler.load_state_dict(ckpt['scaler_state_dict'])
            best_mae = ckpt.get('best_mae', float("inf"))
            pctr = ckpt.get('patience_counter', 0)
            training_history = ckpt.get('training_history', training_history)
            start_epoch = int(ckpt.get('epoch', 0)) + 1
            if 'best_model_state_dict' in ckpt:
                best_model_state = ckpt['best_model_state_dict']
                torch.save(best_model_state, best_path)
            elif os.path.isfile(best_path):
                best_model_state = _safe_torch_load(best_path, map_location="cpu")
            print(f"    Resuming from epoch {start_epoch} (best MAE so far: {best_mae:.4f})")
        else:
            if resume and os.path.isfile(best_path):
                try:
                    _load_model_weights_flexible(model, best_path, device, strict=False)
                    m1, r1, _, _ = evaluate(model, test_loader, device, "1h")
                    m3, r3, _, _ = evaluate(model, test_loader, device, "13c")
                    seed_metrics = {
                        "mae_1h": m1, "r2_1h": r1,
                        "mae_13c": m3, "r2_13c": r3,
                        "source": "best_weight_only",
                        "checkpoint": best_path,
                    }
                    mark_seed_complete(checkpoint_dir, tag, seed, seed_metrics)
                    results["seeds"].append(seed)
                    results["mae_1h"].append(m1)
                    results["r2_1h"].append(r1)
                    results["mae_13c"].append(m3)
                    results["r2_13c"].append(r3)
                    print(f"  └─ Seed {seed} restored from best-weight file (¹H MAE: {m1:.4f})")
                    continue
                except Exception as exc:
                    print(f"    WARNING: Could not restore best-weight file '{best_path}' ({exc}).")
                    print("    Continuing with a fresh training run for this seed.")
            if (not resume) and os.path.exists(best_path):
                try:
                    os.remove(best_path)
                except OSError:
                    pass

        if resume and start_epoch > epochs:
            if os.path.isfile(best_path):
                _load_model_weights_flexible(model, best_path, device, strict=False)
            m1, r1, _, _ = evaluate(model, test_loader, device, "1h")
            m3, r3, _, _ = evaluate(model, test_loader, device, "13c")
            seed_metrics = {
                "mae_1h": m1, "r2_1h": r1,
                "mae_13c": m3, "r2_13c": r3,
                "source": "final_epoch_checkpoint",
            }
            mark_seed_complete(checkpoint_dir, tag, seed, seed_metrics)
            results["seeds"].append(seed)
            results["mae_1h"].append(m1)
            results["r2_1h"].append(r1)
            results["mae_13c"].append(m3)
            results["r2_13c"].append(r3)
            print(f"  └─ Seed {seed} already reached epoch {epochs}; evaluated checkpoint (¹H MAE: {m1:.4f})")
            continue

        t0_seed = time.time()

        for epoch in range(start_epoch, epochs + 1):
            t_loss           = train_epoch(model, train_loader, optimizer, device)
            v_mae, v_r2, _,_ = evaluate(model, val_loader, device, "1h")
            lr_now = optimizer.param_groups[0]['lr']
            scheduler.step()

            training_history["epoch"].append(epoch)
            training_history["loss"].append(float(t_loss))
            training_history["val_mae"].append(float(v_mae))
            training_history["lr"].append(float(lr_now))

            _print_status(tag, seed, si, total_seeds, epoch, epochs,
                          t_loss, v_mae, best_mae if best_mae < float('inf') else v_mae,
                          lr_now, pctr, patience)

            if math.isnan(v_mae):
                if epoch % CHECKPOINT_EVERY == 0:
                    save_checkpoint(checkpoint_dir, tag, seed, epoch, model, optimizer,
                                    scheduler, _scaler, best_mae, pctr,
                                    training_history, best_model_state)
                continue

            if v_mae < best_mae:
                best_mae = v_mae; pctr = 0
                torch.save(model.state_dict(), best_path)
                best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            else:
                pctr += 1

            if epoch % CHECKPOINT_EVERY == 0:
                save_checkpoint(checkpoint_dir, tag, seed, epoch, model, optimizer,
                                scheduler, _scaler, best_mae, pctr,
                                training_history, best_model_state)

            if pctr >= patience:
                _print_status(tag, seed, si, total_seeds, epoch, epochs,
                              t_loss, v_mae, best_mae, lr_now, pctr, patience,
                              end='\n')
                elapsed = time.time() - t0_seed
                print(f"  └─ Early stop @ ep {epoch} ({elapsed:.0f}s)")
                break

        else:
            _print_status(tag, seed, si, total_seeds, epochs, epochs,
                          t_loss, v_mae, best_mae, lr_now, pctr, patience,
                          end='\n')
            elapsed = time.time() - t0_seed
            print(f"  └─ Completed {epochs} epochs ({elapsed:.0f}s)")

        save_checkpoint(checkpoint_dir, tag, seed, epochs, model, optimizer,
                        scheduler, _scaler, best_mae, pctr,
                        training_history, best_model_state)

        if best_model_state is not None:
            torch.save(best_model_state, best_path)

        _load_model_weights_flexible(model, best_path, device, strict=False)
        m1, r1, _, _ = evaluate(model, test_loader, device, "1h")
        m3, r3, _, _ = evaluate(model, test_loader, device, "13c")
        results["seeds"].append(seed)
        results["mae_1h"].append(m1)
        results["r2_1h"].append(r1)
        results["mae_13c"].append(m3)
        results["r2_13c"].append(r3)
        print(f"  └─ Seed {seed} test → ¹H MAE: {m1:.4f}  R²: {r1:.4f}")

        seed_metrics = {"seed": seed, "mae_1h": m1, "r2_1h": r1, "mae_13c": m3, "r2_13c": r3}
        mark_seed_complete(checkpoint_dir, tag, seed, seed_metrics)

    for k in ("mae_1h", "r2_1h", "mae_13c", "r2_13c"):
        arr = np.array([v for v in results[k] if not math.isnan(v)])
        if len(arr) == 0:
            results[f"{k}_mean"] = float("nan")
            results[f"{k}_std"]  = float("nan")
        else:
            results[f"{k}_mean"] = float(arr.mean())
            results[f"{k}_std"]  = float(arr.std())

    print(f"  ┌{'─'*50}┐")
    print(f"  │ RESULTS: {tag.upper():<38}│")
    print(f"  │ ¹H  MAE: {results['mae_1h_mean']:.4f} ± {results['mae_1h_std']:.4f}{' '*22}│")
    print(f"  │ ¹H  R² : {results['r2_1h_mean']:.4f} ± {results['r2_1h_std']:.4f}{' '*22}│")
    if not math.isnan(results["mae_13c_mean"]):
        print(f"  │ ¹³C MAE: {results['mae_13c_mean']:.4f} ± {results['mae_13c_std']:.4f}{' '*22}│")
    print(f"  └{'─'*50}┘")
    return results
