from shiftgat.common import *
from shiftgat.data.NMRDataset3D import NMRDataset3D
from shiftgat.analysis._environment_lookup_mol import _environment_lookup_mol
from shiftgat.analysis.classify_environment import classify_environment


def per_environment_mae(model, test_loader, df_clean, test_idxs, conf_cache, device):
    """
    Compute MAE broken down by chemical environment.
    Returns dict {env_label: (mae, n_observations)}.
    """
    model.eval()
    env_preds = defaultdict(list)
    env_trues = defaultdict(list)

    # Build per-sample dataset for environment lookup
    lookup_dataset = NMRDataset3D(df_clean, conf_cache)

    for df_idx in test_idxs:
        data    = lookup_dataset[df_idx]  # use actual dataset index, not enumeration counter
        data    = data.to(device)
        p1h, _ = model(data)
        mol_env = _environment_lookup_mol(df_clean, conf_cache, df_idx)

        for ai in data.mask_1h.nonzero(as_tuple=True)[0]:
            ai    = ai.item()
            env   = classify_environment(mol_env, ai)
            pred  = p1h[ai].item()
            true  = data.y_1h[ai].item()
            env_preds[env].append(pred)
            env_trues[env].append(true)

    results = {}
    for env in sorted(env_preds.keys()):
        p = np.array(env_preds[env])
        t = np.array(env_trues[env])
        results[env] = (mean_absolute_error(t, p), len(t))

    print(f"\n{'═'*60}")
    print(f"  PER-ENVIRONMENT ERROR BREAKDOWN (¹H)")
    print(f"  {'Environment':<20} {'MAE (ppm)':>10} {'N obs':>8}")
    print(f"  {'-'*42}")
    for env, (mae, n) in results.items():
        print(f"  {env:<20} {mae:>10.4f} {n:>8,}")
    print(f"{'═'*60}")
    return results
