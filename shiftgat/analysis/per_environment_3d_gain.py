from shiftgat.common import *
from shiftgat.data.NMRDataset3D import NMRDataset3D
from shiftgat.analysis._environment_lookup_mol import _environment_lookup_mol
from shiftgat.analysis.classify_environment import classify_environment


def per_environment_3d_gain(full_model, no3d_model, df_clean, test_idxs,
                             conf_cache, device):
    """
    Compare per-environment MAE between full model and the −3D geometry
    ablation model. Both models must already be loaded (trained from scratch).

    This answers W3: "Is the 3D benefit larger for ring-current-sensitive
    protons than the pooled average (+0.031 ppm) suggests?"

    Returns a dict {env: {"full_mae": float, "no3d_mae": float,
                          "delta": float, "n": int}}
    """
    full_model.eval()
    no3d_model.eval()

    # full_dataset uses 3D features; no3d_dataset masks them out
    full_ds = NMRDataset3D(df_clean, conf_cache, mask_3d=False)
    no3d_ds = NMRDataset3D(df_clean, conf_cache, mask_3d=True)

    env_data = defaultdict(lambda: {"full_p": [], "no3d_p": [], "t": []})

    for df_idx in test_idxs:
        full_data = full_ds[df_idx].to(device)
        no3d_data = no3d_ds[df_idx].to(device)
        mol_env   = _environment_lookup_mol(df_clean, conf_cache, df_idx)

        p_full, _ = full_model(full_data)
        p_no3d, _ = no3d_model(no3d_data)

        for ai in full_data.mask_1h.nonzero(as_tuple=True)[0]:
            ai  = ai.item()
            env = classify_environment(mol_env, ai)
            env_data[env]["full_p"].append(p_full[ai].item())
            env_data[env]["no3d_p"].append(p_no3d[ai].item())
            env_data[env]["t"].append(full_data.y_1h[ai].item())

    results = {}
    print(f"\n{'═'*68}")
    print(f"  3D GAIN BY CHEMICAL ENVIRONMENT  (addresses reviewer W3)")
    print(f"  {'Environment':<20} {'Full MAE':>9} {'No-3D MAE':>10} {'Δ (3D gain)':>12} {'N':>7}")
    print(f"  {'-'*60}")

    # Expected ordering: aryl/vinyl and aldehyde should show larger Δ
    env_order = ["aryl/vinyl", "aldehyde", "heteroatom-adj", "alkyl", "other"]
    all_envs  = set(env_data.keys())
    ordered   = [e for e in env_order if e in all_envs] + \
                [e for e in all_envs if e not in env_order]

    for env in ordered:
        d = env_data[env]
        t = np.array(d["t"])
        full_mae = mean_absolute_error(t, np.array(d["full_p"]))
        no3d_mae = mean_absolute_error(t, np.array(d["no3d_p"]))
        delta    = no3d_mae - full_mae          # positive = 3D helps
        n        = len(t)
        results[env] = {"full_mae": full_mae, "no3d_mae": no3d_mae,
                        "delta": delta, "n": n}
        flag = "  ← ring-current" if env in ("aryl/vinyl", "aldehyde") else ""
        print(f"  {env:<20} {full_mae:>9.4f} {no3d_mae:>10.4f} {delta:>+12.4f} {n:>7,}{flag}")

    print(f"{'═'*68}")
    print(f"  Interpretation: If Δ is significantly larger for aryl/vinyl than")
    print(f"  alkyl, the pooled +0.031 ppm conceals environment-specific 3D gains.")
    print(f"  This supports the '3D-Aware' framing for those environments.")
    return results
