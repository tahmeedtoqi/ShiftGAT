from shiftgat.common import *
from shiftgat.data.NMRDataset3D import NMRDataset3D
from shiftgat.analysis._environment_lookup_mol import _environment_lookup_mol
from shiftgat.plots._savefig import _savefig
from shiftgat.analysis.classify_environment import classify_environment
from shiftgat.analysis.compute_cluster_purity import compute_cluster_purity


def tsne_with_validation(model, test_loader, device, df_clean, test_idxs,
                         conf_cache, save_dir):
    """
    Run t-SNE, annotate by chemical environment (not raw element), compute
    cluster purity.  This is scientifically more meaningful than element-level
    purity because the model should learn to distinguish chemical environments
    (alkyl C–H, aryl C–H, heteroatom-adjacent C–H, etc.) rather than merely
    recovering atom identity.

    Returns (tsne_xy, env_labels, cluster_labels).
    """
    embs, y_shifts, env_labels, atom_syms = [], [], [], []
    model.eval()
    lookup_ds = NMRDataset3D(df_clean, conf_cache)

    with torch.no_grad():
        for di in test_idxs:
            data     = lookup_ds[di]
            data_dev = data.to(device)
            e        = model.get_embeddings(data_dev)
            m        = data.mask_1h
            if m.sum() == 0:
                continue
            mol = _environment_lookup_mol(df_clean, conf_cache, di)
            for ai in m.nonzero(as_tuple=True)[0]:
                ai = ai.item()
                embs.append(e[ai].cpu().numpy())
                y_shifts.append(data.y_1h[ai].item())
                atom_syms.append(mol.GetAtomWithIdx(ai).GetSymbol()
                                 if ai < mol.GetNumAtoms() else "other")
                env_labels.append(classify_environment(mol, ai))
            if len(embs) > 2000:
                break

    embs       = np.array(embs[:2000])
    y_shifts   = np.array(y_shifts[:2000])
    env_labels = np.array(env_labels[:2000])
    atom_syms  = np.array(atom_syms[:2000])

    # Encode chemical environment as integer for purity
    unique_envs  = sorted(set(env_labels))
    env_to_int   = {e: i for i, e in enumerate(unique_envs)}
    env_ints     = np.array([env_to_int[e] for e in env_labels])

    # Also compute element-level purity for comparison
    unique_syms  = sorted(set(atom_syms))
    sym_to_int   = {s: i for i, s in enumerate(unique_syms)}
    sym_ints     = np.array([sym_to_int[s] for s in atom_syms])

    n_clusters = max(len(unique_envs), 4)
    print("  Running t-SNE ...")
    tsne_xy  = TSNE(n_components=2, perplexity=30, random_state=42).fit_transform(embs)
    clusters = KMeans(n_clusters=n_clusters, random_state=42, n_init=10).fit_predict(embs)
    purity_env  = compute_cluster_purity(env_ints, clusters)
    purity_elem = compute_cluster_purity(sym_ints, clusters)

    print(f"\n  t-SNE + K-Means cluster analysis (k={n_clusters}):")
    print(f"    Cluster purity (by chemical environment): {purity_env:.3f}")
    print(f"    Cluster purity (by element, for ref.)  : {purity_elem:.3f}")
    print("    Interpretation: qualitative latent-space diagnostic, not proof of "
          "clean chemical-environment separation.")
    cluster_rows = []
    for k in range(n_clusters):
        mask = clusters == k
        if mask.sum() == 0:
            continue
        c_envs, c_cnts = np.unique(env_labels[mask], return_counts=True)
        dominant = c_envs[c_cnts.argmax()]
        dominant_count = int(c_cnts.max())
        dominant_fraction = dominant_count / int(mask.sum())
        mean_shift = y_shifts[mask].mean()
        cluster_rows.append({
            "cluster": int(k),
            "dominant_env": str(dominant),
            "n_atoms": int(mask.sum()),
            "dominant_env_count": dominant_count,
            "dominant_env_fraction": dominant_fraction,
            "mean_shift_ppm": float(mean_shift),
        })
        print(f"    Cluster {k}: dominant_env={dominant}  "
              f"n={mask.sum()}  dominant_frac={dominant_fraction:.2f}  "
              f"mean_shift={mean_shift:.2f} ppm")

    summary_path = os.path.join(save_dir, "tsne_cluster_summary.csv")
    if cluster_rows:
        with open(summary_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(cluster_rows[0].keys()))
            writer.writeheader()
            writer.writerows(cluster_rows)
        dominant_counts = defaultdict(int)
        for row in cluster_rows:
            dominant_counts[row["dominant_env"]] += 1
        repeated = {env: n for env, n in dominant_counts.items() if n > 1}
        if repeated:
            repeated_txt = ", ".join(f"{env} ({n} clusters)"
                                     for env, n in sorted(repeated.items()))
            print("    WARNING: K-Means is not a clean environment partition; "
                  f"repeated dominant environments: {repeated_txt}.")
            print("    Interpret t-SNE as qualitative structure, not four-way "
                  "chemical separation.")
        print(f"    Saved cluster summary -> '{summary_path}'")

    # ── Plot 1: t-SNE coloured by chemical environment
    env_colours = {"alkyl": "#378ADD", "aryl/vinyl": "#D85A30",
                   "aldehyde": "#EF9F27", "heteroatom-adj": "#1D9E75",
                   "other": "#888780"}

    fig, ax = plt.subplots(figsize=(9, 7))
    for env in unique_envs:
        mask = env_labels == env
        c    = env_colours.get(env, "#888780")
        ax.scatter(tsne_xy[mask, 0], tsne_xy[mask, 1], c=c, label=env,
                   alpha=0.70, s=12, rasterized=True)
    ax.set_xlabel("t-SNE Dimension 1", fontsize=13)
    ax.set_ylabel("t-SNE Dimension 2", fontsize=13)
    ax.set_title(f"t-SNE of Atom Embeddings — coloured by chemical environment\n"
                 f"K-Means purity = {purity_env:.3f}  (k={n_clusters}, n={len(embs):,})",
                 fontsize=14, fontweight="bold")
    ax.legend(fontsize=11, markerscale=2)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _savefig(save_dir, "fig5a_tsne_environment.png")

    # ── Plot 2: t-SNE coloured by ¹H shift value
    fig, ax = plt.subplots(figsize=(9, 7))
    sc = ax.scatter(tsne_xy[:, 0], tsne_xy[:, 1], c=y_shifts,
                    cmap="Spectral_r", alpha=0.70, s=12, rasterized=True)
    cbar = plt.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label("¹H Chemical Shift (ppm)", fontsize=12)
    ax.set_xlabel("t-SNE Dimension 1", fontsize=13)
    ax.set_ylabel("t-SNE Dimension 2", fontsize=13)
    ax.set_title("t-SNE of Atom Embeddings — coloured by ¹H shift",
                 fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _savefig(save_dir, "fig5b_tsne_shift.png")

    return tsne_xy, env_labels, clusters
