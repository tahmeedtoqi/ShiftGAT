"""Runnable ShiftGAT pipeline entrypoint."""
from shiftgat.common import *
from shiftgat import *


def main():
    SDF_PATH   = "C:\Users\tahme\OneDrive\Desktop\ShiftGAT\data\nmrshiftdb2withsignals.sd"
    SAVE_DIR   = "C:\Users\tahme\OneDrive\Desktop\ShiftGAT\output"
    SEEDS      = (42, 123, 7)    # 3 seeds for all reported metrics

    # ── Ask user which conformer embeddings to use ───────────────────────────
    # Auto-detect xTB cache at common locations
    _XTB_DEFAULT_PATHS = [
        "C:\Users\tahme\OneDrive\Desktop\ShiftGAT\data\xtb_conformer_cache.pkl",
        f"{SAVE_DIR}/xtb_conformer_cache.pkl",
        os.path.join(os.path.dirname(SDF_PATH), "xtb_conformer_cache.pkl"),
    ]
    if "__file__" in globals():
        try:
            _XTB_DEFAULT_PATHS.append(
                os.path.join(os.path.dirname(os.path.abspath(__file__)), "xtb_conformer_cache.pkl")
            )
        except Exception:
            pass
    _xtb_auto = None
    for _p in _XTB_DEFAULT_PATHS:
        if os.path.isfile(_p):
            _xtb_auto = _p
            break

    print("=" * 60)
    print("  SELECT CONFORMER EMBEDDINGS")
    print("=" * 60)
    print("  [1] xTB conformer cache  (GFN2-xTB optimised geometries)")
    if _xtb_auto:
        print(f"      Auto-detected: {_xtb_auto}")
    else:
        print(f"      (you will be asked for the path)")
    print("  [2] Build fresh ETKDG + MMFF94s cache  (default RDKit pipeline)")
    print("  [3] Provide a custom .pkl cache path")
    print("=" * 60)
    _choice = input("  Your choice [1/2/3]: ").strip()

    USE_XTB = False   # flag to prevent fallback to MMFF94s when user chose xTB

    if _choice == "1":
        USE_XTB = True
        if _xtb_auto:
            CACHE_PATH = _xtb_auto
            print(f"  ✓ Using auto-detected xTB cache: {CACHE_PATH}")
        else:
            _xtb_path = input("  Enter full path to xTB .pkl cache: ").strip().strip('"').strip("'")
            if _xtb_path and os.path.isfile(_xtb_path):
                CACHE_PATH = _xtb_path
                print(f"  ✓ Using xTB cache: {CACHE_PATH}")
            else:
                raise FileNotFoundError(
                    f"xTB cache not found at '{_xtb_path}'.\n"
                    f"  Build it first with: python conf/xtb_conformer_cache_builder_local.py\n"
                    f"  Or choose option [2] to use the default RDKit pipeline.")
    elif _choice == "3":
        _custom = input("  Enter full path to .pkl cache: ").strip().strip('"').strip("'")
        if _custom and os.path.isfile(_custom):
            CACHE_PATH = _custom
            print(f"  ✓ Using custom cache: {CACHE_PATH}")
        else:
            raise FileNotFoundError(f"Cache file not found at '{_custom}'.")
    else:
        # Default: option 2 — build fresh ETKDG+MMFF94s
        CACHE_PATH = f"{SAVE_DIR}/conformer_cache.pkl"
        print(f"  → Will use/build ETKDG+MMFF94s cache at: {CACHE_PATH}")
    print()

    # ── 17.1  Load SDF ─────────────────────────────────────────────────────────
    print("Loading SDF ...")
    df = PandasTools.LoadSDF(SDF_PATH, embedProps=True, molColName="Molecule")
    df["Formula"]   = df["Molecule"].apply(
        lambda m: CalcMolFormula(m) if m is not None else None)
    df["parsed_1h"] = df["Spectrum 1H 0"].apply(parse_nmr_string)
    HAS_13C  = "Spectrum 13C 0" in df.columns
    # IMPORTANT: capture original SDF row indices BEFORE reset_index.
    # The xTB cache may use these original indices as keys.
    _df_filtered = df.dropna(subset=["parsed_1h"])
    _orig_sdf_indices = _df_filtered.index.tolist()   # e.g. [0,1,3,5,...] with gaps
    df_clean = _df_filtered.reset_index(drop=True)    # now 0..N-1 sequential
    print(f"Clean rows: {len(df_clean)}  |  13C available: {HAS_13C}")
    print(f"  Original SDF index range: {min(_orig_sdf_indices)}..{max(_orig_sdf_indices)}  "
          f"(N_gaps = {max(_orig_sdf_indices) - min(_orig_sdf_indices) + 1 - len(_orig_sdf_indices)})")

    # ── 17.2  Conformer cache ───────────────────────────────────────────────────
    conf_cache = None
    if os.path.isfile(CACHE_PATH):
        conf_cache = load_conformer_cache(CACHE_PATH)

    if conf_cache is None:
        if USE_XTB:
            # User explicitly chose xTB — do NOT silently fall back to MMFF94s
            raise RuntimeError(
                f"Failed to load xTB conformer cache from '{CACHE_PATH}'.\n"
                f"  This usually means the .pkl was built with a different RDKit version.\n"
                f"  Fix options:\n"
                f"    1. Rebuild the xTB cache with your current RDKit:\n"
                f"       python conf/xtb_conformer_cache_builder_local.py\n"
                f"    2. Or choose option [2] (ETKDG+MMFF94s) when prompted.\n"
                f"  The code will NOT silently fall back to MMFF94s when you chose xTB.")
        else:
            # Build fresh ETKDG+MMFF94s cache
            REBUILD_PATH = f"{SAVE_DIR}/conformer_cache.pkl"
            print(f"\n  → Building conformer cache at: {REBUILD_PATH}")
            if os.path.isfile(REBUILD_PATH) and REBUILD_PATH != CACHE_PATH:
                os.remove(REBUILD_PATH)
            build_conformer_cache(df_clean, REBUILD_PATH)
            conf_cache = load_conformer_cache(REBUILD_PATH)
            if conf_cache is None:
                raise RuntimeError("Failed to build and load conformer cache. Cannot continue.")

    # ── Validate cache: check that sample entries actually have conformers ──
    _n_checked, _n_with_conf = 0, 0
    for _ci in list(conf_cache.keys())[:50]:
        _mol = conf_cache[_ci]
        _n_checked += 1
        if _mol is not None and _mol.GetNumConformers() > 0:
            _n_with_conf += 1
    _pct = 100 * _n_with_conf / max(_n_checked, 1)
    _cache_type = "xTB" if USE_XTB else "ETKDG+MMFF94s"
    print(f"  Cache validation ({_cache_type}): {_n_with_conf}/{_n_checked} "
          f"sampled entries have conformers ({_pct:.0f}%)")
    if _n_with_conf == 0:
        raise RuntimeError(
            f"Cache at '{CACHE_PATH}' has no valid conformer entries.\n"
            f"  The .pkl file may be corrupted or from an incompatible RDKit version.")
    print(f"  ✓ Conformer cache ready ({len(conf_cache)} entries, type={_cache_type})")

    # ── Remap cache keys using Chemical Structure to prevent any index mismatches ──
    # To be 100% robust against differences in index conventions, file ordering,
    # or row filtering between different environments, we map cache entries to
    # the dataset using canonical SMILES structure matching. This completely
    # avoids index mismatches and IndexError anomalies.
    print("\nMatching cache to dataset molecules using Chemical Structure (SMILES)...")
    _t_start = time.time()

    def _get_clean_smiles(mol, isomeric=True):
        if mol is None:
            return None
        try:
            mol_no_h = Chem.RemoveHs(mol)
            return Chem.MolToSmiles(mol_no_h, canonical=True, isomericSmiles=isomeric)
        except Exception:
            return None

    _cache_isomeric = {}
    _cache_flat = {}  # fallback: non-isomeric SMILES
    for _k, _mol in conf_cache.items():
        if _mol is not None and _mol.GetNumConformers() > 0:
            _s_iso = _get_clean_smiles(_mol, isomeric=True)
            if _s_iso:
                _cache_isomeric[_s_iso] = _mol
            _s_flat = _get_clean_smiles(_mol, isomeric=False)
            if _s_flat:
                _cache_flat[_s_flat] = _mol
            
    _remapped_cache = {}
    _n_remapped = 0
    _n_fallback_flat = 0
    _n_missing = 0

    for _seq_idx, _row in df_clean.iterrows():
        _mol_raw = _row["Molecule"]
        if _mol_raw is not None:
            _s_iso = _get_clean_smiles(_mol_raw, isomeric=True)
            _s_flat = _get_clean_smiles(_mol_raw, isomeric=False)
        
            if _s_iso in _cache_isomeric:
                _remapped_cache[_seq_idx] = _cache_isomeric[_s_iso]
                _n_remapped += 1
            elif _s_flat in _cache_flat:
                _remapped_cache[_seq_idx] = _cache_flat[_s_flat]
                _n_fallback_flat += 1
            else:
                _remapped_cache[_seq_idx] = None
                _n_missing += 1
        else:
            _remapped_cache[_seq_idx] = None
            _n_missing += 1
        
    conf_cache = _remapped_cache
    print(f"  ✓ SMILES matching complete in {time.time() - _t_start:.2f}s")
    print(f"  ✓ Successfully mapped {_n_remapped + _n_fallback_flat}/{len(df_clean)} molecules "
          f"({100*(_n_remapped + _n_fallback_flat)/len(df_clean):.1f}%)")
    if _n_fallback_flat > 0:
        print(f"      - {_n_fallback_flat} molecules matched via non-isomeric SMILES fallback")
    if _n_missing > 0:
        print(f"  ⚠ {_n_missing} molecules had no cached conformer (will build ETKDG on-the-fly)")

    # ── 17.3  Dataset + splits ─────────────────────────────────────────────────
    print("\nBuilding full dataset ...")
    nmr_dataset = NMRDataset3D(df_clean, conf_cache)
    train_idxs, val_idxs, test_idxs = scaffold_split(df_clean)

    # ── 17.4  Dataset statistics table ─────────────────────────────────────────
    all_shifts = print_dataset_stats(
        df_clean, train_idxs, val_idxs, test_idxs, nmr_dataset)

    # ── 17.4b  Ask user for Scratch vs Resume ─────────────────────────────────
    CHECKPOINT_DIR = os.path.join(SAVE_DIR, "checkpoints")

    resume_mode = False
    pipeline_progress = {}

    print("=" * 60)
    print("  TRAINING MODE")
    print("=" * 60)
    print("  [1] Train from scratch  (deletes any existing checkpoints)")
    print("  [2] Resume training     (loads state and continues)")
    print("=" * 60)
    _res_choice = input("  Your choice [1/2]: ").strip()

    if _res_choice == "2":
        resume_mode = True
        while True:
            prompt_dir = input(f"  Enter checkpoint file or directory path (press Enter for default '{CHECKPOINT_DIR}'): ").strip().strip('"').strip("'")
            load_dir = prompt_dir if prompt_dir else CHECKPOINT_DIR

            try:
                if os.path.abspath(load_dir) != os.path.abspath(CHECKPOINT_DIR):
                    print(f"  -> Importing checkpoints from '{load_dir}'...")
                    if os.path.isdir(CHECKPOINT_DIR):
                        shutil.rmtree(CHECKPOINT_DIR)
                    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
                imported = import_resume_source(load_dir, CHECKPOINT_DIR, SAVE_DIR)
                _print_resume_import_summary(imported, CHECKPOINT_DIR, SAVE_DIR)
                if not os.path.isfile(os.path.join(CHECKPOINT_DIR, "pipeline_progress.json")):
                    save_pipeline_progress(CHECKPOINT_DIR, {})
                    print("  NOTE: No pipeline_progress.json found; progress will be reconstructed from checkpoint files.")
                load_dir = CHECKPOINT_DIR
            except Exception as exc:
                print(f"  WARNING: {exc}")
                print("    Please provide a valid checkpoint file or directory to resume.")
                continue
        
            prog_file = os.path.join(load_dir, "pipeline_progress.json")
            if os.path.isfile(prog_file):
                if os.path.abspath(load_dir) != os.path.abspath(CHECKPOINT_DIR):
                    print(f"  → Copying checkpoints from '{load_dir}' to '{CHECKPOINT_DIR}'...")
                    if os.path.isdir(CHECKPOINT_DIR):
                        shutil.rmtree(CHECKPOINT_DIR)
                    shutil.copytree(load_dir, CHECKPOINT_DIR)
            
                pipeline_progress = load_pipeline_progress(CHECKPOINT_DIR)
                print("  ✓ Checkpoints loaded successfully. Resuming training...")
                break
            else:
                print(f"  ⚠ No checkpoints found at '{load_dir}' (missing pipeline_progress.json).")
                print("    Please provide a valid directory path to resume.")
    else:
        if os.path.isdir(CHECKPOINT_DIR):
            print("  → Deleting existing local checkpoints to start fresh...")
            shutil.rmtree(CHECKPOINT_DIR)
        os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    # ── 17.5  Multi-seed training (full model) ─────────────────────────────────
    if resume_mode and pipeline_progress.get("full_training_complete"):
        print("\n  ✓ Full model training already completed. Loading results...")
        full_results = pipeline_progress["full_results"]
    else:
        full_results = train_multiseed(
            nmr_dataset, train_idxs, val_idxs, test_idxs, DEVICE,
            seeds=SEEDS, epochs=100, patience=25, save_dir=SAVE_DIR, tag="full",
            model_factory=ShiftGATv3, resume=resume_mode, checkpoint_dir=CHECKPOINT_DIR)
    
        pipeline_progress["full_training_complete"] = True
        pipeline_progress["full_results"] = full_results
        save_pipeline_progress(CHECKPOINT_DIR, pipeline_progress)

    baseline_mae = full_results["mae_1h_mean"]
    baseline_std = full_results["mae_1h_std"]
    baseline_r2  = full_results["r2_1h_mean"]

    # ── 17.6  Load best seed model for analysis ─────────────────────────────────
    # Use the seed with the median MAE for all subsequent plots/analysis
    best_seed_idx = int(np.argmin(np.abs(
        np.array(full_results["mae_1h"]) - baseline_mae)))
    best_seed = SEEDS[best_seed_idx]
    best_path = f"{SAVE_DIR}/shiftgat_full_seed{best_seed}.pt"
    model = ShiftGATv3().to(DEVICE)
    _load_model_weights_flexible(model, best_path, DEVICE, strict=False)

    test_loader = DataLoader(nmr_dataset[test_idxs], batch_size=32,
                             shuffle=False, num_workers=0, pin_memory=True)
    _, _, p1h, t1h   = evaluate(model, test_loader, DEVICE, "1h")
    _, _, p13c, t13c = evaluate(model, test_loader, DEVICE, "13c")

    te1_mae = mean_absolute_error(t1h,  p1h)
    te1_r2  = r2_score(t1h, p1h)

    print(f"\n{'═'*60}")
    print(f"  FINAL TEST RESULTS (seed {best_seed})")
    print(f"  1H   MAE : {baseline_mae:.4f} ± {baseline_std:.4f} ppm")
    print(f"  1H   R²  : {full_results['r2_1h_mean']:.4f} ± {full_results['r2_1h_std']:.4f}")
    if not math.isnan(full_results["mae_13c_mean"]):
        print(f"  13C  MAE : {full_results['mae_13c_mean']:.4f} ± {full_results['mae_13c_std']:.4f} ppm")
        print(f"  13C  R²  : {full_results['r2_13c_mean']:.4f} ± {full_results['r2_13c_std']:.4f}")
    print(f"{'═'*60}")

    # ── 17.7  Comparison table (populated with literature + naive baseline) ────
    print_comparison_table(
        baseline_mae, baseline_r2, baseline_std,
        df_clean=df_clean, train_idxs=train_idxs, test_idxs=test_idxs,
        shiftgat_13c_mae=full_results.get("mae_13c_mean"),
        shiftgat_13c_r2=full_results.get("r2_13c_mean"),
        shiftgat_13c_std=full_results.get("mae_13c_std"))

    # ── 17.8  Valid ablation study ──────────────────────────────────────────────
    if resume_mode and pipeline_progress.get("ablation_complete"):
        print("\n  ✓ Ablation study already completed. Loading results...")
        ablation_rows = pipeline_progress["ablation_rows"]
    else:
        ablation_rows = run_ablation_study(
            df_clean, conf_cache, train_idxs, val_idxs, test_idxs,
            DEVICE, SAVE_DIR, baseline_mae, seeds=SEEDS,
            full_dataset=nmr_dataset, resume=resume_mode, checkpoint_dir=CHECKPOINT_DIR)
    
        pipeline_progress["ablation_complete"] = True
        pipeline_progress["ablation_rows"] = ablation_rows
        save_pipeline_progress(CHECKPOINT_DIR, pipeline_progress)

    with open(f"{SAVE_DIR}/ablation_results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Configuration", "MAE_ppm", "Std_ppm", "Delta_MAE_ppm"])
        w.writerows(ablation_rows)
    print(f"\n  Saved ablation table → '{SAVE_DIR}/ablation_results.csv'")

    # ── 17.9  Per-environment breakdown ────────────────────────────────────────
    env_results = per_environment_mae(
        model, test_loader, df_clean, test_idxs, conf_cache, DEVICE)

    # ── 17.9b  3D gain by environment (W3 fix) ──────────────────────────────
    # Load the −3D ablation model that was saved by run_ablation_study above.
    # This shows whether the 3D benefit is larger for ring-current-sensitive
    # environments (aryl/vinyl, aldehyde) than the pooled +0.031 ppm suggests.
    no3d_path = f"{SAVE_DIR}/abl_hyb0_arom0_ring0_3d1_seed{SEEDS[0]}.pt"
    if os.path.exists(no3d_path):
        no3d_model = ShiftGATv3().to(DEVICE)
        _load_model_weights_flexible(no3d_model, no3d_path, DEVICE, strict=False)
        per_environment_3d_gain(
            model, no3d_model, df_clean, test_idxs, conf_cache, DEVICE)
    else:
        print(f"\n  ⚠  −3D ablation checkpoint not found at '{no3d_path}'.")
        print(f"     Run ablation study first to generate it.")

    # ── 17.9c  Flexibility analysis (W5 fix) ────────────────────────────────
    analyze_flexibility(model, df_clean, test_idxs, conf_cache, DEVICE, SAVE_DIR)

    # ── 17.10  Inference timing ─────────────────────────────────────────────────
    timing_rows = measure_inference_time(
        model, nmr_dataset, test_idxs, DEVICE, SAVE_DIR)
    timing_by_batch = {row["batch_size"]: row for row in timing_rows}
    timing_b1 = timing_by_batch.get(1)
    timing_b200 = timing_by_batch.get(200)

    # ── 17.11  Figures ──────────────────────────────────────────────────────────
    print(f"\n{'═'*60}\n  SAVING FIGURES\n{'═'*60}")

    # Fig 1: Training curve (reconstructed from the best seed checkpoint history)
    try:
        best_seed_ckpt = load_latest_checkpoint(CHECKPOINT_DIR, "full", best_seed, DEVICE)
        if best_seed_ckpt is not None and "training_history" in best_seed_ckpt:
            hist = best_seed_ckpt["training_history"]
            if hist and "epoch" in hist and len(hist["epoch"]) > 0:
                fig, ax1 = plt.subplots(figsize=(10, 5))
                color = 'tab:red'
                ax1.set_xlabel('Epoch', fontsize=12)
                ax1.set_ylabel('Loss (Huber)', color=color, fontsize=12)
                ax1.plot(hist["epoch"], hist["loss"], color=color, label="Train Loss", lw=2)
                ax1.tick_params(axis='y', labelcolor=color)
            
                ax2 = ax1.twinx()
                color = 'tab:blue'
                ax2.set_ylabel('Val MAE (¹H ppm)', color=color, fontsize=12)
                ax2.plot(hist["epoch"], hist["val_mae"], color=color, linestyle="--", label="Val MAE", lw=2)
                ax2.tick_params(axis='y', labelcolor=color)
            
                plt.title(f"Training History (Best Seed {best_seed})", fontsize=14, fontweight="bold")
                fig.tight_layout()
                _savefig(SAVE_DIR, "fig1_training_curve.png")
                print(f"  ✓ Reconstructed and saved training curve → '{SAVE_DIR}/fig1_training_curve.png'")
    except Exception as e:
        print(f"  ⚠ Could not generate Figure 1 training curve: {e}")

    # Fig 2: Parity — 1H  (with negative-shift outlier annotation)
    fig, ax = plt.subplots(figsize=(8, 8))
    mn, mx  = min(t1h.min(), p1h.min()), max(t1h.max(), p1h.max())
    ax.scatter(t1h, p1h, alpha=0.2, s=4, c="royalblue", rasterized=True)
    ax.plot([mn, mx], [mn, mx], "r--", lw=2, label="Perfect prediction")

    # Annotate negative-shift outliers (δ < 0 ppm region)
    neg_mask = t1h < 0
    n_neg    = neg_mask.sum()
    if n_neg > 0:
        neg_mae = np.mean(np.abs(p1h[neg_mask] - t1h[neg_mask]))
        ax.axvspan(mn, 0, alpha=0.06, color="orange", zorder=0)
        ax.annotate(
            f"δ < 0 region: {n_neg} points, MAE = {neg_mae:.3f} ppm\n"
            f"(shielded protons: metal hydrides, cyclopropane,\n"
            f" ring-current effects — underrepresented in training)",
            xy=(min(t1h[neg_mask].mean(), -0.5), p1h[neg_mask].mean()),
            xytext=(0.03, 0.15), textcoords="axes fraction",
            fontsize=9, color="darkorange", style="italic",
            arrowprops=dict(arrowstyle="->", color="darkorange", lw=1),
            bbox=dict(boxstyle="round,pad=0.3", fc="lightyellow",
                      ec="orange", alpha=0.85))

    ax.set_xlabel("Experimental ¹H shift (ppm)", fontsize=13)
    ax.set_ylabel("Predicted ¹H shift (ppm)",    fontsize=13)
    ax.set_title(
        f"Parity plot — ¹H\n"
        f"MAE = {baseline_mae:.4f} ± {baseline_std:.4f} ppm  |  "
        f"R² = {full_results['r2_1h_mean']:.4f} ± {full_results['r2_1h_std']:.4f}",
        fontsize=13, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _savefig(SAVE_DIR, "fig2_parity_1H.png")

    # Fig 3: Residuals — 1H
    res = p1h - t1h
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(res, bins=150, color="darkorange", edgecolor="black",
            linewidth=0.4, alpha=0.80)
    ax.axvline(0, color="black", linestyle="--", lw=1.5)
    ax.axvline( res.std(), color="red", linestyle=":", lw=1.5,
                label=f"+1σ = {res.std():.3f}")
    ax.axvline(-res.std(), color="red", linestyle=":", lw=1.5, label="−1σ")
    ax.set_xlabel("Prediction error (ppm)", fontsize=13)
    ax.set_ylabel("Count",                  fontsize=13)
    ax.set_title(f"Error distribution — ¹H\n"
                 f"Mean = {res.mean():.3f} ppm  |  Std = {res.std():.3f} ppm",
                 fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    _savefig(SAVE_DIR, "fig3_residuals_1H.png")

    # Fig 4: Parity — 13C
    if len(p13c) > 0:
        te3_mae = mean_absolute_error(t13c, p13c)
        te3_r2  = r2_score(t13c, p13c)
        fig, ax = plt.subplots(figsize=(8, 8))
        mn, mx  = min(t13c.min(), p13c.min()), max(t13c.max(), p13c.max())
        ax.scatter(t13c, p13c, alpha=0.2, s=4, c="seagreen", rasterized=True)
        ax.plot([mn, mx], [mn, mx], "r--", lw=2)
        ax.set_xlabel("Experimental ¹³C shift (ppm)", fontsize=13)
        ax.set_ylabel("Predicted ¹³C shift (ppm)",    fontsize=13)
        ax.set_title(
            f"Parity plot — ¹³C\n"
            f"MAE = {full_results['mae_13c_mean']:.4f} ± {full_results['mae_13c_std']:.4f} ppm  |  "
            f"R² = {full_results['r2_13c_mean']:.4f} ± {full_results['r2_13c_std']:.4f}",
            fontsize=13, fontweight="bold")
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        _savefig(SAVE_DIR, "fig4_parity_13C.png")

    # Fig 5: t-SNE with cluster validation
    tsne_xy, env_labels, clusters = tsne_with_validation(
        model, test_loader, DEVICE, df_clean, test_idxs, conf_cache, SAVE_DIR)

    # Fig 7: Error CDF
    plot_error_cdf(p1h, t1h, SAVE_DIR)

    # Fig 8: MAE vs molecule size
    plot_mae_vs_mol_size(model, nmr_dataset, test_idxs, DEVICE, SAVE_DIR)

    # ── 17.12  Summary (always includes ¹³C) ───────────────────────────────────
    print(f"\n{'═'*60}")
    print(f"  SUMMARY FOR PAPER")
    print(f"{'═'*60}")
    print(f"  Model          : ShiftGATv3 (3D-aware GATv2 baseline)")
    print(f"  Claim          : No new architecture/theory claimed")
    print(f"  Dataset        : NMRShiftDB2 (scaffold split)")
    print(f"  Seeds          : {SEEDS}")
    print(f"  ¹H  MAE        : {baseline_mae:.4f} ± {baseline_std:.4f} ppm")
    print(f"  ¹H  R²         : {full_results['r2_1h_mean']:.4f} ± {full_results['r2_1h_std']:.4f}")
    if not math.isnan(full_results['mae_13c_mean']):
        print(f"  ¹³C MAE        : {full_results['mae_13c_mean']:.4f} ± {full_results['mae_13c_std']:.4f} ppm")
        print(f"  ¹³C R²         : {full_results['r2_13c_mean']:.4f} ± {full_results['r2_13c_std']:.4f}")
    else:
        print(f"  ¹³C             : No ¹³C labels in dataset")
    if timing_b1 is not None:
        print(f"  Inference b=1 : {timing_b1['median_us_per_molecule']:.1f} us/molecule "
              f"(median forward pass, {DEVICE})")
    if timing_b200 is not None:
        print(f"  Inference b=200: {timing_b200['median_us_per_molecule']:.1f} us/molecule "
              f"({timing_b200['median_molecules_per_second']:.1f} mol/s)")
    print(f"{'═'*60}")
    print(f"\nOutputs saved to: {SAVE_DIR}")


if __name__ == "__main__":
    main()
