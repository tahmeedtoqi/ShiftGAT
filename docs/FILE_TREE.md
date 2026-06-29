# File Tree

Generated source bytecode directories such as `__pycache__/` are intentionally excluded.

```text
ShiftGAT/
|-- .gitignore
|-- README.md
|-- main.py
|-- requirements.txt
|-- shiftGat.py
|-- docs/
|   |-- API_REFERENCE.md
|   |-- ARCHITECTURE.md
|   |-- FILE_TREE.md
|   |-- MATHEMATICS.md
|   `-- RUNBOOK.md
`-- shiftgat/
    |-- __init__.py
    |-- common.py
    |-- analysis/
    |   |-- __init__.py
    |   |-- _environment_lookup_mol.py
    |   |-- _sync_if_cuda.py
    |   |-- analyze_flexibility.py
    |   |-- classify_environment.py
    |   |-- compute_cluster_purity.py
    |   |-- compute_naive_baseline.py
    |   |-- explain_prediction.py
    |   |-- measure_inference_time.py
    |   |-- per_environment_3d_gain.py
    |   |-- per_environment_mae.py
    |   |-- print_comparison_table.py
    |   |-- print_dataset_stats.py
    |   `-- tsne_with_validation.py
    |-- checkpoints/
    |   |-- __init__.py
    |   |-- _cleanup_old_checkpoints.py
    |   |-- _copy_file_if_needed.py
    |   |-- _ensure_ckpt_subdir.py
    |   |-- _import_single_resume_checkpoint.py
    |   |-- _is_checkpoint_file.py
    |   |-- _load_model_weights_flexible.py
    |   |-- _normalize_state_dict_keys.py
    |   |-- _parse_best_weight_name.py
    |   |-- _parse_epoch_checkpoint_name.py
    |   |-- _print_resume_import_summary.py
    |   |-- _read_json.py
    |   |-- _safe_int.py
    |   |-- _safe_torch_load.py
    |   |-- _state_dict_from_payload.py
    |   |-- _to_json_serializable.py
    |   |-- _write_json.py
    |   |-- get_seed_completion.py
    |   |-- import_resume_source.py
    |   |-- load_ablation_status.py
    |   |-- load_latest_checkpoint.py
    |   |-- load_pipeline_progress.py
    |   |-- mark_seed_complete.py
    |   |-- save_ablation_status.py
    |   |-- save_checkpoint.py
    |   |-- save_checkpoint_progress_json.py
    |   `-- save_pipeline_progress.py
    |-- config/
    |   `-- __init__.py
    |-- conformer_cache/
    |   |-- __init__.py
    |   |-- _embed_one.py
    |   |-- build_conformer_cache.py
    |   `-- load_conformer_cache.py
    |-- data/
    |   |-- __init__.py
    |   |-- NMRDataset3D.py
    |   |-- NMRGraphData.py
    |   `-- parse_nmr_string.py
    |-- experiments/
    |   |-- __init__.py
    |   |-- run_ablation_study.py
    |   `-- train_ablation_variant.py
    |-- features/
    |   |-- __init__.py
    |   |-- _angle.py
    |   |-- _dihedral.py
    |   |-- _ring_current_bias.py
    |   |-- geo_feats.py
    |   |-- get_atom_features.py
    |   |-- get_bond_topo.py
    |   |-- one_hot.py
    |   `-- rbf.py
    |-- models/
    |   |-- __init__.py
    |   |-- EquivariantAttentionLayer.py
    |   |-- ShiftGATv3.py
    |   |-- ShiftGATv3_NoEdgeUpdate.py
    |   |-- ShiftGATv3_NoGlobalCtx.py
    |   |-- SimpleGCNBaseline.py
    |   |-- _mlp.py
    |   `-- compute_local_frames.py
    |-- pipeline/
    |   |-- __init__.py
    |   `-- run_pipeline.py
    |-- plots/
    |   |-- __init__.py
    |   |-- _bootstrap_mae_ci.py
    |   |-- _savefig.py
    |   |-- plot_error_cdf.py
    |   `-- plot_mae_vs_mol_size.py
    |-- splits/
    |   |-- __init__.py
    |   |-- random_split.py
    |   |-- run_split_baseline_experiment.py
    |   `-- scaffold_split.py
    `-- training/
        |-- __init__.py
        |-- _print_status.py
        |-- _progress_bar.py
        |-- compute_loss.py
        |-- evaluate.py
        |-- set_seed.py
        |-- train_epoch.py
        `-- train_multiseed.py
```
