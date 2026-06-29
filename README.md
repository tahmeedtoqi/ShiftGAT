# ShiftGAT

ShiftGAT is a 3D-aware graph neural network pipeline for predicting NMR chemical shifts from molecular structure. The repository has been refactored from a monolithic `shiftGat.py` script into a modular Python package while preserving the original training, evaluation, ablation, and analysis workflow.

## What This Code Does

The pipeline loads molecules and NMR labels from an SDF dataset, constructs 3D molecular graphs with atom, bond, ring, and conformer geometry features, trains a multi-seed ShiftGATv3 model, evaluates 1H and 13C shift prediction performance, runs ablations, and produces diagnostic analyses such as per-environment MAE, t-SNE clustering, inference timing, and plotting.

## Entry Points

- `main.py`: primary production entrypoint.
- `shiftGat.py`: compatibility launcher for the original filename.
- `shiftgat/pipeline/run_pipeline.py`: callable pipeline implementation exposed as `main()`.

Run with:

```bash
python main.py
```

The current pipeline keeps the original Kaggle-oriented defaults:

```python
SDF_PATH = "/kaggle/input/shiftgat-1/nmrshiftdb2withsignals.sd"
SAVE_DIR = "/kaggle/working"
```

Change those values in `shiftgat/pipeline/run_pipeline.py` when running outside Kaggle.

## Installation

```bash
pip install -r requirements.txt
```

Core dependencies include PyTorch, PyTorch Geometric, torch-scatter, RDKit, pandas, numpy, scikit-learn, tqdm, and matplotlib.

## Documentation Map

- [File Tree](docs/FILE_TREE.md): full source tree and module grouping.
- [Architecture](docs/ARCHITECTURE.md): pipeline flow and subsystem responsibilities.
- [Mathematics](docs/MATHEMATICS.md): graph construction, geometry, attention, loss, metrics, and analysis equations.
- [API Reference](docs/API_REFERENCE.md): documentation for every source file.
- [Runbook](docs/RUNBOOK.md): setup, execution, checkpoints, resume behavior, and operational notes.

## Package Layout

```text
shiftgat/
  analysis/         Diagnostics, interpretability, environment metrics, timing.
  checkpoints/      Checkpoint save/load, resume import, progress JSON.
  conformer_cache/  RDKit conformer embedding and cache loading.
  data/             PyTorch Geometric data objects and dataset construction.
  experiments/      Ablation orchestration.
  features/         Atom, bond, radial, angle, dihedral, and ring-current features.
  models/           ShiftGATv3, equivariant attention, and baselines.
  pipeline/         End-to-end runnable workflow.
  plots/            Plot helpers and diagnostics.
  splits/           Scaffold/random splits and split baseline experiment.
  training/         Loss, train/eval loops, multi-seed training.
```

## Important Known Notes

- `ShiftGATv3_NoEdgeUpdate` and `ShiftGATv3_NoGlobalCtx` reference `ResGATBlock`, which is commented out in the inherited source. The current `run_ablation_study()` sets `arch_configs = []`, so those classes are documented as inherited inactive ablation variants.
- Importing the package requires the scientific stack in `requirements.txt`; a minimal bundled Python without matplotlib or PyTorch Geometric will fail import before reaching model code.
- The original notebook-style `!pip install ...` lines were removed from executable Python and represented through `requirements.txt`.
