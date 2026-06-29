# Architecture

## System Overview

ShiftGAT is organized as a batch-oriented PyTorch Geometric pipeline:

1. Load molecular records from SDF.
2. Parse NMR labels from string properties.
3. Load or build conformer cache.
4. Convert molecules into graph objects.
5. Split by scaffold for generalization testing.
6. Train ShiftGATv3 across multiple seeds.
7. Save checkpoints, progress JSON, best weights, and diagnostics.
8. Evaluate, ablate, compare, and plot.

## Runtime Flow

```mermaid
flowchart TD
    A[main.py] --> B[shiftgat.pipeline.run_pipeline.main]
    B --> C[Load SDF with RDKit PandasTools]
    C --> D[parse_nmr_string]
    D --> E[Load or build conformer cache]
    E --> F[NMRDataset3D]
    F --> G[scaffold_split]
    G --> H[train_multiseed]
    H --> I[ShiftGATv3]
    I --> J[evaluate]
    J --> K[analysis and plots]
    H --> L[checkpoint JSON and weights]
```

## Graph Data Model

`NMRDataset3D.get()` emits `NMRGraphData`, a PyTorch Geometric `Data` subclass. Each graph contains:

- `x`: atom feature matrix, shape `[num_atoms, 55]`.
- `pos`: 3D coordinates, shape `[num_atoms, 3]`.
- `edge_index`: directed atom-atom bond graph, shape `[2, num_edges]`.
- `edge_attr`: bond topology features, shape `[num_edges, 7]`.
- `ring_x`: ring super-node features, shape `[num_rings, 2]`.
- `edge_index_a2r`: atom-to-ring bipartite edges.
- `edge_index_r2a`: ring-to-atom bipartite edges.
- `ring_physics_bias`: McConnell-style ring-current scalar per atom-ring edge.
- `y_1h`, `mask_1h`: 1H labels and valid-label mask.
- `y_13c`, `mask_13c`: 13C labels and valid-label mask.

`NMRGraphData.__inc__()` defines custom batching increments for bipartite atom-ring edge indices.

## Model Architecture

`ShiftGATv3` has four main stages:

1. Atom and ring projection into a common hidden space.
2. Repeated equivariant atom-atom attention layers.
3. Hierarchical atom-ring communication with GRU updates.
4. Global context concatenation and separate 1H/13C prediction heads.

The atom-ring stage lets aromatic systems and ring current information affect atom embeddings without collapsing the molecular graph into only pairwise bonds.

## Training Architecture

`train_multiseed()` is the orchestration layer. It sets seeds, creates loaders, constructs models, resumes checkpoints if requested, trains with early stopping, evaluates on validation/test splits, saves progress, and aggregates mean/std metrics over seeds.

`train_epoch()` performs mixed precision training when CUDA is available. `compute_loss()` combines masked 1H and 13C Huber losses.

## Checkpoint Architecture

Checkpointing is split into weight files and JSON metadata:

- periodic epoch checkpoints for resume,
- best model weights per seed,
- per-seed progress JSON,
- pipeline progress JSON,
- ablation status JSON.

Flexible checkpoint loading normalizes state dict prefixes and supports importing external resume sources.

## Analysis Architecture

Analysis modules are intentionally independent of training. They consume trained models, datasets, split indices, conformer cache, and prediction outputs. This keeps scientific reporting reproducible without modifying core training code.

## Data Assumptions

The pipeline expects SDF columns equivalent to:

- `Molecule`: RDKit molecule object after `PandasTools.LoadSDF`.
- `Spectrum 1H 0`: 1H labels encoded as pipe-separated signal strings.
- `Spectrum 13C 0`: optional 13C labels in the same style.

The parser expects each signal to contain at least three semicolon-separated fields where field 0 is shift and field 2 is atom index.
