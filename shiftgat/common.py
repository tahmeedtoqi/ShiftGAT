"""Shared imports, constants, and top-level runtime setup for ShiftGAT."""
"""
ShiftGATv3 — Reviewer-Fixed Version (v3.1)
============================================

Fixes vs the submitted draft (addressing reviewer fatal/major issues):

  FIX R1 — ABLATION STUDY (FATAL)
    Old: zeroed feature slices at inference time on a trained model.
    New: train_ablation_variant() retrains a fresh model from scratch
         for each configuration. Ablation results are now valid.

  FIX R2 — MULTI-SEED TRAINING (MAJOR)
    All headline metrics are reported as mean ± std across 3 seeds.
    train_multiseed() wraps the training loop.

  FIX R3 — t-SNE CLUSTER VALIDATION (FATAL, v3.1 REVISED)
    Clusters are now labelled by CHEMICAL ENVIRONMENT (alkyl, aryl/vinyl,
    aldehyde, heteroatom-adj), not raw element type.  This is more
    scientifically meaningful: the model should learn chemical environments,
    not merely recover atom identity.  Element-level purity is still
    reported for reference.

  FIX R4 — PER-ENVIRONMENT ERROR BREAKDOWN (MAJOR)
    classify_environment() assigns each ¹H-bearing heavy atom to one of:
    alkyl C–H, vinyl/aryl C–H, aldehyde C–H, heteroatom-adjacent C–H, other.
    MAE is reported per environment.

  FIX R5 — DATASET STATISTICS TABLE (MAJOR)
    print_dataset_stats() prints train/val/test sizes, shift distribution
    (mean, std, min, max, percentiles), molecule size distribution.

  FIX R6 — INFERENCE TIMING (MINOR)
    measure_inference_time() reports batch-aware forward-pass latency and
    throughput for batch sizes 1, 32, and 200.

  FIX R7 — EXTRA DIAGNOSTIC PLOTS (MINOR, v3.1 REVISED)
    Fig 7: Error CDF (% predictions within ±X ppm)
    Fig 8: MAE vs molecule size — now with bootstrap 95% CI error bars
           and n-threshold to grey out unreliable bins (n < 10)

  FIX R8 — PARITY PLOT OUTLIERS (NEW in v3.1)
    Negative-shift outliers (δ < 0 ppm) are explicitly annotated in the
    parity plot with their count, MAE, and likely chemical origin
    (shielded protons, ring-current effects, metal hydrides).

  FIX R9 — COMPARISON TABLE (MAJOR, v3.1 REVISED — addresses W2)
    print_comparison_table() now includes 10+ methods across 4 categories:
      • FP/ML: HOSE-code, ACD/NMR, IMPRESSION (Gerrard 2020), Jonas 2019
      • 2D GNN: GNN-NMR (Kwon 2020)
      • 3D GNN: 3D-MGNN (Yang 2021), DimeNet++*, SphereNet*, GemNet*
      • Transformer: ChemBERTa*
    Methods marked * lack published NMRShiftDB2 ¹H results — this is
    explicitly stated.  The table header says "We do NOT claim SOTA."
    A naive mean baseline is computed on our exact scaffold split.
    Five numbered caveats address split differences, commercial tools,
    and the need for fair re-evaluation.

  FIX R10 — ¹³C RESULTS REPORTED (MAJOR, NEW in v3.1)
    ¹³C MAE and R² are now always reported in the summary, comparison
    table, and final print block.  The code always computed them —
    this version ensures they appear in the paper output.

  FIX R11 — CLAIM HYGIENE
    Removed "DFT-level accuracy" and "milliseconds" language from all
    print statements. These claims require data we do not have.

  FIX R12 — TITLE
    Renamed everywhere to "3D-Aware" to match the actual method.
    "Topological Feature Learning" was incorrect given ETKDG+RBF+dihedral.
"""

# ── 0. ENVIRONMENT ──────────────────────────────────────────────────────────────
# Dependencies: torch_geometric, rdkit-pypi, tqdm
# !pip install torch_geometric rdkit-pypi tqdm torch_scatter
# !pip install --upgrade rdkit

import os, math, random, warnings, pickle, multiprocessing, time, csv, sys, json, re
import shutil
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Linear, LayerNorm, Dropout

from torch_geometric.nn import GATv2Conv, GCNConv, global_mean_pool
from torch_geometric.data import Data, Dataset
from torch_geometric.loader import DataLoader

from rdkit import Chem, RDLogger
from rdkit.Chem import PandasTools, AllChem, rdchem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from rdkit.Chem.Scaffolds import MurckoScaffold

from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from sklearn.metrics import r2_score, mean_absolute_error

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device : {DEVICE}")

CHECKPOINT_EVERY = 10   # Save full checkpoint every N epochs for Kaggle resume


# ═══════════════════════════════════════════════════════════════════════════════
# 1. FEATURE ENGINEERING
# ═══════════════════════════════════════════════════════════════════════════════







_RBF_MU    = np.linspace(0.5, 5.0, 20)
_RBF_SIGMA = _RBF_MU[1] - _RBF_MU[0]







# ─── Extension 1: McConnell / Johnson-Bovey Ring-Current Shielding Helper ─────






ATOM_FEAT_DIM = 55
BOND_FEAT_DIM = 31   # 7 topo + 20 RBF + 2 angle + 2 dihedral


# ═══════════════════════════════════════════════════════════════════════════════
# 2. CONFORMER PRE-CACHING  (unchanged from v3)
# ═══════════════════════════════════════════════════════════════════════════════







# ═══════════════════════════════════════════════════════════════════════════════
# 3. DATA PARSING
# ═══════════════════════════════════════════════════════════════════════════════



# ═══════════════════════════════════════════════════════════════════════════════
# 4. DATASET  — supports feature masking for valid ablation retraining NMRDataset3D
# ═══════════════════════════════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════════════════════════════
# 4. MODIFIED DATASET (WITH SUPER-NODES AND 3D COORDINATES)
# ═══════════════════════════════════════════════════════════════════════════════


# ═══════════════════════════════════════════════════════════════════════════════
# 5. MODEL  (v3.2 — upgraded architecture for competitive performance)
#    Changes vs v3: 6 layers (was 4), 128 hidden (was 64), 8 heads (was 4),
#    edge feature update, global context injection, deeper MLP heads,
#    ELU activation, pre-norm residual.
# ═══════════════════════════════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════════════════════════════
# 5a. CORE E(3) EQUIVARIANT ATTENTION MODULES
# ═══════════════════════════════════════════════════════════════════════════════


# ─── Extension 2: Gauge-Invariant Local Reference Frame Helper ────────────────


# class EdgeUpdate(nn.Module):
#     """Update edge features using source/target node embeddings + current edge."""
#     def __init__(self, node_dim, edge_dim, out_edge_dim):
#         super().__init__()
#         self.mlp = nn.Sequential(
#             Linear(2 * node_dim + edge_dim, out_edge_dim),
#             nn.ELU(),
#             LayerNorm(out_edge_dim),
#         )

#     def forward(self, x, edge_index, edge_attr):
#         src, dst = edge_index
#         inp = torch.cat([x[src], x[dst], edge_attr], dim=-1)
#         return self.mlp(inp)


# class ResGATBlock(nn.Module):
#     def __init__(self, in_dim, hidden_dim, heads, edge_dim, dropout=0.1,
#                  update_edges=False):
#         super().__init__()
#         out_dim   = hidden_dim * heads
#         self.pre_norm = LayerNorm(in_dim)
#         self.conv = GATv2Conv(in_dim, hidden_dim, heads=heads, concat=True,
#                               edge_dim=edge_dim, dropout=dropout,
#                               add_self_loops=True)
#         self.post_norm = LayerNorm(out_dim)
#         self.drop = Dropout(dropout)
#         self.proj = Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()
#         self.update_edges = update_edges
#         if update_edges:
#             self.edge_update = EdgeUpdate(out_dim, edge_dim, edge_dim)

#     def forward(self, x, edge_index, edge_attr):
#         h = self.pre_norm(x)
#         h = self.conv(h, edge_index, edge_attr).relu()
#         out = self.post_norm(h + self.proj(x))
#         if self.update_edges:
#             edge_attr = self.edge_update(out, edge_index, edge_attr)
#         return out, edge_attr

#     def forward_with_attn(self, x, edge_index, edge_attr):
#         h = self.pre_norm(x)
#         h_new, attn = self.conv(h, edge_index, edge_attr,
#                                 return_attention_weights=True)
#         out = self.post_norm(h_new.relu() + self.proj(x))
#         if self.update_edges:
#             edge_attr = self.edge_update(out, edge_index, edge_attr)
#         return out, edge_attr, attn




# ═══════════════════════════════════════════════════════════════════════════════
# 5b. FULL SOTA ARCHITECTURE (E3 TRANSFORMER + HIERARCHICAL CYCLES)
# ═══════════════════════════════════════════════════════════════════════════════



# ═══════════════════════════════════════════════════════════════════════════════
# 5b. ARCHITECTURAL ABLATION VARIANTS  (addresses FATAL W1)
#
#     The two variants below are required to validate contributions (i) and (ii).
#     They must be retrained from scratch — not zeroed at inference time.
#
#     ShiftGATv3_NoEdgeUpdate  — disables the interleaved EdgeUpdate MLP
#                                (update_edges=False for every ResGATBlock).
#                                If the full model beats this by <0.02 ppm,
#                                the edge-update claim is not validated.
#
#     ShiftGATv3_NoGlobalCtx   — removes the global mean-pool → concat step.
#                                The prediction heads now take mdim inputs
#                                (not mdim*2). Same training budget.
#                                If the full model beats this by <0.02 ppm,
#                                the global-context claim is not validated.
# ═══════════════════════════════════════════════════════════════════════════════







# ═══════════════════════════════════════════════════════════════════════════════
# 6. TRAINING UTILITIES
# ═══════════════════════════════════════════════════════════════════════════════

_loss1h  = nn.HuberLoss(delta=1.0, reduction="mean")
_loss13c = nn.HuberLoss(delta=5.0, reduction="mean")






# AMP scaler for mixed-precision training (no-op on CPU)
_use_amp = torch.cuda.is_available()
_scaler  = torch.amp.GradScaler("cuda", enabled=_use_amp)


# ═══════════════════════════════════════════════════════════════════════════════
# 6a. CHECKPOINT & RESUME SYSTEM
#     Saves model state every CHECKPOINT_EVERY epochs so training can be
#     resumed across Kaggle's 12-hour session limit.
# ═══════════════════════════════════════════════════════════════════════════════































CHECKPOINT_EXTS = (".pt", ".pth", ".ckpt")


























# ═══════════════════════════════════════════════════════════════════════════════
# 7. MULTI-SEED TRAINING  (FIX R2)
#    Runs training N times with different seeds and returns all metrics.
# ═══════════════════════════════════════════════════════════════════════════════







# ═══════════════════════════════════════════════════════════════════════════════
# 8. VALID ABLATION STUDY  (FIX R1)
#    Each variant retrains from scratch on a feature-masked dataset.
# ═══════════════════════════════════════════════════════════════════════════════





# ═══════════════════════════════════════════════════════════════════════════════
# 9. SCAFFOLD SPLIT
# ═══════════════════════════════════════════════════════════════════════════════







# ═══════════════════════════════════════════════════════════════════════════════
# 10. DATASET STATISTICS TABLE  (FIX R5)
# ═══════════════════════════════════════════════════════════════════════════════



# ═══════════════════════════════════════════════════════════════════════════════
# 11. PER-ENVIRONMENT ERROR BREAKDOWN  (FIX R4)
# ═══════════════════════════════════════════════════════════════════════════════





# ═══════════════════════════════════════════════════════════════════════════════
# 11b. PER-ENVIRONMENT 3D GAIN ANALYSIS  (addresses MAJOR W3)
#
#  The pooled ablation shows 3D geometry costs only +0.031 ppm when removed.
#  Reviewers correctly note this is weak justification for the "3D-Aware" framing.
#  The fix is to show that the 3D benefit is unevenly distributed: aromatic/vinyl
#  and aldehyde environments (where ring-current shielding dominates) should
#  show a substantially larger degradation than alkyl environments.
#
#  This function runs the full model and the −3D variant side-by-side on the
#  test set and reports per-environment MAE differences.
#  Call it AFTER train_ablation_variant(mask_3d=True) has been run and its
#  model checkpoint is available.
# ═══════════════════════════════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════════════════════════════
# 11c. FLEXIBILITY ANALYSIS  (addresses MAJOR W5)
#
#  NMR shifts are ensemble-averaged. The model uses a single MMFF94s conformer.
#  This analysis quantifies whether prediction error scales with the number of
#  rotatable bonds — the simplest proxy for conformational flexibility.
#  Reviewers demand at minimum: (a) what fraction of test molecules have ≥3
#  rotatable bonds, and (b) whether MAE scales with flexibility.
# ═══════════════════════════════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════════════════════════════





# ═══════════════════════════════════════════════════════════════════════════════
# 13. INFERENCE TIMING  (FIX R6)
# ═══════════════════════════════════════════════════════════════════════════════





# ═══════════════════════════════════════════════════════════════════════════════
# 14. INTERPRETABILITY
# ═══════════════════════════════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════════════════════════════
# 15. COMPARISON TABLE  (expanded per reviewer W2 — all requested baselines)
# ═══════════════════════════════════════════════════════════════════════════════





# ═══════════════════════════════════════════════════════════════════════════════
# 16. PLOT HELPERS
# ═══════════════════════════════════════════════════════════════════════════════







N_THRESHOLD = 10   # minimum observations per bin to be considered reliable




# ═══════════════════════════════════════════════════════════════════════════════
# 17. MAIN
# ═══════════════════════════════════════════════════════════════════════════════
