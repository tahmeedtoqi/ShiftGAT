from shiftgat.common import *
from shiftgat.models._mlp import _mlp


class ShiftGATv3_NoGlobalCtx(nn.Module):
    """
    ShiftGATv3 with global context injection removed.
    No mean-pooling, no global_proj, no concatenation.
    Prediction heads take mdim inputs (not mdim*2).

    Diff vs ShiftGATv3: encode() returns raw node embeddings without
    the graph-level summary concatenated in.  Everything else is identical.
    """
    def __init__(self, atom_dim=ATOM_FEAT_DIM, bond_dim=BOND_FEAT_DIM,
                 hidden_dim=128, heads=8, num_layers=6, dropout=0.25):
        super().__init__()
        mdim            = hidden_dim * heads
        self.input_proj = nn.Sequential(
            Linear(atom_dim, mdim), nn.ELU(), LayerNorm(mdim), Dropout(dropout))
        self.blocks     = nn.ModuleList([
            ResGATBlock(mdim, hidden_dim, heads, bond_dim, dropout,
                        update_edges=(i % 2 == 0))
            for i in range(num_layers)
        ])
        # Heads now take mdim (not mdim*2) — no global concat
        self.head_1h  = _mlp(mdim, (0.5, 0.25, 0.125), dropout)
        self.head_13c = _mlp(mdim, (0.5, 0.25, 0.125), dropout)

    def encode(self, x, edge_index, edge_attr, batch=None):
        x = self.input_proj(x)
        for b in self.blocks:
            x, edge_attr = b(x, edge_index, edge_attr)
        # No global pool — return raw node embeddings directly
        return x

    def forward(self, x, edge_index, edge_attr, batch=None):
        e = self.encode(x, edge_index, edge_attr, batch)
        return self.head_1h(e).squeeze(-1), self.head_13c(e).squeeze(-1)

    def get_embeddings(self, x, ei, ea, batch=None):
        return self.encode(x, ei, ea, batch)
