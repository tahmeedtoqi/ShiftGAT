from shiftgat.common import *
from shiftgat.models._mlp import _mlp


class ShiftGATv3_NoEdgeUpdate(nn.Module):
    """
    ShiftGATv3 with the interleaved EdgeUpdate MLP completely disabled.
    Edge features are initialised from bond topology + 3D geometry and
    then kept static throughout all GATv2 layers.

    Diff vs ShiftGATv3: update_edges=False for every ResGATBlock.
    Everything else (depth, width, global context, heads) is identical
    so the comparison isolates the edge-update contribution only.
    """
    def __init__(self, atom_dim=ATOM_FEAT_DIM, bond_dim=BOND_FEAT_DIM,
                 hidden_dim=128, heads=8, num_layers=6, dropout=0.25):
        super().__init__()
        mdim            = hidden_dim * heads
        self.input_proj = nn.Sequential(
            Linear(atom_dim, mdim), nn.ELU(), LayerNorm(mdim), Dropout(dropout))
        self.blocks     = nn.ModuleList([
            # update_edges=False for every layer — static edges throughout
            ResGATBlock(mdim, hidden_dim, heads, bond_dim, dropout,
                        update_edges=False)
            for _ in range(num_layers)
        ])
        self.global_proj = nn.Sequential(
            Linear(mdim, mdim), nn.ELU(), LayerNorm(mdim))
        self.head_1h  = _mlp(mdim * 2, (0.5, 0.25, 0.125), dropout)
        self.head_13c = _mlp(mdim * 2, (0.5, 0.25, 0.125), dropout)

    def encode(self, x, edge_index, edge_attr, batch=None):
        x = self.input_proj(x)
        for b in self.blocks:
            x, edge_attr = b(x, edge_index, edge_attr)
        if batch is not None:
            from torch_geometric.nn import global_mean_pool
            g     = global_mean_pool(x, batch)
            g_ctx = self.global_proj(g[batch])
        else:
            g     = x.mean(dim=0, keepdim=True)
            g_ctx = self.global_proj(g.expand_as(x))
        return torch.cat([x, g_ctx], dim=-1)

    def forward(self, x, edge_index, edge_attr, batch=None):
        e = self.encode(x, edge_index, edge_attr, batch)
        return self.head_1h(e).squeeze(-1), self.head_13c(e).squeeze(-1)

    def get_embeddings(self, x, ei, ea, batch=None):
        return self.encode(x, ei, ea, batch)
