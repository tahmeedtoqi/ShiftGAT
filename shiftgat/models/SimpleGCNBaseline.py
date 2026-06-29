from shiftgat.common import *
from shiftgat.models._mlp import _mlp


class SimpleGCNBaseline(nn.Module):
    """
    Simple apples-to-apples 2D GCN baseline.

    It uses the same atom labels/features and train/validation/test protocol
    as ShiftGATv3, but intentionally ignores edge attributes and ETKDG-derived
    3D geometry. This makes the random-vs-scaffold degradation measurable
    without claiming a new architecture.
    """
    def __init__(self, atom_dim=ATOM_FEAT_DIM, hidden_dim=256,
                 num_layers=4, dropout=0.1):
        super().__init__()
        dims = [atom_dim] + [hidden_dim] * num_layers
        self.convs = nn.ModuleList([
            GCNConv(dims[i], dims[i + 1]) for i in range(num_layers)
        ])
        self.norms = nn.ModuleList([LayerNorm(hidden_dim)
                                    for _ in range(num_layers)])
        self.drop = Dropout(dropout)
        self.global_proj = nn.Sequential(
            Linear(hidden_dim, hidden_dim), nn.ELU(), LayerNorm(hidden_dim))
        self.head_1h = _mlp(hidden_dim * 2, (0.5, 0.25), dropout)
        self.head_13c = _mlp(hidden_dim * 2, (0.5, 0.25), dropout)

    def encode(self, x, edge_index, edge_attr=None, batch=None):
        del edge_attr  # Edge/geometry attributes are ignored by design.
        h = x
        for conv, norm in zip(self.convs, self.norms):
            h = self.drop(norm(F.relu(conv(h, edge_index))))
        if batch is not None:
            g = global_mean_pool(h, batch)
            g_ctx = self.global_proj(g[batch])
        else:
            g = h.mean(dim=0, keepdim=True)
            g_ctx = self.global_proj(g.expand_as(h))
        return torch.cat([h, g_ctx], dim=-1)

    def forward(self, x, edge_index, edge_attr=None, batch=None):
        e = self.encode(x, edge_index, edge_attr=edge_attr, batch=batch)
        return self.head_1h(e).squeeze(-1), self.head_13c(e).squeeze(-1)
