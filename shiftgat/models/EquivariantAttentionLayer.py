from shiftgat.common import *
from shiftgat.models.compute_local_frames import compute_local_frames


class EquivariantAttentionLayer(nn.Module):
    """
    Combines E(3) Equivariant Message Passing with Distance-Aware Attention.
    Updates both scalar invariant features (h) and vector equivariant coordinates (x).
    """
    def __init__(self, hidden_dim, edge_dim, heads=8, dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.heads = heads
        self.head_dim = hidden_dim // heads
        
        # Message MLP (phi_e) - computes edge messages
        # Input dimensions:
        #   hidden_dim * 2  : concatenated source + destination node features
        #   + edge_dim      : bond topology features
        #   + 1             : log-compressed squared distance
        #   + 3             : Extension 2 — local-frame projection (e1·r, e2·r, e3·r)
        #   + 1             : Extension 3 — 3-body angular cosine
        self.edge_mlp = nn.Sequential(
            Linear(hidden_dim * 2 + edge_dim + 1 + 3 + 1, hidden_dim),
            nn.SiLU(),
            Linear(hidden_dim, hidden_dim),
            nn.SiLU()
        )
        
        # Attention computation
        self.attn_mlp = nn.Sequential(
            Linear(hidden_dim, heads),
            nn.LeakyReLU(0.2)
        )
        
        # Coordinate update MLP (phi_x) - models vector anisotropy
        self.coord_mlp = nn.Sequential(
            Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            Linear(hidden_dim, 1, bias=False)
        )
        
        # Node update MLP (phi_h)
        self.node_mlp = nn.Sequential(
            Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            Linear(hidden_dim, hidden_dim)
        )
        
        self.pre_norm = LayerNorm(hidden_dim)
        self.drop = Dropout(dropout)

    def forward(self, h, pos, edge_index, edge_attr):
        src, dst = edge_index
        
        # 1. Compute relative positions and invariant distances
        rel_pos = pos[src] - pos[dst]  # Equivariant vector [E, 3]
        dist_sq = torch.sum(rel_pos**2, dim=-1, keepdim=True).clamp(min=1e-8)  # [E, 1]
        sq_dist = torch.log1p(dist_sq)  # log-compressed, safe under fp16 1]
        
        h_norm = self.pre_norm(h)

        # ── Extension 2: Gauge-Invariant Local Reference Frame projection ──────
        # Build a per-atom orthonormal frame (e1, e2, e3) from bonded neighbours.
        # Project the equivariant rel_pos vector into the frame of the DESTINATION
        # atom so that the scalar message MLP receives purely invariant geometry.
        frames     = compute_local_frames(pos, edge_index)   # [N, 3, 3]
        # frames[i] = [e1_i | e2_i | e3_i]  (rows), shape [N, 3, 3]
        dst_frames = frames[dst]                             # [E, 3, 3]
        # Normalise rel_pos for projection (direction only; magnitude is in sq_dist)
        rel_dir    = rel_pos / (dist_sq.sqrt() + 1e-8)      # [E, 3], unit vector
        # (v · e_k) = batched dot products via einsum
        frame_proj = torch.einsum("ei,eji->ej", rel_dir, dst_frames)  # [E, 3]

        # ── Extension 3: 3-Body Angular Cosine Feature ───────────────────────
        # For each atom i (as dst), aggregate the mean normalised incoming direction
        # across all neighbours j.  The cosine of each individual edge direction
        # against this aggregate axis encodes the bond-angle environment (3-body)
        # without the O(N³) cost of explicit triplet enumeration.
        from torch_scatter import scatter_add
        mean_dir_raw  = scatter_add(rel_dir, dst, dim=0,
                                    dim_size=pos.size(0))    # [N, 3]
        mean_dir_norm = mean_dir_raw.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        mean_dir      = mean_dir_raw / mean_dir_norm          # [N, 3] — local axis
        # cos θ_ijk approximation: alignment of each bond direction with local axis
        cos_3body     = (rel_dir * mean_dir[dst]).sum(-1, keepdim=True)  # [E, 1]

        # 2. Compute edge messages (now includes local-frame + 3-body features)
        edge_input = torch.cat(
            [h_norm[src], h_norm[dst], edge_attr, sq_dist,
             frame_proj, cos_3body],          # Extensions 2 and 3
            dim=-1
        )
        m_ij = self.edge_mlp(edge_input)      # [E, hidden_dim]
        
        # 3. Attention mechanism over messages
        attn_logits = self.attn_mlp(m_ij) # [E, heads]
        
        # PyTorch Geometric softmax over neighborhoods
        from torch_geometric.utils import softmax
        alpha = softmax(attn_logits, dst, dim=0) # [E, heads]
        alpha = self.drop(alpha)
        
        # Reshape for multi-head attention application
        m_ij_heads = m_ij.view(-1, self.heads, self.head_dim)
        weighted_m_ij = (m_ij_heads * alpha.unsqueeze(-1)).view(-1, self.hidden_dim)
        
        # 4. Aggregate scalar messages
        from torch_scatter import scatter_add
        m_i = scatter_add(weighted_m_ij, dst, dim=0, dim_size=h.size(0))
        
        # 5. Coordinate Update (Equivariant vector channel)
        # Senses the direction of shielding groups
        raw_weights  = self.coord_mlp(m_ij)                          # [E, 1]
        coord_weights = torch.tanh(raw_weights) / (dist_sq + 1.0)   # bounded + distance-damped
        pos_update   = scatter_add(rel_pos * coord_weights, dst, dim=0, dim_size=pos.size(0))
        pos_new      = pos + 0.1 * pos_update
        
        # 6. Final Scalar Update
        h_new = self.node_mlp(torch.cat([h_norm, m_i], dim=-1))
        h_out = h + h_new  # Residual
        h_out = torch.nan_to_num(h_out, nan=0.0, posinf=1.0, neginf=-1.0)

        return h_out, pos_new
